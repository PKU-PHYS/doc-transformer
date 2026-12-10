import unittest
import numpy as np
import torch
from pymatgen.core import Structure, Lattice

from config import ModelConfig, get_configs
from data.base import collate_fn, compute_single_structural_bias
from data.matbench.loader import structure_to_json
from data.matbench.dataset import MatbenchDataset
from model.document_transformer import DocumentTransformer
from model.json_parser import JSONParser
from model.spatial import (
    SPATIAL_FEAT_DIM,
    compute_spatial_pair_features,
    detect_and_extract_euclidean_spatial,
    lattice_params_to_matrix,
)


class _DummyFrozenLM:
    def __init__(self, dim: int = 16):
        self._dim = dim

    def dim(self) -> int:
        return self._dim

    def encode(self, texts):
        rows = []
        for t in texts:
            g = torch.Generator().manual_seed(abs(hash(t)) % (2**31))
            v = torch.randn(self._dim, generator=g)
            rows.append(v / v.norm().clamp_min(1e-8))
        return torch.stack(rows, dim=0) if rows else torch.zeros((0, self._dim))


class TestUniversalSpatialCapability(unittest.TestCase):
    def test_o3_rotation_reflection_translation_and_pbc_invariance(self):
        rng = np.random.default_rng(123)
        L = lattice_params_to_matrix(4.0, 4.1, 4.25, 88.0, 91.5, 92.0)
        frac = np.array([
            [0.02, 0.05, 0.01],
            [0.51, 0.48, 0.53],
            [0.50, 0.02, 0.03],
            [0.01, 0.52, 0.04],
            [0.03, 0.01, 0.54],
        ], dtype=np.float64)
        base_feats = compute_spatial_pair_features(frac, lattice=L, frac_coords=True)
        self.assertEqual(base_feats.shape, (5, 5, SPATIAL_FEAT_DIM))
        self.assertTrue(torch.isfinite(base_feats).all())
        # Verify self-image periodicity (i == i, n != 0) is non-zero for 4 A cell
        self.assertGreater(float(base_feats[0, 0, 0:24].abs().sum()), 0.1)
        # Verify 3-body angular features are non-zero
        self.assertGreater(float(base_feats[:, :, 28:40].abs().sum()), 0.1)

        # Random improper orthogonal matrix Q in O(3) (det = -1, rotation + reflection)
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) > 0:
            Q[:, 0] *= -1.0
        L_rot = L @ Q
        # Random fractional translation + integer periodic wrap shifts
        shift = np.array([0.37, -1.62, 2.84])
        frac_shifted = (frac + shift) % 1.0
        rot_feats = compute_spatial_pair_features(frac_shifted, lattice=L_rot, frac_coords=True)
        self.assertTrue(torch.allclose(base_feats.float(), rot_feats.float(), atol=5e-3))

        # Non-periodic Euclidean O(3) + translation invariance
        pts = rng.uniform(-2.0, 2.0, size=(6, 3))
        e_base = compute_spatial_pair_features(pts, lattice=None, adaptive_scale=True)
        pts_rot = pts @ Q + np.array([15.3, -9.2, 4.7])
        e_rot = compute_spatial_pair_features(pts_rot, lattice=None, adaptive_scale=True)
        self.assertTrue(torch.allclose(e_base.float(), e_rot.float(), atol=5e-3))

    def test_matbench_spatial_sites_supercell_and_rotation_invariance_end_to_end(self):
        torch.manual_seed(42)
        s1 = Structure(
            Lattice.tetragonal(4.0, 4.18),
            ["Ti", "O", "O", "O", "Ba"],
            [[0.0, 0.0, 0.02], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.52], [0.5, 0.5, 0.5]],
        )
        # Build 2x2x2 supercell AND rotate + translate it arbitrarily
        s2 = s1.copy()
        s2.make_supercell([2, 2, 2])
        rng = np.random.default_rng(7)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        s2 = Structure(
            Lattice(s2.lattice.matrix @ Q),
            [st.specie for st in s2],
            (s2.frac_coords + np.array([0.23, 0.71, -0.41])) % 1.0,
        )

        opts = dict(
            add_composition=True,
            drop_coords=True,
            add_comp_ewald=True,
            add_comp_nn=True,
            add_density=True,
            add_spacegroup=True,
            add_nn_stats=True,
            add_mean_bonds=True,
            add_rich_element_props=True,
            add_comp_angles=True,
            add_spatial_sites=True,
        )
        d1 = structure_to_json(s1, target_val=1.5, **opts)
        d2 = structure_to_json(s2, target_val=1.5, **opts)
        self.assertEqual(len(d1["spatial_sites"]), 5)
        self.assertEqual(len(d2["spatial_sites"]), 5)
        self.assertTrue(
            torch.allclose(d1["_spatial_pair_feats"].float(), d2["_spatial_pair_feats"].float(), atol=1e-2)
        )

        # End-to-end MatbenchDataset -> collate_fn -> DocumentTransformer spatial_hybrid invariance
        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)
        mcfg, _ = get_configs("small", arch="spatial_hybrid")
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_edge = 16
        mcfg.spatial_d_geo = 32

        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(mcfg, lm)
        model.set_target_scaler(1.0, 1.0)

        # Take 2 training steps so zero-init edge_to_bias & geo_layers activate non-zero weights
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl1, pm1, bias_indices=bi1)
            loss = model.compute_loss(out, bl1, bm1)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        # Verify gradients flowed through ALL spatial components
        sp = model.transformer.spatial_encoder
        self.assertIsNotNone(sp.edge_to_bias.weight.grad)
        self.assertIsNotNone(sp.tri_update.out_proj.weight.grad)
        self.assertIsNotNone(sp.geo_layers[0].out_proj.weight.grad)
        self.assertGreater(sp.edge_to_bias.weight.grad.abs().sum().item(), 0.0)

        # Verify exact supercell + O(3) rotation + translation invariance of predictions!
        model.eval()
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        with torch.no_grad():
            o1 = model(bl1, pm1, bias_indices=bi1)
            o2 = model(bl2, pm2, bias_indices=bi2)
            t1_idx = next(iter(bm1[0].keys()))
            t2_idx = next(iter(bm2[0].keys()))
            p1 = model.decode_head.predict_number(o1[0, t1_idx:t1_idx + 1])
            p2 = model.decode_head.predict_number(o2[0, t2_idx:t2_idx + 1])
        self.assertTrue(
            torch.allclose(p1, p2, rtol=1e-3, atol=2e-3),
            f"p1={p1.item()} vs p2={p2.item()}",
        )

        # Verify batch padding invariance with variable N (e.g. 5-atom crystal + 2-atom crystal)
        s_small = Structure(Lattice.cubic(3.5), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        d_small = structure_to_json(s_small, target_val=0.8, **opts)
        ds_pair = MatbenchDataset([d1, d_small], max_tokens=256)
        bl_p, _, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        bl_s, _, pm_s, bi_s = collate_fn([ds_pair[1]], max_tokens=256)
        with torch.no_grad():
            out_p = model(bl_p, pm_p, bias_indices=bi_p)
            out_s = model(bl_s, pm_s, bias_indices=bi_s)
        n_tok_small = len(bl_s[0])
        self.assertTrue(torch.allclose(out_p[1, :n_tok_small], out_s[0], atol=1e-4))

    def test_universal_euclidean_json_spatial_detection_and_bypass(self):
        doc = {
            "particles": [
                {"type": "A", "x": 0.0, "y": 0.0, "z": 0.0},
                {"type": "B", "x": 1.0, "y": 0.0, "z": 0.0},
                {"type": "A", "x": 0.0, "y": 1.5, "z": 0.5},
            ],
            "target": "[MASK]",
        }
        leaves = JSONParser().parse(doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        sp_feats, leaf_ent = detect_and_extract_euclidean_spatial(leaves)
        self.assertEqual(sp_feats.shape, (3, 3, SPATIAL_FEAT_DIM))
        self.assertEqual(int((leaf_ent == 0).sum()), 4)
        self.assertEqual(int((leaf_ent == 1).sum()), 4)
        self.assertEqual(int((leaf_ent == 2).sum()), 4)
        self.assertEqual(int(leaf_ent[-1]), -1)  # target [MASK] is non-spatial

        # Non-spatial doc should bypass spatial module cleanly with zero error
        non_sp_doc = {"a": 1.0, "b": 2.0, "target": "[MASK]"}
        ns_leaves = JSONParser().parse(non_sp_doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        ns_bias = compute_single_structural_bias(ns_leaves)
        mcfg, _ = get_configs("small", arch="spatial_hybrid")
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        model = DocumentTransformer(mcfg, _DummyFrozenLM(16)).eval()
        bl, _, pm, bi = collate_fn([(ns_leaves, {2: (1.0, "number")}, ns_bias)], max_tokens=64)
        with torch.no_grad():
            out = model(bl, pm, bias_indices=bi)
        self.assertEqual(out.shape, (1, 3, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_unified_pure_transformer_and_multiquery_mask(self):
        """unified: Pure Transformer (NO sidecar GNN, NO AttnRes) with Factorized
        Pair-Value Injection + Full-Depth Multi-Query [MASK]_K must:
        1) have geo_layers=None and spatial_pv_proj active on every layer,
        2) preserve exact O(3) + supercell invariance through predict_masked_numbers,
        3) preserve exact context invariance & batch padding invariance under K>1,
        4) flow finite gradients to spatial_pv_proj, edge_to_bias, mask_query_offsets, multi_mask_w.
        """
        import math
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn

        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.52], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        ang = 0.91
        R = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang),  np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ])
        rot_sup = Structure(
            Lattice(sup.lattice.matrix @ R.T),
            [str(s.specie) for s in sup],
            [s.frac_coords for s in sup],
        )

        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True)
        d1 = structure_to_json(base, target_val=1.25, **opts)
        d2 = structure_to_json(rot_sup, target_val=1.25, **opts)
        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)

        torch.manual_seed(7)
        mcfg, _ = get_configs("small", arch="unified")
        self.assertTrue(mcfg.use_spatial_pure_attn)
        self.assertFalse(mcfg.use_attn_res)
        self.assertEqual(mcfg.multi_mask_k, 8)
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_edge = 16
        mcfg.multi_mask_k = 4

        model = DocumentTransformer(mcfg, _DummyFrozenLM(16))
        model.set_target_scaler(1.0, 1.0)

        # Verify pure Transformer: NO sidecar GNN, Pair-Value projection present in attention
        sp = model.transformer.spatial_encoder
        self.assertIsNone(sp.geo_layers)
        self.assertIsNotNone(model.transformer.layers[0].spatial_pv_proj)
        self.assertIsNotNone(model.mask_query_offsets)
        self.assertIsNotNone(model.decode_head.multi_mask_w)

        # Take 2 training steps to activate zero-init spatial_pv_proj & edge_to_bias
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl1, pm1, bias_indices=bi1)
            loss = model.compute_loss(out, bl1, bm1)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        # Verify gradients flowed into Pure-Attention spatial & Multi-Query [MASK]_K params
        self.assertIsNotNone(sp.edge_to_bias.weight.grad)
        self.assertIsNotNone(model.transformer.layers[0].spatial_pv_proj.weight.grad)
        self.assertIsNotNone(model.mask_query_offsets.grad)
        self.assertIsNotNone(model.decode_head.multi_mask_w.grad)
        self.assertGreater(model.transformer.layers[0].spatial_pv_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.mask_query_offsets.grad.abs().sum().item(), 0.0)

        # Verify exact O(3) + supercell invariance via predict_masked_numbers
        model.eval()
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        with torch.no_grad():
            o1 = model(bl1, pm1, bias_indices=bi1)
            t1_idx = next(iter(bm1[0].keys()))
            p1 = model.predict_masked_numbers(o1, [(0, t1_idx)])
            o2 = model(bl2, pm2, bias_indices=bi2)
            t2_idx = next(iter(bm2[0].keys()))
            p2 = model.predict_masked_numbers(o2, [(0, t2_idx)])
        self.assertEqual(p1.shape, (1,))
        self.assertTrue(
            torch.allclose(p1, p2, rtol=1e-3, atol=2e-3),
            f"p1={p1.item()} vs p2={p2.item()}",
        )

        # Verify batch padding invariance with variable N and multi_mask_k > 1
        s_small = Structure(Lattice.cubic(3.5), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        d_small = structure_to_json(s_small, target_val=0.8, **opts)
        ds_pair = MatbenchDataset([d1, d_small], max_tokens=256)
        bl_p, bm_p, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        bl_s, bm_s, pm_s, bi_s = collate_fn([ds_pair[1]], max_tokens=256)
        with torch.no_grad():
            out_p = model(bl_p, pm_p, bias_indices=bi_p)
            idx_p = next(iter(bm_p[1].keys()))
            pred_p = model.predict_masked_numbers(out_p, [(1, idx_p)])
            out_s = model(bl_s, pm_s, bias_indices=bi_s)
            idx_s = next(iter(bm_s[0].keys()))
            pred_s = model.predict_masked_numbers(out_s, [(0, idx_s)])
        self.assertTrue(torch.allclose(pred_p, pred_s, atol=1e-4), f"pred_p={pred_p.item()} vs pred_s={pred_s.item()}")
        n_tok_small = len(bl_s[0])
        self.assertTrue(torch.allclose(out_p[1, :n_tok_small], out_s[0], atol=1e-4))

    def test_unified_entity_norm_and_swiglu_multiquery_head(self):
        """Unified pure-Transformer architecture: conditional entity-normalized Pair-Value
        injection + Residual SwiGLU Multi-Query [MASK]_K readout (for heavy-tailed targets)."""
        import math
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn

        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.52], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True)
        d1 = structure_to_json(base, target_val=25.0, **opts)  # heavy-tailed target
        d2 = structure_to_json(sup, target_val=25.0, **opts)
        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)

        torch.manual_seed(11)
        mcfg, _ = get_configs("small", arch="unified")
        self.assertTrue(mcfg.use_spatial_pure_attn)
        self.assertTrue(mcfg.use_spatial_entity_norm)
        self.assertEqual(mcfg.decode_head_type, "mlp")
        self.assertEqual(mcfg.multi_mask_k, 8)
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_edge = 16
        mcfg.multi_mask_k = 4

        model = DocumentTransformer(mcfg, _DummyFrozenLM(16))
        model.set_target_scaler(2.0, 1.0)
        self.assertIsNone(model.transformer.spatial_encoder.geo_layers)
        self.assertIsNotNone(model.transformer.layers[0].spatial_pv_tau)
        self.assertIsNotNone(model.decode_head.multi_mask_mlp_out)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        for _ in range(3):
            opt.zero_grad()
            out = model(bl1, pm1, bias_indices=bi1)
            loss = model.compute_loss(out, bl1, bm1)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        self.assertGreater(model.transformer.layers[0].spatial_pv_tau.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.decode_head.multi_mask_mlp_out.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.decode_head.mlp_gate.weight.grad.abs().sum().item(), 0.0)

        model.eval()
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        with torch.no_grad():
            o1 = model(bl1, pm1, bias_indices=bi1)
            p1 = model.predict_masked_numbers(o1, [(0, next(iter(bm1[0].keys())))])
            o2 = model(bl2, pm2, bias_indices=bi2)
            p2 = model.predict_masked_numbers(o2, [(0, next(iter(bm2[0].keys())))])
        self.assertTrue(
            torch.allclose(p1, p2, rtol=1e-3, atol=2e-3),
            f"p1={p1.item()} vs p2={p2.item()}",
        )

    def test_dynamic_entity_edge_coevolution_and_invariance(self):
        """Layer-wise dynamic entity-edge co-evolution updates (B, N, N, d_edge) across
        depth while preserving exact O(3)/supercell invariance and batch padding invariance."""
        import math
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn

        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.52], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True)
        d1 = structure_to_json(base, target_val=1.5, **opts)
        d2 = structure_to_json(sup, target_val=1.5, **opts)
        s_small = Structure(Lattice.cubic(3.5), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        d_small = structure_to_json(s_small, target_val=0.8, **opts)

        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)
        ds_pair = MatbenchDataset([d1, d_small], max_tokens=256)

        torch.manual_seed(17)
        mcfg, _ = get_configs("small", arch="unified")
        mcfg.use_spatial_dynamic_edge = True
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 4
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_edge = 16
        mcfg.multi_mask_k = 4

        model = DocumentTransformer(mcfg, _DummyFrozenLM(16))
        model.set_target_scaler(1.0, 1.0)
        sp = model.transformer.spatial_encoder
        self.assertIsNotNone(sp.dynamic_edge_updates)
        self.assertIn("1", sp.dynamic_edge_updates)
        self.assertIn("2", sp.dynamic_bias_projs)
        self.assertIn("3", sp.dynamic_bias_projs)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        for _ in range(3):
            opt.zero_grad()
            out = model(bl1, pm1, bias_indices=bi1)
            loss = model.compute_loss(out, bl1, bm1)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        self.assertGreater(sp.dynamic_edge_updates["1"].mlp_out.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(sp.dynamic_bias_projs["2"].weight.grad.abs().sum().item(), 0.0)

        # Verify exact supercell invariance
        model.eval()
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        with torch.no_grad():
            o1 = model(bl1, pm1, bias_indices=bi1)
            p1 = model.predict_masked_numbers(o1, [(0, next(iter(bm1[0].keys())))])
            o2 = model(bl2, pm2, bias_indices=bi2)
            p2 = model.predict_masked_numbers(o2, [(0, next(iter(bm2[0].keys())))])
        self.assertTrue(torch.allclose(p1, p2, rtol=5e-3, atol=1e-2), f"p1={p1.item()} vs p2={p2.item()}")

        # Verify variable-N batch padding invariance
        bl_p, bm_p, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        bl_s, bm_s, pm_s, bi_s = collate_fn([ds_pair[1]], max_tokens=256)
        with torch.no_grad():
            op = model(bl_p, pm_p, bias_indices=bi_p)
            pp = model.predict_masked_numbers(op, [(1, next(iter(bm_p[1].keys())))])
            os_ = model(bl_s, pm_s, bias_indices=bi_s)
            ps = model.predict_masked_numbers(os_, [(0, next(iter(bm_s[0].keys())))])
        self.assertTrue(torch.allclose(pp, ps, atol=1e-4), f"pp={pp.item()} vs ps={ps.item()}")

    def test_spatial_frame_o3_pbc_supercell_and_gradients(self):
        """Zero-histogram spatial_frame mode (Crystalformer + CrystalFramer):
        1. Exact multi-image resolution (no collision even on N=2 cells)
        2. Exact O(3) rotation + translation invariance on non-periodic 3D JSON
        3. Exact PBC supercell + variable-N batch padding invariance on crystals
        4. Non-zero gradients across sigma_proj, rad_bias, val_geo, qkv, out_proj."""
        import math
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn, compute_single_structural_bias
        from model.json_parser import JSONParser, LeafNode
        from model.spatial import compute_spatial_knn_vectors, extract_spatial_knn_from_leaves

        # 1. Multi-image resolution on tiny 2-atom BCC cell
        lat = np.eye(3) * 3.0
        ni, nv, nm = compute_spatial_knn_vectors(
            np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), lattice=lat, frac_coords=True, k_neighbors=24
        )
        self.assertEqual(ni.shape, (2, 24))
        self.assertEqual(nv.shape, (2, 24, 3))
        self.assertTrue(bool(nm.all()))  # All 24 periodic images populated despite N=2!

        # 2. Exact O(3) rotation + reflection + translation invariance on non-periodic 3D JSON
        rng = np.random.default_rng(7)
        pts = rng.normal(size=(7, 3)) * 2.5
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Q[:, 0] *= -1.0  # reflection (det = -1, full O(3))
        pts_rot = pts @ Q.T + np.array([15.3, -8.2, 4.1])

        def _make_nonperiodic(coords_arr):
            doc = {
                "particles": [
                    {"id": f"p{i}", "mass": float(i + 1), "x": float(c[0]), "y": float(c[1]), "z": float(c[2])}
                    for i, c in enumerate(coords_arr)
                ],
                "target": 3.14,
            }
            leaves = JSONParser().parse(doc, ["scene"], [0], [JSONParser._key_hash("scene")], [])
            # Mask x,y,z raw leaves? No: test pure spatial_frame on schema without leaking raw coords
            doc_noxyz = {
                "particles": [{"id": f"p{i}", "mass": float(i + 1)} for i in range(len(coords_arr))],
                "target": 3.14,
            }
            leaves = JSONParser().parse(doc_noxyz, ["scene"], [0], [JSONParser._key_hash("scene")], [])
            sb = compute_single_structural_bias(leaves)
            k_i, k_v, k_m = compute_spatial_knn_vectors(coords_arr, lattice=None, k_neighbors=12)
            le = torch.full((len(leaves),), -1, dtype=torch.int16)
            gid_map = {}
            for idx_l, lf in enumerate(leaves):
                if len(lf.path) >= 3 and lf.path[1] == "particles" and lf.path_types[2] == 1:
                    gid = int(lf.path_ids[2])
                    if gid not in gid_map:
                        gid_map[gid] = len(gid_map)
                    le[idx_l] = gid_map[gid]
            sb["spatial_nbr_idx"], sb["spatial_nbr_vec"], sb["spatial_nbr_mask"], sb["leaf_entity_id"] = k_i, k_v, k_m, le
            t_idx = next(idx_l for idx_l, lf in enumerate(leaves) if lf.path[-1] == "target")
            t_lf = leaves[t_idx]
            leaves[t_idx] = LeafNode(
                path=t_lf.path, path_types=t_lf.path_types, path_ids=t_lf.path_ids,
                group_ids=t_lf.group_ids, value=None, value_type="mask",
            )
            return (leaves, {t_idx: (3.14, "number")}, sb)

        torch.manual_seed(23)
        mcfg, _ = get_configs("small", arch="spatial_frame")
        self.assertEqual(mcfg.spatial_mode, "frame")
        self.assertIsNone(DocumentTransformer(mcfg, _DummyFrozenLM(mcfg.frozen_lm_dim)).transformer.spatial_encoder)
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.multi_mask_k = 4
        model = DocumentTransformer(mcfg, _DummyFrozenLM(16))
        model.set_target_scaler(1.0, 1.0)
        self.assertIsNotNone(model.transformer.frame_spatial_layers)

        # Gradient flow check
        item_a = _make_nonperiodic(pts)
        item_b = _make_nonperiodic(pts_rot)
        bl_a, bm_a, pm_a, bi_a = collate_fn([item_a], max_tokens=256)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl_a, pm_a, bias_indices=bi_a)
            loss = model.compute_loss(out, bl_a, bm_a)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()
        fl0 = model.transformer.frame_spatial_layers[0]
        self.assertGreater(fl0.sigma_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(fl0.val_geo[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(fl0.out_proj.weight.grad.abs().sum().item(), 0.0)

        # Exact O(3) + translation invariance after training updates
        model.eval()
        bl_b, bm_b, pm_b, bi_b = collate_fn([item_b], max_tokens=256)
        with torch.no_grad():
            pa = model.predict_masked_numbers(model(bl_a, pm_a, bias_indices=bi_a), [(0, next(iter(bm_a[0].keys())))])
            pb = model.predict_masked_numbers(model(bl_b, pm_b, bias_indices=bi_b), [(0, next(iter(bm_b[0].keys())))])
        self.assertTrue(torch.allclose(pa, pb, rtol=1e-3, atol=2e-3), f"O(3) mismatch: pa={pa.item()} vs pb={pb.item()}")

        # 3. Exact PBC supercell + variable-N batch padding invariance on periodic crystals
        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.52], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        s_small = Structure(Lattice.cubic(3.5), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True)
        d1 = structure_to_json(base, target_val=1.5, **opts)
        d2 = structure_to_json(sup, target_val=1.5, **opts)
        d3 = structure_to_json(s_small, target_val=0.8, **opts)
        # Verify site_ewald is NOT attached when add_comp_ewald=False and add_ewald=False
        self.assertFalse(any("site_ewald" in s for s in d1["spatial_sites"]))
        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)
        ds_pair = MatbenchDataset([d1, d3], max_tokens=256)

        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        with torch.no_grad():
            p1 = model.predict_masked_numbers(model(bl1, pm1, bias_indices=bi1), [(0, next(iter(bm1[0].keys())))])
            p2 = model.predict_masked_numbers(model(bl2, pm2, bias_indices=bi2), [(0, next(iter(bm2[0].keys())))])
        self.assertTrue(torch.allclose(p1, p2, rtol=5e-3, atol=1e-2), f"Supercell mismatch: p1={p1.item()} vs p2={p2.item()}")

        bl_p, bm_p, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        bl_s, bm_s, pm_s, bi_s = collate_fn([ds_pair[1]], max_tokens=256)
        with torch.no_grad():
            pp = model.predict_masked_numbers(model(bl_p, pm_p, bias_indices=bi_p), [(1, next(iter(bm_p[1].keys())))])
            ps = model.predict_masked_numbers(model(bl_s, pm_s, bias_indices=bi_s), [(0, next(iter(bm_s[0].keys())))])
        self.assertTrue(torch.allclose(pp, ps, atol=1e-4), f"Padding mismatch: pp={pp.item()} vs ps={ps.item()}")

    def test_dual_space_ewald_o3_pbc_supercell_and_gradients(self):
        """dual_space: Real-Space Adaptive Frame + Exact Reciprocal Ewald/Yukawa/Bloch
        + Main-SDPA Pair-Value + Triangle Update must:
        1) reproduce the textbook NaCl Madelung constant (1.747565) in channel 8,
        2) preserve exact O(3) rotation+reflection+translation invariance on dual_feats,
        3) preserve exact supercell + O(3) prediction invariance and batch padding invariance,
        4) flow step-0 finite gradients to BOTH spatial_encoder (reciprocal Ewald + triangle + Pair-Value)
           and frame_spatial_layers (real-space adaptive frame + directional moments),
        5) bypass cleanly on non-spatial JSON.
        """
        import math
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn
        from model.spatial import compute_dual_space_pair_feats, DUAL_PAIR_DIM

        # 1) Physics check: NaCl primitive cell Madelung constant alpha_M = 1.747565
        a = 5.64
        nacl_L = np.array([[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]])
        nacl_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
        df_nacl = compute_dual_space_pair_feats(nacl_frac, lattice=nacl_L, frac_coords=True)
        self.assertEqual(df_nacl.shape, (2, 2, DUAL_PAIR_DIM))
        self.assertTrue(torch.isfinite(df_nacl).all())
        g_same = math.sinh(float(df_nacl[0, 0, 8].item()))
        g_opp = math.sinh(float(df_nacl[0, 1, 8].item()))
        madelung = -(a / 2.0) * (g_same - g_opp)
        self.assertAlmostEqual(madelung, 1.747565, delta=0.02, msg=f"NaCl Madelung={madelung}")

        # 2) O(3) improper rotation (reflection + rotation) + translation invariance on BaTiO3
        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.52], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        ang = 1.13
        R = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang),  np.cos(ang), 0.0],
            [0.0, 0.0, -1.0],  # improper rotation (det = -1)
        ])
        df1 = compute_dual_space_pair_feats(base.frac_coords, lattice=base.lattice.matrix, frac_coords=True)
        df2 = compute_dual_space_pair_feats(
            (base.cart_coords @ R.T) + np.array([3.7, -2.1, 5.4]),
            lattice=base.lattice.matrix @ R.T,
            frac_coords=False,
        )
        self.assertTrue(
            torch.allclose(df1.float(), df2.float(), rtol=2e-2, atol=2e-2),
            f"max diff={(df1.float() - df2.float()).abs().max().item()}",
        )

        # 3) End-to-end dual_space model: supercell + O(3) + padding invariance + step-0 gradients
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        rot_sup = Structure(
            Lattice(sup.lattice.matrix @ R.T),
            [str(s.specie) for s in sup],
            [s.frac_coords for s in sup],
        )
        s_small = Structure(Lattice.cubic(3.5), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True)
        d1 = structure_to_json(base, target_val=1.5, **opts)
        d2 = structure_to_json(rot_sup, target_val=1.5, **opts)
        d3 = structure_to_json(s_small, target_val=0.8, **opts)
        self.assertIn("_spatial_dual_feats", d1)
        self.assertFalse(any("site_ewald" in s for s in d1["spatial_sites"]))

        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)
        ds_pair = MatbenchDataset([d1, d3], max_tokens=256)

        torch.manual_seed(17)
        mcfg, _ = get_configs("small", arch="dual_space")
        self.assertEqual(mcfg.spatial_mode, "dual_space")
        self.assertTrue(mcfg.use_spatial_pure_attn)
        self.assertTrue(mcfg.use_spatial_entity_norm)
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_edge = 16
        mcfg.multi_mask_k = 4

        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(mcfg, lm)
        model.set_target_scaler(1.0, 1.0)
        self.assertIsNotNone(model.transformer.spatial_encoder)
        self.assertIsNotNone(model.transformer.frame_spatial_layers)

        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl1, pm1, bias_indices=bi1)
            loss = model.compute_loss(out, bl1, bm1)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        # Gradients must flow to BOTH reciprocal/triangle/Pair-Value branch AND real-space frame branch
        self.assertGreater(model.transformer.spatial_encoder.edge_to_bias.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.spatial_encoder.tri_update.out_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].spatial_pv_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.frame_spatial_layers[0].sigma_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.frame_spatial_layers[0].val_geo[0].weight.grad.abs().sum().item(), 0.0)

        model.eval()
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        with torch.no_grad():
            p1 = model.predict_masked_numbers(model(bl1, pm1, bias_indices=bi1), [(0, next(iter(bm1[0].keys())))])
            p2 = model.predict_masked_numbers(model(bl2, pm2, bias_indices=bi2), [(0, next(iter(bm2[0].keys())))])
        self.assertTrue(torch.allclose(p1, p2, rtol=5e-3, atol=1e-2), f"Supercell+O(3) mismatch: {p1.item()} vs {p2.item()}")

        bl_p, bm_p, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        bl_s, bm_s, pm_s, bi_s = collate_fn([ds_pair[1]], max_tokens=256)
        with torch.no_grad():
            pp = model.predict_masked_numbers(model(bl_p, pm_p, bias_indices=bi_p), [(1, next(iter(bm_p[1].keys())))])
            ps = model.predict_masked_numbers(model(bl_s, pm_s, bias_indices=bi_s), [(0, next(iter(bm_s[0].keys())))])
        self.assertTrue(torch.allclose(pp, ps, atol=1e-4), f"Padding mismatch: {pp.item()} vs {ps.item()}")

        # Non-spatial JSON clean bypass + BF16 autocast safety
        ns_doc = {"a": 1.0, "b": 2.0, "target": "[MASK]"}
        ns_leaves = JSONParser().parse(ns_doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        ns_bias = compute_single_structural_bias(ns_leaves)
        bl_n, _, pm_n, bi_n = collate_fn([(ns_leaves, {2: (1.0, "number")}, ns_bias)], max_tokens=64)
        with torch.no_grad():
            out_n = model(bl_n, pm_n, bias_indices=bi_n)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out_bf16 = model(bl_p, pm_p, bias_indices=bi_p)
        self.assertTrue(torch.isfinite(out_n).all())
        self.assertTrue(torch.isfinite(out_bf16).all())

    def test_geo_mixer_o3_supercell_strain_and_muon_routing(self):
        """Universal O(NK) SO(3)-equivariant geo_mixer: exact O(3) rotation+reflection+supercell
        invariance, uniform strain sensitivity (no d_min scale cancellation), native FlashAttention
        (spatial_pv_proj=None), non-spatial bypass, step-0 gradients, and Muon routing."""
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn

        # Asymmetric polar BaTiO3 (tests non-zero l=1 vectors & 3-body angles)
        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.53], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        # Apply improper O(3) rotation+reflection + translation + 2x1x1 supercell
        ang = 0.91
        R = np.array([
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang),  math.cos(ang), 0.0],
            [0.0, 0.0, -1.0],
        ], dtype=np.float64)
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        sup_o3 = Structure(
            Lattice(sup.lattice.matrix @ R.T),
            [s.specie for s in sup],
            sup.frac_coords,
        )
        # Uniform 10% lattice expansion (must produce a DIFFERENT prediction unlike scale-cancelling frame!)
        expanded = Structure(
            Lattice(base.lattice.matrix * 1.10),
            [s.specie for s in base],
            base.frac_coords,
        )

        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True)
        d1 = structure_to_json(base, target_val=1.5, **opts)
        d2 = structure_to_json(sup_o3, target_val=1.5, **opts)
        d_exp = structure_to_json(expanded, target_val=1.5, **opts)
        s_small = Structure(Lattice.cubic(3.5), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        d_small = structure_to_json(s_small, target_val=0.8, **opts)

        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)
        ds_exp = MatbenchDataset([d_exp], max_tokens=256)
        ds_pair = MatbenchDataset([d1, d_small], max_tokens=256)

        torch.manual_seed(23)
        mcfg, _ = get_configs("small", arch="geo_mixer")
        self.assertEqual(mcfg.spatial_mode, "geo_mixer")
        self.assertFalse(mcfg.use_spatial_pure_attn)
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_geo = 24
        mcfg.spatial_d_vec = 16
        mcfg.multi_mask_k = 4

        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(mcfg, lm)
        model.set_target_scaler(1.0, 1.0)
        # Must use native FlashAttention (no spatial_pv_proj) and single embedded geo_mixer
        self.assertIsNone(model.transformer.spatial_encoder)
        self.assertIsNone(model.transformer.frame_spatial_layers)
        self.assertIsNone(model.transformer.layers[0].spatial_pv_proj)
        self.assertIsNotNone(model.transformer.layers[0].geo_mixer)
        self.assertIsNotNone(model.transformer.geo_radial_encoder)

        # Verify all 2D geo_mixer weights sit under transformer.layers.* (Muon-routed!)
        geo_2d = [n for n, p in model.named_parameters() if "geo_mixer" in n and p.ndim == 2]
        self.assertGreater(len(geo_2d), 8)
        for n in geo_2d:
            self.assertTrue(n.startswith("transformer.layers."), f"Not Muon-routed: {n}")

        # Step-0 gradients must reach radial basis AND scalar/vector mixer branches
        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl1, pm1, bias_indices=bi1)
            loss = model.compute_loss(out, bl1, bm1)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        self.assertGreater(model.transformer.geo_radial_encoder.abs_centers.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.geo_radial_encoder.rel_centers.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].geo_mixer.v_U.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].geo_mixer.v_V.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].geo_mixer.phi_net[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[1].geo_mixer.s_out_proj.weight.grad.abs().sum().item(), 0.0)

        model.eval()
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        ble, bme, pme, bie = collate_fn([ds_exp[0]], max_tokens=256)
        with torch.no_grad():
            p1 = model.predict_masked_numbers(model(bl1, pm1, bias_indices=bi1), [(0, next(iter(bm1[0].keys())))])
            p2 = model.predict_masked_numbers(model(bl2, pm2, bias_indices=bi2), [(0, next(iter(bm2[0].keys())))])
            pe = model.predict_masked_numbers(model(ble, pme, bias_indices=bie), [(0, next(iter(bme[0].keys())))])
        # Exact O(3) + 2x1x1 supercell invariance
        self.assertTrue(torch.allclose(p1, p2, rtol=1e-3, atol=2e-3), f"O(3)+Supercell mismatch: {p1.item()} vs {p2.item()}")
        # Uniform strain sensitivity (absolute bond length preserved!)
        self.assertGreater(abs(p1.item() - pe.item()), 1e-5, f"Uniform strain ignored: {p1.item()} vs {pe.item()}")

        # Batch padding invariance
        bl_p, bm_p, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        bl_s, bm_s, pm_s, bi_s = collate_fn([ds_pair[1]], max_tokens=256)
        with torch.no_grad():
            pp = model.predict_masked_numbers(model(bl_p, pm_p, bias_indices=bi_p), [(1, next(iter(bm_p[1].keys())))])
            ps = model.predict_masked_numbers(model(bl_s, pm_s, bias_indices=bi_s), [(0, next(iter(bm_s[0].keys())))])
        self.assertTrue(torch.allclose(pp, ps, atol=1e-4), f"Padding mismatch: {pp.item()} vs {ps.item()}")

        # Non-spatial JSON clean bypass + BF16 autocast safety
        ns_doc = {"a": 1.0, "b": 2.0, "target": "[MASK]"}
        ns_leaves = JSONParser().parse(ns_doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        ns_bias = compute_single_structural_bias(ns_leaves)
        bl_n, _, pm_n, bi_n = collate_fn([(ns_leaves, {2: (1.0, "number")}, ns_bias)], max_tokens=64)
        with torch.no_grad():
            out_n = model(bl_n, pm_n, bias_indices=bi_n)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out_bf16 = model(bl_p, pm_p, bias_indices=bi_p)
        self.assertTrue(torch.isfinite(out_n).all())
        self.assertTrue(torch.isfinite(out_bf16).all())

    def test_multipole_doc_harmonics_o3_supercell_n1_and_centrosymmetry(self):
        """4-way consensus multipole_doc: exact real spherical harmonics Addition Theorem (l=1..4),
        non-zero l=3/l=4 on centrosymmetric Oh & Td sites, exact O(3)+reflection+supercell invariance,
        N=1 fcc Cu zero-NaN safety, padding invariance, non-spatial bypass, Muon routing & gradients."""
        import math
        from pymatgen.core import Lattice, Structure
        from data.matbench.dataset import MatbenchDataset
        from data.matbench.loader import structure_to_json
        from data.base import collate_fn
        from model.spatial import real_spherical_harmonics_1_to_4, MULTIPOLE_M_DIMS

        # 1. Verify exact Legendre Addition Theorem Y_l(u).Y_l(v) == P_l(u.v) for l=1,2,3,4
        rng = torch.Generator().manual_seed(42)
        u = torch.randn(64, 3, generator=rng, dtype=torch.float64)
        u = u / u.norm(dim=-1, keepdim=True)
        v = torch.randn(64, 3, generator=rng, dtype=torch.float64)
        v = v / v.norm(dim=-1, keepdim=True)
        c = (u * v).sum(dim=-1)
        Yu = real_spherical_harmonics_1_to_4(u)
        Yv = real_spherical_harmonics_1_to_4(v)
        P_exact = [
            c,
            0.5 * (3.0 * c ** 2 - 1.0),
            0.5 * (5.0 * c ** 3 - 3.0 * c),
            0.125 * (35.0 * c ** 4 - 30.0 * c ** 2 + 3.0),
        ]
        off = 0
        for idx_l, m_d in enumerate(MULTIPOLE_M_DIMS):
            dot_uv = (Yu[:, off : off + m_d] * Yv[:, off : off + m_d]).sum(dim=-1)
            norm_u = (Yu[:, off : off + m_d] ** 2).sum(dim=-1)
            self.assertTrue(torch.allclose(norm_u, torch.ones_like(norm_u), atol=1e-6), f"l={idx_l+1} norm")
            self.assertTrue(torch.allclose(dot_uv, P_exact[idx_l], atol=1e-6), f"l={idx_l+1} Addition Theorem")
            off += m_d

        # 2. Verify centrosymmetric regular octahedron (Oh) & tetrahedron (Td): l=1 == 0, l=3/l=4 > 0!
        oh_dirs = torch.tensor([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], dtype=torch.float64)
        Y_oh = real_spherical_harmonics_1_to_4(oh_dirs).sum(dim=0)
        self.assertLess(Y_oh[0:3].norm().item(), 1e-6)      # l=1 vanishes on Oh!
        self.assertGreater(Y_oh[15:24].norm().item(), 2.0)  # l=4 strongly non-zero on Oh!

        td_dirs = torch.tensor([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], dtype=torch.float64) / math.sqrt(3.0)
        Y_td = real_spherical_harmonics_1_to_4(td_dirs).sum(dim=0)
        self.assertLess(Y_td[0:3].norm().item(), 1e-6)      # l=1 vanishes on Td!
        self.assertGreater(Y_td[8:15].norm().item(), 1.5)   # l=3 strongly non-zero on Td!

        # 3. End-to-end multipole_doc invariance, N=1 Cu safety, padding & gradients
        base = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ba", "Ti", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.53], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
        ang = 1.13
        R = np.array([
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang),  math.cos(ang), 0.0],
            [0.0, 0.0, -1.0],
        ], dtype=np.float64)
        sup = base.copy()
        sup.make_supercell([2, 1, 1])
        sup_o3 = Structure(Lattice(sup.lattice.matrix @ R.T), [s.specie for s in sup], sup.frac_coords)
        expanded = Structure(Lattice(base.lattice.matrix * 1.10), [s.specie for s in base], base.frac_coords)
        fcc_cu = Structure(Lattice.from_parameters(2.55, 2.55, 2.55, 60, 60, 60), ["Cu"], [[0, 0, 0]])

        opts = dict(add_composition=True, drop_coords=True, add_spatial_sites=True, spatial_precompute="knn")
        d1 = structure_to_json(base, target_val=1.5, **opts)
        d2 = structure_to_json(sup_o3, target_val=1.5, **opts)
        d_exp = structure_to_json(expanded, target_val=1.5, **opts)
        d_cu = structure_to_json(fcc_cu, target_val=0.0, **opts)
        self.assertNotIn("_spatial_pair_feats", d1)
        self.assertNotIn("_spatial_dual_feats", d1)

        ds1 = MatbenchDataset([d1], max_tokens=256)
        ds2 = MatbenchDataset([d2], max_tokens=256)
        ds_exp = MatbenchDataset([d_exp], max_tokens=256)
        ds_cu = MatbenchDataset([d_cu], max_tokens=256)
        ds_pair = MatbenchDataset([d1, d_cu], max_tokens=256)

        torch.manual_seed(31)
        mcfg, _ = get_configs("small", arch="multipole_doc")
        self.assertEqual(mcfg.spatial_mode, "multipole")
        self.assertTrue(mcfg.use_qk_temp)
        self.assertTrue(mcfg.use_attn_res)
        self.assertTrue(mcfg.use_balanced_emb_norm)
        mcfg.frozen_lm_dim = 16
        mcfg.d_model = 32
        mcfg.n_layers = 2
        mcfg.n_heads = 4
        mcfg.d_ff = 64
        mcfg.dropout = 0.0
        mcfg.spatial_d_geo = 24
        mcfg.spatial_d_edge_mixer = 16
        mcfg.attn_res_blocks = 2
        mcfg.attn_res_heads = 2
        mcfg.n_registers = 2
        mcfg.multi_mask_k = 4

        model = DocumentTransformer(mcfg, _DummyFrozenLM(16))
        model.set_target_scaler(1.0, 1.0)
        self.assertIsNotNone(model.transformer.layers[0].multipole_mixer)
        self.assertIsNotNone(model.transformer.layers[0].qk_log_temp)
        self.assertIsNone(model.transformer.layers[0].spatial_pv_proj)

        # Verify all 2D multipole_mixer weights sit under transformer.layers.* (Muon-routed)
        mp_2d = [n for n, p in model.named_parameters() if "multipole_mixer" in n and p.ndim == 2]
        self.assertGreater(len(mp_2d), 15)
        for n in mp_2d:
            self.assertTrue(n.startswith("transformer.layers."), f"Not Muon-routed: {n}")

        # Train 2 steps on mixed batch including N=1 fcc Cu (verifies zero NaNs + full gradients!)
        bl_p, bm_p, pm_p, bi_p = collate_fn([ds_pair[0], ds_pair[1]], max_tokens=256)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl_p, pm_p, bias_indices=bi_p)
            self.assertTrue(torch.isfinite(out).all())
            loss = model.compute_loss(out, bl_p, bm_p)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        self.assertGreater(model.transformer.multipole_radial_encoder.abs_centers.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].multipole_mixer.edge_upd_out.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].multipole_mixer.u_to_edge_film.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[1].multipole_mixer.m_U_weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].multipole_mixer.phi_net[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.transformer.layers[0].qk_log_temp.grad.abs().sum().item(), 0.0)

        model.eval()
        bl1, bm1, pm1, bi1 = collate_fn([ds1[0]], max_tokens=256)
        bl2, bm2, pm2, bi2 = collate_fn([ds2[0]], max_tokens=256)
        ble, bme, pme, bie = collate_fn([ds_exp[0]], max_tokens=256)
        blc, bmc, pmc, bic = collate_fn([ds_cu[0]], max_tokens=256)
        with torch.no_grad():
            p1 = model.predict_masked_numbers(model(bl1, pm1, bias_indices=bi1), [(0, next(iter(bm1[0].keys())))])
            p2 = model.predict_masked_numbers(model(bl2, pm2, bias_indices=bi2), [(0, next(iter(bm2[0].keys())))])
            pe = model.predict_masked_numbers(model(ble, pme, bias_indices=bie), [(0, next(iter(bme[0].keys())))])
            pc = model.predict_masked_numbers(model(blc, pmc, bias_indices=bic), [(0, next(iter(bmc[0].keys())))])
            pp = model.predict_masked_numbers(model(bl_p, pm_p, bias_indices=bi_p), [(1, next(iter(bm_p[1].keys())))])
        self.assertTrue(torch.isfinite(pc).all(), "N=1 fcc Cu produced non-finite prediction!")
        self.assertTrue(torch.allclose(p1, p2, rtol=2e-3, atol=3e-3), f"O(3)+Supercell mismatch: {p1.item()} vs {p2.item()}")
        self.assertGreater(abs(p1.item() - pe.item()), 1e-5, f"Uniform strain ignored: {p1.item()} vs {pe.item()}")
        self.assertTrue(torch.allclose(pp, pc, atol=1e-4), f"Padding mismatch: {pp.item()} vs {pc.item()}")

        # Non-spatial JSON clean bypass + BF16 autocast safety
        ns_doc = {"a": 1.0, "b": 2.0, "target": "[MASK]"}
        ns_leaves = JSONParser().parse(ns_doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        ns_bias = compute_single_structural_bias(ns_leaves)
        bl_n, _, pm_n, bi_n = collate_fn([(ns_leaves, {2: (1.0, "number")}, ns_bias)], max_tokens=64)
        with torch.no_grad():
            out_n = model(bl_n, pm_n, bias_indices=bi_n)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out_bf16 = model(bl_p, pm_p, bias_indices=bi_p)
        self.assertTrue(torch.isfinite(out_n).all())
        self.assertTrue(torch.isfinite(out_bf16).all())


if __name__ == "__main__":
    unittest.main()
