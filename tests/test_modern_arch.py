import unittest
import torch
from transformers import get_cosine_schedule_with_warmup

from config import ModelConfig
from data.base import compute_single_structural_bias, collate_fn
from model.json_parser import JSONParser
from model.document_transformer import DocumentTransformer
from model.muon import HybridMuonAdamW, zeropower_via_newtonschulz5
from train import ModelEMA


class _DummyFrozenLM:
    def __init__(self, lm_dim: int = 16):
        self._dim = lm_dim

    def dim(self) -> int:
        return self._dim

    def encode(self, texts):
        rows = []
        for t in texts:
            g = torch.Generator().manual_seed(abs(hash(t)) % (2**31))
            rows.append(torch.randn(self._dim, generator=g))
        return torch.stack(rows, dim=0) if rows else torch.zeros((0, self._dim))


class TestModernArch(unittest.TestCase):
    def _make_sample_doc(self):
        doc = {
            "lattice": {"a": 4.0, "b": 4.0},
            "composition": [
                {"element": "Ba", "ratio": 0.2},
                {"element": "Ti", "ratio": 0.2},
                {"element": "O", "ratio": 0.6},
            ],
            "bonds_stats": [
                {"elements": ["Ba", "O"], "dist": 2.83},
                {"elements": ["Ti", "O"], "dist": 2.00},
            ],
            "target": "[MASK]",
        }
        parser = JSONParser()
        leaves = parser.parse(doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        bias = compute_single_structural_bias(leaves)
        mask_idx = next(i for i, l in enumerate(leaves) if l.value_type == "mask")
        return leaves, {mask_idx: (2.5, "number")}, bias

    def test_same_string_value_relational_join_bias(self):
        leaves, _, bias = self._make_sample_doc()
        ssv = bias["same_string_value"]
        self.assertEqual(ssv.shape, (len(leaves), len(leaves)))
        # Diagonal must be 0
        self.assertEqual(int(ssv.diagonal().sum().item()), 0)

        ba_indices = [i for i, l in enumerate(leaves) if l.value_type == "string" and l.value == "Ba"]
        o_indices = [i for i, l in enumerate(leaves) if l.value_type == "string" and l.value == "O"]
        num_indices = [i for i, l in enumerate(leaves) if l.value_type == "number"]
        self.assertEqual(len(ba_indices), 2)
        self.assertEqual(len(o_indices), 3)

        # Ba in composition joins with Ba in bonds_stats
        self.assertEqual(int(ssv[ba_indices[0], ba_indices[1]].item()), 1)
        self.assertEqual(int(ssv[ba_indices[1], ba_indices[0]].item()), 1)
        # Ba does not join with O or numbers
        self.assertEqual(int(ssv[ba_indices[0], o_indices[0]].item()), 0)
        self.assertEqual(int(ssv[ba_indices[0], num_indices[0]].item()), 0)

    def test_modern_backbone_full_stack_forward_backward_and_padding_invariance(self):
        torch.manual_seed(42)
        cfg = ModelConfig(
            d_model=32,
            n_layers=3,
            n_heads=4,
            d_ff=96,
            dropout=0.0,
            frozen_lm_dim=16,
            bias_same_parent=True,
            bias_shared_group_depth=True,
            bias_same_path_template=True,
            bias_value_type_pair=True,
            bias_same_string_value=True,
            bias_discrete_depths=True,
            per_layer_structural_bias=True,
            use_modern_block=True,
            use_qk_norm=True,
            use_gated_attn=True,
            use_value_residual=True,
            use_attn_res=True,
            drop_path_rate=0.0,
            use_plr_numeric=True,
            use_mlp_text_proj=True,
            numeric_path_film=True,
            numeric_loss="iqr_smooth_l1",
            decode_head_type="tabm",
            tabm_k=8,
            hl_gauss_weight=0.1,
            hl_gauss_bins=32,
        )
        lm = _DummyFrozenLM(lm_dim=16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(shift=2.0, scale=1.0)
        model.set_hl_gauss_bounds(-3.0, 3.0)

        leaves1, mask1, bias1 = self._make_sample_doc()
        # Second shorter sample to exercise padding invariance
        leaves2 = leaves1[:6]
        mask2 = {0: (4.0, "number")}
        bias2 = compute_single_structural_bias(leaves2)

        batched_leaves, batched_masks, padding_mask, bias_indices = collate_fn(
            [(leaves1, mask1, bias1), (leaves2, mask2, bias2)], max_tokens=64
        )
        model.train()
        out = model(batched_leaves, padding_mask, bias_indices=bias_indices)
        self.assertEqual(out.shape, (2, len(leaves1), 32))
        loss = model.compute_loss(out, batched_leaves, batched_masks)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Verify gradients flow to key modern backbone modules
        self.assertIsNotNone(model.transformer.layers[0].attn_gate.weight.grad)
        self.assertIsNotNone(model.transformer.layers[1].v_res_logit.grad)
        self.assertIsNotNone(model.transformer.depth_mixers[-1].query.grad)
        self.assertIsNotNone(model.decode_head.tabm_r_in.grad)
        self.assertIsNotNone(model.decode_head.hl_gauss_head.weight.grad)

        # Verify padding invariance in eval mode
        model.eval()
        with torch.no_grad():
            out_batched = model(batched_leaves, padding_mask, bias_indices=bias_indices)
            b_leaves_s, _, pad_s, b_idx_s = collate_fn([(leaves2, mask2, bias2)], max_tokens=64)
            out_single = model(b_leaves_s, pad_s, bias_indices=b_idx_s)
        self.assertTrue(torch.allclose(out_batched[1, :6], out_single[0], atol=1e-4))

    def test_mlp_decode_head_and_state_dict_roundtrip(self):
        torch.manual_seed(7)
        cfg = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, d_ff=64, frozen_lm_dim=16,
            numeric_loss="iqr_smooth_l1", decode_head_type="mlp", hl_gauss_weight=0.05,
        )
        lm = _DummyFrozenLM(16)
        m1 = DocumentTransformer(cfg, lm)
        m1.set_target_scaler(1.5, 0.7)
        m1.set_hl_gauss_bounds(-2.5, 4.0)
        x = torch.randn(4, 32)
        y1 = m1.decode_head.predict_number(x)

        m2 = DocumentTransformer(cfg, lm)
        m2.load_state_dict(m1.state_dict())
        y2 = m2.decode_head.predict_number(x)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-6))

    def test_hybrid_muon_adamw_and_ema(self):
        torch.manual_seed(9)
        G = torch.randn(32, 64)
        O = zeropower_via_newtonschulz5(G, steps=5)
        self.assertEqual(O.shape, G.shape)
        # Rows of O (since 32 < 64) should be approximately orthonormal
        gram = O @ O.T
        eye = torch.eye(32)
        self.assertLess((gram - eye).abs().mean().item(), 0.15)

        cfg = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, d_ff=64, frozen_lm_dim=16,
            use_modern_block=True, numeric_loss="iqr_smooth_l1",
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(2.0, 1.0)
        muon_p, adam_p = [], []
        for name, p in model.named_parameters():
            if p.ndim == 2 and name.startswith("transformer.layers."):
                muon_p.append(p)
            else:
                adam_p.append(p)
        opt = HybridMuonAdamW([
            {"params": muon_p, "lr": 1e-3, "weight_decay": 0.01, "use_muon": True},
            {"params": adam_p, "lr": 1e-4, "weight_decay": 0.0, "use_muon": False},
        ])
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=2, num_training_steps=10)
        ema = ModelEMA(model, decay=0.99)

        leaves, masks, bias = self._make_sample_doc()
        b_leaves, b_masks, pad, b_idx = collate_fn([(leaves, masks, bias)], max_tokens=64)
        for _ in range(3):
            opt.zero_grad()
            out = model(b_leaves, pad, bias_indices=b_idx)
            loss = model.compute_loss(out, b_leaves, b_masks)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(model)

        orig_w = model.transformer.layers[0].proj.weight.detach().clone()
        ema.apply_to(model)
        ema_w = model.transformer.layers[0].proj.weight.detach().clone()
        self.assertFalse(torch.allclose(orig_w, ema_w))
        ema.restore(model)
        self.assertTrue(torch.allclose(orig_w, model.transformer.layers[0].proj.weight))

    def test_wyckoff_sites_and_bond_stats_supercell_invariance(self):
        from pymatgen.core import Structure, Lattice
        from data.matbench.loader import structure_to_json

        s1 = Structure(
            Lattice.tetragonal(4.0, 4.15),
            ["Ti", "O", "O", "O", "Ba"],
            [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]],
        )
        s2 = s1.copy()
        s2.make_supercell([2, 2, 2])
        opts = dict(
            add_composition=True,
            drop_coords=True,
            add_comp_ewald=True,
            add_comp_nn=True,
            add_mean_bonds=True,
            add_bond_stats=True,
            add_wyckoff_sites=True,
            add_rich_element_props=True,
            add_comp_angles=True,
        )
        d1 = structure_to_json(s1, target_val=1.2, **opts)
        d2 = structure_to_json(s2, target_val=1.2, **opts)
        self.assertEqual(len(d1["wyckoff_sites"]), 4)  # equatorial O, apical O, Ti, Ba
        self.assertEqual(d1["wyckoff_sites"], d2["wyckoff_sites"])
        self.assertEqual(d1["bonds_stats"], d2["bonds_stats"])

    def test_balanced_emb_norm_fixes_modality_scale_imbalance(self):
        from model.token_embedding import TokenEmbedding
        torch.manual_seed(0)
        cfg = ModelConfig(d_model=64, frozen_lm_dim=32, use_balanced_emb_norm=True)
        te = TokenEmbedding(cfg)

        class UnitLM:
            def dim(self): return 32
            def encode(self, texts):
                rows = []
                for t in texts:
                    g = torch.Generator().manual_seed(abs(hash(t)) % (2**31))
                    v = torch.randn(32, generator=g)
                    rows.append(v / v.norm())
                return torch.stack(rows, dim=0)

        leaves, _, _ = self._make_sample_doc()
        embs = te(leaves, UnitLM())
        self.assertEqual(embs.shape, (len(leaves), 64))
        self.assertTrue(torch.isfinite(embs).all())
        # String tokens and number tokens should now have comparable norms (within 2x, not 20x!)
        num_norms = embs[[i for i, l in enumerate(leaves) if l.value_type == "number"]].norm(dim=-1).mean().item()
        str_norms = embs[[i for i, l in enumerate(leaves) if l.value_type == "string"]].norm(dim=-1).mean().item()
        ratio = max(num_norms, str_norms) / min(num_norms, str_norms)
        self.assertLess(ratio, 1.8)

    def test_document_pairformer_forward_backward_and_padding_invariance(self):
        torch.manual_seed(13)
        cfg = ModelConfig(
            d_model=32, n_layers=3, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            bias_same_parent=True, bias_same_string_value=True, bias_discrete_depths=True,
            use_modern_block=True, use_qk_norm=True, use_gated_attn=True,
            use_attn_res=True, use_pairformer=True, pair_dim=16,
            numeric_loss="iqr_smooth_l1",
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(2.0, 1.0)
        l1, m1, b1 = self._make_sample_doc()
        l2 = l1[:6]
        m2 = {0: (4.0, "number")}
        b2 = compute_single_structural_bias(l2)
        bl, bm, pm, bi = collate_fn([(l1, m1, b1), (l2, m2, b2)], max_tokens=64)

        # Two steps so zero-init pair_to_bias activates gradients to PairUpdateBlock
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            out = model(bl, pm, bias_indices=bi)
            loss = model.compute_loss(out, bl, bm)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()
        self.assertIsNotNone(model.transformer.pair_updates["0"].tri_out.weight.grad)

        # Verify exact padding invariance in eval mode
        model.eval()
        with torch.no_grad():
            out_b = model(bl, pm, bias_indices=bi)
            bl_s, _, pm_s, bi_s = collate_fn([(l2, m2, b2)], max_tokens=64)
            out_s = model(bl_s, pm_s, bias_indices=bi_s)
        self.assertTrue(torch.allclose(out_b[1, :6], out_s[0], atol=1e-4))

    def test_global_register_tokens_padding_invariance_and_grads(self):
        torch.manual_seed(21)
        cfg = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            bias_same_parent=True, bias_same_string_value=True, per_layer_structural_bias=True,
            use_modern_block=True, use_qk_norm=True, use_gated_attn=True,
            use_value_residual=True, use_attn_res=True, n_registers=4,
            numeric_loss="iqr_smooth_l1",
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(2.0, 1.0)
        l1, m1, b1 = self._make_sample_doc()
        l2 = l1[:6]
        m2 = {0: (4.0, "number")}
        b2 = compute_single_structural_bias(l2)
        bl, bm, pm, bi = collate_fn([(l1, m1, b1), (l2, m2, b2)], max_tokens=64)

        out = model(bl, pm, bias_indices=bi)
        self.assertEqual(out.shape, (2, len(l1), 32))
        loss = model.compute_loss(out, bl, bm)
        loss.backward()
        self.assertIsNotNone(model.transformer.register_tokens.grad)
        self.assertIsNotNone(model.transformer.tok_to_reg_bias.grad)

        model.eval()
        with torch.no_grad():
            out_b = model(bl, pm, bias_indices=bi)
            bl_s, _, pm_s, bi_s = collate_fn([(l2, m2, b2)], max_tokens=64)
            out_s = model(bl_s, pm_s, bias_indices=bi_s)
        self.assertTrue(torch.allclose(out_b[1, :6], out_s[0], atol=1e-4))

    def test_joined_group_relational_foreign_key_and_dynamic_fallback(self):
        doc = {
            "density": 5.0,
            "composition": [
                {"element": "Au", "en": 2.54},
                {"element": "Be", "en": 1.57},
                {"element": "N", "en": 3.04},
            ],
            "bonds": [
                {"elements": ["Au", "N"], "dist": 2.10},
                {"elements": ["Be", "N"], "dist": 1.99},
            ],
            "target": 1.0,
        }
        leaves = JSONParser().parse(doc, ["doc"], [0], [JSONParser._key_hash("doc")], [])
        bias = compute_single_structural_bias(leaves)
        jg = bias["joined_group"]
        idx_density = next(i for i, l in enumerate(leaves) if l.path[-1] == "density")
        idx_au_en = next(i for i, l in enumerate(leaves) if l.value == 2.54)
        idx_be_en = next(i for i, l in enumerate(leaves) if l.value == 1.57)
        idx_n_en = next(i for i, l in enumerate(leaves) if l.value == 3.04)
        idx_aun_dist = next(i for i, l in enumerate(leaves) if l.value == 2.10)
        idx_ben_dist = next(i for i, l in enumerate(leaves) if l.value == 1.99)

        # Au-N bond joins with Au.en, N.en, AND Be-N bond (shared 'N' line-graph!), NOT Be.en or density
        self.assertEqual(int(jg[idx_aun_dist, idx_au_en]), 1)
        self.assertEqual(int(jg[idx_aun_dist, idx_n_en]), 1)
        self.assertEqual(int(jg[idx_aun_dist, idx_ben_dist]), 1)
        self.assertEqual(int(jg[idx_aun_dist, idx_be_en]), 0)
        self.assertEqual(int(jg[idx_aun_dist, idx_density]), 0)
        self.assertEqual(int(jg[idx_aun_dist, idx_aun_dist]), 0)

        # Verify GlobalTransformer dynamic fallback matches precomputed joined_group bit-for-bit
        torch.manual_seed(7)
        cfg = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            bias_same_parent=True, bias_shared_group_depth=True,
            bias_same_string_value=True, bias_joined_group=True,
            per_layer_structural_bias=True, use_modern_block=True,
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm).eval()
        with torch.no_grad():
            model.transformer.bias_encoder._encoders["joined_group"].weight.fill_(0.5)
        bl, bm, pm, bi_full = collate_fn([(leaves, {len(leaves) - 1: (1.0, "number")}, bias)], max_tokens=64)
        bi_legacy = {k: v for k, v in bi_full.items() if k != "joined_group"}
        with torch.no_grad():
            out_full = model(bl, pm, bias_indices=bi_full)
            out_dyn = model(bl, pm, bias_indices=bi_legacy)
        self.assertTrue(torch.allclose(out_full, out_dyn, atol=1e-5))

    def test_block_and_multihead_attn_res_forward_backward(self):
        torch.manual_seed(31)
        cfg = ModelConfig(
            d_model=32, n_layers=4, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            bias_same_parent=True, bias_same_string_value=True, per_layer_structural_bias=True,
            use_modern_block=True, use_qk_norm=True, use_gated_attn=True,
            use_value_residual=True, use_attn_res=True, attn_res_blocks=2, attn_res_heads=4,
            numeric_loss="iqr_smooth_l1",
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(2.0, 1.0)
        l1, m1, b1 = self._make_sample_doc()
        bl, bm, pm, bi = collate_fn([(l1, m1, b1)], max_tokens=64)
        out = model(bl, pm, bias_indices=bi)
        self.assertEqual(out.shape, (1, len(l1), 32))
        self.assertTrue(torch.isfinite(out).all())
        loss = model.compute_loss(out, bl, bm)
        loss.backward()
        self.assertIsNotNone(model.transformer.depth_mixers[-1].query.grad)
        self.assertEqual(model.transformer.depth_mixers[-1].query.shape, (4, 8))

    def test_deepseek_mhc_doubly_stochastic_and_padding_invariance(self):
        from model.transformer import _sinkhorn_knopp_log
        torch.manual_seed(42)
        logits = torch.randn(2, 5, 4, 4)
        ds = _sinkhorn_knopp_log(logits, iters=15)
        self.assertTrue((ds >= 0).all())
        self.assertTrue(torch.allclose(ds.sum(dim=-1), torch.ones(2, 5, 4), atol=1e-4))
        self.assertTrue(torch.allclose(ds.sum(dim=-2), torch.ones(2, 5, 4), atol=1e-4))

        cfg = ModelConfig(
            d_model=32, n_layers=3, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            bias_same_parent=True, bias_same_string_value=True, per_layer_structural_bias=True,
            use_modern_block=True, use_qk_norm=True, use_gated_attn=True,
            use_value_residual=True, use_mhc=True, mhc_streams=4, mhc_sinkhorn_iters=10,
            numeric_loss="iqr_smooth_l1",
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(2.0, 1.0)
        l1, m1, b1 = self._make_sample_doc()
        l2 = l1[:6]
        m2 = {0: (4.0, "number")}
        b2 = compute_single_structural_bias(l2)
        bl, bm, pm, bi = collate_fn([(l1, m1, b1), (l2, m2, b2)], max_tokens=64)

        out = model(bl, pm, bias_indices=bi)
        loss = model.compute_loss(out, bl, bm)
        loss.backward()
        self.assertIsNotNone(model.transformer.mhc_routers[0].b_res.grad)
        self.assertIsNotNone(model.transformer.mhc_routers[0].dyn_proj.weight.grad)

        model.eval()
        with torch.no_grad():
            out_b = model(bl, pm, bias_indices=bi)
            bl_s, _, pm_s, bi_s = collate_fn([(l2, m2, b2)], max_tokens=64)
            out_s = model(bl_s, pm_s, bias_indices=bi_s)
        self.assertTrue(torch.allclose(out_b[1, :6], out_s[0], atol=1e-4))

    def test_differential_attention_forward_backward_and_padding_invariance(self):
        torch.manual_seed(55)
        cfg = ModelConfig(
            d_model=32, n_layers=3, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            bias_same_parent=True, bias_same_string_value=True, per_layer_structural_bias=True,
            use_modern_block=True, use_qk_norm=True, use_gated_attn=True,
            use_diff_attn=True, use_value_residual=True,
            numeric_loss="iqr_smooth_l1",
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(2.0, 1.0)
        l1, m1, b1 = self._make_sample_doc()
        l2 = l1[:6]
        m2 = {0: (4.0, "number")}
        b2 = compute_single_structural_bias(l2)
        bl, bm, pm, bi = collate_fn([(l1, m1, b1), (l2, m2, b2)], max_tokens=64)

        out = model(bl, pm, bias_indices=bi)
        loss = model.compute_loss(out, bl, bm)
        loss.backward()
        self.assertIsNotNone(model.transformer.layers[0].lambda_q1.grad)
        self.assertIsNotNone(model.transformer.layers[0].diff_norm.weight.grad)

        model.eval()
        with torch.no_grad():
            out_b = model(bl, pm, bias_indices=bi)
            bl_s, _, pm_s, bi_s = collate_fn([(l2, m2, b2)], max_tokens=64)
            out_s = model(bl_s, pm_s, bias_indices=bi_s)
        self.assertTrue(torch.allclose(out_b[1, :6], out_s[0], atol=1e-4))

    def test_hl_gauss_weight_override_zero_disables_aux_loss(self):
        torch.manual_seed(77)
        cfg = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0, frozen_lm_dim=16,
            use_modern_block=True, numeric_loss="iqr_smooth_l1",
            hl_gauss_weight=0.05, hl_gauss_bins=32, hl_gauss_anneal_frac=0.5,
        )
        lm = _DummyFrozenLM(16)
        model = DocumentTransformer(cfg, lm).eval()
        model.set_target_scaler(2.0, 1.0)
        l1, m1, b1 = self._make_sample_doc()
        bl, bm, pm, bi = collate_fn([(l1, m1, b1)], max_tokens=64)
        with torch.no_grad():
            out = model(bl, pm, bias_indices=bi)
            loss_with_hl = model.compute_loss(out, bl, bm, hl_gauss_weight_override=0.05)
            loss_no_hl = model.compute_loss(out, bl, bm, hl_gauss_weight_override=0.0)
        self.assertGreater(loss_with_hl.item(), loss_no_hl.item())

    def test_arch_presets_construct_and_run_forward_backward(self):
        from config import ARCH_PRESETS, get_configs
        lm = _DummyFrozenLM(16)
        l1, m1, b1 = self._make_sample_doc()
        bl, bm, pm, bi = collate_fn([(l1, m1, b1)], max_tokens=64)
        for arch_name in ARCH_PRESETS:
            mcfg, tcfg = get_configs("small", arch=arch_name)
            mcfg.frozen_lm_dim = 16
            mcfg.d_model = 32
            mcfg.n_layers = 2
            mcfg.n_heads = 4
            mcfg.d_ff = 64
            model = DocumentTransformer(mcfg, lm)
            model.set_target_scaler(2.0, 1.0)
            out = model(bl, pm, bias_indices=bi)
            loss = model.compute_loss(out, bl, bm)
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for arch={arch_name}")
            loss.backward()


if __name__ == "__main__":
    unittest.main()
