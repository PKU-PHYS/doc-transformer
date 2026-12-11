"""Unit tests for Phase-1 pure-O(NK) multipole geometry upgrades:
plateau sharp radial basis, center-gated 128D continuous filter, and
supercell-invariant smooth LSE global equilibration readout."""

import unittest
import torch

from config import get_configs
from model.spatial import MultipoleRadialEncoder, MultipoleEdgeMixerLayer
from model.transformer import GlobalTransformer


class TestMultipoleGeometryUpgrades(unittest.TestCase):
    def test_plateau_radial_encoder_flat_region_and_shape(self):
        enc = MultipoleRadialEncoder(radial_mode="plateau")
        self.assertEqual(enc.out_dim, 36)
        # 4 neighbors at distances [1.0, 2.0, 3.0, 4.0]; r_max = 4.0 * 1.05 = 4.2
        # u = [0.238, 0.476, 0.714, 0.952] -> first two MUST have envelope == 1.0, third > 0.85, fourth < 0.15
        nbr_vec = torch.tensor([[[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]])
        nbr_mask = torch.ones(1, 1, 4, dtype=torch.bool)
        rad, Y_pad, env = enc(nbr_vec, nbr_mask, torch.float32)
        self.assertEqual(rad.shape, (1, 1, 4, 36))
        self.assertEqual(Y_pad.shape, (1, 1, 4, 4, 9))
        self.assertAlmostEqual(env[0, 0, 0, 0].item(), 1.0, places=6)
        self.assertAlmostEqual(env[0, 0, 1, 0].item(), 1.0, places=6)
        self.assertGreater(env[0, 0, 2, 0].item(), 0.85)
        self.assertLess(env[0, 0, 3, 0].item(), 0.15)

    def test_exact_o3_rotation_reflection_invariance_and_grads(self):
        torch.manual_seed(123)
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.n_layers = 2
        cfg.n_registers = 0
        cfg.use_attn_res = False
        cfg.use_qk_temp = False
        cfg.dropout = 0.0
        cfg.spatial_d_edge_mixer = 64
        cfg.spatial_radial_mode = "plateau"
        cfg.spatial_center_gate = True
        cfg.spatial_global_readout = True

        gt = GlobalTransformer(cfg).eval()
        # Non-zero init on zero-init projections to verify invariance even after training
        with torch.no_grad():
            gt.mp_u_readout_proj.weight.normal_(std=0.05)
            for layer in gt.layers:
                layer.multipole_mixer.s_center_gate.weight.normal_(std=0.05)
                layer.multipole_mixer.u_to_node.weight.normal_(std=0.05)
                layer.multipole_mixer.u_to_edge_film.weight.normal_(std=0.05)

        B, S, N, K = 2, 7, 5, 4
        x = torch.randn(B, S, cfg.d_model)
        nbr_idx = torch.randint(0, N, (B, N, K))
        nbr_vec = torch.randn(B, N, K, 3) * 2.0 + 0.5
        nbr_mask = torch.ones(B, N, K, dtype=torch.bool)
        leaf_ent = torch.tensor([[0, 1, 2, 3, 4, -1, -1], [0, 1, 2, 3, 4, -1, -1]])

        # Random improper O(3) matrix (reflection, det = -1)
        Q, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(Q) > 0:
            Q[:, 0] = -Q[:, 0]
        nbr_vec_rot = torch.einsum("bnkc,dc->bnkd", nbr_vec, Q)

        td = torch.zeros(B, S, S, dtype=torch.long)
        bi_orig = {"tree_dist": td, "spatial_nbr_idx": nbr_idx, "spatial_nbr_vec": nbr_vec, "spatial_nbr_mask": nbr_mask, "leaf_entity_id": leaf_ent}
        bi_rot = {"tree_dist": td, "spatial_nbr_idx": nbr_idx, "spatial_nbr_vec": nbr_vec_rot, "spatial_nbr_mask": nbr_mask, "leaf_entity_id": leaf_ent}

        with torch.no_grad():
            out1 = gt(x, bias_indices=bi_orig)
            out2 = gt(x, bias_indices=bi_rot)
        diff = (out1 - out2).abs().max().item()
        self.assertLess(diff, 1e-4, f"O(3) invariance violated: max_diff={diff}")

        # Gradient flow check through all newly added projections
        gt.train()
        out = gt(x, bias_indices=bi_orig)
        out.pow(2).mean().backward()
        self.assertGreater(gt.mp_u_readout_proj.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(gt.layers[0].multipole_mixer.s_center_gate.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(gt.layers[0].multipole_mixer.u_to_node.weight.grad.abs().max().item(), 0.0)

    def test_supercell_replication_invariance_smooth_lse(self):
        torch.manual_seed(7)
        enc = MultipoleRadialEncoder(radial_mode="plateau")
        mixer = MultipoleEdgeMixerLayer(
            d_model=64, d_geo=32, d_edge=32, rad_dim=36,
            dropout=0.0, center_gate=True, global_readout=True,
        ).eval()
        with torch.no_grad():
            mixer.s_center_gate.weight.normal_(std=0.05)
            mixer.u_to_node.weight.normal_(std=0.05)
            mixer.u_to_edge_film.weight.normal_(std=0.05)

        N, K, D = 3, 4, 64
        x1 = torch.randn(1, N, D)
        nbr_idx1 = torch.randint(0, N, (1, N, K))
        nbr_vec1 = torch.randn(1, N, K, 3) * 2.0 + 0.5
        nbr_mask1 = torch.ones(1, N, K, dtype=torch.bool)

        # 2x replicated supercell (2N identical entities with identical neighborhoods)
        x2 = torch.cat([x1, x1], dim=1)
        nbr_idx2 = torch.cat([nbr_idx1, nbr_idx1 + N], dim=1)
        nbr_vec2 = torch.cat([nbr_vec1, nbr_vec1], dim=1)
        nbr_mask2 = torch.cat([nbr_mask1, nbr_mask1], dim=1)

        def _run(x, idx, vec, mask):
            B, n_ent, k_nbr = idx.shape
            rad, Y_pad, env = enc(vec, mask, torch.float32)
            leaf_id = torch.arange(n_ent).unsqueeze(0)
            safe_id_exp = leaf_id.unsqueeze(-1).expand(B, n_ent, D)
            has_ent_f = torch.ones(B, n_ent, 1)
            ent_count = torch.ones(B, n_ent, 1)
            ent_valid = torch.ones(B, n_ent, dtype=torch.bool)
            ctx = (idx, mask, rad, Y_pad, env, safe_id_exp, has_ent_f, ent_count, ent_valid)
            e = torch.zeros(B, n_ent, k_nbr, 32)
            m = torch.zeros(B, n_ent, 4, 9, 12)
            u = torch.zeros(B, D)
            with torch.no_grad():
                d0, e, m, u = mixer(x, e, m, u, ctx, layer_idx=0)
                d1, e, m, u = mixer(x + d0, e, m, u, ctx, layer_idx=1)
            return d1, u

        d1, u1 = _run(x1, nbr_idx1, nbr_vec1, nbr_mask1)
        d2, u2 = _run(x2, nbr_idx2, nbr_vec2, nbr_mask2)
        self.assertLess((u1 - u2).abs().max().item(), 1e-5, "Smooth LSE u_state broke supercell invariance!")
        self.assertLess((d1 - d2[:, :N, :]).abs().max().item(), 1e-5, "Node output broke supercell invariance!")


if __name__ == "__main__":
    unittest.main()
