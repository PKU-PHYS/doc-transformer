"""Unit tests for Differentiable Charge-Neutral Latent-QEq and decoupled spatial_lr."""

import math
import unittest

import torch

from model.spatial import (
    MULTIPOLE_C,
    MULTIPOLE_MAX_M,
    MultipoleEdgeMixerLayer,
    MultipoleRadialEncoder,
)


def _build_synthetic_ctx(N: int = 6, K: int = 4, D: int = 32, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x_tok = torch.randn(1, N, D, generator=g)
    nbr_idx = torch.randint(0, N, (1, N, K), generator=g)
    nbr_vec = torch.randn(1, N, K, 3, generator=g) * 1.5 + 0.5
    nbr_mask = torch.ones(1, N, K, dtype=torch.bool)
    rad_enc = MultipoleRadialEncoder(radial_mode="plateau")
    rad_feats, Y_pad, envelope = rad_enc(nbr_vec, nbr_mask, torch.float32)
    nbr_dist = torch.linalg.norm(nbr_vec.float(), dim=-1)
    safe_id = torch.arange(N).view(1, N)
    safe_id_exp = safe_id.unsqueeze(-1).expand(1, N, D)
    has_ent_f = torch.ones(1, N, 1)
    ent_count = torch.ones(1, N, 1)
    ent_valid = torch.ones(1, N, dtype=torch.bool)
    ctx = (
        nbr_idx,
        nbr_mask,
        rad_feats,
        Y_pad,
        envelope,
        safe_id_exp,
        has_ent_f,
        ent_count,
        ent_valid,
        nbr_dist,
    )
    return x_tok, nbr_idx, nbr_vec, nbr_mask, ctx


class TestSpatialQEq(unittest.TestCase):
    def test_zero_init_identity_at_step_zero(self):
        torch.manual_seed(42)
        D, d_geo, d_edge = 32, 32, 16
        x_tok, _, _, _, ctx = _build_synthetic_ctx(N=5, K=4, D=D, seed=1)
        e0 = torch.zeros(1, 5, 4, d_edge)
        m0 = torch.zeros(1, 5, 4, MULTIPOLE_MAX_M, MULTIPOLE_C)
        u0 = torch.zeros(1, D)

        torch.manual_seed(7)
        layer_base = MultipoleEdgeMixerLayer(
            d_model=D, d_geo=d_geo, d_edge=d_edge, rad_dim=36,
            center_gate=True, global_readout=True, use_qeq=False,
        ).eval()
        torch.manual_seed(7)
        layer_qeq = MultipoleEdgeMixerLayer(
            d_model=D, d_geo=d_geo, d_edge=d_edge, rad_dim=36,
            center_gate=True, global_readout=True, use_qeq=True, qeq_channels=12,
        ).eval()
        layer_qeq.load_state_dict(layer_base.state_dict(), strict=False)

        with torch.no_grad():
            d_base, e_base, m_base, u_base = layer_base(x_tok, e0, m0, u0, ctx, layer_idx=0)
            d_qeq, e_qeq, m_qeq, u_qeq = layer_qeq(x_tok, e0, m0, u0, ctx, layer_idx=0)

        self.assertLess((d_base - d_qeq).abs().max().item(), 1e-6)
        self.assertLess((u_base - u_qeq).abs().max().item(), 1e-6)
        self.assertLess((e_base - e_qeq).abs().max().item(), 1e-6)
        self.assertLess((m_base - m_qeq).abs().max().item(), 1e-6)

    def test_exact_o3_and_supercell_invariance_and_grads(self):
        torch.manual_seed(123)
        D, d_geo, d_edge, N, K = 32, 32, 16, 5, 4
        x_tok, nbr_idx, nbr_vec, nbr_mask, ctx = _build_synthetic_ctx(N=N, K=K, D=D, seed=2)

        layer = MultipoleEdgeMixerLayer(
            d_model=D, d_geo=d_geo, d_edge=d_edge, rad_dim=36,
            center_gate=True, global_readout=True, use_qeq=True, qeq_channels=12,
        ).eval()
        # Activate non-zero QEq projections to test actual QEq outputs
        with torch.no_grad():
            layer.qeq_node_proj.weight.normal_(std=0.1)
            layer.qeq_u_proj.weight.normal_(std=0.1)

        e0 = torch.zeros(1, N, K, d_edge)
        m0 = torch.zeros(1, N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C)
        u0 = torch.zeros(1, D)

        with torch.no_grad():
            d1, e1, _, u1 = layer(x_tok, e0, m0, u0, ctx, layer_idx=0)

        # 1. Improper O(3) rotation + reflection (det = -1)
        A = torch.randn(3, 3)
        Q, _ = torch.linalg.qr(A)
        if torch.det(Q) > 0:
            Q[:, 0] = -Q[:, 0]
        nbr_vec_rot = nbr_vec @ Q.T
        rad_enc = MultipoleRadialEncoder(radial_mode="plateau")
        rad_r, Y_r, env_r = rad_enc(nbr_vec_rot, nbr_mask, torch.float32)
        dist_r = torch.linalg.norm(nbr_vec_rot.float(), dim=-1)
        ctx_rot = (nbr_idx, nbr_mask, rad_r, Y_r, env_r, ctx[5], ctx[6], ctx[7], ctx[8], dist_r)
        with torch.no_grad():
            d_rot, e_rot, _, u_rot = layer(x_tok, e0, m0, u0, ctx_rot, layer_idx=0)

        self.assertLess((d1 - d_rot).abs().max().item(), 1e-4)
        self.assertLess((u1 - u_rot).abs().max().item(), 1e-4)
        self.assertLess((e1 - e_rot).abs().max().item(), 1e-4)

        # 2. Exact 2x supercell replication invariance
        x_2x = torch.cat([x_tok, x_tok], dim=1)
        nbr_idx_2x = torch.cat([nbr_idx, nbr_idx + N], dim=1)
        nbr_vec_2x = torch.cat([nbr_vec, nbr_vec], dim=1)
        nbr_mask_2x = torch.cat([nbr_mask, nbr_mask], dim=1)
        rad_2x, Y_2x, env_2x = rad_enc(nbr_vec_2x, nbr_mask_2x, torch.float32)
        dist_2x = torch.linalg.norm(nbr_vec_2x.float(), dim=-1)
        safe_id_2x = torch.arange(2 * N).view(1, 2 * N).unsqueeze(-1).expand(1, 2 * N, D)
        ctx_2x = (
            nbr_idx_2x,
            nbr_mask_2x,
            rad_2x,
            Y_2x,
            env_2x,
            safe_id_2x,
            torch.ones(1, 2 * N, 1),
            torch.ones(1, 2 * N, 1),
            torch.ones(1, 2 * N, dtype=torch.bool),
            dist_2x,
        )
        with torch.no_grad():
            d_2x, _, _, u_2x = layer(
                x_2x,
                torch.zeros(1, 2 * N, K, d_edge),
                torch.zeros(1, 2 * N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                u0,
                ctx_2x,
                layer_idx=0,
            )
        self.assertLess((d_2x[:, :N] - d1).abs().max().item(), 1e-4)
        self.assertLess((d_2x[:, N:] - d1).abs().max().item(), 1e-4)
        self.assertLess((u_2x - u1).abs().max().item(), 1e-4)

        # 3. Finite gradient flow through QEq weights
        layer.train()
        x_req = x_tok.clone().requires_grad_(True)
        d_tr, _, _, u_tr = layer(x_req, e0, m0, u0, ctx, layer_idx=0)
        loss = (d_tr ** 2).mean() + (u_tr ** 2).mean()
        loss.backward()
        for name in ("qeq_chi_j", "qeq_node_proj", "qeq_u_proj"):
            w = getattr(layer, name).weight
            self.assertIsNotNone(w.grad, f"missing grad on {name}")
            self.assertTrue(torch.isfinite(w.grad).all().item())
            self.assertGreater(w.grad.abs().sum().item(), 0.0)

    def test_single_atom_elemental_metal_nan_free(self):
        torch.manual_seed(9)
        D, d_geo, d_edge = 32, 32, 16
        x_tok, _, _, _, ctx = _build_synthetic_ctx(N=1, K=2, D=D, seed=5)
        layer = MultipoleEdgeMixerLayer(
            d_model=D, d_geo=d_geo, d_edge=d_edge, rad_dim=36,
            center_gate=True, global_readout=True, use_qeq=True, qeq_channels=12,
        ).eval()
        with torch.no_grad():
            layer.qeq_node_proj.weight.normal_(std=0.1)
            layer.qeq_u_proj.weight.normal_(std=0.1)
            d1, e1, m1, u1 = layer(
                x_tok,
                torch.zeros(1, 1, 2, d_edge),
                torch.zeros(1, 1, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                torch.zeros(1, D),
                ctx,
                layer_idx=0,
            )
        for t in (d1, e1, m1, u1):
            self.assertTrue(torch.isfinite(t).all().item())

    def test_bfloat16_autocast_compatibility(self):
        torch.manual_seed(11)
        D, d_geo, d_edge, N, K = 32, 32, 16, 4, 3
        x_tok, _, _, _, ctx = _build_synthetic_ctx(N=N, K=K, D=D, seed=6)
        layer = MultipoleEdgeMixerLayer(
            d_model=D, d_geo=d_geo, d_edge=d_edge, rad_dim=36,
            center_gate=True, global_readout=True, use_qeq=True, qeq_channels=12,
        ).eval()
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            d1, e1, m1, u1 = layer(
                x_tok,
                torch.zeros(1, N, K, d_edge),
                torch.zeros(1, N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                torch.zeros(1, D),
                ctx,
                layer_idx=0,
            )
        for t in (d1, e1, m1, u1):
            self.assertTrue(torch.isfinite(t).all().item())


if __name__ == "__main__":
    unittest.main()
