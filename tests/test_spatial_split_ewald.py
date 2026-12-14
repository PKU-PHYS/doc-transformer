"""Unit tests for On-the-Fly FP32 Reciprocal-Space Split-Ewald inside MultipoleEdgeMixerLayer."""

import math
import unittest

import numpy as np
import torch

from model.spatial import (
    MULTIPOLE_C,
    MULTIPOLE_MAX_M,
    MultipoleEdgeMixerLayer,
    MultipoleRadialEncoder,
    compute_spatial_knn_vectors,
    precompute_split_ewald_context,
)


def _make_nacl_conventional(a: float = 5.64):
    """Conventional 8-atom NaCl cubic cell (4 Na+, 4 Cl-)."""
    lattice = np.eye(3, dtype=np.float64) * a
    frac_na = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    frac_cl = np.array([[0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
    frac = np.vstack([frac_na, frac_cl])
    charges = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    return frac, lattice, charges


class TestSpatialSplitEwald(unittest.TestCase):
    def test_exact_madelung_constant_on_nacl(self):
        """Verify split-Ewald phi_real + phi_recip - phi_self reproduces exact NaCl Madelung constant 1.74756."""
        a = 5.64
        r_nn = a / 2.0  # 2.82 A
        frac, lattice, charges = _make_nacl_conventional(a=a)
        nbr_idx, nbr_vec, nbr_mask = compute_spatial_knn_vectors(
            frac, lattice=lattice, frac_coords=True, k_neighbors=24
        )
        nbr_idx = nbr_idx.unsqueeze(0).long()
        nbr_vec = nbr_vec.unsqueeze(0).float()
        nbr_mask = nbr_mask.unsqueeze(0)
        nbr_dist = torch.linalg.norm(nbr_vec, dim=-1)

        fc_t = torch.from_numpy(frac.astype(np.float32)).unsqueeze(0)
        lat_t = torch.from_numpy(lattice.astype(np.float32)).unsqueeze(0)
        ent_valid = torch.ones(1, 8, dtype=torch.bool)
        q = torch.from_numpy(charges.astype(np.float32)).view(1, 8, 1)

        eta = 0.45
        c_phi, s_phi, w_k, has_lat = precompute_split_ewald_context(
            fc_t, lat_t, ent_valid, eta=eta, k_cut=2.8, max_k=256
        )
        self.assertTrue(has_lat.item())

        r_safe = nbr_dist.clamp(min=0.25)
        erfc_over_r = (torch.special.erfc(eta * r_safe) / r_safe) * nbr_mask.float()
        b_idx = torch.zeros(1, 8 * 24, dtype=torch.long)
        q_nbr = q[b_idx, nbr_idx.reshape(1, -1)].view(1, 8, 24, 1)
        phi_real = (q_nbr * erfc_over_r.unsqueeze(-1)).sum(dim=2)
        sc = torch.bmm(c_phi.transpose(1, 2), q)
        ss = torch.bmm(s_phi.transpose(1, 2), q)
        phi_recip = torch.bmm(c_phi, sc * w_k.unsqueeze(-1)) + torch.bmm(s_phi, ss * w_k.unsqueeze(-1))
        phi_self = (2.0 * eta / math.sqrt(math.pi)) * q
        phi = (phi_real + phi_recip - phi_self).squeeze(0).squeeze(-1)

        # On Na+ (q=+1), phi = -M_NaCl / r_nn where M_NaCl = 1.7475645946
        madelung_est = (-phi[:4] * r_nn).mean().item()
        self.assertAlmostEqual(madelung_est, 1.7475646, places=2)
        # Opposite sign symmetry on Cl-
        self.assertLess((phi[:4] + phi[4:]).abs().max().item(), 1e-4)

    def test_supercell_and_o3_invariance_and_bf16_grads(self):
        torch.manual_seed(42)
        D, d_geo, d_edge = 32, 32, 16
        frac, lattice, _ = _make_nacl_conventional(a=5.64)
        N = 8

        # Build 2x1x1 supercell (16 atoms)
        frac_sc = np.vstack([
            np.column_stack([frac[:, 0] * 0.5, frac[:, 1], frac[:, 2]]),
            np.column_stack([frac[:, 0] * 0.5 + 0.5, frac[:, 1], frac[:, 2]]),
        ])
        lat_sc = lattice.copy()
        lat_sc[0] *= 2.0

        def make_ctx(fc, lat, x_in):
            n_at = fc.shape[0]
            nbr_idx, nbr_vec, nbr_mask = compute_spatial_knn_vectors(
                fc, lattice=lat, frac_coords=True, k_neighbors=24
            )
            nbr_idx = nbr_idx.unsqueeze(0)
            nbr_vec = nbr_vec.unsqueeze(0)
            nbr_mask = nbr_mask.unsqueeze(0)
            rad_enc = MultipoleRadialEncoder(radial_mode="plateau")
            rad_f, Y_p, env = rad_enc(nbr_vec, nbr_mask, torch.float32)
            nbr_dist = torch.linalg.norm(nbr_vec.float(), dim=-1)
            safe_id_exp = torch.arange(n_at).view(1, n_at, 1).expand(1, n_at, D)
            has_ent_f = torch.ones(1, n_at, 1)
            ent_count = torch.ones(1, n_at, 1)
            ent_valid = torch.ones(1, n_at, dtype=torch.bool)
            ewald_ctx = precompute_split_ewald_context(
                torch.from_numpy(fc.astype(np.float32)).unsqueeze(0),
                torch.from_numpy(lat.astype(np.float32)).unsqueeze(0),
                ent_valid,
            )
            return (
                nbr_idx, nbr_mask, rad_f, Y_p, env,
                safe_id_exp, has_ent_f, ent_count, ent_valid,
                nbr_dist, ewald_ctx,
            )

        layer = MultipoleEdgeMixerLayer(
            d_model=D, d_geo=d_geo, d_edge=d_edge, rad_dim=36,
            center_gate=True, global_readout=True, use_qeq=True, qeq_channels=12,
            use_split_ewald=True,
        ).eval()
        with torch.no_grad():
            layer.qeq_node_proj.weight.normal_(std=0.1)
            layer.qeq_u_proj.weight.normal_(std=0.1)

        x_na = torch.randn(1, 1, D)
        x_cl = torch.randn(1, 1, D)
        x_prim = torch.cat([x_na.expand(1, 4, D), x_cl.expand(1, 4, D)], dim=1)
        x_sc = torch.cat([x_prim, x_prim], dim=1)

        ctx_p = make_ctx(frac, lattice, x_prim)
        ctx_sc = make_ctx(frac_sc, lat_sc, x_sc)

        with torch.no_grad():
            d_p, _, _, u_p = layer(
                x_prim,
                torch.zeros(1, N, 24, d_edge),
                torch.zeros(1, N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                torch.zeros(1, D),
                ctx_p,
                layer_idx=0,
            )
            d_sc, _, _, u_sc = layer(
                x_sc,
                torch.zeros(1, 2 * N, 24, d_edge),
                torch.zeros(1, 2 * N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                torch.zeros(1, D),
                ctx_sc,
                layer_idx=0,
            )

        self.assertLess((d_sc[:, :N] - d_p).abs().max().item(), 1e-3)
        self.assertLess((d_sc[:, N:] - d_p).abs().max().item(), 1e-3)
        self.assertLess((u_sc - u_p).abs().max().item(), 1e-3)

        # Improper O(3) rotation + reflection on lattice
        Q, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(Q) > 0:
            Q[:, 0] = -Q[:, 0]
        lat_rot = lattice @ Q.numpy().T
        ctx_rot = make_ctx(frac, lat_rot, x_prim)
        with torch.no_grad():
            d_rot, _, _, u_rot = layer(
                x_prim,
                torch.zeros(1, N, 24, d_edge),
                torch.zeros(1, N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                torch.zeros(1, D),
                ctx_rot,
                layer_idx=0,
            )
        self.assertLess((d_rot - d_p).abs().max().item(), 1e-3)
        self.assertLess((u_rot - u_p).abs().max().item(), 1e-3)

        # Non-periodic fallback (zero lattice -> NaN-free)
        ewald_np = precompute_split_ewald_context(
            torch.from_numpy(frac.astype(np.float32)).unsqueeze(0),
            torch.zeros(1, 3, 3, dtype=torch.float32),
            torch.ones(1, N, dtype=torch.bool),
        )
        ctx_np = ctx_p[:10] + (ewald_np,)
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            d_np, _, _, u_np = layer(
                x_prim,
                torch.zeros(1, N, 24, d_edge),
                torch.zeros(1, N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
                torch.zeros(1, D),
                ctx_np,
                layer_idx=0,
            )
        self.assertTrue(torch.isfinite(d_np).all().item())
        self.assertTrue(torch.isfinite(u_np).all().item())

        # Finite gradients
        layer.train()
        x_req = x_prim.clone().requires_grad_(True)
        d_tr, _, _, u_tr = layer(
            x_req,
            torch.zeros(1, N, 24, d_edge),
            torch.zeros(1, N, 4, MULTIPOLE_MAX_M, MULTIPOLE_C),
            torch.zeros(1, D),
            ctx_p,
            layer_idx=0,
        )
        ((d_tr ** 2).mean() + (u_tr ** 2).mean()).backward()
        self.assertTrue(torch.isfinite(layer.qeq_chi_j.weight.grad).all().item())
        self.assertGreater(layer.qeq_chi_j.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
