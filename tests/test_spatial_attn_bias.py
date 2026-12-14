"""Unit tests for live supercell-invariant 3D edge-to-SDPA attention bias and reverse-edge coupling."""

import math
import torch
import torch.nn.functional as F

from config import ModelConfig
from model.spatial import (
    MultipoleEdgeMixerLayer,
    MultipoleRadialEncoder,
    precompute_reverse_edge_slots,
)
from model.transformer import GlobalTransformer


def _make_nacl_periodic_knn(supercell_x: int = 1, k: int = 12):
    """Build a small periodic NaCl-like lattice with exact kNN vectors and indices."""
    a = 5.64
    base_frac = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.5],
        ],
        dtype=torch.float32,
    )
    coords = []
    for sx in range(supercell_x):
        c = base_frac * a
        c[:, 0] += sx * a
        coords.append(c)
    pos = torch.cat(coords, dim=0)  # (N, 3)
    N = pos.size(0)
    cell = torch.diag(torch.tensor([supercell_x * a, a, a], dtype=torch.float32))

    shifts = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                shifts.append(torch.tensor([ix, iy, iz], dtype=torch.float32) @ cell)
    shifts = torch.stack(shifts, dim=0)  # (27, 3)

    nbr_idx = torch.zeros(1, N, k, dtype=torch.long)
    nbr_vec = torch.zeros(1, N, k, 3, dtype=torch.float32)
    nbr_mask = torch.ones(1, N, k, dtype=torch.bool)
    for i in range(N):
        all_v = []
        all_j = []
        all_d = []
        for s in shifts:
            for j in range(N):
                v = (pos[j] + s) - pos[i]
                d = float(v.norm().item())
                if d > 1e-4:
                    all_v.append(v)
                    all_j.append(j)
                    all_d.append(d)
        order = sorted(range(len(all_d)), key=lambda idx: all_d[idx])[:k]
        for slot, oi in enumerate(order):
            nbr_idx[0, i, slot] = all_j[oi]
            nbr_vec[0, i, slot] = all_v[oi]
    return nbr_idx, nbr_vec, nbr_mask


def test_reverse_edge_slots_small_periodic_cell():
    """In a small periodic cell with repeated (i, j) pairs, rev_slot must match anti-parallel vectors."""
    # NaCl has 6 first-shell + 12 second-shell neighbors -> k=18 is a complete symmetric shell
    nbr_idx, nbr_vec, nbr_mask = _make_nacl_periodic_knn(supercell_x=1, k=18)
    rev_slot, has_rev = precompute_reverse_edge_slots(nbr_idx, nbr_vec, nbr_mask, tol=2e-2)
    assert has_rev.all(), "All NaCl symmetric kNN edges should have exact anti-parallel reverses"
    B, N, K = nbr_idx.shape
    b_idx = torch.arange(B).view(B, 1, 1)
    rev_idx = nbr_idx[b_idx, nbr_idx, rev_slot]
    rev_vec = nbr_vec[b_idx, nbr_idx, rev_slot]
    expected_i = torch.arange(N).view(1, N, 1).expand(B, N, K)
    assert torch.equal(rev_idx, expected_i)
    err = (nbr_vec + rev_vec).norm(dim=-1).max().item()
    assert err < 1e-5, f"Anti-parallel reverse vector mismatch: {err}"


def test_attn_bias_exact_supercell_and_o3_invariance():
    """Live 3D attention bias must be bit-exact supercell-invariant in softmax and O(3)-invariant."""
    torch.manual_seed(42)
    nbr_idx_1, nbr_vec_1, nbr_mask_1 = _make_nacl_periodic_knn(supercell_x=1, k=18)
    nbr_idx_2, nbr_vec_2, nbr_mask_2 = _make_nacl_periodic_knn(supercell_x=2, k=18)

    rad_enc = MultipoleRadialEncoder(radial_mode="plateau")
    rad_dim = rad_enc(nbr_vec_1, nbr_mask_1, target_dtype=torch.float32)[0].size(-1)
    layer = MultipoleEdgeMixerLayer(
        d_model=64,
        d_geo=32,
        d_edge=16,
        rad_dim=rad_dim,
        n_heads=4,
        use_attn_bias=True,
        use_rev_edge=True,
    )
    layer.eval()
    # Set non-zero weights so we test the active bias (not trivial zero)
    with torch.no_grad():
        layer.edge_to_attn_bias.weight.normal_(std=0.25)
        layer.attn_bias_alpha.copy_(torch.tensor([-3.0, -0.5, 1.5, 4.0]))

    def _run_attn(nbr_idx, nbr_vec, nbr_mask, rep_factor):
        B, N, K = nbr_idx.shape
        rad, Y, env = rad_enc(nbr_vec, nbr_mask, target_dtype=torch.float32)
        # Edge features depend only on O(3)/supercell-invariant radial features (as in real model)
        e_next = rad[..., :16]
        ent_valid = torch.ones(1, N, dtype=torch.bool)
        leaf_ent = torch.arange(N, dtype=torch.long).unsqueeze(0)
        B_bias = layer.compute_attn_bias(e_next, nbr_idx, nbr_mask, env, ent_valid, leaf_ent, torch.float32)
        base_qkv = torch.randn(1, 4, 8, 16, generator=torch.Generator().manual_seed(11))
        q = base_qkv.repeat(1, 1, rep_factor, 1)
        k = base_qkv.repeat(1, 1, rep_factor, 1)
        v = base_qkv.repeat(1, 1, rep_factor, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=B_bias)
        return out[:, :, :8, :], B_bias

    out_1, b_1 = _run_attn(nbr_idx_1, nbr_vec_1, nbr_mask_1, rep_factor=1)
    out_2, _ = _run_attn(nbr_idx_2, nbr_vec_2, nbr_mask_2, rep_factor=2)
    diff_sc = (out_1 - out_2).abs().max().item()
    assert diff_sc < 1e-5, f"Supercell softmax invariance failed: max diff={diff_sc}"

    # Improper O(3) reflection (det = -1)
    R_imp = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    _, b_ref = _run_attn(nbr_idx_1, nbr_vec_1 @ R_imp.T, nbr_mask_1, rep_factor=1)
    diff_o3 = (b_1 - b_ref).abs().max().item()
    assert diff_o3 < 1e-5, f"O(3) reflection invariance failed: max diff={diff_o3}"


def test_non_spatial_token_isolation_and_global_transformer_bf16():
    """[MASK]/non-spatial tokens receive strictly 0 bias; full GlobalTransformer runs cleanly in bf16."""
    torch.manual_seed(123)
    nbr_idx, nbr_vec, nbr_mask = _make_nacl_periodic_knn(supercell_x=1, k=12)
    B, N, K = nbr_idx.shape
    S = N + 3  # 2 non-spatial tokens + 8 spatial entities + 1 [MASK]
    leaf_ent = torch.tensor([[-1, -1, 0, 1, 2, 3, 4, 5, 6, 7, -1]], dtype=torch.long)

    rad_enc = MultipoleRadialEncoder(radial_mode="plateau")
    rad, _, env = rad_enc(nbr_vec, nbr_mask, target_dtype=torch.float32)
    mp = MultipoleEdgeMixerLayer(
        d_model=64, d_geo=32, d_edge=16, rad_dim=rad.size(-1), n_heads=4, use_attn_bias=True, use_rev_edge=True
    )
    with torch.no_grad():
        mp.edge_to_attn_bias.weight.normal_(std=0.3)
        mp.attn_bias_alpha.fill_(1.0)
    e_next = torch.randn(B, N, K, 16)
    ent_valid = torch.ones(B, N, dtype=torch.bool)
    B_ss = mp.compute_attn_bias(e_next, nbr_idx, nbr_mask, env, ent_valid, leaf_ent, torch.float32)
    assert B_ss.shape == (B, 4, S, S)
    # Non-spatial rows/cols (0, 1, 10) must be strictly 0.0
    for idx in (0, 1, 10):
        assert B_ss[:, :, idx, :].abs().max().item() == 0.0
        assert B_ss[:, :, :, idx].abs().max().item() == 0.0
    # Spatial-spatial block must be non-zero
    assert B_ss[:, :, 2:10, 2:10].abs().max().item() > 1e-3

    # Full GlobalTransformer forward + backward (both R=0 and R=2)
    for n_reg in (0, 2):
        cfg = ModelConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            dropout=0.1,
            use_modern_block=True,
            use_qk_norm=True,
            use_gated_attn=True,
            use_attn_res=False,
            n_registers=n_reg,
            use_spatial=True,
            spatial_mode="multipole",
            spatial_radial_mode="plateau",
            spatial_d_geo=32,
            spatial_d_edge_mixer=16,
            spatial_center_gate=True,
            spatial_global_readout=True,
            spatial_attn_bias=True,
            spatial_rev_edge=True,
        )
        gt = GlobalTransformer(cfg)
        x = torch.randn(B, S, 64, requires_grad=True)
        bias_indices = {
            "same_parent": torch.zeros(B, S, S, dtype=torch.long),
            "spatial_nbr_idx": nbr_idx,
            "spatial_nbr_vec": nbr_vec,
            "spatial_nbr_mask": nbr_mask,
            "leaf_entity_id": leaf_ent,
        }
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = gt(x, bias_indices=bias_indices)
            loss = out.float().pow(2).mean()
        loss.backward()
        assert torch.isfinite(out).all()
        assert torch.isfinite(loss)
        for i, layer in enumerate(gt.layers):
            g_b = layer.multipole_mixer.edge_to_attn_bias.weight.grad
            g_a = layer.multipole_mixer.attn_bias_alpha.grad
            g_r = layer.multipole_mixer.edge_rev_proj.weight.grad
            assert g_b is not None and torch.isfinite(g_b).all() and g_b.abs().sum() > 0, f"L{i} edge_to_attn_bias grad"
            assert g_a is not None and torch.isfinite(g_a).all() and g_a.abs().sum() > 0, f"L{i} attn_bias_alpha grad"
            assert g_r is not None and torch.isfinite(g_r).all() and g_r.abs().sum() > 0, f"L{i} edge_rev_proj grad"


if __name__ == "__main__":
    test_reverse_edge_slots_small_periodic_cell()
    test_attn_bias_exact_supercell_and_o3_invariance()
    test_non_spatial_token_isolation_and_global_transformer_bf16()
    print("ALL 3/3 SPATIAL ATTN-BIAS & REV-EDGE TESTS PASSED!")
