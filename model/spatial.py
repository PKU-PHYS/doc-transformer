"""
Universal Spatial Geometry Module for DocumentTransformer.

Provides schema-agnostic E(3)-invariant (rotation, reflection, translation, and
periodic-boundary invariant) 2-body radial + 3-body angular geometric reasoning for
ANY structured JSON document containing spatial entities:
  - Periodic 3D crystals (lattice + frac_coords / cart_coords)
  - Non-periodic Euclidean 2D/3D/k-D objects (particles, molecules, 3D scenes, CAD, robotics)

Design principles:
  1. Compact entity-level storage: stores (N, N, C_geo) fp16 per document plus a tiny
     (T,) int16 leaf_entity_id map (-1 for non-spatial leaves), keeping memory & PCIe
     bandwidth ~200x smaller than dense (T, T, C_geo) storage.
  2. Strict E(3) & PBC invariance: multi-image smooth Gaussian RBFs (including self-image
     lattice periodicity i == j, n != 0) + 3-body shared-neighbor cosine-angle histograms
     and Legendre moments P_1..P_4(cos theta).
  3. Zero-overhead bypass: documents without spatial entities incur zero spatial compute
     and preserve bit-exact non-spatial behavior.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from model.json_parser import LeafNode

SPATIAL_FEAT_DIM = 40  # 24 radial RBF + 4 shortest-image scalars + 12 angular 3-body features
DUAL_PAIR_DIM = 24     # 8 real-space potentials + 1 exact Ewald Green + 7 screened Yukawa + 8 Bloch shells


def lattice_params_to_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Convert crystallographic (a, b, c, alpha, beta, gamma [deg]) to 3x3 row-vector lattice matrix."""
    ar = math.radians(alpha)
    br = math.radians(beta)
    gr = math.radians(gamma)
    cos_a, cos_b, cos_g = math.cos(ar), math.cos(br), math.cos(gr)
    sin_g = max(math.sin(gr), 1e-8)

    vec_a = np.array([a, 0.0, 0.0], dtype=np.float64)
    vec_b = np.array([b * cos_g, b * sin_g, 0.0], dtype=np.float64)
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = max(c * c - cx * cx - cy * cy, 1e-12)
    vec_c = np.array([cx, cy, math.sqrt(cz_sq)], dtype=np.float64)
    return np.stack([vec_a, vec_b, vec_c], axis=0)


def compute_spatial_pair_features(
    coords: np.ndarray,
    lattice: Optional[np.ndarray] = None,
    frac_coords: bool = False,
    r_cut: float = 6.5,
    r_ang: float = 4.5,
    adaptive_scale: bool = False,
) -> torch.Tensor:
    """
    Compute strictly E(3)-invariant (and PBC-invariant when lattice is provided)
    pairwise 2-body radial + 3-body angular geometric features for N spatial entities.

    Args:
        coords: (N, D) float coordinates (D >= 2; fractional if frac_coords=True).
        lattice: Optional (3, 3) row-vector lattice matrix for periodic crystals.
        frac_coords: Whether `coords` are fractional coordinates in [0, 1)^3.
        r_cut: Radial cutoff for multi-image RBF spectrum.
        r_ang: Neighbor cutoff for 3-body angular spectrum around each entity.
        adaptive_scale: If True and lattice is None, automatically scale r_cut to cover
            the coordinate cloud smoothly (for unit-agnostic non-periodic 3D JSONs).

    Returns:
        (N, N, 40) float16 tensor of E(3)-invariant pairwise geometric descriptors.
    """
    coords_arr = np.asarray(coords, dtype=np.float64)
    N = coords_arr.shape[0]
    if N == 0:
        return torch.zeros((0, 0, SPATIAL_FEAT_DIM), dtype=torch.float16)

    D = coords_arr.shape[1]
    feats = np.zeros((N, N, SPATIAL_FEAT_DIM), dtype=np.float32)

    if lattice is not None:
        L = np.asarray(lattice, dtype=np.float64)
        assert L.shape == (3, 3), f"lattice must be (3, 3), got {L.shape}"
        if frac_coords:
            f = coords_arr % 1.0
            cart = f @ L
        else:
            cart = coords_arr
            f = np.linalg.solve(L.T, cart.T).T % 1.0
            cart = f @ L

        # Perpendicular slab heights for exact periodic image bounding box
        vol = abs(float(np.linalg.det(L)))
        if vol < 1e-8:
            # Degenerate lattice fallback to non-periodic
            lattice = None
        else:
            cross_bc = np.linalg.norm(np.cross(L[1], L[2]))
            cross_ca = np.linalg.norm(np.cross(L[2], L[0]))
            cross_ab = np.linalg.norm(np.cross(L[0], L[1]))
            h0 = max(vol / max(cross_bc, 1e-8), 1e-3)
            h1 = max(vol / max(cross_ca, 1e-8), 1e-3)
            h2 = max(vol / max(cross_ab, 1e-8), 1e-3)
            n0 = min(int(math.ceil(r_cut / h0)) + 1, 6)
            n1 = min(int(math.ceil(r_cut / h1)) + 1, 6)
            n2 = min(int(math.ceil(r_cut / h2)) + 1, 6)

            g0, g1, g2 = np.meshgrid(
                np.arange(-n0, n0 + 1),
                np.arange(-n1, n1 + 1),
                np.arange(-n2, n2 + 1),
                indexing="ij",
            )
            shifts_int = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=-1)  # (M, 3)
            shifts_cart = shifts_int @ L  # (M, 3)

            # Pairwise base displacement: cart[j] - cart[i] -> (N, N, 3)
            base_diff = cart[None, :, :] - cart[:, None, :]
            # All periodic image vectors: (N, N, M, 3)
            all_vecs = base_diff[:, :, None, :] + shifts_cart[None, None, :, :]
            all_dists = np.linalg.norm(all_vecs, axis=-1)  # (N, N, M)

    if lattice is None:
        cart = coords_arr
        base_diff = cart[None, :, :] - cart[:, None, :]  # (N, N, D)
        all_vecs = base_diff[:, :, None, :]              # (N, N, 1, D)
        all_dists = np.linalg.norm(all_vecs, axis=-1)    # (N, N, 1)
        if adaptive_scale and N > 1:
            pos_d = all_dists[all_dists > 1e-6]
            if pos_d.size > 0:
                scale = float(np.percentile(pos_d, 95))
                if scale > 1e-4:
                    r_cut = max(scale * 1.25, 1e-3)
                    r_ang = max(scale * 0.90, 1e-3)

    # ── 1. Multi-image smooth Gaussian RBF spectrum (24 dims) ──
    n_rbf = 24
    rbf_centers = np.linspace(0.08 * r_cut, r_cut, n_rbf, dtype=np.float64)
    rbf_sigma = max((rbf_centers[1] - rbf_centers[0]) * 1.15, 1e-4)

    valid = (all_dists > 1e-5) & (all_dists < r_cut)  # (N, N, M)
    safe_d = np.where(valid, all_dists, r_cut)
    f_cut = np.where(valid, 0.5 * (1.0 + np.cos(math.pi * safe_d / r_cut)), 0.0)  # (N, N, M)

    # Vectorized Gaussian RBF summed over all valid periodic images
    # Compute in chunks over M if large to keep peak RAM tiny
    rbf_sum = np.zeros((N, N, n_rbf), dtype=np.float64)
    M = all_dists.shape[2]
    chunk = 64
    for start in range(0, M, chunk):
        end = min(start + chunk, M)
        d_c = safe_d[:, :, start:end, None]        # (N, N, c, 1)
        w_c = f_cut[:, :, start:end, None]         # (N, N, c, 1)
        g_c = np.exp(-0.5 * ((d_c - rbf_centers[None, None, None, :]) / rbf_sigma) ** 2) * w_c
        rbf_sum += g_c.sum(axis=2)
    feats[:, :, 0:24] = rbf_sum.astype(np.float32)

    # ── 2. Exact shortest-image radial summaries (4 dims) ──
    masked_d = np.where(valid, all_dists, 1e9)
    min_img_idx = np.argmin(masked_d, axis=2)  # (N, N)
    d_min = np.take_along_axis(masked_d, min_img_idx[:, :, None], axis=2).squeeze(-1)  # (N, N)
    is_conn = d_min < r_cut
    d_min_clean = np.where(is_conn, d_min, r_cut)
    n_imgs = valid.sum(axis=2).astype(np.float32)

    feats[:, :, 24] = is_conn.astype(np.float32)
    feats[:, :, 25] = np.where(is_conn, 1.0 / (1.0 + d_min_clean), 0.0).astype(np.float32)
    feats[:, :, 26] = (d_min_clean / max(r_cut, 1e-6)).astype(np.float32)
    feats[:, :, 27] = np.minimum(n_imgs / 12.0, 2.0)

    # ── 3. Exact 3-body shared-neighbor angular spectrum (12 dims) ──
    # For each entity i, gather all neighbor unit vectors u_{ik} within r_ang (0 < d < r_ang).
    # For every connected pair (i, j), average over ALL shortest-image ties (|d - d_min| < 1e-3)
    # so high-symmetry crystals with equidistant periodic images (e.g. cubic/tetragonal perovskites)
    # are 100% strictly O(3)-, basis-, and supercell-invariant!
    ang_centers = np.linspace(-1.0, 1.0, 8, dtype=np.float64)
    ang_sigma = 0.32

    ang_valid = (all_dists > 1e-5) & (all_dists < r_ang)  # (N, N, M)
    for i in range(N):
        # Collect all neighbor vectors (j_k, m_k) around center i
        js, ms = np.nonzero(ang_valid[i])
        if js.size < 2:
            continue
        nbr_vecs = all_vecs[i, js, ms]                       # (K, D)
        nbr_d = all_dists[i, js, ms]                         # (K,)
        nbr_u = nbr_vecs / np.maximum(nbr_d[:, None], 1e-8)  # (K, D)
        nbr_w = 0.5 * (1.0 + np.cos(math.pi * nbr_d / r_ang))  # (K,)

        w_norm = max(float(nbr_w.sum()), 1.0)

        for j in range(N):
            if not is_conn[i, j]:
                continue
            d_ij = float(d_min_clean[i, j])
            tie_ms = np.nonzero(valid[i, j] & (np.abs(all_dists[i, j] - d_ij) < 1e-3))[0]
            if tie_ms.size == 0:
                continue
            acc_bins = np.zeros(8, dtype=np.float64)
            acc_leg = np.zeros(4, dtype=np.float64)
            n_ties = 0
            for m_star in tie_ms:
                u_ij = all_vecs[i, j, m_star] / max(float(all_dists[i, j, m_star]), 1e-8)
                other_mask = ~((js == j) & (ms == int(m_star)))
                if not np.any(other_mask):
                    continue
                cos_th = np.clip(nbr_u[other_mask] @ u_ij, -1.0, 1.0)
                w_k = nbr_w[other_mask] / w_norm

                ang_bins = np.exp(-0.5 * ((cos_th[:, None] - ang_centers[None, :]) / ang_sigma) ** 2)
                acc_bins += (ang_bins * w_k[:, None]).sum(axis=0)

                c = cos_th
                c2 = c * c
                acc_leg[0] += float(np.dot(w_k, c))
                acc_leg[1] += float(np.dot(w_k, 0.5 * (3.0 * c2 - 1.0)))
                acc_leg[2] += float(np.dot(w_k, 0.5 * (5.0 * c2 * c - 3.0 * c)))
                acc_leg[3] += float(np.dot(w_k, 0.125 * (35.0 * c2 * c2 - 30.0 * c2 + 3.0)))
                n_ties += 1
            if n_ties > 0:
                feats[i, j, 28:36] = (acc_bins / n_ties).astype(np.float32)
                feats[i, j, 36:40] = (acc_leg / n_ties).astype(np.float32)

    return torch.from_numpy(feats).to(torch.float16)


def detect_and_extract_euclidean_spatial(
    leaves: List[LeafNode],
    max_entities: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Universal schema-agnostic spatial extractor for arbitrary non-periodic JSON documents.

    Scans `leaves` for any array of objects containing coordinate keys (`x,y,z` or `x,y`
    or `coords`/`pos`/`position` numeric lists) and returns:
      - spatial_pair_feats: (N, N, 40) float16
      - leaf_entity_id:     (T,) int16 (-1 for leaves outside the spatial entity array)
    """
    T = len(leaves)
    leaf_ent = torch.full((T,), -1, dtype=torch.int16)
    if T == 0:
        return torch.zeros((0, 0, SPATIAL_FEAT_DIM), dtype=torch.float16), leaf_ent

    # Group leaves by their outermost array-instance entity (array_key, group_id)
    array_entities: Dict[Tuple[str, ...], Dict[int, List[int]]] = {}
    for idx, lf in enumerate(leaves):
        # Find first depth where path_types[d] == 1 (array element)
        arr_d = -1
        for d, pt in enumerate(lf.path_types):
            if pt == 1:
                arr_d = d
                break
        if arr_d < 0:
            continue
        arr_prefix = tuple(lf.path[:arr_d + 1])
        gid = int(lf.path_ids[arr_d])
        array_entities.setdefault(arr_prefix, {}).setdefault(gid, []).append(idx)

    # Look for an array whose entities carry (x, y[, z]) or a numeric coords/pos/position list
    for arr_prefix, gid_map in array_entities.items():
        if len(gid_map) < 2:
            continue
        coords_list = []
        ordered_gids = []
        coord_mode = None
        for gid, idxs in gid_map.items():
            # Map last key -> value(s)
            by_key: Dict[str, List[float]] = {}
            for li in idxs:
                lf = leaves[li]
                if lf.value_type != "number":
                    continue
                k = lf.path[-1].lower()
                by_key.setdefault(k, []).append(float(lf.value))
            vec = None
            if "x" in by_key and "y" in by_key and "z" in by_key:
                vec = [by_key["x"][0], by_key["y"][0], by_key["z"][0]]
                coord_mode = "xyz"
            elif "x" in by_key and "y" in by_key:
                vec = [by_key["x"][0], by_key["y"][0]]
                coord_mode = "xy"
            else:
                for ck in ("coords", "coord", "pos", "position", "xyz"):
                    if ck in by_key and len(by_key[ck]) in (2, 3):
                        vec = by_key[ck]
                        coord_mode = ck
                        break
            if vec is not None:
                coords_list.append(vec)
                ordered_gids.append(gid)
        if len(coords_list) == len(gid_map) and len(coords_list) >= 2:
            if len(coords_list) > max_entities:
                coords_list = coords_list[:max_entities]
                ordered_gids = ordered_gids[:max_entities]
            for e_idx, gid in enumerate(ordered_gids):
                for li in gid_map[gid]:
                    leaf_ent[li] = e_idx
            pair_feats = compute_spatial_pair_features(
                np.asarray(coords_list, dtype=np.float64),
                lattice=None,
                adaptive_scale=True,
            )
            return pair_feats, leaf_ent

    return torch.zeros((0, 0, SPATIAL_FEAT_DIM), dtype=torch.float16), leaf_ent


class _SpatialRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SpatialPairTriangleUpdate(nn.Module):
    """
    Lightweight AlphaFold3-style gated triangle multiplication running ONLY on the
    compact spatial entity graph (B, N, N, d_edge), where N << S (e.g. N=5..32).
    Provides 4-body / dihedral / ring geometric composition at < 0.5 ms/step.
    """
    def __init__(self, d_edge: int = 64, tri_dim: int = 32):
        super().__init__()
        self.norm = _SpatialRMSNorm(d_edge)
        self.l_proj = nn.Linear(d_edge, tri_dim, bias=False)
        self.l_gate = nn.Linear(d_edge, tri_dim, bias=True)
        self.r_proj = nn.Linear(d_edge, tri_dim, bias=False)
        self.r_gate = nn.Linear(d_edge, tri_dim, bias=True)
        self.out_norm = _SpatialRMSNorm(tri_dim)
        self.out_proj = nn.Linear(tri_dim, d_edge, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, edge: Tensor, entity_valid: Tensor) -> Tensor:
        # edge: (B, N, N, C), entity_valid: (B, N) bool
        B, N, _, _ = edge.shape
        en = self.norm(edge)
        pl = torch.sigmoid(self.l_gate(en)) * self.l_proj(en)
        pr = torch.sigmoid(self.r_gate(en)) * self.r_proj(en)
        valid_k = entity_valid.to(edge.dtype).view(B, 1, N, 1)
        pl = pl * valid_k
        pr = pr * valid_k
        denom = entity_valid.sum(dim=1).clamp_min(1).float().sqrt().view(B, 1, 1, 1).to(edge.dtype)
        tri = torch.einsum("bikc,bjkc->bijc", pl, pr) / denom
        return edge + self.out_proj(self.out_norm(tri))


class GeometricMessagePassingLayer(nn.Module):
    """
    Continuous-filter 3D geometric message passing operating on spatial entities (B, N, D).
    Aggregates edge-gated neighbor messages weighted by learned spatial attention + continuous
    2-body/3-body edge features, then injects the zero-initialized residual back to each
    entity's leaves. Strictly padding-invariant and exact identity at initialization.
    """
    def __init__(self, d_model: int, d_edge: int = 64, d_geo: int = 128, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_geo % n_heads == 0
        self.d_geo = d_geo
        self.n_heads = n_heads
        self.hd = d_geo // n_heads

        self.h_norm = _SpatialRMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_geo, bias=False)
        self.k_proj = nn.Linear(d_model, d_geo, bias=False)
        self.v_proj = nn.Linear(d_model, d_geo, bias=False)

        self.e_bias = nn.Linear(d_edge, n_heads, bias=False)
        self.e_gate = nn.Linear(d_edge, d_geo, bias=True)
        self.e_val = nn.Linear(d_edge, d_geo, bias=False)
        nn.init.constant_(self.e_gate.bias, 0.0)

        self.out_norm = _SpatialRMSNorm(d_geo)
        self.out_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_geo, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h_ent: Tensor, edge: Tensor, entity_valid: Tensor) -> Tensor:
        """
        h_ent: (B, N, D)
        edge:  (B, N, N, d_edge)
        entity_valid: (B, N) bool (True = valid entity, False = padding)
        Returns: delta_h_ent: (B, N, D)
        """
        B, N, _ = h_ent.shape
        H, hd = self.n_heads, self.hd
        hn = self.h_norm(h_ent)

        q = self.q_proj(hn).view(B, N, H, hd)
        k = self.k_proj(hn).view(B, N, H, hd)
        v = self.v_proj(hn).view(B, N, H, hd)

        # Pairwise spatial attention logits: (B, H, N, N)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) * (hd ** -0.5)
        logits = logits + self.e_bias(edge).permute(0, 3, 1, 2)
        invalid_k = (~entity_valid).view(B, 1, 1, N)
        logits = logits.masked_fill(invalid_k, -1e9)
        attn = F.softmax(logits.float(), dim=-1).to(h_ent.dtype)
        # Zero out rows for invalid query entities
        attn = attn * entity_valid.to(h_ent.dtype).view(B, 1, N, 1)

        # Continuous edge-gated value message: (B, N, N, H, hd)
        eg = torch.sigmoid(self.e_gate(edge)).view(B, N, N, H, hd)
        ev = self.e_val(edge).view(B, N, N, H, hd)
        msg = v.unsqueeze(1) * eg + ev  # (B, N, N, H, hd)

        agg = torch.einsum("bhij,bijhd->bihd", attn, msg).reshape(B, N, self.d_geo)
        return self.out_proj(self.out_drop(self.out_norm(agg)))


class SpatialDynamicEdgeUpdate(nn.Module):
    """
    Lightweight node-to-edge bidirectional coupling on the compact entity graph (B, N, N, d_edge).
    Updates geometric edge states from current Transformer entity hidden states so 3D geometry
    co-evolves with chemical/semantic context across depth (zero-initialized residual).
    """
    def __init__(self, d_model: int, d_edge: int = 64, dropout: float = 0.1):
        super().__init__()
        self.node_norm = _SpatialRMSNorm(d_model)
        self.src_proj = nn.Linear(d_model, d_edge, bias=False)
        self.dst_proj = nn.Linear(d_model, d_edge, bias=False)
        self.edge_norm = _SpatialRMSNorm(d_edge)
        self.mlp_in = nn.Linear(3 * d_edge, d_edge)
        self.drop = nn.Dropout(dropout)
        self.mlp_out = nn.Linear(d_edge, d_edge)
        nn.init.zeros_(self.mlp_out.weight)
        nn.init.zeros_(self.mlp_out.bias)

    def forward(self, edge: Tensor, h_ent: Tensor, entity_valid: Tensor) -> Tensor:
        hn = self.node_norm(h_ent)
        u = self.src_proj(hn)
        v = self.dst_proj(hn)
        pair_sum = u.unsqueeze(2) + v.unsqueeze(1)
        pair_mul = u.unsqueeze(2) * v.unsqueeze(1)
        en = self.edge_norm(edge)
        fused = torch.cat([pair_sum, pair_mul, en], dim=-1)
        delta = self.mlp_out(self.drop(F.silu(self.mlp_in(fused))))
        pair_valid = (entity_valid.unsqueeze(2) & entity_valid.unsqueeze(1)).unsqueeze(-1).to(edge.dtype)
        return (edge + delta) * pair_valid


class SpatialGeometryEncoder(nn.Module):
    """
    Universal Spatial Capability Encoder attached to GlobalTransformer.

    Given entity-level geometric tensors `spatial_pair_feats: (B, N, N, C_geo)` and
    per-leaf entity indices `leaf_entity_id: (B, S)` (-1 for non-spatial leaves):
      1. Encodes (B, N, N, C_geo) into rich edge embeddings (B, N, N, d_edge),
         optionally refined by fast N x N triangle updates.
      2. Projects into per-layer per-head continuous geometric attention bias (L, B, H, S, S)
         via fast entity-to-leaf gather.
      3. Pools spatial leaf representations to entity vectors (B, N, D), runs per-layer
         continuous-filter GeometricMessagePassingLayer, and scatters residual updates back
         to spatial leaves.
    """
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_heads: int,
        in_dim: int = SPATIAL_FEAT_DIM,
        d_edge: int = 64,
        d_geo: int = 128,
        dropout: float = 0.1,
        use_geo_mp: bool = True,
        use_dynamic_edge: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_edge = d_edge
        self.use_geo_mp = use_geo_mp
        self.use_dynamic_edge = use_dynamic_edge

        self.edge_in = nn.Sequential(
            nn.Linear(in_dim, d_edge),
            _SpatialRMSNorm(d_edge),
            nn.SiLU(),
            nn.Linear(d_edge, d_edge),
        )
        # Lightweight N x N triangle update before projecting per-layer biases
        self.tri_update = SpatialPairTriangleUpdate(d_edge=d_edge, tri_dim=min(32, d_edge))
        self.edge_norm = _SpatialRMSNorm(d_edge)

        # Zero-initialized per-layer per-head geometric attention bias projection
        self.edge_to_bias = nn.Linear(d_edge, n_layers * n_heads, bias=False)
        nn.init.zeros_(self.edge_to_bias.weight)

        # Optional sidecar geometric message passing (disabled in unified pure-Transformer mode)
        if use_geo_mp:
            self.geo_layers = nn.ModuleList([
                GeometricMessagePassingLayer(
                    d_model=d_model,
                    d_edge=d_edge,
                    d_geo=d_geo,
                    n_heads=min(4, n_heads),
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ])
        else:
            self.geo_layers = None

        # Optional layer-wise dynamic entity-edge co-evolution (updates compact N x N edges every 2 layers)
        if use_dynamic_edge and n_layers >= 3:
            self.dynamic_edge_updates = nn.ModuleDict({
                str(i): SpatialDynamicEdgeUpdate(d_model=d_model, d_edge=d_edge, dropout=dropout)
                for i in range(1, n_layers - 1, 2)
            })
            self.dynamic_bias_projs = nn.ModuleDict()
            for i in range(2, n_layers):
                proj = nn.Linear(d_edge, n_heads, bias=False)
                nn.init.zeros_(proj.weight)
                self.dynamic_bias_projs[str(i)] = proj
        else:
            self.dynamic_edge_updates = None
            self.dynamic_bias_projs = None

    def encode_edges(
        self,
        spatial_pair_feats: Tensor,
        entity_valid: Tensor,
        leaf_entity_id: Tensor,
        target_dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor]:
        """
        Encode entity pair features once per forward pass.
        Returns:
          - edge_state: (B, N, N, d_edge) in target_dtype
          - leaf_geo_biases: (L, B, H, S, S) in target_dtype (0 wherever either leaf has entity_id < 0)
        """
        B, N, _, _ = spatial_pair_feats.shape
        S = leaf_entity_id.shape[1]
        if N == 0:
            empty_e = torch.zeros(B, 0, 0, self.d_edge, device=spatial_pair_feats.device, dtype=target_dtype)
            empty_b = torch.zeros(self.n_layers, B, self.n_heads, S, S, device=spatial_pair_feats.device, dtype=target_dtype)
            return empty_e, empty_b

        pair_valid = entity_valid.unsqueeze(2) & entity_valid.unsqueeze(1)  # (B, N, N)
        e = self.edge_in(spatial_pair_feats.to(target_dtype))
        e = e * pair_valid.unsqueeze(-1).to(target_dtype)
        e = self.tri_update(e, entity_valid)
        e = self.edge_norm(e) * pair_valid.unsqueeze(-1).to(target_dtype)

        # Project to (B, N, N, L*H) -> gather to (B, S, S, L*H) -> (L, B, H, S, S)
        ent_bias = self.edge_to_bias(e)  # (B, N, N, L*H)
        has_ent = (leaf_entity_id >= 0) & (leaf_entity_id < N)  # (B, S)
        safe_id = leaf_entity_id.clamp(0, max(N - 1, 0)).long()  # (B, S)

        b_idx = torch.arange(B, device=e.device).view(B, 1, 1)
        idx_i = safe_id.unsqueeze(2).expand(B, S, S)
        idx_j = safe_id.unsqueeze(1).expand(B, S, S)
        leaf_bias = ent_bias[b_idx, idx_i, idx_j]  # (B, S, S, L*H)

        leaf_pair_valid = (has_ent.unsqueeze(2) & has_ent.unsqueeze(1)).unsqueeze(-1).to(target_dtype)
        leaf_bias = leaf_bias * leaf_pair_valid
        leaf_bias = leaf_bias.view(B, S, S, self.n_layers, self.n_heads).permute(3, 0, 4, 1, 2).contiguous()
        return e, leaf_bias

    def apply_geo_mp(
        self,
        layer_idx: int,
        x_tok: Tensor,
        edge_state: Tensor,
        entity_valid: Tensor,
        leaf_entity_id: Tensor,
    ) -> Tensor:
        """
        Pool token states x_tok: (B, S, D) -> entity states (B, N, D), run layer_idx
        GeometricMessagePassingLayer, and scatter residual delta back onto spatial leaves.
        Non-spatial leaves receive exact 0.0 delta.
        """
        B, N, _, _ = edge_state.shape
        if N == 0:
            return torch.zeros_like(x_tok)
        S, D = x_tok.shape[1], x_tok.shape[2]
        has_ent = (leaf_entity_id >= 0) & (leaf_entity_id < N)  # (B, S)
        if not has_ent.any():
            return torch.zeros_like(x_tok)

        safe_id = leaf_entity_id.clamp(0, N - 1).long()  # (B, S)
        mask_f = has_ent.to(x_tok.dtype).unsqueeze(-1)   # (B, S, 1)

        # Mean-pool leaves belonging to each spatial entity
        h_sum = torch.zeros(B, N, D, device=x_tok.device, dtype=x_tok.dtype)
        counts = torch.zeros(B, N, 1, device=x_tok.device, dtype=x_tok.dtype)
        h_sum.scatter_add_(1, safe_id.unsqueeze(-1).expand(B, S, D), x_tok * mask_f)
        counts.scatter_add_(1, safe_id.unsqueeze(-1), mask_f)
        h_ent = h_sum / counts.clamp_min(1.0)

        delta_ent = self.geo_layers[layer_idx](h_ent, edge_state, entity_valid)  # (B, N, D)

        # Scatter entity geometric residual back to corresponding spatial leaves
        delta_tok = delta_ent.gather(1, safe_id.unsqueeze(-1).expand(B, S, D)) * mask_f
        return delta_tok

    def update_edges(
        self,
        layer_idx: int,
        x_tok: Tensor,
        edge_state: Tensor,
        entity_valid: Tensor,
        leaf_entity_id: Tensor,
    ) -> Tensor:
        """Mean-pool current token states to entities and apply dynamic node-to-edge update."""
        if self.dynamic_edge_updates is None or str(layer_idx) not in self.dynamic_edge_updates:
            return edge_state
        B, N, _, _ = edge_state.shape
        if N == 0:
            return edge_state
        S, D = x_tok.shape[1], x_tok.shape[2]
        has_ent = (leaf_entity_id >= 0) & (leaf_entity_id < N)
        if not has_ent.any():
            return edge_state
        safe_id = leaf_entity_id.clamp(0, N - 1).long()
        mask_f = has_ent.to(x_tok.dtype).unsqueeze(-1)
        h_sum = torch.zeros(B, N, D, device=x_tok.device, dtype=x_tok.dtype)
        counts = torch.zeros(B, N, 1, device=x_tok.device, dtype=x_tok.dtype)
        h_sum.scatter_add_(1, safe_id.unsqueeze(-1).expand(B, S, D), x_tok * mask_f)
        counts.scatter_add_(1, safe_id.unsqueeze(-1), mask_f)
        h_ent = h_sum / counts.clamp_min(1.0)
        return self.dynamic_edge_updates[str(layer_idx)](edge_state, h_ent.to(edge_state.dtype), entity_valid)

    def project_dynamic_layer_bias(
        self,
        layer_idx: int,
        edge_state: Tensor,
        leaf_entity_id: Tensor,
        target_dtype: torch.dtype,
    ) -> Optional[Tensor]:
        """Project dynamically updated entity edge state to a per-layer (B, H, S, S) bias delta."""
        if self.dynamic_bias_projs is None or str(layer_idx) not in self.dynamic_bias_projs:
            return None
        B, N, _, _ = edge_state.shape
        S = leaf_entity_id.shape[1]
        if N == 0:
            return None
        has_ent = (leaf_entity_id >= 0) & (leaf_entity_id < N)
        if not has_ent.any():
            return None
        ent_bias = self.dynamic_bias_projs[str(layer_idx)](edge_state.to(target_dtype))  # (B, N, N, H)
        safe_id = leaf_entity_id.clamp(0, N - 1).long()
        b_idx = torch.arange(B, device=edge_state.device).view(B, 1, 1)
        idx_i = safe_id.unsqueeze(2).expand(B, S, S)
        idx_j = safe_id.unsqueeze(1).expand(B, S, S)
        leaf_bias = ent_bias[b_idx, idx_i, idx_j]  # (B, S, S, H)
        leaf_pair_valid = (has_ent.unsqueeze(2) & has_ent.unsqueeze(1)).unsqueeze(-1).to(target_dtype)
        return (leaf_bias * leaf_pair_valid).permute(0, 3, 1, 2).contiguous()


# ═══════════════════════════════════════════════════════════════════════════════
# Zero-Histogram Multi-Image Periodic Potential + Dynamic Directional Attention
# (Inspired by Crystalformer [ICLR 2024] & CrystalFramer [ICLR 2025])
# ═══════════════════════════════════════════════════════════════════════════════

def compute_spatial_knn_vectors(
    coords: np.ndarray,
    lattice: Optional[np.ndarray] = None,
    frac_coords: bool = False,
    k_neighbors: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact top-K nearest 3D displacement vectors per spatial entity, natively
    handling both periodic crystals (distinct periodic images preserved with ZERO
    image collision) and non-periodic 2D/3D Euclidean JSON documents (n = {0}).

    Returns:
      - nbr_idx:  (N, K) int16   target entity index j in [0, N-1]
      - nbr_vec:  (N, K, 3) float16 displacement vector (p_j + n*L - p_i)
      - nbr_mask: (N, K) bool    True for valid neighbor slots
    """
    coords_arr = np.asarray(coords, dtype=np.float64)
    N = coords_arr.shape[0]
    K = int(k_neighbors)
    nbr_idx = np.zeros((N, K), dtype=np.int16)
    nbr_vec = np.zeros((N, K, 3), dtype=np.float32)
    nbr_mask = np.zeros((N, K), dtype=bool)
    if N == 0 or K <= 0:
        return (
            torch.from_numpy(nbr_idx),
            torch.from_numpy(nbr_vec.astype(np.float16)),
            torch.from_numpy(nbr_mask),
        )

    D = coords_arr.shape[1]
    if lattice is not None:
        L = np.asarray(lattice, dtype=np.float64)
        assert L.shape == (3, 3), f"lattice must be (3, 3), got {L.shape}"
        vol = abs(float(np.linalg.det(L)))
        if vol < 1e-8:
            lattice = None
        else:
            if frac_coords:
                cart = (coords_arr % 1.0) @ L
            else:
                f = np.linalg.solve(L.T, coords_arr.T).T % 1.0
                cart = f @ L
            # Choose periodic search radius guaranteed to enclose >= K neighbors
            # Estimate sphere radius covering at least max(4*K, K+32) atoms
            target_atoms = max(4 * K, K + 32)
            r_est = max(((3.0 * target_atoms * vol / max(N, 1)) / (4.0 * math.pi)) ** (1.0 / 3.0), 4.0)
            cross_bc = np.linalg.norm(np.cross(L[1], L[2]))
            cross_ca = np.linalg.norm(np.cross(L[2], L[0]))
            cross_ab = np.linalg.norm(np.cross(L[0], L[1]))
            h0 = max(vol / max(cross_bc, 1e-8), 1e-3)
            h1 = max(vol / max(cross_ca, 1e-8), 1e-3)
            h2 = max(vol / max(cross_ab, 1e-8), 1e-3)
            n0 = min(max(int(math.ceil(r_est / h0)), 1), 6)
            n1 = min(max(int(math.ceil(r_est / h1)), 1), 6)
            n2 = min(max(int(math.ceil(r_est / h2)), 1), 6)

            g0, g1, g2 = np.meshgrid(
                np.arange(-n0, n0 + 1),
                np.arange(-n1, n1 + 1),
                np.arange(-n2, n2 + 1),
                indexing="ij",
            )
            shifts_cart = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=-1) @ L  # (M, 3)
            M = shifts_cart.shape[0]
            # (N, N, M, 3) -> flatten (N, N*M, 3)
            base_diff = cart[None, :, :] - cart[:, None, :]  # (N, N, 3)
            all_vecs = (base_diff[:, :, None, :] + shifts_cart[None, None, :, :]).reshape(N, N * M, 3)
            all_dists = np.linalg.norm(all_vecs, axis=-1)  # (N, N*M)
            all_j = np.repeat(np.arange(N, dtype=np.int16), M)  # (N*M,)

            for i in range(N):
                d_i = all_dists[i]
                valid_i = d_i > 1e-5
                v_idx = np.nonzero(valid_i)[0]
                if v_idx.size == 0:
                    continue
                d_v = d_i[v_idx]
                k_take = min(K, v_idx.size)
                if v_idx.size > k_take:
                    part = np.argpartition(d_v, k_take - 1)[:k_take]
                    part = part[np.argsort(d_v[part])]
                    sel = v_idx[part]
                else:
                    sel = v_idx[np.argsort(d_v)]
                nbr_idx[i, :k_take] = all_j[sel]
                nbr_vec[i, :k_take] = all_vecs[i, sel]
                nbr_mask[i, :k_take] = True

    if lattice is None:
        if D == 2:
            cart = np.concatenate([coords_arr, np.zeros((N, 1), dtype=np.float64)], axis=-1)
        elif D >= 3:
            cart = coords_arr[:, :3]
        else:
            cart = np.pad(coords_arr, ((0, 0), (0, 3 - D)))
        diffs = cart[None, :, :] - cart[:, None, :]  # (N, N, 3)
        dists = np.linalg.norm(diffs, axis=-1)       # (N, N)
        for i in range(N):
            d_i = dists[i]
            valid_i = (np.arange(N) != i) & (d_i > 1e-6)
            v_idx = np.nonzero(valid_i)[0]
            if v_idx.size == 0:
                continue
            d_v = d_i[v_idx]
            k_take = min(K, v_idx.size)
            order = np.argsort(d_v)[:k_take]
            sel = v_idx[order]
            nbr_idx[i, :k_take] = sel.astype(np.int16)
            nbr_vec[i, :k_take] = diffs[i, sel]
            nbr_mask[i, :k_take] = True

    return (
        torch.from_numpy(nbr_idx),
        torch.from_numpy(nbr_vec.astype(np.float16)),
        torch.from_numpy(nbr_mask),
    )


def extract_spatial_knn_from_leaves(
    leaves: List[LeafNode],
    k_neighbors: int = 24,
    max_entities: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Universal zero-histogram spatial extractor for non-periodic 2D/3D JSON documents.
    Extracts exact raw 3D neighbor displacement vectors (N, K, 3) directly from JSON
    coordinate leaves (`x,y,z`, `x,y`, or `coords`/`pos`/`position`).
    """
    T = len(leaves)
    K = int(k_neighbors)
    leaf_ent = torch.full((T,), -1, dtype=torch.int16)
    empty = (
        torch.zeros((0, K), dtype=torch.int16),
        torch.zeros((0, K, 3), dtype=torch.float16),
        torch.zeros((0, K), dtype=torch.bool),
        leaf_ent,
    )
    if T == 0:
        return empty

    array_entities: Dict[Tuple[str, ...], Dict[int, List[int]]] = {}
    for idx, lf in enumerate(leaves):
        arr_d = -1
        for d, pt in enumerate(lf.path_types):
            if pt == 1:
                arr_d = d
                break
        if arr_d < 0:
            continue
        arr_prefix = tuple(lf.path[:arr_d + 1])
        gid = int(lf.path_ids[arr_d])
        array_entities.setdefault(arr_prefix, {}).setdefault(gid, []).append(idx)

    for arr_prefix, gid_map in array_entities.items():
        if len(gid_map) < 2:
            continue
        coords_list = []
        ordered_gids = []
        for gid, idxs in gid_map.items():
            by_key: Dict[str, List[float]] = {}
            for li in idxs:
                lf = leaves[li]
                if lf.value_type != "number":
                    continue
                by_key.setdefault(lf.path[-1].lower(), []).append(float(lf.value))
            vec = None
            if "x" in by_key and "y" in by_key and "z" in by_key:
                vec = [by_key["x"][0], by_key["y"][0], by_key["z"][0]]
            elif "x" in by_key and "y" in by_key:
                vec = [by_key["x"][0], by_key["y"][0]]
            else:
                for ck in ("coords", "coord", "pos", "position", "xyz"):
                    if ck in by_key and len(by_key[ck]) in (2, 3):
                        vec = by_key[ck]
                        break
            if vec is not None:
                coords_list.append(vec)
                ordered_gids.append(gid)
        if len(coords_list) == len(gid_map) and len(coords_list) >= 2:
            if len(coords_list) > max_entities:
                coords_list = coords_list[:max_entities]
                ordered_gids = ordered_gids[:max_entities]
            for e_idx, gid in enumerate(ordered_gids):
                for li in gid_map[gid]:
                    leaf_ent[li] = e_idx
            ni, nv, nm = compute_spatial_knn_vectors(
                np.asarray(coords_list, dtype=np.float64),
                lattice=None,
                k_neighbors=K,
            )
            return ni, nv, nm, leaf_ent
    return empty


class PeriodicFrameSpatialAttention(nn.Module):
    """
    Zero-histogram, E(3)/PBC/supercell-invariant multi-image spatial attention layer
    combining Crystalformer's adaptive per-head Gaussian potential summation with
    CrystalFramer's attention-weighted dynamic directional moments & soft coordination.

    Operates natively on raw 3D neighbor displacement vectors (B, N, K, 3):
      - Periodic crystals: each periodic image (j, n) is a distinct neighbor slot k -> ZERO collision
      - Non-periodic 2D/3D JSON: identical code path with n = {0}
      - Non-spatial JSON: zero-overhead bypass (exact 0.0 delta)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = float(dropout)

        self.norm = _SpatialRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = _SpatialRMSNorm(self.head_dim)
        self.k_norm = _SpatialRMSNorm(self.head_dim)

        # Adaptive per-entity, per-head Gaussian length-scale sigma_{i,h} (scaled to local d_min)
        self.sigma_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.sigma_proj.weight)
        # Initialize heads across a spectrum from tight 1st-shell (~0.8*d_min) to broad 3rd-shell (~3.0*d_min)
        with torch.no_grad():
            self.sigma_proj.bias.copy_(torch.linspace(-1.2, 1.8, n_heads))

        # Compact radial RBF centers: 8 unit-agnostic relative (r / d_min) + 8 physical log(1 + r)
        self.register_buffer("rel_centers", torch.linspace(0.85, 3.3, 8))
        self.register_buffer("log_centers", torch.linspace(0.2, 2.3, 8))
        self.rel_inv_2s2 = 1.0 / (2.0 * (0.35 ** 2))
        self.log_inv_2s2 = 1.0 / (2.0 * (0.30 ** 2))

        # Radial logit bias (16 -> 32 -> H)
        self.rad_bias = nn.Sequential(
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, n_heads, bias=False),
        )
        nn.init.zeros_(self.rad_bias[-1].weight)

        # Value geometry injection: [16 radial + 4 attention-weighted Legendre P1..P4 + 2 soft-CN] = 22 -> hd
        self.val_geo = nn.Sequential(
            nn.Linear(22, 48),
            nn.SiLU(),
            nn.Linear(48, self.head_dim),
        )
        nn.init.normal_(self.val_geo[-1].weight, std=0.01)
        nn.init.zeros_(self.val_geo[-1].bias)

        # Output gating & projection (zero-init residual for smooth integration into Transformer)
        self.attn_gate = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.attn_gate.weight)
        nn.init.constant_(self.attn_gate.bias, 0.5)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.01)

    def forward_entities(
        self,
        h_ent: Tensor,
        nbr_idx: Tensor,
        nbr_vec: Tensor,
        nbr_mask: Tensor,
    ) -> Tensor:
        """
        Args:
          h_ent:    (B, N, D) pooled entity representations
          nbr_idx:  (B, N, K) int16/long target entity indices
          nbr_vec:  (B, N, K, 3) displacement vectors
          nbr_mask: (B, N, K) bool valid mask
        Returns:
          delta_ent: (B, N, D) residual update in h_ent.dtype
        """
        B, N, D = h_ent.shape
        K = nbr_idx.size(-1)
        if N == 0 or K == 0 or not nbr_mask.any():
            return torch.zeros_like(h_ent)

        H, hd = self.n_heads, self.head_dim
        orig_dtype = h_ent.dtype

        h = self.norm(h_ent)
        qkv = self.qkv(h).view(B, N, 3, H, hd)
        q = self.q_norm(qkv[:, :, 0])  # (B, N, H, hd)
        k = self.k_norm(qkv[:, :, 1])  # (B, N, H, hd)
        v = qkv[:, :, 2]               # (B, N, H, hd)

        # Geometry computations strictly in fp32 for exact O(3)/PBC precision
        vec = nbr_vec.float()                                  # (B, N, K, 3)
        r = torch.linalg.norm(vec, dim=-1).clamp(min=1e-6)     # (B, N, K)
        # Local scale d_min per entity (strictly E(3)-invariant & unit-agnostic)
        r_for_min = r.masked_fill(~nbr_mask, 1e6)
        d_min = r_for_min.min(dim=-1, keepdim=True).values.clamp(min=1e-4, max=1e5)  # (B, N, 1)
        has_any_nbr = nbr_mask.any(dim=-1)  # (B, N)

        # Adaptive per-entity, per-head Gaussian potential scale sigma_{i,h}
        sigma_mult = 0.35 + F.softplus(self.sigma_proj(h).float())  # (B, N, H)
        sigma = d_min * sigma_mult                                   # (B, N, H)
        r_sq = (r * r).unsqueeze(2)                                  # (B, N, 1, K)
        gauss_bias = -r_sq / (2.0 * (sigma.unsqueeze(-1) ** 2) + 1e-6)  # (B, N, H, K)

        # Radial basis features: 8 relative (r / d_min) + 8 physical log(1 + r)
        r_rel = (r / d_min).clamp(max=8.0)                           # (B, N, K)
        r_log = torch.log1p(r)                                       # (B, N, K)
        rbf_rel = torch.exp(-((r_rel.unsqueeze(-1) - self.rel_centers) ** 2) * self.rel_inv_2s2)
        rbf_log = torch.exp(-((r_log.unsqueeze(-1) - self.log_centers) ** 2) * self.log_inv_2s2)
        rad_feat = torch.cat([rbf_rel, rbf_log], dim=-1)             # (B, N, K, 16)
        rad_feat = rad_feat * nbr_mask.unsqueeze(-1).float()
        rb = self.rad_bias(rad_feat.to(orig_dtype)).float().permute(0, 1, 3, 2)  # (B, N, H, K)

        # Gather neighbor K and V across all K periodic images (ZERO multi-image collision!)
        safe_idx = nbr_idx.clamp(0, N - 1).long()                    # (B, N, K)
        flat_idx = safe_idx.view(B, N * K)                           # (B, N*K)
        b_idx = torch.arange(B, device=h.device).unsqueeze(1)
        k_nbr = k[b_idx, flat_idx].view(B, N, K, H, hd).permute(0, 1, 3, 2, 4)  # (B, N, H, K, hd)
        v_nbr = v[b_idx, flat_idx].view(B, N, K, H, hd).permute(0, 1, 3, 2, 4)  # (B, N, H, K, hd)

        # Crystalformer multi-image attention logits: (B, N, H, K)
        dot = torch.einsum("bnhd,bnhkd->bnhk", q.float(), k_nbr.float()) * (hd ** -0.5)
        logits = dot + gauss_bias + rb
        logits = logits.masked_fill(~nbr_mask.unsqueeze(2), -1e9)
        alpha = F.softmax(logits, dim=-1)                            # (B, N, H, K)
        alpha = alpha * has_any_nbr.view(B, N, 1, 1).float()

        # CrystalFramer Attention-Weighted Dynamic Directional Moments (exact O(3), zero eigh/NaN!)
        u = (vec / r.unsqueeze(-1)) * nbr_mask.unsqueeze(-1).float()  # (B, N, K, 3)
        C = torch.einsum("bnkd,bnld->bnkl", u, u).clamp(-1.0, 1.0)    # (B, N, K, K)
        off_diag = (~torch.eye(K, dtype=torch.bool, device=h.device)).view(1, 1, K, K)
        valid_pair = nbr_mask.unsqueeze(-1) & nbr_mask.unsqueeze(-2) & off_diag
        vp_f = valid_pair.float()

        C2 = C * C
        P1 = C * vp_f
        P2 = (0.5 * (3.0 * C2 - 1.0)) * vp_f
        P3 = (0.5 * (5.0 * C2 * C - 3.0 * C)) * vp_f
        P4 = (0.125 * (35.0 * C2 * C2 - 30.0 * C2 + 3.0)) * vp_f
        P_stack = torch.stack([P1, P2, P3, P4], dim=-1)               # (B, N, K, K, 4)

        # Contract with live per-head attention weights alpha_{i,h,k'} -> (B, N, H, K, 4)
        ang_mom = torch.einsum("bnhl,bnklp->bnhkp", alpha, P_stack)

        # Exact differentiable soft coordination number via participation ratio 1 / sum(alpha^2)
        inv_pr = (alpha * alpha).sum(dim=-1, keepdim=True).clamp(min=1e-4)  # (B, N, H, 1)
        cn_eff = (1.0 / inv_pr).clamp(max=float(K))                         # (B, N, H, 1)
        cn_norm = (cn_eff / float(K)).unsqueeze(-2).expand(B, N, H, K, 1)
        cn_log = (torch.log(cn_eff) / math.log(max(K, 2))).unsqueeze(-2).expand(B, N, H, K, 1)

        rad_exp = rad_feat.unsqueeze(2).expand(B, N, H, K, 16)
        geo_in = torch.cat([rad_exp, ang_mom, cn_norm, cn_log], dim=-1)     # (B, N, H, K, 22)
        v_geo = self.val_geo(geo_in.to(orig_dtype)).float()                 # (B, N, H, K, hd)

        # Multi-image Crystalformer value aggregation
        y = torch.einsum("bnhk,bnhkd->bnhd", alpha, v_nbr.float() + v_geo)  # (B, N, H, hd)
        y = y.to(orig_dtype).reshape(B, N, D)
        y = y * torch.sigmoid(self.attn_gate(h))
        y = y * has_any_nbr.unsqueeze(-1).to(orig_dtype)
        return self.out_proj(y)

    def forward_tokens(
        self,
        x_tok: Tensor,
        nbr_idx: Tensor,
        nbr_vec: Tensor,
        nbr_mask: Tensor,
        leaf_entity_id: Tensor,
    ) -> Tensor:
        """Pool spatial leaf tokens -> entities, run PeriodicFrameSpatialAttention, scatter back."""
        B, S, D = x_tok.shape
        N = nbr_idx.size(1)
        if N == 0:
            return torch.zeros_like(x_tok)
        has_ent = (leaf_entity_id >= 0) & (leaf_entity_id < N)
        if not has_ent.any():
            return torch.zeros_like(x_tok)
        safe_id = leaf_entity_id.clamp(0, N - 1).long()
        mask_f = has_ent.to(x_tok.dtype).unsqueeze(-1)
        h_sum = torch.zeros(B, N, D, device=x_tok.device, dtype=x_tok.dtype)
        counts = torch.zeros(B, N, 1, device=x_tok.device, dtype=x_tok.dtype)
        h_sum.scatter_add_(1, safe_id.unsqueeze(-1).expand(B, S, D), x_tok * mask_f)
        counts.scatter_add_(1, safe_id.unsqueeze(-1), mask_f)
        h_ent = h_sum / counts.clamp_min(1.0)
        delta_ent = self.forward_entities(h_ent, nbr_idx, nbr_vec, nbr_mask)
        return delta_ent.gather(1, safe_id.unsqueeze(-1).expand(B, S, D)) * mask_f


def _enumerate_lattice_shifts(lattice: np.ndarray, r_cut: float, max_n: int = 6) -> np.ndarray:
    """Enumerate all Cartesian lattice translation vectors t = n @ L covering sphere radius r_cut."""
    L = np.asarray(lattice, dtype=np.float64)
    vol = abs(float(np.linalg.det(L)))
    if vol < 1e-8:
        return np.zeros((1, 3), dtype=np.float64)
    # Exact perpendicular spacing along each lattice axis handles skewed triclinic cells cleanly
    cross_norms = np.array([
        np.linalg.norm(np.cross(L[1], L[2])),
        np.linalg.norm(np.cross(L[2], L[0])),
        np.linalg.norm(np.cross(L[0], L[1])),
    ], dtype=np.float64)
    heights = vol / np.maximum(cross_norms, 1e-8)
    n_rep = np.minimum(np.ceil(r_cut / np.maximum(heights, 1e-4)).astype(int) + 1, max_n)
    grid = np.stack(
        np.meshgrid(
            np.arange(-n_rep[0], n_rep[0] + 1),
            np.arange(-n_rep[1], n_rep[1] + 1),
            np.arange(-n_rep[2], n_rep[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    return grid @ L


def _enumerate_halfspace_recip(
    lattice: np.ndarray,
    g_max: float,
    max_vecs: int = 256,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Enumerate nonzero reciprocal lattice vectors g = h b1 + k b2 + l b3 in one
    strictly canonical half-space (since cos(g·dx) = cos(-g·dx)), bounded by ||g|| <= g_max.
    Returns (g_vecs: (M, 3), g_norms: (M,), volume: float).
    """
    L = np.asarray(lattice, dtype=np.float64)
    vol = abs(float(np.linalg.det(L)))
    if vol < 1e-8:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), max(vol, 1e-8)
    # Rows of G are reciprocal basis vectors b1, b2, b3 satisfying L @ G.T = 2*pi*I
    G = 2.0 * math.pi * np.linalg.inv(L).T
    # Exact perpendicular spacing along each direct vector gives tight integer bounds:
    # For g = h b1 + k b2 + l b3, |h| = |g · a1| / (2*pi) <= ||g|| * ||a1|| / (2*pi)
    a_norms = np.linalg.norm(L, axis=1)
    n_max = np.minimum(np.ceil(g_max * a_norms / (2.0 * math.pi)).astype(int) + 1, 8)
    h_r = np.arange(-n_max[0], n_max[0] + 1)
    k_r = np.arange(-n_max[1], n_max[1] + 1)
    l_r = np.arange(-n_max[2], n_max[2] + 1)
    hkl = np.stack(np.meshgrid(h_r, k_r, l_r, indexing="ij"), axis=-1).reshape(-1, 3)
    # Canonical half-space: first nonzero index > 0
    pos = (
        (hkl[:, 0] > 0)
        | ((hkl[:, 0] == 0) & (hkl[:, 1] > 0))
        | ((hkl[:, 0] == 0) & (hkl[:, 1] == 0) & (hkl[:, 2] > 0))
    )
    hkl = hkl[pos]
    g_vecs = hkl @ G  # (M_raw, 3)
    g_norms = np.linalg.norm(g_vecs, axis=1)
    keep = (g_norms > 1e-8) & (g_norms <= g_max)
    g_vecs = g_vecs[keep]
    g_norms = g_norms[keep]
    if g_norms.size > max_vecs:
        # Keep shortest reciprocal shells cleanly (preserving degenerate shells)
        order = np.argsort(g_norms)
        cutoff = g_norms[order[max_vecs - 1]] + 1e-6
        sel = g_norms <= cutoff
        g_vecs = g_vecs[sel]
        g_norms = g_norms[sel]
    return g_vecs, g_norms, vol


def compute_dual_space_pair_feats(
    coords: np.ndarray,
    lattice: Optional[np.ndarray] = None,
    frac_coords: bool = False,
) -> Tensor:
    """
    Zero-histogram, E(3)/translation/PBC-invariant Dual-Space Pair Feature Tensor (N, N, 24) fp16:
      - Channels 0..7   (Real-Space Potentials, 8 dims):
          is_conn, 1/(1+d_min), d_min/r_scale, log1p(d_min), plus 4 multi-image smooth Gaussian
          potential sums log1p(sum_n exp(-d^2 / (2 sigma_b^2))) (NO fixed histogram bins!).
      - Channel  8      (Exact 1/r Periodic Ewald Madelung Green's Function, 1 dim):
          asinh(G_Ewald(x_i - x_j)) computed purely from coordinates & lattice — ZERO oxidation-state
          guesses, 100% coverage on all crystals!
      - Channels 9..15  (7 Exact Screened-Yukawa Periodic Potentials, 7 dims):
          asinh(G_Yukawa(x_i - x_j; kappa_b)) for Thomas-Fermi screening lengths
          lambda_b in [1.2, 1.8, 2.8, 4.5, 7.0, 11.0, 18.0] A via overflow-proof erfcx Ewald split.
      - Channels 16..23 (8 Reciprocal-Space Bloch / Bragg Shell Structure Factors, 8 dims):
          asinh((8*pi/V) sum_{g in G+} exp(-(||g|| - mu_b)^2 / (2 s^2)) / (1 + ||g||^2) cos(g·dx)).

    For non-periodic 2D/3D JSON (lattice=None), channels 0..7 adaptively rescale to cloud diameter
    and channels 8..23 are cleanly 0.0.
    """
    from scipy.special import erfc, erfcx

    coords_arr = np.asarray(coords, dtype=np.float64)
    N = coords_arr.shape[0]
    feats = np.zeros((N, N, DUAL_PAIR_DIM), dtype=np.float32)
    if N == 0:
        return torch.from_numpy(feats.astype(np.float16))

    if lattice is not None:
        L = np.asarray(lattice, dtype=np.float64)
        vol = abs(float(np.linalg.det(L)))
        if frac_coords:
            frac = coords_arr % 1.0
            cart = frac @ L
        else:
            cart = coords_arr
            frac = (cart @ np.linalg.inv(L)) % 1.0
            cart = frac @ L

        # Optimal Ewald splitting parameter eta (total Green's function is eta-independent)
        eta = float(np.clip(math.sqrt(math.pi) * ((max(N, 1) / max(vol * vol, 1e-6)) ** (1.0 / 6.0)), 0.25, 0.65))
        r_real_max = max(8.0, min(11.0, 4.0 / eta))
        shifts = _enumerate_lattice_shifts(L, r_real_max)  # (M_s, 3)

        # Pairwise Cartesian differences across all real-space periodic images: (N, N, M_s, 3)
        base_diff = cart[None, :, :] - cart[:, None, :]    # (N, N, 3)
        all_diffs = base_diff[:, :, None, :] + shifts[None, None, :, :]
        all_dists = np.linalg.norm(all_diffs, axis=-1)     # (N, N, M_s)
        valid_r = all_dists > 1e-6

        # ── Channels 0..7: Real-Space Multi-Image Physical Potentials ──
        masked_d = np.where(valid_r, all_dists, 1e9)
        d_min = masked_d.min(axis=-1)                      # (N, N)
        feats[:, :, 0] = (d_min < 6.5).astype(np.float32)
        feats[:, :, 1] = (1.0 / (1.0 + d_min)).astype(np.float32)
        feats[:, :, 2] = np.minimum(d_min / 6.5, 2.0).astype(np.float32)
        feats[:, :, 3] = np.log1p(np.minimum(d_min, 50.0)).astype(np.float32)

        sigmas = np.array([1.2, 2.0, 3.2, 5.0], dtype=np.float64)
        d_sq = all_dists * all_dists
        for b_i, sig in enumerate(sigmas):
            g_sum = np.where(valid_r & (all_dists < 3.5 * sig), np.exp(-d_sq / (2.0 * sig * sig)), 0.0).sum(axis=-1)
            feats[:, :, 4 + b_i] = np.log1p(g_sum).astype(np.float32)

        # ── Reciprocal half-space vectors for Ewald + Yukawa + Bloch shells ──
        g_ew_cut = max(5.2, min(7.2, 4.0 * 2.0 * eta))
        g_vecs, g_norms, vol_c = _enumerate_halfspace_recip(L, g_ew_cut, max_vecs=256)
        if g_norms.size > 0:
            # Phase cos(g · (x_j - x_i)): (N, N, M_g)
            # Vectorized via cos(g·x_j - g·x_i) = cos(g·x_i)cos(g·x_j) + sin(g·x_i)sin(g·x_j) -> O(N*M_g) trig!
            phi = cart @ g_vecs.T                          # (N, M_g)
            c_phi = np.cos(phi)                            # (N, M_g)
            s_phi = np.sin(phi)                            # (N, M_g)
            g_sq = g_norms * g_norms                       # (M_g,)
            inv_4eta2 = 1.0 / (4.0 * eta * eta)
            pref = 8.0 * math.pi / vol_c

            def _recip_contract(weights: np.ndarray) -> np.ndarray:
                # sum_m w_m * (cos_i cos_j + sin_i sin_j) = (c * w) @ c.T + (s * w) @ s.T
                cw = c_phi * weights[None, :]
                sw = s_phi * weights[None, :]
                return cw @ c_phi.T + sw @ s_phi.T
        else:
            g_sq = np.zeros((0,), dtype=np.float64)
            inv_4eta2 = 1.0 / (4.0 * eta * eta)
            pref = 8.0 * math.pi / max(vol, 1e-8)

            def _recip_contract(weights: np.ndarray) -> np.ndarray:
                return np.zeros((N, N), dtype=np.float64)

        eye_n = np.eye(N, dtype=np.float64)
        inv_d = np.where(valid_r, 1.0 / np.where(valid_r, all_dists, 1.0), 0.0)
        eta_d = eta * all_dists
        eta2_d2 = eta_d * eta_d

        # ── Channel 8: Exact 1/r Periodic Ewald Madelung Green's Function ──
        ew_real = np.where(valid_r & (eta_d < 4.5), erfc(eta_d) * inv_d, 0.0).sum(axis=-1)
        if g_norms.size > 0:
            w_ew = pref * np.exp(-g_sq * inv_4eta2) / g_sq
            ew_recip = _recip_contract(w_ew)
        else:
            ew_recip = 0.0
        g_ewald = ew_real + ew_recip - (math.pi / (eta * eta * max(vol, 1e-8))) - eye_n * (2.0 * eta / math.sqrt(math.pi))
        feats[:, :, 8] = np.arcsinh(np.clip(g_ewald, -1e4, 1e4)).astype(np.float32)

        # ── Channels 9..15: 7 Exact Screened-Yukawa Periodic Potentials (overflow-proof erfcx) ──
        lambdas = np.array([1.2, 1.8, 2.8, 4.5, 7.0, 11.0, 18.0], dtype=np.float64)
        for k_i, lam in enumerate(lambdas):
            kappa = 1.0 / lam
            k_over_2eta = kappa / (2.0 * eta)
            k2_over_4eta2 = k_over_2eta * k_over_2eta
            # Exact real-space term using erfcx: exp(-eta^2 d^2 - k^2/(4 eta^2)) * [erfcx(eta d + k/2eta) + erfcx(eta d - k/2eta)] / (2d)
            # Only evaluate where eta_d < 4.5 + k_over_2eta (outside is < 1e-9)
            active = valid_r & (eta_d < (4.5 + k_over_2eta))
            arg_p = np.where(active, eta_d + k_over_2eta, 10.0)
            arg_m = np.where(active, eta_d - k_over_2eta, 10.0)
            env = np.where(active, np.exp(-np.minimum(eta2_d2 + k2_over_4eta2, 700.0)), 0.0)
            # For arg_m < 0, erfcx(z) = 2*exp(z^2) - erfcx(-z); safely compute via exp(-kappa*d)*erfc(arg_m) when arg_m < 0!
            term_p = env * erfcx(arg_p)
            term_m = np.where(
                arg_m >= 0.0,
                env * erfcx(np.maximum(arg_m, 0.0)),
                np.exp(-np.minimum(kappa * all_dists, 700.0)) * erfc(arg_m),
            )
            yk_real = np.where(active, 0.5 * (term_p + term_m) * inv_d, 0.0).sum(axis=-1)
            if g_norms.size > 0:
                denom = g_sq + kappa * kappa
                w_yk = pref * np.exp(-denom * inv_4eta2) / denom
                yk_recip = _recip_contract(w_yk)
            else:
                yk_recip = 0.0
            yk_g0 = (4.0 * math.pi / max(vol, 1e-8)) * math.exp(-k2_over_4eta2) / (kappa * kappa)
            yk_self = (2.0 * eta / math.sqrt(math.pi)) * math.exp(-k2_over_4eta2) - kappa * float(erfc(k_over_2eta))
            g_yk = yk_real + yk_recip + yk_g0 - eye_n * yk_self
            feats[:, :, 9 + k_i] = np.arcsinh(np.clip(g_yk, -1e4, 1e4)).astype(np.float32)

        # ── Channels 16..23: 8 Reciprocal-Space Bloch / Bragg Shell Structure Factors ──
        if g_norms.size > 0:
            mu_g = np.linspace(0.6, 4.8, 8)
            inv_2sg2 = 1.0 / (2.0 * (0.55 ** 2))
            base_g = pref / (1.0 + g_sq)
            for b_i, mu in enumerate(mu_g):
                w_bl = base_g * np.exp(-((g_norms - mu) ** 2) * inv_2sg2)
                psi = _recip_contract(w_bl)
                feats[:, :, 16 + b_i] = np.arcsinh(np.clip(psi, -1e4, 1e4)).astype(np.float32)
    else:
        # Non-periodic 2D/3D Euclidean JSON (adaptive scale, zero reciprocal dims)
        D = coords_arr.shape[1]
        if D >= 3:
            cart = coords_arr[:, :3]
        else:
            cart = np.pad(coords_arr, ((0, 0), (0, 3 - D)))
        diffs = cart[None, :, :] - cart[:, None, :]
        dists = np.linalg.norm(diffs, axis=-1)
        off_d = dists[dists > 1e-6]
        r_scale = max(float(np.percentile(off_d, 95)), 1e-3) if off_d.size > 0 else 1.0
        d_norm = dists / r_scale
        valid = dists > 1e-6
        feats[:, :, 0] = valid.astype(np.float32)
        feats[:, :, 1] = np.where(valid, 1.0 / (1.0 + 3.0 * d_norm), 0.0).astype(np.float32)
        feats[:, :, 2] = np.minimum(d_norm, 2.0).astype(np.float32)
        feats[:, :, 3] = np.log1p(d_norm).astype(np.float32)
        for b_i, sig in enumerate([0.15, 0.30, 0.55, 1.0]):
            g_val = np.where(valid, np.exp(-(d_norm * d_norm) / (2.0 * sig * sig)), 0.0)
            feats[:, :, 4 + b_i] = np.log1p(g_val).astype(np.float32)

    return torch.from_numpy(feats.astype(np.float16))


def extract_spatial_dual_from_leaves(
    leaves: List[LeafNode],
    k_neighbors: int = 24,
    max_entities: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Universal dual-space extractor for non-periodic 2D/3D JSON documents.
    Returns (dual_pair_feats, nbr_idx, nbr_vec, nbr_mask, leaf_ent).
    """
    ni, nv, nm, leaf_ent = extract_spatial_knn_from_leaves(
        leaves, k_neighbors=k_neighbors, max_entities=max_entities
    )
    N = ni.size(0)
    if N == 0:
        return torch.zeros((0, 0, DUAL_PAIR_DIM), dtype=torch.float16), ni, nv, nm, leaf_ent
    # Reconstruct relative Euclidean coords from leaves for exact non-periodic pair potentials
    coords = []
    seen = set()
    by_ent: Dict[int, Dict[str, float]] = {}
    for li, lf in enumerate(leaves):
        e = int(leaf_ent[li].item())
        if e < 0 or lf.value_type != "number":
            continue
        by_ent.setdefault(e, {})[lf.path[-1].lower()] = float(lf.value)
    for e in range(N):
        d = by_ent.get(e, {})
        if "x" in d and "y" in d and "z" in d:
            coords.append([d["x"], d["y"], d["z"]])
        elif "x" in d and "y" in d:
            coords.append([d["x"], d["y"], 0.0])
        else:
            coords.append([0.0, 0.0, 0.0])
    dual_feats = compute_dual_space_pair_feats(np.asarray(coords, dtype=np.float64), lattice=None)
    return dual_feats, ni, nv, nm, leaf_ent


# ═══════════════════════════════════════════════════════════════════════════════
# Universal O(NK) SO(3)-Equivariant Scalar-Vector Geometric Mixer ("geo_mixer")
# ═══════════════════════════════════════════════════════════════════════════════
# 100% domain-agnostic, zero reciprocal space, zero `if periodic:` branches,
# zero O(NK^2) pair-angle tensors, 100% native FlashAttention compatible.
#
# Takes universal (nbr_idx, nbr_vec, nbr_mask) for any 2D/3D point cloud,
# molecule, rigid body, or periodic crystal:
#   1. GeoRadialBasisEncoder computes ONCE before layer 0:
#        - Absolute log-distance RBFs (preserves uniform strain/volume/band-gap deformation)
#        - Robust top-4 relative-distance RBFs (scale-invariant across arbitrary JSON units)
#        - C^1 smooth adaptive cutoff envelope (zero hardcoded Angstrom cutoffs)
#   2. EquivariantGeoMixerLayer lives INSIDE ModernDocEncoderLayer (sequentially before
#      Main FlashAttention SDPA), so:
#        - All 2D projections automatically receive Muon optimization
#        - Main SDPA + [MASK] read all L layers of updated equivariant geometry via FlashAttention
#        - Multiplicative continuous-filter gating + extensive unnormalized radial sum
#          preserves coordination numbers and bandwidth sums
#        - Persistent O(3)-equivariant l=1 vector stream yields element-aware 3-body bond
#          angles and 4-body dihedrals in O(NK) time with smooth saturating equivariant norm.

GEO_MIXER_RAD_DIM = 20


class GeoRadialBasisEncoder(nn.Module):
    """Precomputes universal continuous radial basis + unit directions + smooth envelope ONCE."""

    def __init__(self, n_abs_rbf: int = 8, n_rel_rbf: int = 8, radial_mode: str = "cosine"):
        super().__init__()
        self.radial_mode = str(radial_mode)
        if self.radial_mode == "plateau":
            n_abs_rbf = 16
            n_rel_rbf = 16
            abs_lo, abs_hi, abs_sigma = 0.30, 2.20, 0.14
            rel_lo, rel_hi, rel_sigma = 0.65, 3.40, 0.16
        else:
            abs_lo, abs_hi, abs_sigma = 0.40, 2.60, 0.35
            rel_lo, rel_hi, rel_sigma = 0.70, 3.20, 0.40
        self.n_abs_rbf = n_abs_rbf
        self.n_rel_rbf = n_rel_rbf
        self.out_dim = n_abs_rbf + n_rel_rbf + 4
        # Absolute log1p(r) centers
        self.abs_centers = nn.Parameter(torch.linspace(abs_lo, abs_hi, n_abs_rbf))
        self.abs_log_widths = nn.Parameter(torch.full((n_abs_rbf,), math.log(abs_sigma)))
        # Scale-invariant relative r / d_ref centers
        self.rel_centers = nn.Parameter(torch.linspace(rel_lo, rel_hi, n_rel_rbf))
        self.rel_log_widths = nn.Parameter(torch.full((n_rel_rbf,), math.log(rel_sigma)))

    def forward(
        self,
        nbr_vec: Tensor,
        nbr_mask: Tensor,
        target_dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            nbr_vec: (B, N, K, 3) relative displacement vectors
            nbr_mask: (B, N, K) bool valid neighbor mask
        Returns:
            rad_feats: (B, N, K, out_dim) in target_dtype
            unit_dir: (B, N, K, 3) in target_dtype
            envelope: (B, N, K, 1) in target_dtype
        """
        v = nbr_vec.float()
        m_f = nbr_mask.float()  # (B, N, K)
        dist = torch.linalg.norm(v, dim=-1).clamp(min=1e-6)  # (B, N, K)
        unit_dir = (v / dist.unsqueeze(-1)) * m_f.unsqueeze(-1)  # (B, N, K, 3)

        # Local reference scale: exact d_min in plateau mode (uncorrupted for low-CN atoms),
        # or mean of top-4 smallest valid distances in legacy cosine mode.
        K = dist.size(-1)
        m_top = 1 if self.radial_mode == "plateau" else min(4, max(1, K))
        dist_for_min = dist.masked_fill(~nbr_mask, 1e6)
        top_vals, _ = torch.topk(dist_for_min, k=m_top, dim=-1, largest=False)
        top_valid = top_vals < 5e5
        top_cnt = top_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        d_ref = (top_vals * top_valid.float()).sum(dim=-1, keepdim=True) / top_cnt  # (B, N, 1)
        d_ref = d_ref.clamp(min=1e-3)

        # Smooth C^1 cutoff envelope anchored to each entity's adaptive K-th neighbor radius
        dist_for_max = dist.masked_fill(~nbr_mask, 0.0)
        r_max = dist_for_max.amax(dim=-1, keepdim=True).clamp(min=1e-3) * 1.05  # (B, N, 1)
        if self.radial_mode == "plateau":
            # Flat 1.0 plateau for u <= 0.65 (preserves 1st & 2nd shells), smooth C^1 cosine rolloff on [0.65, 1.0]
            u_env = ((dist / r_max - 0.65) / 0.35).clamp(0.0, 1.0)
        else:
            u_env = (dist / r_max).clamp(0.0, 1.0)
        envelope = (0.5 * (1.0 + torch.cos(math.pi * u_env))) * m_f  # (B, N, K)

        log_r = torch.log1p(dist)  # (B, N, K)
        rel_r = (dist / d_ref).clamp(max=20.0)  # (B, N, K)

        abs_w = torch.exp(self.abs_log_widths.float().clamp(-2.5, 2.0)).view(1, 1, 1, -1)
        rel_w = torch.exp(self.rel_log_widths.float().clamp(-2.5, 2.0)).view(1, 1, 1, -1)

        rbf_abs = torch.exp(
            -0.5 * ((log_r.unsqueeze(-1) - self.abs_centers.float().view(1, 1, 1, -1)) / abs_w) ** 2
        )
        rbf_rel = torch.exp(
            -0.5 * ((rel_r.unsqueeze(-1) - self.rel_centers.float().view(1, 1, 1, -1)) / rel_w) ** 2
        )

        scalars = torch.stack(
            [
                envelope,
                1.0 / (1.0 + dist),
                1.0 / (1.0 + rel_r),
                log_r * envelope,
            ],
            dim=-1,
        )  # (B, N, K, 4)

        rad_feats = torch.cat([rbf_abs, rbf_rel, scalars], dim=-1) * m_f.unsqueeze(-1)
        return (
            rad_feats.to(target_dtype),
            unit_dir.to(target_dtype),
            envelope.unsqueeze(-1).to(target_dtype),
        )


class EquivariantGeoMixerLayer(nn.Module):
    """
    Lightweight O(NK) SO(3)/O(3)-Equivariant Scalar-Vector Geometric Mixer (PaiNN-inspired).
    Designed to sit directly inside ModernDocEncoderLayer sequentially BEFORE Main FlashAttention SDPA.

    Properties:
      - Exact O(3) equivariance (rotations + reflections + translations) and supercell invariance.
      - Absolute + relative radial filters (preserves uniform strain/volume & non-periodic scaling).
      - Multiplicative continuous-filter gating + unnormalized extensive envelope sum (no softmax erasure).
      - Persistent l=1 equivariant vector channel yields element-aware 3-body angles & 4-body dihedrals in O(NK).
      - Smooth saturating equivariant normalization: exact zero stays zero on centrosymmetric sites.
    """

    def __init__(
        self,
        d_model: int,
        d_geo: int = 128,
        d_vec: int = 64,
        rad_dim: int = GEO_MIXER_RAD_DIM,
        k_ref: float = 8.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_geo = d_geo
        self.d_vec = d_vec
        self.inv_sqrt_k = 1.0 / math.sqrt(float(k_ref))

        self.in_norm = _SpatialRMSNorm(d_model)
        self.s_in_proj = nn.Linear(d_model, d_geo, bias=False)

        # Continuous radial filter network -> (phi_s: d_geo, phi_vu: d_vec, phi_vv: d_vec)
        self.phi_net = nn.Sequential(
            nn.Linear(rad_dim, d_geo),
            nn.SiLU(),
            nn.Linear(d_geo, d_geo + 2 * d_vec),
        )
        self.s_to_v = nn.Linear(d_geo, d_vec, bias=False)

        # Bias-free channel mixing on the 3D vector stream preserves exact O(3) equivariance
        self.v_U = nn.Linear(d_vec, d_vec, bias=False)
        self.v_V = nn.Linear(d_vec, d_vec, bias=False)

        # Scalar-vector update gate MLP
        self.upd_mlp = nn.Sequential(
            nn.Linear(d_geo + d_vec, d_geo),
            nn.SiLU(),
            nn.Linear(d_geo, d_geo + d_geo + d_vec),
        )
        self.vv_to_s = nn.Linear(d_vec, d_geo, bias=False)

        self.out_norm = _SpatialRMSNorm(d_geo)
        self.s_out_proj = nn.Linear(d_geo, d_model, bias=False)
        nn.init.normal_(self.s_out_proj.weight, std=0.02)
        # Soft learnable residual scale: gentle initial perturbation + full step-0 gradients to all weights
        self.res_scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(
        self,
        x_tok: Tensor,
        v_eq: Tensor,
        geo_ctx: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x_tok: (B, S, D) document leaf representations (without register prefix)
            v_eq: (B, N, 3, d_vec) persistent O(3)-equivariant vector state
            geo_ctx: (nbr_idx, rad_feats, unit_dir, envelope, safe_id_exp, has_ent_f, ent_count)
        Returns:
            delta_tok: (B, S, D) geometric update to add to x_tok before Main SDPA
            v_eq_next: (B, N, 3, d_vec) updated equivariant vector state
        """
        nbr_idx, rad_feats, unit_dir, envelope, safe_id_exp, has_ent_f, ent_count = geo_ctx
        B, S, D = x_tok.shape
        N, K = nbr_idx.shape[1], nbr_idx.shape[2]
        dtype = x_tok.dtype

        # 1. Pool leaf tokens -> entity states (B, N, D)
        has_ent_f = has_ent_f.to(dtype)
        ent_count = ent_count.to(dtype)
        h_ent = torch.zeros(B, N, D, device=x_tok.device, dtype=dtype)
        h_ent.scatter_add_(1, safe_id_exp, x_tok * has_ent_f)
        h_ent = h_ent / ent_count  # (B, N, D)

        s = self.s_in_proj(self.in_norm(h_ent))  # (B, N, d_geo)
        s_v = self.s_to_v(s)  # (B, N, d_vec)

        # 2. Continuous radial filters masked by C^1 smooth envelope (envelope == 0 on invalid nbrs)
        phi = self.phi_net(rad_feats) * envelope  # (B, N, K, d_geo + 2*d_vec)
        phi_s, phi_vu, phi_vv = torch.split(phi, [self.d_geo, self.d_vec, self.d_vec], dim=-1)

        # 3. Gather neighbor scalar & vector states via nbr_idx (B, N, K)
        safe_nbr = nbr_idx.clamp(0, max(0, N - 1)).long()
        flat_nbr = safe_nbr.reshape(B, N * K)
        b_idx = torch.arange(B, device=x_tok.device).unsqueeze(1)  # (B, 1)

        s_nbr = s[b_idx, flat_nbr].view(B, N, K, self.d_geo)
        sv_nbr = s_v[b_idx, flat_nbr].view(B, N, K, self.d_vec)
        v_nbr = v_eq[b_idx, flat_nbr].view(B, N, K, 3, self.d_vec)

        # 4. O(NK) Message Step: multiplicative continuous-filter + extensive envelope sum
        ds = (s_nbr * phi_s).sum(dim=2) * self.inv_sqrt_k  # (B, N, d_geo)
        vec_dir_msg = (sv_nbr * phi_vu).unsqueeze(-2) * unit_dir.unsqueeze(-1)  # (B, N, K, 3, d_vec)
        vec_trans_msg = v_nbr * phi_vv.unsqueeze(-2)  # (B, N, K, 3, d_vec)
        dv = (vec_dir_msg + vec_trans_msg).sum(dim=2) * self.inv_sqrt_k  # (B, N, 3, d_vec)

        s_cur = s + ds
        v_cur = v_eq + dv

        # 5. O(N) PaiNN Update Step: element-aware scalar <-> vector inner-product coupling
        U_v = self.v_U(v_cur)  # (B, N, 3, d_vec)
        V_v = self.v_V(v_cur)  # (B, N, 3, d_vec)
        vv_dot = (U_v.float() * V_v.float()).sum(dim=-2).to(dtype)  # (B, N, d_vec)
        v_norm = torch.sqrt((V_v.float() * V_v.float()).sum(dim=-2) + 1e-8).to(dtype)  # (B, N, d_vec)

        a_ss, a_sv, a_vv = torch.split(
            self.upd_mlp(torch.cat([s_cur, v_norm], dim=-1)),
            [self.d_geo, self.d_geo, self.d_vec],
            dim=-1,
        )
        s_next = s_cur + a_ss + a_sv * self.vv_to_s(vv_dot)
        v_raw = v_cur + a_vv.unsqueeze(-2) * U_v  # (B, N, 3, d_vec)

        # Smooth saturating O(3)-equivariant norm: zero stays exact zero, large norms bound to ~1
        v_sq_mean = (v_raw.float() * v_raw.float()).sum(dim=-2).mean(dim=-1, keepdim=True).unsqueeze(-2)  # (B, N, 1, 1)
        v_eq_next = (v_raw.float() * torch.rsqrt(1.0 + v_sq_mean)).to(dtype)

        # 6. Project entity delta back to document tokens
        dh_ent = self.s_out_proj(self.out_norm(s_next)) * self.res_scale.to(dtype)  # (B, N, D)
        delta_tok = torch.gather(dh_ent, 1, safe_id_exp) * has_ent_f  # (B, S, D)
        return delta_tok, v_eq_next


# ═══════════════════════════════════════════════════════════════════════════════
# Universal O(NK) Spherical-Multipole Edge-Node Mixer ("multipole")
# ═══════════════════════════════════════════════════════════════════════════════
# 4-way red-teamed, 100% domain-agnostic, zero reciprocal space, zero `if periodic:`,
# 100% native FlashAttention compatible, single-gather O(NK), exact O(3) + supercell invariance.
#
# Resolves centrosymmetric & high-symmetry blindness of l=1-only geo_mixer (Oh, Td, D4h,
# Jahn-Teller, 2D layers, FCC/BCC) using closed-form orthonormal real spherical harmonics
# l in {1, 2, 3, 4} (24 polynomials, zero Clebsch-Gordan, zero trig), persistent edge states
# e_ik (d_edge=32), analytic pre-EqSatNorm leave-one-out 3-body scalars, free 4-body dihedral
# twist <M_i, M_j>, triple-statistic node readout (sum + softmax attn + channel max), and
# O(N) strictly supercell-invariant Global Equilibration State u ([mean, max, min, pop_std]).

MULTIPOLE_ORDERS = (1, 2, 3, 4)
MULTIPOLE_M_DIMS = (3, 5, 7, 9)             # 2*l + 1 -> sum = 24
MULTIPOLE_MAX_M = 9                         # padded m-dim for zero-loop batched cuBLAS GEMMs
MULTIPOLE_C = 12                            # uniform channels per order l -> 4 * 12 = 48 scalar channels
MULTIPOLE_TOTAL_C = 4 * MULTIPOLE_C         # 48
MULTIPOLE_FLAT_DIM = 4 * MULTIPOLE_MAX_M * MULTIPOLE_C  # 4 * 9 * 12 = 432 (padded zero slots)

_SQRT3 = math.sqrt(3.0)
_SQRT3_HALF = 0.5 * math.sqrt(3.0)
_SQRT5_8 = math.sqrt(5.0 / 8.0)
_SQRT15 = math.sqrt(15.0)
_SQRT15_HALF = 0.5 * math.sqrt(15.0)
_SQRT3_8 = math.sqrt(3.0 / 8.0)
_SQRT35_HALF = 0.5 * math.sqrt(35.0)
_SQRT35_8 = math.sqrt(35.0 / 8.0)
_SQRT5_HALF = 0.5 * math.sqrt(5.0)
_SQRT5_QUARTER = 0.25 * math.sqrt(5.0)
_SQRT35_EIGHTH = 0.125 * math.sqrt(35.0)


def real_spherical_harmonics_1_to_4(unit_dir: Tensor) -> Tensor:
    """
    Closed-form orthonormal Real Spherical Harmonics Y_l(u) for l in {1, 2, 3, 4},
    rescaled by sqrt(4*pi / (2*l + 1)) so the Addition Theorem holds with unit norm:
        Y_l(u) . Y_l(v) = P_l(u . v),   ||Y_l(u)||_2^2 = 1   for every l in {1, 2, 3, 4}.
    Args:
        unit_dir: (..., 3) unit vectors (or zeros on masked edges -> outputs zeros).
    Returns:
        Y: (..., 24) concatenated [Y_1 (3), Y_2 (5), Y_3 (7), Y_4 (9)].
    """
    x = unit_dir[..., 0]
    y = unit_dir[..., 1]
    z = unit_dir[..., 2]
    x2 = x * x
    y2 = y * y
    z2 = z * z
    r2 = x2 + y2 + z2  # 1.0 on valid unit vectors, 0.0 on masked zero vectors
    r4 = r2 * r2

    # l = 1 (3)
    y1_m1 = y
    y1_0 = z
    y1_p1 = x

    # l = 2 (5)
    y2_m2 = _SQRT3 * x * y
    y2_m1 = _SQRT3 * y * z
    y2_0 = 0.5 * (3.0 * z2 - r2)
    y2_p1 = _SQRT3 * z * x
    y2_p2 = _SQRT3_HALF * (x2 - y2)

    # l = 3 (7)
    y3_m3 = _SQRT5_8 * y * (3.0 * x2 - y2)
    y3_m2 = _SQRT15 * x * y * z
    y3_m1 = _SQRT3_8 * y * (5.0 * z2 - r2)
    y3_0 = 0.5 * z * (5.0 * z2 - 3.0 * r2)
    y3_p1 = _SQRT3_8 * x * (5.0 * z2 - r2)
    y3_p2 = _SQRT15_HALF * z * (x2 - y2)
    y3_p3 = _SQRT5_8 * x * (x2 - 3.0 * y2)

    # l = 4 (9)
    y4_m4 = _SQRT35_HALF * x * y * (x2 - y2)
    y4_m3 = _SQRT35_8 * y * z * (3.0 * x2 - y2)
    y4_m2 = _SQRT5_HALF * x * y * (7.0 * z2 - r2)
    y4_m1 = _SQRT5_8 * y * z * (7.0 * z2 - 3.0 * r2)
    y4_0 = 0.125 * (35.0 * z2 * z2 - 30.0 * z2 * r2 + 3.0 * r4)
    y4_p1 = _SQRT5_8 * x * z * (7.0 * z2 - 3.0 * r2)
    y4_p2 = _SQRT5_QUARTER * (x2 - y2) * (7.0 * z2 - r2)
    y4_p3 = _SQRT35_8 * x * z * (x2 - 3.0 * y2)
    y4_p4 = _SQRT35_EIGHTH * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2)

    return torch.stack(
        [
            y1_m1, y1_0, y1_p1,
            y2_m2, y2_m1, y2_0, y2_p1, y2_p2,
            y3_m3, y3_m2, y3_m1, y3_0, y3_p1, y3_p2, y3_p3,
            y4_m4, y4_m3, y4_m2, y4_m1, y4_0, y4_p1, y4_p2, y4_p3, y4_p4,
        ],
        dim=-1,
    )


class MultipoleRadialEncoder(GeoRadialBasisEncoder):
    """Precomputes radial basis, C^1 envelope, and zero-padded batched l=1..4 harmonics (B,N,4,K,9) ONCE."""

    def forward(
        self,
        nbr_vec: Tensor,
        nbr_mask: Tensor,
        target_dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        rad_feats, unit_dir, envelope = super().forward(nbr_vec, nbr_mask, torch.float32)
        Y_14 = real_spherical_harmonics_1_to_4(unit_dir) * nbr_mask.float().unsqueeze(-1)  # (B, N, K, 24)
        B, N, K, _ = Y_14.shape
        Y_pad = Y_14.new_zeros((B, N, 4, K, MULTIPOLE_MAX_M))
        Y_pad[:, :, 0, :, :3] = Y_14[..., 0:3]
        Y_pad[:, :, 1, :, :5] = Y_14[..., 3:8]
        Y_pad[:, :, 2, :, :7] = Y_14[..., 8:15]
        Y_pad[:, :, 3, :, :9] = Y_14[..., 15:24]
        return rad_feats.to(target_dtype), Y_pad.to(target_dtype), envelope.to(target_dtype)


_SPLIT_EWALD_H_CACHE: dict = {}


def _get_half_space_hkl_grid(device: torch.device, max_h: int = 7) -> Tensor:
    """Return canonical half-space integer Miller grid (M, 3) fp32 excluding (0,0,0)."""
    key = (device, max_h)
    grid = _SPLIT_EWALD_H_CACHE.get(key)
    if grid is not None:
        return grid
    rng = torch.arange(-max_h, max_h + 1, dtype=torch.int32)
    h, k, l = torch.meshgrid(rng, rng, rng, indexing="ij")
    mask = (h > 0) | ((h == 0) & (k > 0)) | ((h == 0) & (k == 0) & (l > 0))
    grid = torch.stack([h[mask], k[mask], l[mask]], dim=-1).to(device=device, dtype=torch.float32)
    _SPLIT_EWALD_H_CACHE[key] = grid
    return grid


def precompute_split_ewald_context(
    frac_coords: Tensor,
    lattice: Tensor,
    ent_valid: Tensor,
    eta: float = 0.45,
    k_cut: float = 2.8,
    max_k: int = 256,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Precompute FP32 reciprocal-space Split-Ewald basis ONCE before Layer 0.

    Strictly O(3)-invariant and supercell-replication-invariant (fixed physical eta & k_cut).
    Zero heavy CPU precomputation; operates directly on raw (frac_coords, lattice).

    Returns:
        (c_phi, s_phi, w_k, has_lattice):
          c_phi, s_phi: (B, N, M_max) fp32
          w_k:          (B, M_max) fp32
          has_lattice:  (B,) bool
    """
    device = frac_coords.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        B, N, _ = frac_coords.shape
        fc_f = frac_coords.float()
        lat_f = lattice.float()
        ev_f = ent_valid.float().unsqueeze(-1)  # (B, N, 1)

        vol = torch.abs(torch.linalg.det(lat_f))  # (B,)
        has_lattice = vol > 1e-6
        eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).expand(B, 3, 3)
        lat_safe = torch.where(has_lattice.view(B, 1, 1), lat_f, eye)

        # Reciprocal lattice rows G = 2*pi * (L^-1)^T
        G = (2.0 * math.pi) * torch.linalg.inv(lat_safe).transpose(-2, -1)  # (B, 3, 3)
        H_half = _get_half_space_hkl_grid(device, max_h=7)  # (M_all, 3)
        g_vecs = torch.einsum("mc,bcj->bmj", H_half, G)  # (B, M_all, 3)
        g_sq = (g_vecs * g_vecs).sum(dim=-1)  # (B, M_all)

        valid_k = has_lattice.unsqueeze(1) & (g_sq > 1e-8) & (g_sq <= (k_cut * k_cut))
        m_max = min(max(int(valid_k.sum(dim=1).max().item()), 1), int(max_k))
        # Prioritize valid vectors ordered by smallest ||g||^2
        score = valid_k.float() - 1e-4 * g_sq
        top_idx = torch.topk(score, k=m_max, dim=1).indices  # (B, M_max)

        h_sel = H_half[top_idx]  # (B, M_max, 3)
        g_sq_sel = torch.gather(g_sq, 1, top_idx)  # (B, M_max)
        k_mask = torch.gather(valid_k, 1, top_idx).float()  # (B, M_max)

        # Exact k . r = 2*pi * (h . f) -> bit-exact O(3) invariant
        phase = (2.0 * math.pi) * torch.bmm(fc_f, h_sel.transpose(1, 2))  # (B, N, M_max)
        c_phi = torch.cos(phase) * ev_f
        s_phi = torch.sin(phase) * ev_f
        w_k = (
            (8.0 * math.pi / vol.clamp(min=1.0).view(B, 1))
            * torch.exp(-g_sq_sel / (4.0 * eta * eta))
            / g_sq_sel.clamp(min=1e-6)
            * k_mask
        )
        return c_phi, s_phi, w_k, has_lattice


def precompute_reverse_edge_slots(
    nbr_idx: Tensor,
    nbr_vec: Tensor,
    nbr_mask: Tensor,
    tol: float = 2e-2,
) -> Tuple[Tensor, Tensor]:
    """
    Compute periodic anti-parallel reverse-edge slot indices once on GPU (FP32).

    For each directed edge (i, k) pointing to j = nbr_idx[i, k] with displacement
    r_ik = nbr_vec[i, k], finds the slot k' on entity j such that:
      nbr_idx[j, k'] == i  AND  ||nbr_vec[j, k'] + r_ik|| < tol.
    Matching both target index and anti-parallel displacement guarantees exact
    periodic-image pairing even in small unit cells (N=1..2) where (i, j) repeats.

    Returns:
        rev_slot: (B, N, K) long — reverse slot k' on neighbor j (clamped 0..K-1)
        has_rev:  (B, N, K) bool — True iff an exact anti-parallel reverse edge exists
    """
    B, N, K = nbr_idx.shape
    device = nbr_idx.device
    if N == 0 or K == 0:
        return (
            torch.zeros(B, N, K, device=device, dtype=torch.long),
            torch.zeros(B, N, K, device=device, dtype=torch.bool),
        )
    with torch.amp.autocast("cuda", enabled=False):
        safe_nbr = nbr_idx.clamp(0, N - 1).long()
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        nbr_idx_j = nbr_idx[b_idx, safe_nbr]            # (B, N, K, K)
        nbr_vec_j = nbr_vec.float()[b_idx, safe_nbr]    # (B, N, K, K, 3)
        nbr_mask_j = nbr_mask[b_idx, safe_nbr]          # (B, N, K, K)

        i_idx = torch.arange(N, device=device).view(1, N, 1, 1)
        valid_match = (nbr_idx_j == i_idx) & nbr_mask_j & nbr_mask.unsqueeze(3)
        vec_err = torch.linalg.norm(nbr_vec.float().unsqueeze(3) + nbr_vec_j, dim=-1)  # (B, N, K, K)
        vec_err = vec_err.masked_fill(~valid_match, 1e6)
        min_err, rev_slot = vec_err.min(dim=-1)         # (B, N, K)
        has_rev = (min_err < tol) & nbr_mask
    return rev_slot, has_rev


class MultipoleEdgeMixerLayer(nn.Module):
    """
    Kernel-Fused Single-Gather O(NK) Spherical-Multipole (l=1..4) + Full-Rank Multiplicative
    Continuous-Filter Edge-Node Mixer + Supercell-Invariant Global Equilibration State u.

    Key properties:
      - Zero Python loops over harmonic orders (all 4 orders l=1..4 execute in batched cuBLAS GEMMs).
      - Full-rank d_geo=128 multiplicative continuous-filter convolution (s_nbr * phi_val) fused with
        persistent directed edges e_ik (d_edge=32) and l=1..4 multipole 3-body/4-body geometry.
      - Single fused neighbor gather for (s_nbr, s_k_nbr, s_v_nbr) and single gather for M_prev.
      - Layer-0 skips edge_norm so envelope & radial scale are never erased.
    """

    def __init__(
        self,
        d_model: int,
        d_geo: int = 128,
        d_edge: int = 32,
        rad_dim: int = GEO_MIXER_RAD_DIM,
        k_ref: float = 8.0,
        dropout: float = 0.0,
        center_gate: bool = False,
        global_readout: bool = False,
        use_qeq: bool = False,
        qeq_channels: int = 12,
        use_split_ewald: bool = False,
        n_heads: int = 8,
        use_attn_bias: bool = False,
        use_rev_edge: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_geo = d_geo
        self.d_edge = d_edge
        self.c_l = MULTIPOLE_C                # 12 per order
        self.total_c = MULTIPOLE_TOTAL_C      # 48
        self.inv_sqrt_k = 1.0 / math.sqrt(float(k_ref))
        self.drop = nn.Dropout(dropout)
        self.center_gate = bool(center_gate)
        self.global_readout = bool(global_readout)
        self.use_split_ewald = bool(use_split_ewald)
        self.use_qeq = bool(use_qeq) or self.use_split_ewald
        self.qeq_channels = int(qeq_channels)
        self.n_heads = int(n_heads)
        self.use_attn_bias = bool(use_attn_bias)
        self.use_rev_edge = bool(use_rev_edge)

        # Per-order parity (-1)^l for l=1,2,3,4 -> (1, 1, 1, 4, 1)
        self.register_buffer(
            "order_parity",
            torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float32).view(1, 1, 1, 4, 1),
            persistent=False,
        )

        # Input projections (fused q/k/u/v into 1 Linear!)
        self.in_norm = _SpatialRMSNorm(d_model)
        self.s_in_proj = nn.Linear(d_model, d_geo, bias=False)
        self.s_to_qkuv = nn.Linear(d_geo, 4 * d_edge, bias=False)
        self.edge_norm = _SpatialRMSNorm(d_edge)

        # 2-layer continuous radial filter -> (phi_z_scale: d_edge, phi_z_shift: d_edge, phi_val: d_geo)
        self.phi_net = nn.Sequential(
            nn.Linear(rad_dim, d_geo),
            nn.SiLU(),
            nn.Linear(d_geo, 2 * d_edge + d_geo),
        )

        # Global equilibration state u (strictly intensive [mean, max, min, pop_std]) -> FiLM
        self.u_norm = _SpatialRMSNorm(d_model)
        self.u_pool_proj = nn.Sequential(
            nn.Linear(4 * d_geo, d_geo),
            nn.SiLU(),
            nn.Linear(d_geo, d_model),
        )
        self.u_to_edge_film = nn.Linear(d_model, 2 * d_edge)
        nn.init.zeros_(self.u_to_edge_film.weight)
        nn.init.zeros_(self.u_to_edge_film.bias)

        # Edge -> multipole directional emission w_dir (48) & neighbor transport gate w_trans (48)
        self.z_to_w = nn.Sequential(
            nn.Linear(d_edge, 2 * self.total_c),
            nn.SiLU(),
            nn.Linear(2 * self.total_c, 2 * self.total_c),
        )

        # Fused persistent edge update conditioned on [z_ik (d_edge), a_ik (48), b_ik (48), d_ik (48)]
        ang_in = d_edge + 3 * self.total_c
        self.edge_upd_in_gate = nn.Linear(ang_in, 4 * d_edge)  # fused (in: 2*d_edge, gate: 2*d_edge)
        self.edge_upd_out = nn.Linear(2 * d_edge, d_edge)
        nn.init.normal_(self.edge_upd_out.weight, std=0.02)
        nn.init.zeros_(self.edge_upd_out.bias)

        # Triple-statistic edge -> node readout (full-rank 128D multiplicative filter + edge correction)
        self.edge_to_val = nn.Linear(d_edge, d_geo, bias=False)
        self.edge_to_logit = nn.Linear(d_edge, 4)  # 4-head edge attention
        if self.center_gate:
            # Zero-init center-atom gate -> exact 1.0x initial scale on full-rank pair filter
            self.s_center_gate = nn.Linear(d_geo, d_geo)
            nn.init.zeros_(self.s_center_gate.weight)
            nn.init.zeros_(self.s_center_gate.bias)
        else:
            self.s_center_gate = None
        if self.global_readout:
            # Zero-init global equilibration feedback u_next -> entity node state
            self.u_to_node = nn.Linear(d_model, d_geo, bias=False)
            nn.init.zeros_(self.u_to_node.weight)
        else:
            self.u_to_node = None

        if self.use_qeq:
            # Closed-form charge-neutral Latent-QEq equilibration (strictly FP32, O(N) + O(NK), zero-init)
            self.qeq_chi_j = nn.Linear(d_geo, 2 * self.qeq_channels)
            self.qeq_node_proj = nn.Linear(3 * self.qeq_channels, d_geo, bias=False)
            self.qeq_u_proj = nn.Linear(5 * self.qeq_channels, d_model, bias=False)
            nn.init.zeros_(self.qeq_node_proj.weight)
            nn.init.zeros_(self.qeq_u_proj.weight)
        else:
            self.qeq_chi_j = None
            self.qeq_node_proj = None
            self.qeq_u_proj = None

        if self.use_attn_bias:
            # Live supercell-invariant 3D edge-to-SDPA attention bias (zero-init, 512 params/layer)
            self.edge_to_attn_bias = nn.Linear(d_edge, self.n_heads, bias=False)
            nn.init.zeros_(self.edge_to_attn_bias.weight)
            self.attn_bias_alpha = nn.Parameter(torch.full((self.n_heads,), -3.5))
        else:
            self.edge_to_attn_bias = None
            self.attn_bias_alpha = None

        if self.use_rev_edge:
            # Zero-init symmetric reverse-edge (j->i) projection into directed edge state
            self.edge_rev_proj = nn.Linear(d_edge, d_edge, bias=False)
            nn.init.zeros_(self.edge_rev_proj.weight)
        else:
            self.edge_rev_proj = None

        # Batched on-site O(N) multipole invariants (4 orders x 12 x 12, bias-free -> exact O(3))
        scale = 1.0 / math.sqrt(float(self.c_l))
        self.m_U_weight = nn.Parameter(torch.empty(4, self.c_l, self.c_l).uniform_(-scale, scale))
        self.m_V_weight = nn.Parameter(torch.empty(4, self.c_l, self.c_l).uniform_(-scale, scale))

        self.node_fuse = nn.Sequential(
            nn.Linear(3 * d_geo + 2 * self.total_c, d_geo),
            nn.SiLU(),
            nn.Linear(d_geo, d_geo),
        )
        self.out_norm = _SpatialRMSNorm(d_geo)
        self.s_out_proj = nn.Linear(d_geo, d_model, bias=False)
        nn.init.normal_(self.s_out_proj.weight, std=0.02)
        self.res_scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(
        self,
        x_tok: Tensor,
        e_state: Tensor,
        m_state: Tensor,
        u_state: Tensor,
        geo_ctx: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
        layer_idx: int = 0,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Args:
            x_tok: (B, S, D) document tokens
            e_state: (B, N, K, d_edge) persistent directed edge state
            m_state: (B, N, 4, 9, 12) persistent batched O(3)-equivariant multipoles l=1..4
            u_state: (B, D) persistent strictly supercell-invariant global equilibration state
            geo_ctx: (nbr_idx, nbr_mask, rad_feats, Y_pad, envelope, safe_id_exp, has_ent_f, ent_count, ent_valid)
        """
        (
            nbr_idx,
            nbr_mask,
            rad_feats,
            Y_pad,
            envelope,
            safe_id_exp,
            has_ent_f,
            ent_count,
            ent_valid,
        ) = geo_ctx[:9]
        nbr_dist = geo_ctx[9] if len(geo_ctx) > 9 else None
        ewald_ctx = geo_ctx[10] if len(geo_ctx) > 10 else None
        rev_ctx = geo_ctx[11] if len(geo_ctx) > 11 else None
        B, S, D = x_tok.shape
        N, K = nbr_idx.shape[1], nbr_idx.shape[2]
        in_dtype = x_tok.dtype
        has_ent_f = has_ent_f.to(in_dtype)
        ent_count = ent_count.to(in_dtype)

        # 1. Pool leaf tokens -> entity states (B, N, D) & project to d_geo
        h_ent = torch.zeros(B, N, D, device=x_tok.device, dtype=in_dtype)
        h_ent.scatter_add_(1, safe_id_exp, x_tok * has_ent_f)
        h_ent = h_ent / ent_count
        s = self.s_in_proj(self.in_norm(h_ent))  # (B, N, d_geo)

        # Align all internal tensors to actual autocast linear dtype
        dtype = s.dtype
        rad_feats = rad_feats.to(dtype)
        Y_pad = Y_pad.to(dtype)          # (B, N, 4, K, 9)
        envelope = envelope.to(dtype)    # (B, N, K, 1)
        e_state = e_state.to(dtype)
        m_state = m_state.to(dtype)      # (B, N, 4, 9, 12)
        u_state = u_state.to(dtype)

        # 2. Strictly supercell-invariant O(N) Global Equilibration State u: [mean, max/LSE+, min/LSE-, pop_std]
        ev_f = ent_valid.float().unsqueeze(-1)
        n_valid = ev_f.sum(dim=1).clamp(min=1.0)
        has_any_ent = ent_valid.any(dim=1).float().unsqueeze(-1)
        s_f = s.float()
        s_mean = (s_f * ev_f).sum(dim=1) / n_valid
        s_var = (((s_f - s_mean.unsqueeze(1)) ** 2) * ev_f).sum(dim=1) / n_valid
        s_std = torch.sqrt(s_var + 1e-6) * has_any_ent
        if self.global_readout:
            # Smooth supercell-invariant LogSumExp extrema (tau=2.0): exact replication invariance + multi-site grads
            tau = 2.0
            log_n = torch.log(n_valid)
            s_pos = (s_f * tau).masked_fill(~ent_valid.unsqueeze(-1), -1e4)
            s_max = ((torch.logsumexp(s_pos, dim=1) - log_n) / tau) * has_any_ent
            s_neg = (-s_f * tau).masked_fill(~ent_valid.unsqueeze(-1), -1e4)
            s_min = (-(torch.logsumexp(s_neg, dim=1) - log_n) / tau) * has_any_ent
        else:
            s_max = s_f.masked_fill(~ent_valid.unsqueeze(-1), -1e4).amax(dim=1) * has_any_ent
            s_min = s_f.masked_fill(~ent_valid.unsqueeze(-1), 1e4).amin(dim=1) * has_any_ent
        u_delta = self.drop(self.u_pool_proj(torch.cat([s_mean, s_max, s_min, s_std], dim=-1).to(dtype)))
        u_next = u_state + u_delta * has_any_ent.to(dtype)

        # 3. Fused q/k/u/v projection + SINGLE neighbor gather for (s_nbr, s_k_nbr, s_v_nbr)
        s_q, s_k, s_u, s_v = self.s_to_qkuv(s).chunk(4, dim=-1)
        safe_nbr = nbr_idx.clamp(0, max(0, N - 1)).long()
        flat_nbr = safe_nbr.reshape(B, N * K)
        b_idx = torch.arange(B, device=x_tok.device).unsqueeze(1)

        gather_src = torch.cat([s, s_k, s_v], dim=-1)  # (B, N, d_geo + 2*d_edge)
        g_nbr = gather_src[b_idx, flat_nbr].view(B, N, K, self.d_geo + 2 * self.d_edge)
        s_nbr, s_k_nbr, s_v_nbr = torch.split(g_nbr, [self.d_geo, self.d_edge, self.d_edge], dim=-1)

        # 3b. Differentiable Charge-Neutral Latent-QEq (strictly FP32, exact sum(q)=0, supercell-invariant)
        qeq_node = None
        if self.qeq_chi_j is not None:
            with torch.amp.autocast(device_type=x_tok.device.type, enabled=False):
                chi_raw, j_raw = self.qeq_chi_j(s.float()).chunk(2, dim=-1)
                chi = 4.0 * torch.tanh(chi_raw)
                hardness = 0.5 + F.softplus(j_raw)  # >= 0.5 -> 1/J <= 2.0
                inv_j = (1.0 / hardness) * ev_f
                inv_j_sum = inv_j.sum(dim=1, keepdim=True).clamp(min=1e-6)
                mu = (chi * inv_j).sum(dim=1, keepdim=True) / inv_j_sum  # (B, 1, C_q) Fermi level
                q = (mu - chi) * inv_j  # (B, N, C_q), exact sum_i q_i == 0

                if nbr_dist is not None:
                    eta_e = 0.45
                    r_safe = nbr_dist.float().clamp(min=0.25)
                    q_nbr = q[b_idx, flat_nbr].view(B, N, K, self.qeq_channels)
                    erfc_over_r = (torch.special.erfc(eta_e * r_safe) / r_safe) * nbr_mask.float()
                    kernel_sr = erfc_over_r * envelope.float().squeeze(-1)
                    phi_sr_all = (q_nbr * kernel_sr.unsqueeze(-1)).sum(dim=2) * ev_f
                    if self.use_split_ewald and ewald_ctx is not None:
                        c_phi, s_phi, w_k, has_lattice = ewald_ctx
                        c_lr = max(1, self.qeq_channels // 2)
                        q_lr = q[..., :c_lr]
                        # Exact real-space complement (no envelope!) + reciprocal structure-factor sum - self-potential
                        phi_real_lr = (q_nbr[..., :c_lr] * erfc_over_r.unsqueeze(-1)).sum(dim=2)
                        sc = torch.bmm(c_phi.transpose(1, 2), q_lr)
                        ss = torch.bmm(s_phi.transpose(1, 2), q_lr)
                        w_k_e = w_k.unsqueeze(-1)
                        phi_recip_lr = torch.bmm(c_phi, sc * w_k_e) + torch.bmm(s_phi, ss * w_k_e)
                        phi_self_lr = (2.0 * eta_e / math.sqrt(math.pi)) * q_lr
                        phi_lr_periodic = (phi_real_lr + phi_recip_lr - phi_self_lr) * ev_f
                        phi_lr = torch.where(
                            has_lattice.view(B, 1, 1), phi_lr_periodic, phi_sr_all[..., :c_lr]
                        )
                        if c_lr < self.qeq_channels:
                            phi = torch.cat([phi_lr, phi_sr_all[..., c_lr:]], dim=-1)
                        else:
                            phi = phi_lr
                    else:
                        phi = phi_sr_all
                else:
                    phi = torch.zeros_like(q)

                energy = 0.5 * q * phi
                phi_c = torch.asinh(phi)
                e_c = torch.asinh(energy)

                # Strictly supercell-invariant global summaries -> u_next before u_to_edge_film
                mu_g = mu.squeeze(1) * has_any_ent
                q_rms = torch.sqrt(((q * q) * ev_f).sum(dim=1) / n_valid + 1e-6) * has_any_ent
                e_mean = (e_c * ev_f).sum(dim=1) / n_valid
                tau_q = 2.0
                log_n_q = torch.log(n_valid)
                phi_pos = (phi_c * tau_q).masked_fill(~ent_valid.unsqueeze(-1), -1e4)
                phi_lse_pos = ((torch.logsumexp(phi_pos, dim=1) - log_n_q) / tau_q) * has_any_ent
                phi_neg = (-phi_c * tau_q).masked_fill(~ent_valid.unsqueeze(-1), -1e4)
                phi_lse_neg = (-(torch.logsumexp(phi_neg, dim=1) - log_n_q) / tau_q) * has_any_ent
                qeq_u_in = torch.cat([mu_g, q_rms, e_mean, phi_lse_pos, phi_lse_neg], dim=-1)
                qeq_node_in = torch.cat([q, phi_c, e_c], dim=-1)

            qeq_u_delta = self.drop(self.qeq_u_proj(qeq_u_in.to(dtype)))
            u_next = u_next + qeq_u_delta * has_any_ent.to(dtype)
            qeq_node = self.drop(self.qeq_node_proj(qeq_node_in.to(dtype))) * ev_f.to(dtype)

        # 2-layer continuous radial filter (un-enveloped here; smooth envelope applied ONCE at aggregation!)
        nbr_mask_f = nbr_mask.to(dtype).unsqueeze(-1)  # (B, N, K, 1) exact 0/1 mask for invalid edges
        phi_all = self.phi_net(rad_feats) * nbr_mask_f  # (B, N, K, 2*d_edge + d_geo)
        phi_z_s, phi_z_b, phi_val = torch.split(phi_all, [self.d_edge, self.d_edge, self.d_geo], dim=-1)

        pair_term = s_q.unsqueeze(2) + s_k_nbr + s_u.unsqueeze(2) * s_v_nbr
        pair_mod = (pair_term * (1.0 + phi_z_s) + phi_z_b) * nbr_mask_f
        if layer_idx == 0:
            e_cur = pair_mod
            z_ik = e_cur
        else:
            e_cur = e_state
            z_ik = (self.edge_norm(e_cur) + pair_mod) * nbr_mask_f

        if self.edge_rev_proj is not None and rev_ctx is not None:
            rev_slot, has_rev = rev_ctx
            e_rev = e_cur[b_idx, flat_nbr, rev_slot.view(B, N * K)].view(B, N, K, self.d_edge)
            e_rev_in = e_rev if layer_idx == 0 else self.edge_norm(e_rev)
            z_ik = z_ik + self.drop(self.edge_rev_proj(e_rev_in)) * has_rev.unsqueeze(-1).to(dtype)

        u_scale, u_shift = self.u_to_edge_film(self.u_norm(u_next)).chunk(2, dim=-1)
        z_ik = (z_ik * (1.0 + u_scale.view(B, 1, 1, self.d_edge)) + u_shift.view(B, 1, 1, self.d_edge)) * nbr_mask_f

        # 4. ZERO-LOOP Batched l=1..4 Multipole Accumulation, Single Gather, & Exact Pre-EqSatNorm 3/4-body
        # Smooth C^1 envelope applied EXACTLY ONCE here for multipole summation
        w_dir_flat, w_trans_flat = (self.z_to_w(z_ik) * envelope).chunk(2, dim=-1)  # each (B, N, K, 48)
        w_dir_nk = w_dir_flat.view(B, N, K, 4, self.c_l)
        w_trans_nk = w_trans_flat.view(B, N, K, 4, self.c_l)
        w_dir_4 = w_dir_nk.transpose(2, 3)      # (B, N, 4, K, 12)
        w_trans_4 = w_trans_nk.transpose(2, 3)  # (B, N, 4, K, 12)

        # ONE batched cuBLAS GEMM for ALL 4 orders: (B,N,4,9,K) @ (B,N,4,K,12) -> (B,N,4,9,12)
        msg_dir = torch.matmul(Y_pad.transpose(-2, -1), w_dir_4)

        has_prev_m = layer_idx > 0
        if has_prev_m:
            # SINGLE gather of M_prev across all 4 orders: (B, N, K, 4, 9, 12)
            m_nbr = m_state[b_idx, flat_nbr].view(B, N, K, 4, MULTIPOLE_MAX_M, self.c_l)
            Y_nk = Y_pad.transpose(2, 3)  # (B, N, K, 4, 9)
            # Batched neighbor projection c_ik = <M_{j,prev}, Y(u_ik)>_m: (B, N, K, 4, 12)
            c_nk = torch.matmul(Y_nk.unsqueeze(-2), m_nbr).squeeze(-2)
            # Free 4-body dihedral/polyhedral twist d_ik = <M_{i,prev}, M_{j,prev}>_m: (B, N, K, 4, 12)
            d_nk = (m_state.unsqueeze(2) * m_nbr).sum(dim=-2)
            # Transport accumulation: (B, N, 4, 9, 12)
            msg_trans = (m_nbr * w_trans_nk.unsqueeze(-2)).sum(dim=2)
            m_raw = m_state + (msg_dir + msg_trans) * self.inv_sqrt_k
        else:
            c_nk = torch.zeros(B, N, K, 4, self.c_l, device=x_tok.device, dtype=dtype)
            d_nk = torch.zeros(B, N, K, 4, self.c_l, device=x_tok.device, dtype=dtype)
            m_raw = msg_dir * self.inv_sqrt_k

        # Per-order smooth saturating O(3)-equivariant norm in 1 op: (B, N, 4, 1, 1)
        m_sq = (m_raw.float() * m_raw.float()).sum(dim=-2).mean(dim=-1, keepdim=True).unsqueeze(-2)
        gamma = torch.rsqrt(1.0 + m_sq)  # (B, N, 4, 1, 1) fp32
        m_next = (m_raw.float() * gamma).to(dtype)

        # ONE batched cuBLAS GEMM for ALL 4 orders' exact pre-EqSatNorm leave-one-out a_ik:
        # (B, N, 4, K, 9) @ (B, N, 4, 9, 12) -> (B, N, 4, K, 12)
        proj_raw = torch.matmul(Y_pad, m_raw)
        if has_prev_m:
            self_term = (w_dir_4 + w_trans_4 * c_nk.transpose(2, 3)) * self.inv_sqrt_k
        else:
            self_term = w_dir_4 * self.inv_sqrt_k
        a_nk = ((proj_raw.float() - self_term.float()) * gamma).to(dtype).transpose(2, 3)  # (B, N, K, 4, 12)

        a_ik = a_nk.reshape(B, N, K, self.total_c) * nbr_mask_f
        b_ik = (c_nk * self.order_parity.to(dtype)).reshape(B, N, K, self.total_c) * nbr_mask_f
        d_ik = d_nk.reshape(B, N, K, self.total_c) * nbr_mask_f

        # 5. Fused persistent edge update (1 Linear for in+gate, masked by binary nbr_mask_f)
        ang_feat = torch.cat([z_ik, a_ik, b_ik, d_ik], dim=-1)
        e_in, e_gate = self.edge_upd_in_gate(ang_feat).chunk(2, dim=-1)
        e_next = (e_cur + self.drop(self.edge_upd_out(F.silu(e_in) * e_gate))) * nbr_mask_f

        # 6. Full-Rank 128D Multiplicative Continuous-Filter + Persistent-Edge Triple-Stat Readout
        has_nbr = nbr_mask.any(dim=2, keepdim=True).to(dtype)
        if self.s_center_gate is not None:
            c_gate = 1.0 + torch.tanh(self.s_center_gate(s)).unsqueeze(2)
            e_val_raw = (s_nbr * c_gate * phi_val + self.edge_to_val(e_next)) * nbr_mask_f
            e_val_env = e_val_raw * envelope
            agg_sum = e_val_env.sum(dim=2) * self.inv_sqrt_k
            # Smooth C^1 log-envelope bias on attention logits keeps full value amplitude inside plateau
            logits = (
                self.edge_to_logit(e_next).float() + torch.log(envelope.float().clamp(min=1e-4))
            ).masked_fill(~nbr_mask.unsqueeze(-1), -1e4)
            alpha = F.softmax(logits, dim=2).to(dtype) * nbr_mask.to(dtype).unsqueeze(-1)
            agg_attn = torch.einsum("bnkh,bnkhd->bnhd", alpha, e_val_raw.view(B, N, K, 4, self.d_geo // 4)).reshape(B, N, self.d_geo)
            agg_max = e_val_env.masked_fill(~nbr_mask.unsqueeze(-1), -1e4).amax(dim=2) * has_nbr
        else:
            # Smooth C^1 envelope applied EXACTLY ONCE here for node aggregation
            e_val = (s_nbr * phi_val + self.edge_to_val(e_next)) * envelope  # (B, N, K, d_geo=128!)
            agg_sum = e_val.sum(dim=2) * self.inv_sqrt_k
            logits = self.edge_to_logit(e_next).float().masked_fill(~nbr_mask.unsqueeze(-1), -1e4)
            alpha = F.softmax(logits, dim=2).to(dtype) * nbr_mask.to(dtype).unsqueeze(-1)
            agg_attn = torch.einsum("bnkh,bnkhd->bnhd", alpha, e_val.view(B, N, K, 4, self.d_geo // 4)).reshape(B, N, self.d_geo)
            agg_max = e_val.masked_fill(~nbr_mask.unsqueeze(-1), -1e4).amax(dim=2) * has_nbr

        # ONE batched cuBLAS GEMM for ALL 4 orders' on-site multipole invariants
        u_m = torch.matmul(m_next, self.m_U_weight.to(dtype))  # (B, N, 4, 9, 12)
        v_m = torch.matmul(m_next, self.m_V_weight.to(dtype))
        onsite_norm = torch.sqrt((v_m.float() * v_m.float()).sum(dim=-2) + 1e-8).to(dtype).reshape(B, N, self.total_c)
        onsite_dot = (u_m.float() * v_m.float()).sum(dim=-2).to(dtype).reshape(B, N, self.total_c)

        node_in = torch.cat([agg_sum, agg_attn, agg_max, onsite_norm, onsite_dot], dim=-1)
        s_delta = self.drop(self.node_fuse(node_in))
        node_sum = s + agg_sum + s_delta
        if qeq_node is not None:
            node_sum = node_sum + qeq_node
        if self.u_to_node is not None:
            node_sum = node_sum + self.drop(self.u_to_node(self.u_norm(u_next))).unsqueeze(1)
        # Direct linear continuous-filter skip (s + agg_sum) + multipole/attention correction s_delta
        dh_ent = self.s_out_proj(self.out_norm(node_sum)) * self.res_scale.to(dtype)

        delta_tok = torch.gather(dh_ent.to(in_dtype), 1, safe_id_exp) * has_ent_f
        return delta_tok, e_next, m_next, u_next

    def compute_attn_bias(
        self,
        e_next: Tensor,
        nbr_idx: Tensor,
        nbr_mask: Tensor,
        envelope: Tensor,
        ent_valid: Tensor,
        leaf_ent: Tensor,
        target_dtype: torch.dtype,
    ) -> Optional[Tensor]:
        """
        Compute live supercell-invariant 3D edge-to-SDPA attention bias (B, H, S, S).

        Exact m-fold supercell-invariant convex mixture in FP32:
            w_{i,k} = env_{i,k} / sum_{k'} env_{i,k'}
            S_{i,j,h} = sum_{k: j_k = j} w_{i,k} * exp(6 * tanh(b_{i,k,h} / 6))
            B_{i,j,h} = log((1 - g_h) + g_h * N_valid * S_{i,j,h})
        where g_h = 0.9999 * sigmoid(alpha_h). Non-spatial tokens (leaf_ent < 0)
        strictly receive 0.0 bias.
        """
        if self.edge_to_attn_bias is None:
            return None
        B, N, K, _ = e_next.shape
        H = self.n_heads
        S = leaf_ent.size(1)
        if N == 0:
            return None
        with torch.amp.autocast("cuda", enabled=False):
            b_nk = 6.0 * torch.tanh(self.edge_to_attn_bias(e_next.float()) / 6.0)  # (B, N, K, H)
            env_f = envelope.float() * nbr_mask.float().unsqueeze(-1)              # (B, N, K, 1)
            w_ik = env_f / env_f.sum(dim=2, keepdim=True).clamp(min=1e-6)          # (B, N, K, 1)
            mass_nk = w_ik * torch.exp(b_nk)                                       # (B, N, K, H)
            safe_nbr = nbr_idx.clamp(0, N - 1).long()
            mass_nn = torch.zeros(B, N, N, H, device=e_next.device, dtype=torch.float32)
            mass_nn.scatter_add_(2, safe_nbr.unsqueeze(-1).expand(B, N, K, H), mass_nk)
            g_h = 0.9999 * torch.sigmoid(self.attn_bias_alpha.float()).view(1, 1, 1, H)
            n_valid = ent_valid.float().sum(dim=1).clamp(min=1.0).view(B, 1, 1, 1)
            B_nn = torch.log((1.0 - g_h) + g_h * n_valid * mass_nn)                # (B, N, N, H)

            valid_leaf = (leaf_ent >= 0) & (leaf_ent < N)                          # (B, S)
            safe_leaf = leaf_ent.clamp(0, N - 1).long()                            # (B, S)
            b_idx_s = torch.arange(B, device=e_next.device).unsqueeze(1)
            B_sn = B_nn[b_idx_s, safe_leaf]                                        # (B, S, N, H)
            B_ss = torch.gather(
                B_sn, 2, safe_leaf.unsqueeze(1).unsqueeze(-1).expand(B, S, S, H)
            )                                                                      # (B, S, S, H)
            pair_valid = valid_leaf.unsqueeze(2) & valid_leaf.unsqueeze(1)         # (B, S, S)
            B_ss = B_ss.masked_fill(~pair_valid.unsqueeze(-1), 0.0)
        return B_ss.permute(0, 3, 1, 2).contiguous().to(target_dtype)


