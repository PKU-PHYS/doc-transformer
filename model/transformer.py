import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List, Tuple
from torch import Tensor
from config import ModelConfig
from .spatial import (
    SpatialGeometryEncoder,
    PeriodicFrameSpatialAttention,
    DUAL_PAIR_DIM,
    GEO_MIXER_RAD_DIM,
    MULTIPOLE_MAX_M,
    MULTIPOLE_C,
    GeoRadialBasisEncoder,
    EquivariantGeoMixerLayer,
    MultipoleRadialEncoder,
    MultipoleEdgeMixerLayer,
    precompute_split_ewald_context,
    precompute_reverse_edge_slots,
)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (FP32 internal accumulation for BF16 safety)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


def _param_free_rmsnorm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free RMSNorm for AttnRes depth keys so layer norms don't hijack softmax."""
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _param_free_group_rmsnorm(x: Tensor, n_heads: int = 1, eps: float = 1e-6) -> Tensor:
    """Per-head parameter-free RMSNorm for MHAR depth keys (identical to _param_free_rmsnorm when n_heads=1)."""
    if n_heads <= 1:
        return _param_free_rmsnorm(x, eps=eps)
    B, S, D = x.shape
    xg = x.view(B, S, n_heads, D // n_heads).float()
    xg = xg * torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xg.to(x.dtype).view(B, S, D)


def _sinkhorn_knopp_log(logits: Tensor, iters: int = 10) -> Tensor:
    """
    Numerically stable log-space Sinkhorn-Knopp projection onto the Birkhoff polytope
    of doubly stochastic matrices (DeepSeek mHC, Dec 2025 / Jan 2026).
    Input/Output: (..., N, N) -> strictly non-negative, every row & column sums to 1.
    """
    log_m = logits.float()
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class MHCSublayerRouter(nn.Module):
    """
    DeepSeek Manifold-Constrained Hyper-Connections (mHC) router for one sublayer.

    Maintains N parallel residual streams X ∈ R^{B × S × N × D}:
      - H_pre  ∈ R_+^{B × S × N}    (softmax convex read weights across streams)
      - H_post ∈ R_+^{B × S × N}    (2 * sigmoid non-negative write weights, init=1.0)
      - H_res  ∈ B_N^{B × S × N × N} (doubly stochastic via log-space Sinkhorn-Knopp, init≈I)
    Exact identity-preserving initialization at step 0 guarantees PreNorm-grade stability.
    """
    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 10):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.in_norm = RMSNorm(d_model)
        # Dynamic input-dependent routing projection (zero-initialized for exact step-0 identity)
        self.dyn_proj = nn.Linear(d_model, n_streams + n_streams + n_streams * n_streams, bias=False)
        nn.init.zeros_(self.dyn_proj.weight)

        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        # Static biases: uniform read, unit write (2*sigmoid(0)=1), near-identity doubly stochastic residual
        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        eye_bias = torch.eye(n_streams) * 6.0 - (1.0 - torch.eye(n_streams)) * 2.0
        self.b_res = nn.Parameter(eye_bias)

    def read(self, streams: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        streams: (B, S, N, D)
        Returns: (h_in: (B, S, D), H_post: (B, S, N), H_res: (B, S, N, N))
        """
        B, S, N, D = streams.shape
        x_summary = self.in_norm(streams.mean(dim=2))  # (B, S, D)
        dyn = self.dyn_proj(x_summary)                 # (B, S, 2N + N^2)
        d_pre, d_post, d_res = torch.split(dyn, [N, N, N * N], dim=-1)

        pre_logits = (self.alpha_pre * d_pre + self.b_pre).float()
        h_pre = F.softmax(pre_logits, dim=-1).to(streams.dtype)  # (B, S, N)

        post_logits = (self.alpha_post * d_post + self.b_post).float()
        h_post = (2.0 * torch.sigmoid(post_logits)).to(streams.dtype)  # (B, S, N)

        res_logits = (self.alpha_res * d_res.view(B, S, N, N) + self.b_res).float()
        h_res = _sinkhorn_knopp_log(res_logits, iters=self.sinkhorn_iters).to(streams.dtype)  # (B, S, N, N)

        h_in = torch.einsum("bsn,bsnd->bsd", h_pre, streams)
        return h_in, h_post, h_res

    @staticmethod
    def write(streams: Tensor, sublayer_out: Tensor, h_post: Tensor, h_res: Tensor) -> Tensor:
        """Mix parallel streams via doubly-stochastic H_res and write sublayer output via H_post."""
        mixed = torch.einsum("bsnm,bsmd->bsnd", h_res, streams)
        return mixed + h_post.unsqueeze(-1) * sublayer_out.unsqueeze(2)


class DropPath(nn.Module):
    """Per-sample Stochastic Depth."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x * mask / keep_prob


class DepthAttnMix(nn.Module):
    """
    Vectorized Attention Residuals / Multi-Head Attention Residuals (Kimi AttnRes / MHAR 2026).

    Computes content-dependent depth-wise softmax attention over preceding sources
    `[v_0, v_1, ..., v_{m-1}]` using zero-initialized pseudo-queries `w_m` and pre-normalized
    parameter-free RMSNorm keys. Fully vectorized via einsum (zero Python inner loop).
    When n_heads > 1, each channel group independently routes across depth.
    """
    def __init__(self, d_model: int, n_heads: int = 1):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by attn_res_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.query = nn.Parameter(torch.zeros(n_heads, self.head_dim))

    def forward(self, sources: List[Tensor], keys: List[Tensor]) -> Tensor:
        M = len(sources)
        if M == 1:
            return sources[0]
        B, S, D = sources[0].shape
        G, gd = self.n_heads, self.head_dim
        k_stack = torch.stack(keys, dim=0).view(M, B, S, G, gd)
        v_stack = torch.stack(sources, dim=0).view(M, B, S, G, gd)
        q = self.query.to(k_stack.dtype)
        logits = torch.einsum("mbsgd,gd->mbsg", k_stack, q).float()
        weights = F.softmax(logits, dim=0).to(v_stack.dtype)
        out = torch.einsum("mbsg,mbsgd->bsgd", weights, v_stack)
        return out.reshape(B, S, D)


class SwiGLU(nn.Module):
    """Gated bilinear FFN: W_down(Dropout(SiLU(W_gate(x)) * W_up(x)))."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # Parameter-matched hidden dim (~2/3 d_ff, rounded to multiple of 64 for Tensor Cores)
        hidden = max(64, int(round((2.0 * d_ff / 3.0) / 64.0) * 64))
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class PairUpdateBlock(nn.Module):
    """
    Lightweight AlphaFold3-style Pairformer update for JSON graphs:
      1. Token-to-Pair outer bilinear update: z_ij += W_o(a_i * b_j)
      2. Gated Triangle Multiplication (2-hop transitive relational composition):
         z_ij += W_t(Norm(sum_k p_l(i,k) * p_r(j,k) / sqrt(valid_len)))
    Strictly padding-invariant via valid_mask and per-sample sqrt(valid_len).
    """
    def __init__(self, d_model: int, pair_dim: int = 32, rank: int = 16, tri_dim: int = 16):
        super().__init__()
        self.x_norm = RMSNorm(d_model)
        self.outer_a = nn.Linear(d_model, rank, bias=False)
        self.outer_b = nn.Linear(d_model, rank, bias=False)
        self.outer_proj = nn.Linear(rank, pair_dim, bias=True)
        nn.init.zeros_(self.outer_proj.weight)
        nn.init.zeros_(self.outer_proj.bias)

        self.tri_norm = RMSNorm(pair_dim)
        self.tri_l = nn.Linear(pair_dim, tri_dim, bias=False)
        self.tri_lg = nn.Linear(pair_dim, tri_dim, bias=True)
        self.tri_r = nn.Linear(pair_dim, tri_dim, bias=False)
        self.tri_rg = nn.Linear(pair_dim, tri_dim, bias=True)
        self.tri_out_norm = RMSNorm(tri_dim)
        self.tri_out = nn.Linear(tri_dim, pair_dim, bias=True)
        nn.init.zeros_(self.tri_out.weight)
        nn.init.zeros_(self.tri_out.bias)

    def forward(self, z: Tensor, x: Tensor, padding_mask: Optional[Tensor] = None) -> Tensor:
        B, S, _ = x.shape
        xn = self.x_norm(x)
        a = self.outer_a(xn)  # (B, S, r)
        b = self.outer_b(xn)  # (B, S, r)
        z = z + self.outer_proj(a.unsqueeze(2) * b.unsqueeze(1))

        zn = self.tri_norm(z)
        p_l = torch.sigmoid(self.tri_lg(zn)) * self.tri_l(zn)  # (B, S, S, C_t)
        p_r = torch.sigmoid(self.tri_rg(zn)) * self.tri_r(zn)  # (B, S, S, C_t)
        if padding_mask is not None:
            valid_k = (~padding_mask).to(z.dtype).view(B, 1, S, 1)
            p_l = p_l * valid_k
            p_r = p_r * valid_k
            norm_denom = (~padding_mask).sum(dim=1).clamp_min(1).float().sqrt().view(B, 1, 1, 1).to(z.dtype)
        else:
            norm_denom = math.sqrt(max(S, 1))
        tri = torch.einsum("bikc,bjkc->bijc", p_l, p_r) / norm_denom
        z = z + self.tri_out(self.tri_out_norm(tri))
        return z


class ModernDocEncoderLayer(nn.Module):
    """
    Modern Document Transformer layer (2025-2026 LLM architecture best practices):
      - Pre-RMSNorm
      - Native F.scaled_dot_product_attention with 4D (B, H, S, S) structural bias mask
      - Optional per-head QK-Norm (RMSNorm on Q and K)
      - Optional Differential Attention (Microsoft Research ICLR Oral): A_1 - lambda * A_2
      - Optional Gated Attention (Position G1, NeurIPS 2025 Best Paper): Y' = SDPA * sigmoid(X W_g)
      - Optional Value Residual (ResFormer): mixes current V with Layer-0 V_0
      - SwiGLU FFN
      - Optional Stochastic Depth (DropPath)
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        use_qk_norm: bool = True,
        use_qk_temp: bool = False,
        use_gated_attn: bool = True,
        use_diff_attn: bool = False,
        use_value_residual: bool = False,
        spatial_pv_dim: int = 0,
        spatial_pv_entity_norm: bool = False,
        use_geo_mixer: bool = False,
        use_multipole_mixer: bool = False,
        geo_d_geo: int = 128,
        geo_d_vec: int = 64,
        geo_d_edge: int = 32,
        geo_rad_dim: int = GEO_MIXER_RAD_DIM,
        geo_center_gate: bool = False,
        geo_global_readout: bool = False,
        geo_use_qeq: bool = False,
        geo_qeq_channels: int = 12,
        geo_use_split_ewald: bool = False,
        geo_use_attn_bias: bool = False,
        geo_use_rev_edge: bool = False,
        layer_idx: int = 0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        if use_diff_attn:
            assert n_heads % 2 == 0, f"use_diff_attn requires even n_heads, got {n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_qk_norm = use_qk_norm
        self.use_gated_attn = use_gated_attn
        self.use_diff_attn = use_diff_attn
        self.use_value_residual = use_value_residual and (layer_idx > 0)
        self.attn_dropout_p = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

        if use_qk_temp:
            # Learnable per-head log-temperature (zero-init -> exact 1.0x initial scale, SDPA-native)
            self.qk_log_temp = nn.Parameter(torch.zeros(n_heads))
        else:
            self.qk_log_temp = None

        if use_diff_attn:
            hp = n_heads // 2
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
            self.lambda_q1 = nn.Parameter(torch.zeros(hp, self.head_dim).normal_(std=0.1))
            self.lambda_k1 = nn.Parameter(torch.zeros(hp, self.head_dim).normal_(std=0.1))
            self.lambda_q2 = nn.Parameter(torch.zeros(hp, self.head_dim).normal_(std=0.1))
            self.lambda_k2 = nn.Parameter(torch.zeros(hp, self.head_dim).normal_(std=0.1))
            self.diff_norm = RMSNorm(2 * self.head_dim)
        else:
            self.lambda_init = 0.0
            self.diff_norm = None

        if use_gated_attn:
            # Position G1 (NeurIPS 2025 Best Paper): query-dependent head-specific sigmoid gate
            self.attn_gate = nn.Linear(d_model, d_model, bias=True)
            nn.init.normal_(self.attn_gate.weight, std=0.02)
            nn.init.constant_(self.attn_gate.bias, 1.0)
        else:
            self.attn_gate = None

        if self.use_value_residual:
            # sigmoid(-1.5) ≈ 0.18 initial blend from Layer-0 V_0
            self.v_res_logit = nn.Parameter(torch.full((n_heads,), -1.5))
        else:
            self.v_res_logit = None

        if spatial_pv_dim > 0:
            # Pure-Transformer Factorized Pair-Value Injection:
            # contracts exact attention weights alpha_{h,i,j} with compact entity edge state e_{e(i),e(j)}
            self.spatial_pv_proj = nn.Linear(n_heads * spatial_pv_dim, d_model, bias=False)
            nn.init.zeros_(self.spatial_pv_proj.weight)
            self.spatial_pv_entity_norm = bool(spatial_pv_entity_norm)
            if self.spatial_pv_entity_norm:
                # softplus(-2.25) ≈ 0.10 initial confidence threshold tau_h per head
                self.spatial_pv_tau = nn.Parameter(torch.full((n_heads,), -2.25))
            else:
                self.spatial_pv_tau = None
        else:
            self.spatial_pv_proj = None
            self.spatial_pv_entity_norm = False
            self.spatial_pv_tau = None

        if use_multipole_mixer:
            self.multipole_mixer = MultipoleEdgeMixerLayer(
                d_model=d_model,
                d_geo=geo_d_geo,
                d_edge=geo_d_edge,
                rad_dim=geo_rad_dim,
                dropout=dropout,
                center_gate=geo_center_gate,
                global_readout=geo_global_readout,
                use_qeq=geo_use_qeq,
                qeq_channels=geo_qeq_channels,
                use_split_ewald=geo_use_split_ewald,
                n_heads=n_heads,
                use_attn_bias=geo_use_attn_bias,
                use_rev_edge=geo_use_rev_edge,
            )
            self.geo_mixer = None
            self.drop_path_geo = DropPath(drop_path)
        elif use_geo_mixer:
            self.multipole_mixer = None
            self.geo_mixer = EquivariantGeoMixerLayer(
                d_model=d_model,
                d_geo=geo_d_geo,
                d_vec=geo_d_vec,
                rad_dim=GEO_MIXER_RAD_DIM,
            )
            self.drop_path_geo = DropPath(drop_path)
        else:
            self.multipole_mixer = None
            self.geo_mixer = None
            self.drop_path_geo = None

        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_dropout = nn.Dropout(dropout)
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop_path2 = DropPath(drop_path)

    def attn_sublayer(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor] = None,
        v0: Optional[Tensor] = None,
        spatial_ctx: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tensor]:
        B, S, D = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.norm1(x)

        qkv = self.qkv(h).reshape(B, S, 3, H, hd)
        q, k, v = qkv.unbind(dim=2)  # each (B, S, H, hd)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)  # (B, H, S, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.qk_log_temp is not None:
            q = q * torch.exp(self.qk_log_temp.float().clamp(-2.0, 3.0)).view(1, H, 1, 1).to(q.dtype)

        v_raw = v
        if self.use_value_residual and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).view(1, H, 1, 1).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)

        sdpa_mask = attn_mask.to(q.dtype) if attn_mask is not None else None
        drop_p = self.attn_dropout_p if self.training else 0.0
        if self.spatial_pv_proj is not None and spatial_ctx is not None and not self.use_diff_attn:
            # 100% Pure-Transformer Attention + Factorized Spatial Pair-Value Injection (zero sidecar GNN)
            edge_state, leaf_ent = spatial_ctx  # (B, N, N, C_e), (B, S) int16
            scores = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
            if sdpa_mask is not None:
                scores = scores + sdpa_mask
            attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
            attn_d = F.dropout(attn, p=drop_p, training=self.training) if drop_p > 0.0 else attn
            y = torch.matmul(attn_d, v).transpose(1, 2).contiguous().reshape(B, S, D)

            N = edge_state.size(1)
            if N > 0:
                has_ent = (leaf_ent >= 0) & (leaf_ent < N)  # (B, S)
                if has_ent.any():
                    safe_id = leaf_ent.clamp(0, N - 1).long()  # (B, S)
                    # Aggregate attention over keys belonging to each spatial entity n: (B, H, S, N)
                    attn_m = attn_d * has_ent.view(B, 1, 1, S).to(attn_d.dtype)
                    attn_to_ent = torch.zeros(B, H, S, N, device=x.device, dtype=attn_d.dtype)
                    attn_to_ent.scatter_add_(3, safe_id.view(B, 1, 1, S).expand(B, H, S, S), attn_m)
                    if self.spatial_pv_entity_norm:
                        # Conditional entity-normalized distribution: alpha_{i->n} / (m_i + tau_h)
                        # Prevents global-softmax dilution on variable-N or descriptor-heavy documents.
                        mass = attn_to_ent.float().sum(dim=-1, keepdim=True)
                        tau = F.softplus(self.spatial_pv_tau.float()).view(1, H, 1, 1)
                        attn_to_ent = (attn_to_ent.float() / (mass + tau + 1e-6)).to(attn_d.dtype)
                    # Contract with query entity's edge rows (B, S, N, C_e) -> (B, S, H, C_e)
                    b_idx = torch.arange(B, device=x.device).view(B, 1)
                    e_q = edge_state[b_idx, safe_id].to(attn_to_ent.dtype)
                    pv = torch.einsum("bhsn,bsnc->bshc", attn_to_ent, e_q)
                    pv = pv * has_ent.view(B, S, 1, 1).to(pv.dtype)
                    y = y + self.spatial_pv_proj(pv.reshape(B, S, H * edge_state.size(-1)))
        elif self.use_diff_attn:
            Hp = H // 2
            q1, q2 = q[:, 0::2], q[:, 1::2]
            k1, k2 = k[:, 0::2], k[:, 1::2]
            v_pair = v.transpose(1, 2).contiguous().view(B, S, Hp, 2 * hd).transpose(1, 2)
            if sdpa_mask is not None and sdpa_mask.size(1) == H:
                m1, m2 = sdpa_mask[:, 0::2], sdpa_mask[:, 1::2]
            else:
                m1 = m2 = sdpa_mask
            y1 = F.scaled_dot_product_attention(q1, k1, v_pair, attn_mask=m1, dropout_p=drop_p)
            y2 = F.scaled_dot_product_attention(q2, k2, v_pair, attn_mask=m2, dropout_p=drop_p)
            lam_1 = torch.exp((self.lambda_q1.float() * self.lambda_k1.float()).sum(dim=-1).clamp(-8.0, 8.0))
            lam_2 = torch.exp((self.lambda_q2.float() * self.lambda_k2.float()).sum(dim=-1).clamp(-8.0, 8.0))
            lam_d = (lam_1 - lam_2 + self.lambda_init).to(y1.dtype).view(1, Hp, 1, 1)
            y = self.diff_norm(y1 - lam_d * y2) * (1.0 - self.lambda_init)
            y = y.transpose(1, 2).contiguous().reshape(B, S, D)
        else:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                dropout_p=drop_p,
            )
            y = y.transpose(1, 2).contiguous().reshape(B, S, D)

        if self.attn_gate is not None:
            gate = torch.sigmoid(self.attn_gate(h))
            y = y * gate

        out = self.drop_path1(self.resid_dropout(self.proj(y)))
        return out, v_raw

    def ffn_sublayer(self, x: Tensor) -> Tensor:
        return self.drop_path2(self.resid_dropout(self.ffn(self.norm2(x))))

    def forward(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor] = None,
        v0: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        attn_out, v_raw = self.attn_sublayer(x, attn_mask=attn_mask, v0=v0)
        x = x + attn_out
        x = x + self.ffn_sublayer(x)
        return x, v_raw


class StructuralBiasEncoder(nn.Module):
    """
    可扩展的 attention bias 编码器，支持任意数量的结构关系信号。

    每个信号要么是:
      - "category": 离散类别 → nn.Embedding(num_classes, out_heads) 查表
      - "continuous": 整数值 → sinusoidal + Linear(encoding_dim, out_heads) 投影

    当 num_layers=1（默认共享模式）时，out_heads = num_heads，返回 (B*H, T, T)。
    当 num_layers>1（每层独立偏置模式）时，out_heads = num_layers * num_heads，
    共享一次正弦基底计算并一次投影出所有层的偏置，返回 (L, B, H, T, T)。

    所有信号的 per-head bias 独立计算后线性相加。

    扩展方式：在初始化时调用 register_category / register_continuous，
    新信号无需修改 forward，只需在调用方传入对应的 (B, T, T) 张量。
    """
    def __init__(self, num_heads: int, encoding_dim: int = 32, num_layers: int = 1):
        super().__init__()
        self.num_heads = num_heads
        self.encoding_dim = encoding_dim
        self.num_layers = num_layers
        self.out_dim = num_heads * num_layers
        self._encoders = nn.ModuleDict()
        self._kinds: Dict[str, str] = {}          # name -> "category"/"continuous"
        self._enabled: Dict[str, bool] = {}       # 消融实验开关

    def register_category(self, name: str, num_classes: int):
        emb = nn.Embedding(num_classes, self.out_dim)
        nn.init.zeros_(emb.weight)                # 零初始化，训练初期 bias ≡ 0
        self._encoders[name] = emb
        self._kinds[name] = "category"
        self._enabled[name] = True

    def register_continuous(self, name: str):
        proj = nn.Linear(self.encoding_dim, self.out_dim)
        nn.init.zeros_(proj.weight)
        nn.init.zeros_(proj.bias)
        self._encoders[name] = proj
        self._kinds[name] = "continuous"
        self._enabled[name] = True

    def set_enabled(self, name: str, enabled: bool):
        """消融实验：运行时打开/关闭某个信号，无需重训。"""
        self._enabled[name] = enabled

    def _sinusoidal_encode(self, levels: Tensor) -> Tensor:
        """levels: 任意形状整数张量 → (..., encoding_dim)

        归一化到 ‖b‖²=1：sinusoidal 基底 ‖b‖² = half（每个频率 sin²+cos²=1），
        固定基底 + 线性投影下输出空间有效 lr ∝ ‖b‖²+1，会把该信号隐式放大 ~(half+1)×。
        缩放到单位范数使其有效 lr 与 category(Embedding) 同量级，消除隐藏自由度。
        proj 为零初始化，故无需 init 补偿（初始输出恒为 0）。
        """
        half = self.encoding_dim // 2
        div_term = torch.exp(
            torch.arange(half, device=levels.device, dtype=torch.float32)
            * (-math.log(10000.0) / half)
        )
        pos = levels.unsqueeze(-1).float()  # (..., 1)
        pe = torch.zeros(*levels.shape, self.encoding_dim, device=levels.device)
        pe[..., 0::2] = torch.sin(pos * div_term)
        pe[..., 1::2] = torch.cos(pos * div_term)
        return pe * (half ** -0.5)

    def forward(self, target_dtype: Optional[torch.dtype] = None, **signals: Tensor) -> Tensor:
        """
        Args:
            target_dtype: optional dtype (e.g. bf16 under autocast) to accumulate bias signals
                directly in low precision and cut peak structural bias VRAM by 2x.
            **signals: {name: (B, T, T) int/long tensor}，name 必须已注册
        Returns:
            num_layers == 1: (B*H, T, T) float，全部启用信号的 per-head 贡献之和
            num_layers > 1:  (L, B, H, T, T) float，每层独立的 per-head 贡献之和
        """
        total = None
        for name, value in signals.items():
            if name not in self._encoders:
                continue
            if not self._enabled.get(name, True):
                continue
            module = self._encoders[name]
            if self._kinds[name] == "category":
                indices = value.long().clamp(0, module.num_embeddings - 1)
                contrib = module(indices)                            # (B,T,T,L*H)
            else:
                contrib = module(self._sinusoidal_encode(value))     # (B,T,T,L*H)
            if target_dtype is not None and contrib.dtype != target_dtype:
                contrib = contrib.to(target_dtype)
            total = contrib if total is None else total + contrib
        if total is None:
            # 所有信号被禁用时返回零张量
            B, T = next(iter(signals.values())).shape[:2]
            device = next(iter(signals.values())).device
            total = torch.zeros(B, T, T, self.out_dim, device=device, dtype=target_dtype or torch.float32)
        B, T, _, _ = total.shape
        H = self.num_heads
        if self.num_layers == 1:
            # [B, T, T, H] → [B, H, T, T] → [B*H, T, T]
            return total.permute(0, 3, 1, 2).reshape(B * H, T, T)
        # [B, T, T, L, H] → [L, B, H, T, T]
        return total.view(B, T, T, self.num_layers, H).permute(3, 0, 4, 1, 2).contiguous()


class GlobalTransformer(nn.Module):
    """
    Document Transformer 主干。

    - 兼容模式 (use_modern_block=False): 包装标准 nn.TransformerEncoder，保留原有行为。
    - 现代模式 (use_modern_block=True): RMSNorm + SwiGLU + QK-Norm + Gated Attention
      + 可选 Per-Layer Structural Bias + Value Residual + Full AttnRes + DropPath。
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.use_modern_block = config.use_modern_block
        self.per_layer_bias = config.per_layer_structural_bias
        self.use_value_residual = config.use_value_residual
        self.use_attn_res = config.use_attn_res
        self.attn_res_blocks = config.attn_res_blocks
        self.attn_res_heads = config.attn_res_heads
        self.use_mhc = config.use_mhc and config.use_modern_block
        self.mhc_streams = config.mhc_streams
        if self.use_mhc and self.use_attn_res:
            raise ValueError("use_mhc and use_attn_res are mutually exclusive residual routing mechanisms.")
        self.use_pairformer = config.use_pairformer and config.use_modern_block
        self.pair_dim = config.pair_dim
        self.n_registers = config.n_registers if config.use_modern_block else 0
        self.n_layers = config.n_layers
        self.n_heads = config.n_heads
        self.bias_joined_group = config.bias_joined_group
        self.use_spatial = config.use_spatial and config.use_modern_block
        self.spatial_mode = config.spatial_mode if self.use_spatial else "pair"
        self.use_spatial_pure_attn = (
            config.use_spatial_pure_attn and self.use_spatial and self.spatial_mode in ("pair", "dual_space")
        )

        # Structural bias 编码器
        if self.use_pairformer:
            # Pairformer 模式：先编码为 (B, S, S, pair_dim) 初始边表征（小随机初始化以激活首步梯度）
            self.bias_encoder = StructuralBiasEncoder(
                num_heads=config.pair_dim,
                encoding_dim=config.bias_encoding_dim,
                num_layers=1,
            )
        else:
            bias_layers = config.n_layers if self.per_layer_bias else 1
            self.bias_encoder = StructuralBiasEncoder(
                num_heads=config.n_heads,
                encoding_dim=config.bias_encoding_dim,
                num_layers=bias_layers,
            )
        self.bias_encoder.register_category("is_group_fork", num_classes=2)
        if config.bias_discrete_depths:
            self.bias_encoder.register_category("first_diff", num_classes=config.bias_discrete_depth_bins)
            self.bias_encoder.register_category("tree_dist", num_classes=config.bias_discrete_depth_bins)
        else:
            self.bias_encoder.register_continuous("first_diff")
            self.bias_encoder.register_continuous("tree_dist")
        if config.bias_same_parent:
            self.bias_encoder.register_category("same_parent", num_classes=2)
        if config.bias_shared_group_depth:
            if config.bias_discrete_depths:
                self.bias_encoder.register_category(
                    "shared_group_depth",
                    num_classes=config.bias_discrete_depth_bins,
                )
            else:
                self.bias_encoder.register_continuous("shared_group_depth")
        if config.bias_same_path_template:
            self.bias_encoder.register_category("same_path_template", num_classes=2)
        if config.bias_value_type_pair:
            self.bias_encoder.register_category("value_type_pair", num_classes=16)
        if config.bias_same_string_value:
            self.bias_encoder.register_category("same_string_value", num_classes=2)
        if config.bias_joined_group:
            self.bias_encoder.register_category("joined_group", num_classes=2)

        # Apply config-driven enable flags
        self.bias_encoder.set_enabled("is_group_fork", config.bias_is_group_fork)
        self.bias_encoder.set_enabled("first_diff", config.bias_first_diff)
        self.bias_encoder.set_enabled("tree_dist", config.bias_tree_dist)
        if config.bias_same_parent:
            self.bias_encoder.set_enabled("same_parent", True)
        if config.bias_shared_group_depth:
            self.bias_encoder.set_enabled("shared_group_depth", True)
        if config.bias_same_path_template:
            self.bias_encoder.set_enabled("same_path_template", True)
        if config.bias_value_type_pair:
            self.bias_encoder.set_enabled("value_type_pair", True)
        if config.bias_same_string_value:
            self.bias_encoder.set_enabled("same_string_value", True)
        if config.bias_joined_group:
            self.bias_encoder.set_enabled("joined_group", True)

        if self.use_pairformer:
            # Non-zero small init on pair features so zero-init pair_to_bias receives gradient at step 0
            for mod in self.bias_encoder._encoders.values():
                nn.init.normal_(mod.weight, std=0.05)

        if self.use_modern_block:
            self.emb_norm = RMSNorm(config.d_model)
            if self.n_registers > 0:
                self.register_tokens = nn.Parameter(torch.randn(1, self.n_registers, config.d_model) * 0.02)
                # Zero-initialized per-layer per-head register attention biases
                self.reg_to_tok_bias = nn.Parameter(torch.zeros(config.n_layers, 1, config.n_heads, self.n_registers, 1))
                self.tok_to_reg_bias = nn.Parameter(torch.zeros(config.n_layers, 1, config.n_heads, 1, self.n_registers))
                self.reg_to_reg_bias = nn.Parameter(torch.zeros(config.n_layers, 1, config.n_heads, self.n_registers, self.n_registers))
            else:
                self.register_tokens = None
            dpr = [
                config.drop_path_rate * i / max(1, config.n_layers - 1)
                for i in range(config.n_layers)
            ]
            mp_rad_dim = 36 if config.spatial_radial_mode == "plateau" else GEO_MIXER_RAD_DIM
            self.layers = nn.ModuleList([
                ModernDocEncoderLayer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    use_qk_norm=config.use_qk_norm,
                    use_qk_temp=config.use_qk_temp,
                    use_gated_attn=config.use_gated_attn,
                    use_diff_attn=config.use_diff_attn,
                    use_value_residual=config.use_value_residual,
                    spatial_pv_dim=config.spatial_d_edge if self.use_spatial_pure_attn else 0,
                    spatial_pv_entity_norm=config.use_spatial_entity_norm,
                    use_geo_mixer=(self.use_spatial and self.spatial_mode == "geo_mixer"),
                    use_multipole_mixer=(self.use_spatial and self.spatial_mode == "multipole"),
                    geo_d_geo=config.spatial_d_geo,
                    geo_d_vec=config.spatial_d_vec,
                    geo_d_edge=config.spatial_d_edge_mixer,
                    geo_rad_dim=mp_rad_dim,
                    geo_center_gate=config.spatial_center_gate,
                    geo_global_readout=config.spatial_global_readout,
                    geo_use_qeq=config.spatial_qeq,
                    geo_qeq_channels=config.spatial_qeq_channels,
                    geo_use_split_ewald=config.spatial_split_ewald,
                    geo_use_attn_bias=config.spatial_attn_bias,
                    geo_use_rev_edge=config.spatial_rev_edge,
                    layer_idx=i,
                    drop_path=dpr[i],
                )
                for i in range(config.n_layers)
            ])
            if self.use_pairformer:
                self.pair_norms = nn.ModuleList([RMSNorm(config.pair_dim) for _ in range(config.n_layers)])
                self.pair_to_biases = nn.ModuleList([nn.Linear(config.pair_dim, config.n_heads, bias=False) for _ in range(config.n_layers)])
                for p2b in self.pair_to_biases:
                    nn.init.zeros_(p2b.weight)
                # Update pair state after even layers (0, 2, 4, ...) before last layer
                self.pair_updates = nn.ModuleDict({
                    str(i): PairUpdateBlock(config.d_model, pair_dim=config.pair_dim)
                    for i in range(0, config.n_layers - 1, 2)
                })
            else:
                self.pair_norms = None
                self.pair_to_biases = None
                self.pair_updates = None
            if self.use_attn_res:
                # 2*L sublayers (attn + ffn per layer) + 1 final readout mixer
                self.depth_mixers = nn.ModuleList([
                    DepthAttnMix(config.d_model, n_heads=config.attn_res_heads)
                    for _ in range(2 * config.n_layers + 1)
                ])
            else:
                self.depth_mixers = None
            if self.use_mhc:
                self.mhc_routers = nn.ModuleList([
                    MHCSublayerRouter(
                        config.d_model,
                        n_streams=config.mhc_streams,
                        sinkhorn_iters=config.mhc_sinkhorn_iters,
                    )
                    for _ in range(2 * config.n_layers)
                ])
                self.mhc_readout_logits = nn.Parameter(torch.zeros(config.mhc_streams))
            else:
                self.mhc_routers = None
                self.mhc_readout_logits = None
            if self.use_spatial and self.spatial_mode == "multipole":
                self.spatial_encoder = None
                self.frame_spatial_layers = None
                self.geo_radial_encoder = None
                self.multipole_radial_encoder = MultipoleRadialEncoder(
                    radial_mode=config.spatial_radial_mode
                )
                self.geo_d_vec = 0
                self.geo_d_edge = config.spatial_d_edge_mixer
                if config.spatial_global_readout:
                    self.mp_u_readout_norm = RMSNorm(config.d_model)
                    self.mp_u_readout_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                    self.mp_u_readout_drop = nn.Dropout(config.dropout)
                    nn.init.zeros_(self.mp_u_readout_proj.weight)
                else:
                    self.mp_u_readout_norm = None
                    self.mp_u_readout_proj = None
                    self.mp_u_readout_drop = None
            elif self.use_spatial and self.spatial_mode == "geo_mixer":
                self.spatial_encoder = None
                self.frame_spatial_layers = None
                self.multipole_radial_encoder = None
                self.mp_u_readout_norm = None
                self.mp_u_readout_proj = None
                self.geo_radial_encoder = GeoRadialBasisEncoder()
                self.geo_d_vec = config.spatial_d_vec
                self.geo_d_edge = 0
            elif self.use_spatial and self.spatial_mode == "frame":
                self.spatial_encoder = None
                self.geo_radial_encoder = None
                self.multipole_radial_encoder = None
                self.mp_u_readout_norm = None
                self.mp_u_readout_proj = None
                self.geo_d_vec = 0
                self.geo_d_edge = 0
                self.frame_spatial_layers = nn.ModuleList([
                    PeriodicFrameSpatialAttention(
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                        dropout=config.dropout,
                    )
                    for _ in range(config.n_layers)
                ])
            elif self.use_spatial and self.spatial_mode == "dual_space":
                self.geo_radial_encoder = None
                self.multipole_radial_encoder = None
                self.geo_d_vec = 0
                self.geo_d_edge = 0
                self.spatial_encoder = SpatialGeometryEncoder(
                    d_model=config.d_model,
                    n_layers=config.n_layers,
                    n_heads=config.n_heads,
                    in_dim=DUAL_PAIR_DIM,
                    d_edge=config.spatial_d_edge,
                    d_geo=config.spatial_d_geo,
                    dropout=config.dropout,
                    use_geo_mp=False,
                    use_dynamic_edge=config.use_spatial_dynamic_edge,
                )
                self.frame_spatial_layers = nn.ModuleList([
                    PeriodicFrameSpatialAttention(
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                        dropout=config.dropout,
                    )
                    for _ in range(config.n_layers)
                ])
            elif self.use_spatial:
                self.frame_spatial_layers = None
                self.geo_radial_encoder = None
                self.multipole_radial_encoder = None
                self.geo_d_vec = 0
                self.geo_d_edge = 0
                self.spatial_encoder = SpatialGeometryEncoder(
                    d_model=config.d_model,
                    n_layers=config.n_layers,
                    n_heads=config.n_heads,
                    d_edge=config.spatial_d_edge,
                    d_geo=config.spatial_d_geo,
                    dropout=config.dropout,
                    use_geo_mp=not self.use_spatial_pure_attn,
                    use_dynamic_edge=config.use_spatial_dynamic_edge,
                )
            else:
                self.spatial_encoder = None
                self.frame_spatial_layers = None
                self.geo_radial_encoder = None
                self.multipole_radial_encoder = None
                self.geo_d_vec = 0
                self.geo_d_edge = 0
            self.out_norm = RMSNorm(config.d_model)
        else:
            self.emb_norm = nn.LayerNorm(config.d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.d_ff,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,   # (batch_size, seq_len, d_model)
                norm_first=True     # Pre-LN
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=config.n_layers,
                enable_nested_tensor=False
            )
            self.out_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: Tensor, padding_mask: Tensor = None,
                bias_indices: Dict[str, Tensor] = None,
                extra_attn_bias: Optional[Tensor] = None) -> Tensor:
        """
        x: (B, seq_len, d_model)
        padding_mask: (B, seq_len) Boolean Tensor, True 表示是 <PAD>，会被赋 -inf
        bias_indices: Dict[str, Tensor]，每个 value 为 (B, seq_len, seq_len) 整数张量
        """
        x = self.emb_norm(x)

        has_bias = (bias_indices is not None and len(bias_indices) > 0)
        if (
            has_bias
            and self.bias_joined_group
            and "joined_group" not in bias_indices
            and "shared_group_depth" in bias_indices
            and "same_string_value" in bias_indices
        ):
            with torch.no_grad():
                same_ent = (bias_indices["shared_group_depth"] > 0).to(torch.float32)
                sv_cross = (bias_indices["same_string_value"] > 0).to(torch.float32) * (1.0 - same_ent)
                jg = (
                    (torch.bmm(torch.bmm(same_ent, sv_cross), same_ent) > 0.5) & (same_ent < 0.5)
                ).to(torch.int8)
            bias_indices = {**bias_indices, "joined_group": jg}

        B, S, _ = x.shape
        H = self.n_heads

        if self.use_modern_block:
            R = self.n_registers
            if R > 0:
                reg = self.register_tokens.expand(B, R, -1).to(dtype=x.dtype)
                x = torch.cat([reg, x], dim=1)  # (B, R+S, D)
                if padding_mask is not None:
                    reg_pad = torch.zeros(B, R, dtype=torch.bool, device=x.device)
                    eff_pad = torch.cat([reg_pad, padding_mask], dim=1)  # (B, R+S)
                else:
                    eff_pad = None
            else:
                eff_pad = padding_mask

            # Build 4D additive mask: (B, 1, R+S, R+S) combining padding + optional multi-query exclusion
            pad_bias_4d = None
            if eff_pad is not None:
                pad_bias_4d = eff_pad.view(B, 1, 1, R + S).to(dtype=x.dtype) * (-1e9)
            if extra_attn_bias is not None:
                eb = extra_attn_bias.to(dtype=x.dtype)
                if R > 0:
                    eb = F.pad(eb, (R, 0, R, 0), value=0.0)
                    # Registers must respect the same extra-query exclusion mask as context tokens
                    eb[:, :, :R, R:] = eb[:, :, R:R + 1, R:]
                pad_bias_4d = eb if pad_bias_4d is None else (pad_bias_4d + eb)

            def _expand_for_registers(bias_4d: Optional[Tensor], layer_i: int) -> Optional[Tensor]:
                if R == 0:
                    if bias_4d is None:
                        return pad_bias_4d
                    return bias_4d + pad_bias_4d if pad_bias_4d is not None else bias_4d
                if bias_4d is None:
                    full = torch.zeros(B, H, R + S, R + S, device=x.device, dtype=x.dtype)
                else:
                    full = F.pad(bias_4d, (R, 0, R, 0), value=0.0)
                full[:, :, :R, R:] = self.reg_to_tok_bias[layer_i].to(x.dtype)
                full[:, :, R:, :R] = self.tok_to_reg_bias[layer_i].to(x.dtype)
                full[:, :, :R, :R] = self.reg_to_reg_bias[layer_i].to(x.dtype)
                return full + pad_bias_4d if pad_bias_4d is not None else full

            # Optional Universal E(3)-Invariant Spatial Geometry Module
            sp_edge_state = None
            sp_entity_valid = None
            sp_leaf_ent = None
            sp_pure_ctx = None
            leaf_geo_biases = None
            pair_feat_key = "spatial_dual_feats" if self.spatial_mode == "dual_space" else "spatial_pair_feats"
            if (
                self.spatial_encoder is not None
                and has_bias
                and pair_feat_key in bias_indices
                and "leaf_entity_id" in bias_indices
            ):
                sp_feats = bias_indices[pair_feat_key]
                if sp_feats.size(1) > 0:
                    sp_entity_valid = bias_indices["spatial_entity_valid"]
                    sp_leaf_ent = bias_indices["leaf_entity_id"]
                    sp_edge_state, leaf_geo_biases = self.spatial_encoder.encode_edges(
                        sp_feats, sp_entity_valid, sp_leaf_ent, target_dtype=x.dtype
                    )
                    if self.use_spatial_pure_attn:
                        ent_full = (
                            F.pad(sp_leaf_ent, (R, 0), value=-1) if R > 0 else sp_leaf_ent
                        )
                        sp_pure_ctx = (sp_edge_state, ent_full)

            use_sidecar_mp = (sp_edge_state is not None) and (not self.use_spatial_pure_attn)
            sp_frame_ctx = None
            if (
                self.frame_spatial_layers is not None
                and has_bias
                and "spatial_nbr_idx" in bias_indices
                and "spatial_nbr_vec" in bias_indices
                and "spatial_nbr_mask" in bias_indices
                and "leaf_entity_id" in bias_indices
            ):
                if bias_indices["spatial_nbr_idx"].size(1) > 0:
                    sp_frame_ctx = (
                        bias_indices["spatial_nbr_idx"],
                        bias_indices["spatial_nbr_vec"],
                        bias_indices["spatial_nbr_mask"],
                        bias_indices["leaf_entity_id"],
                    )

            def _apply_spatial_mp(layer_i: int, h_in: Tensor) -> Tensor:
                if sp_frame_ctx is not None:
                    n_idx, n_vec, n_msk, l_ent = sp_frame_ctx
                    delta_tok = self.frame_spatial_layers[layer_i].forward_tokens(
                        h_in[:, R:, :], n_idx, n_vec, n_msk, l_ent
                    )
                    if R > 0:
                        delta_tok = F.pad(delta_tok, (0, 0, R, 0), value=0.0)
                    return delta_tok
                if not use_sidecar_mp:
                    return 0.0
                delta_tok = self.spatial_encoder.apply_geo_mp(
                    layer_i, h_in[:, R:, :], sp_edge_state, sp_entity_valid, sp_leaf_ent
                )
                if R > 0:
                    delta_tok = F.pad(delta_tok, (0, 0, R, 0), value=0.0)
                return delta_tok

            use_layer_spatial_branch = use_sidecar_mp or (sp_frame_ctx is not None)

            # Universal O(NK) SO(3)-equivariant scalar-vector geometric mixer context (computed ONCE)
            geo_ctx = None
            v_eq = None
            if (
                self.geo_radial_encoder is not None
                and has_bias
                and "spatial_nbr_idx" in bias_indices
                and "spatial_nbr_vec" in bias_indices
                and "spatial_nbr_mask" in bias_indices
                and "leaf_entity_id" in bias_indices
            ):
                nbr_idx_g = bias_indices["spatial_nbr_idx"]
                N_g = nbr_idx_g.size(1)
                if N_g > 0:
                    leaf_ent_g = bias_indices["leaf_entity_id"]
                    has_ent_g = (leaf_ent_g >= 0) & (leaf_ent_g < N_g)
                    if has_ent_g.any():
                        rad_feats_g, unit_dir_g, env_g = self.geo_radial_encoder(
                            bias_indices["spatial_nbr_vec"],
                            bias_indices["spatial_nbr_mask"],
                            target_dtype=x.dtype,
                        )
                        safe_id_g = leaf_ent_g.clamp(0, N_g - 1).long()
                        safe_id_exp_g = safe_id_g.unsqueeze(-1).expand(B, S, x.size(-1))
                        has_ent_f_g = has_ent_g.unsqueeze(-1).to(x.dtype)
                        ent_count_g = torch.zeros(B, N_g, 1, device=x.device, dtype=x.dtype)
                        ent_count_g.scatter_add_(1, safe_id_g.unsqueeze(-1), has_ent_f_g)
                        ent_count_g = ent_count_g.clamp(min=1.0)
                        geo_ctx = (
                            nbr_idx_g,
                            rad_feats_g,
                            unit_dir_g,
                            env_g,
                            safe_id_exp_g,
                            has_ent_f_g,
                            ent_count_g,
                        )
                        v_eq = torch.zeros(
                            B, N_g, 3, self.geo_d_vec, device=x.device, dtype=x.dtype
                        )

            # Universal O(NK) Spherical-Multipole (l=1..4) Edge-Node Mixer context (computed ONCE)
            mp_ctx = None
            mp_leaf_ent = None
            mp_e_state = None
            mp_m_state = None
            mp_u_state = None
            mp_ckpt = False
            if (
                self.multipole_radial_encoder is not None
                and has_bias
                and "spatial_nbr_idx" in bias_indices
                and "spatial_nbr_vec" in bias_indices
                and "spatial_nbr_mask" in bias_indices
                and "leaf_entity_id" in bias_indices
            ):
                nbr_idx_m = bias_indices["spatial_nbr_idx"]
                N_m = nbr_idx_m.size(1)
                K_m = nbr_idx_m.size(2)
                if N_m > 0:
                    leaf_ent_m = bias_indices["leaf_entity_id"]
                    has_ent_m = (leaf_ent_m >= 0) & (leaf_ent_m < N_m)
                    if has_ent_m.any():
                        nbr_mask_m = bias_indices["spatial_nbr_mask"]
                        rad_feats_m, Y_14_m, env_m = self.multipole_radial_encoder(
                            bias_indices["spatial_nbr_vec"],
                            nbr_mask_m,
                            target_dtype=x.dtype,
                        )
                        safe_id_m = leaf_ent_m.clamp(0, N_m - 1).long()
                        safe_id_exp_m = safe_id_m.unsqueeze(-1).expand(B, S, x.size(-1))
                        has_ent_f_m = has_ent_m.unsqueeze(-1).to(x.dtype)
                        ent_count_raw = torch.zeros(B, N_m, 1, device=x.device, dtype=x.dtype)
                        ent_count_raw.scatter_add_(1, safe_id_m.unsqueeze(-1), has_ent_f_m)
                        ent_valid_m = ent_count_raw.squeeze(-1) > 0.5  # (B, N_m) bool
                        ent_count_m = ent_count_raw.clamp(min=1.0)
                        nbr_dist_m = torch.linalg.norm(
                            bias_indices["spatial_nbr_vec"].float(), dim=-1
                        )  # (B, N_m, K_m) fp32
                        ewald_ctx_m = None
                        if (
                            getattr(self.config, "spatial_split_ewald", False)
                            and "spatial_frac_coords" in bias_indices
                            and "spatial_lattice" in bias_indices
                        ):
                            ewald_ctx_m = precompute_split_ewald_context(
                                bias_indices["spatial_frac_coords"],
                                bias_indices["spatial_lattice"],
                                ent_valid_m,
                            )
                        rev_ctx_m = None
                        if getattr(self.config, "spatial_rev_edge", False):
                            rev_ctx_m = precompute_reverse_edge_slots(
                                nbr_idx_m,
                                bias_indices["spatial_nbr_vec"],
                                nbr_mask_m,
                            )
                        mp_leaf_ent = leaf_ent_m
                        mp_ctx = (
                            nbr_idx_m,
                            nbr_mask_m,
                            rad_feats_m,
                            Y_14_m,
                            env_m,
                            safe_id_exp_m,
                            has_ent_f_m,
                            ent_count_m,
                            ent_valid_m,
                            nbr_dist_m,
                            ewald_ctx_m,
                            rev_ctx_m,
                        )
                        mp_e_state = torch.zeros(
                            B, N_m, K_m, self.geo_d_edge, device=x.device, dtype=x.dtype
                        )
                        mp_m_state = torch.zeros(
                            B, N_m, 4, MULTIPOLE_MAX_M, MULTIPOLE_C, device=x.device, dtype=x.dtype
                        )
                        mp_u_state = torch.zeros(B, x.size(-1), device=x.device, dtype=x.dtype)
                        mp_ckpt = bool(self.training and N_m > 64)

            z = None
            layer_masks: Optional[List[Optional[Tensor]]] = None
            if self.use_pairformer:
                if has_bias:
                    # (B*C_p, S, S) -> (B, S, S, C_p)
                    z = self.bias_encoder(target_dtype=x.dtype, **bias_indices).view(B, self.pair_dim, S, S).permute(0, 2, 3, 1).contiguous()
                else:
                    z = torch.zeros(B, S, S, self.pair_dim, device=x.device, dtype=x.dtype)
            else:
                if has_bias:
                    raw_bias = self.bias_encoder(target_dtype=x.dtype, **bias_indices)
                    if self.per_layer_bias:
                        # (L, B, H, S, S)
                        layer_masks = []
                        for i in range(self.n_layers):
                            b_i = raw_bias[i].to(x.dtype)
                            if leaf_geo_biases is not None:
                                b_i = b_i + leaf_geo_biases[i]
                            layer_masks.append(_expand_for_registers(b_i, i))
                    else:
                        shared_4d = raw_bias.view(B, H, S, S).to(x.dtype)
                        layer_masks = []
                        for i in range(self.n_layers):
                            b_i = shared_4d + leaf_geo_biases[i] if leaf_geo_biases is not None else shared_4d
                            layer_masks.append(_expand_for_registers(b_i, i))
                else:
                    layer_masks = [
                        _expand_for_registers(leaf_geo_biases[i] if leaf_geo_biases is not None else None, i)
                        for i in range(self.n_layers)
                    ]

            def _get_layer_mask(layer_i: int) -> Optional[Tensor]:
                if self.use_pairformer:
                    pb = self.pair_to_biases[layer_i](self.pair_norms[layer_i](z)).permute(0, 3, 1, 2)
                    if leaf_geo_biases is not None:
                        pb = pb + leaf_geo_biases[layer_i]
                    base = _expand_for_registers(pb, layer_i)
                else:
                    base = layer_masks[layer_i]
                if (
                    sp_edge_state is not None
                    and self.spatial_encoder is not None
                    and self.spatial_encoder.dynamic_bias_projs is not None
                    and str(layer_i) in self.spatial_encoder.dynamic_bias_projs
                ):
                    dyn_b = self.spatial_encoder.project_dynamic_layer_bias(
                        layer_i, sp_edge_state, sp_leaf_ent, target_dtype=x.dtype
                    )
                    if dyn_b is not None:
                        if R > 0:
                            dyn_b = F.pad(dyn_b, (R, 0, R, 0), value=0.0)
                        base = dyn_b if base is None else (base + dyn_b)
                return base

            v0 = None
            if self.use_mhc:
                # DeepSeek mHC: N parallel residual streams with Sinkhorn-Knopp doubly stochastic mixing
                streams = x.unsqueeze(2).expand(B, R + S, self.mhc_streams, x.size(-1)).contiguous()
                for i, layer in enumerate(self.layers):
                    lmask = _get_layer_mask(i)
                    h_attn, h_post_a, h_res_a = self.mhc_routers[2 * i].read(streams)
                    v_attn, v_raw = layer.attn_sublayer(h_attn, attn_mask=lmask, v0=v0, spatial_ctx=sp_pure_ctx)
                    if use_layer_spatial_branch:
                        v_attn = v_attn + _apply_spatial_mp(i, h_attn)
                    if i == 0:
                        v0 = v_raw
                    streams = MHCSublayerRouter.write(streams, v_attn, h_post_a, h_res_a)

                    h_ffn, h_post_f, h_res_f = self.mhc_routers[2 * i + 1].read(streams)
                    v_ffn = layer.ffn_sublayer(h_ffn)
                    streams = MHCSublayerRouter.write(streams, v_ffn, h_post_f, h_res_f)

                    if self.use_pairformer and str(i) in self.pair_updates:
                        tok_state = streams.mean(dim=2)[:, R:, :]
                        z = self.pair_updates[str(i)](z, tok_state, padding_mask=padding_mask)
                ro_w = F.softmax(self.mhc_readout_logits.float(), dim=0).to(streams.dtype)
                out = torch.einsum("n,bsnd->bsd", ro_w, streams)
            elif self.use_attn_res:
                ar_heads = self.attn_res_heads
                ar_blocks = self.attn_res_blocks
                use_block = ar_blocks > 0
                block_size = max(1, (2 * self.n_layers) // ar_blocks) if use_block else 1
                completed: List[Tensor] = [x]
                completed_keys: List[Tensor] = [_param_free_group_rmsnorm(x, ar_heads)]
                partial: Optional[Tensor] = None

                def _ar_read(mixer_idx: int) -> Tensor:
                    if partial is None:
                        return self.depth_mixers[mixer_idx](completed, completed_keys)
                    return self.depth_mixers[mixer_idx](
                        completed + [partial],
                        completed_keys + [_param_free_group_rmsnorm(partial, ar_heads)],
                    )

                for i, layer in enumerate(self.layers):
                    lmask = _get_layer_mask(i)
                    s_attn = 2 * i
                    h_attn = _ar_read(s_attn)
                    if mp_ctx is not None and layer.multipole_mixer is not None:
                        if mp_ckpt:
                            delta_geo, mp_e_state, mp_m_state, mp_u_state = torch.utils.checkpoint.checkpoint(
                                lambda _x, _e, _m, _u, _l=layer, _i=i: _l.multipole_mixer(_x, _e, _m, _u, mp_ctx, layer_idx=_i),
                                h_attn[:, R:, :], mp_e_state, mp_m_state, mp_u_state,
                                use_reentrant=False,
                            )
                        else:
                            delta_geo, mp_e_state, mp_m_state, mp_u_state = layer.multipole_mixer(
                                h_attn[:, R:, :], mp_e_state, mp_m_state, mp_u_state, mp_ctx, layer_idx=i
                            )
                        delta_geo = layer.drop_path_geo(delta_geo)
                        if R > 0:
                            delta_geo = F.pad(delta_geo, (0, 0, R, 0), value=0.0)
                        h_attn_in = h_attn + delta_geo
                        if layer.multipole_mixer.use_attn_bias and mp_leaf_ent is not None:
                            mp_ab = layer.multipole_mixer.compute_attn_bias(
                                mp_e_state, mp_ctx[0], mp_ctx[1], mp_ctx[4], mp_ctx[8], mp_leaf_ent, target_dtype=x.dtype
                            )
                            if mp_ab is not None:
                                if R > 0:
                                    mp_ab = F.pad(mp_ab, (R, 0, R, 0), value=0.0)
                                lmask = mp_ab if lmask is None else (lmask + mp_ab)
                    elif geo_ctx is not None and layer.geo_mixer is not None:
                        delta_geo, v_eq = layer.geo_mixer(h_attn[:, R:, :], v_eq, geo_ctx)
                        delta_geo = layer.drop_path_geo(delta_geo)
                        if R > 0:
                            delta_geo = F.pad(delta_geo, (0, 0, R, 0), value=0.0)
                        h_attn_in = h_attn + delta_geo
                    else:
                        delta_geo = None
                        h_attn_in = h_attn
                    v_attn, v_raw = layer.attn_sublayer(h_attn_in, attn_mask=lmask, v0=v0, spatial_ctx=sp_pure_ctx)
                    if delta_geo is not None:
                        v_attn = v_attn + delta_geo
                    if use_layer_spatial_branch:
                        v_attn = v_attn + _apply_spatial_mp(i, h_attn)
                    if i == 0:
                        v0 = v_raw
                    if use_block:
                        partial = v_attn if partial is None else (partial + v_attn)
                        if (s_attn + 1) % block_size == 0:
                            completed.append(partial)
                            completed_keys.append(_param_free_group_rmsnorm(partial, ar_heads))
                            partial = None
                    else:
                        completed.append(v_attn)
                        completed_keys.append(_param_free_group_rmsnorm(v_attn, ar_heads))

                    s_ffn = 2 * i + 1
                    h_ffn = _ar_read(s_ffn)
                    v_ffn = layer.ffn_sublayer(h_ffn)
                    if use_block:
                        partial = v_ffn if partial is None else (partial + v_ffn)
                        if (s_ffn + 1) % block_size == 0:
                            completed.append(partial)
                            completed_keys.append(_param_free_group_rmsnorm(partial, ar_heads))
                            partial = None
                    else:
                        completed.append(v_ffn)
                        completed_keys.append(_param_free_group_rmsnorm(v_ffn, ar_heads))

                    if self.use_pairformer and str(i) in self.pair_updates:
                        tok_state = (h_ffn + v_ffn)[:, R:, :]
                        z = self.pair_updates[str(i)](z, tok_state, padding_mask=padding_mask)
                out = _ar_read(2 * self.n_layers)
            else:
                out = x
                for i, layer in enumerate(self.layers):
                    lmask = _get_layer_mask(i)
                    if mp_ctx is not None and layer.multipole_mixer is not None:
                        if mp_ckpt:
                            delta_geo, mp_e_state, mp_m_state, mp_u_state = torch.utils.checkpoint.checkpoint(
                                lambda _x, _e, _m, _u, _l=layer, _i=i: _l.multipole_mixer(_x, _e, _m, _u, mp_ctx, layer_idx=_i),
                                out[:, R:, :], mp_e_state, mp_m_state, mp_u_state,
                                use_reentrant=False,
                            )
                        else:
                            delta_geo, mp_e_state, mp_m_state, mp_u_state = layer.multipole_mixer(
                                out[:, R:, :], mp_e_state, mp_m_state, mp_u_state, mp_ctx, layer_idx=i
                            )
                        delta_geo = layer.drop_path_geo(delta_geo)
                        if R > 0:
                            out = torch.cat([out[:, :R, :], out[:, R:, :] + delta_geo], dim=1)
                        else:
                            out = out + delta_geo
                        if layer.multipole_mixer.use_attn_bias and mp_leaf_ent is not None:
                            mp_ab = layer.multipole_mixer.compute_attn_bias(
                                mp_e_state, mp_ctx[0], mp_ctx[1], mp_ctx[4], mp_ctx[8], mp_leaf_ent, target_dtype=x.dtype
                            )
                            if mp_ab is not None:
                                if R > 0:
                                    mp_ab = F.pad(mp_ab, (R, 0, R, 0), value=0.0)
                                lmask = mp_ab if lmask is None else (lmask + mp_ab)
                    elif geo_ctx is not None and layer.geo_mixer is not None:
                        delta_geo, v_eq = layer.geo_mixer(out[:, R:, :], v_eq, geo_ctx)
                        delta_geo = layer.drop_path_geo(delta_geo)
                        if R > 0:
                            out = torch.cat([out[:, :R, :], out[:, R:, :] + delta_geo], dim=1)
                        else:
                            out = out + delta_geo
                    attn_out, v_raw = layer.attn_sublayer(out, attn_mask=lmask, v0=v0, spatial_ctx=sp_pure_ctx)
                    if use_layer_spatial_branch:
                        attn_out = attn_out + _apply_spatial_mp(i, out)
                    out = out + attn_out
                    out = out + layer.ffn_sublayer(out)
                    if i == 0:
                        v0 = v_raw
                    if (
                        sp_edge_state is not None
                        and self.spatial_encoder is not None
                        and self.spatial_encoder.dynamic_edge_updates is not None
                        and str(i) in self.spatial_encoder.dynamic_edge_updates
                    ):
                        sp_edge_state = self.spatial_encoder.update_edges(
                            i, out[:, R:, :], sp_edge_state, sp_entity_valid, sp_leaf_ent
                        )
                        if sp_pure_ctx is not None:
                            sp_pure_ctx = (sp_edge_state, sp_pure_ctx[1])
                    if self.use_pairformer and str(i) in self.pair_updates:
                        z = self.pair_updates[str(i)](z, out[:, R:, :], padding_mask=padding_mask)
            out_tok = out[:, R:, :]
            if mp_ctx is not None and getattr(self, "mp_u_readout_proj", None) is not None:
                has_any_ent = mp_ctx[8].any(dim=1).to(out_tok.dtype).view(B, 1, 1)
                u_ro = self.mp_u_readout_proj(self.mp_u_readout_norm(mp_u_state.to(out_tok.dtype)))
                if getattr(self, "mp_u_readout_drop", None) is not None:
                    u_ro = self.mp_u_readout_drop(u_ro)
                out_tok = out_tok + u_ro.unsqueeze(1) * has_any_ent
            return self.out_norm(out_tok)

        # ── Legacy nn.TransformerEncoder path ──
        pad_bias_3d = None
        if padding_mask is not None:
            pad_mask_col = padding_mask.unsqueeze(1)          # (B, 1, S)
            pad_bias = pad_mask_col.unsqueeze(1).float() * (-1e9)  # (B, 1, 1, S)
            pad_bias_3d = pad_bias.expand(B, H, S, S).reshape(B * H, S, S).to(x.dtype)

        if self.per_layer_bias:
            raw_bias = self.bias_encoder(**bias_indices) if has_bias else None  # (L, B, H, S, S)
            out = x
            for i, layer in enumerate(self.encoder.layers):
                if raw_bias is not None:
                    src_mask = raw_bias[i].reshape(B * H, S, S).to(x.dtype)
                    if pad_bias_3d is not None:
                        src_mask = src_mask + pad_bias_3d
                elif pad_bias_3d is not None:
                    src_mask = pad_bias_3d
                else:
                    src_mask = torch.zeros(B * H, S, S, device=x.device, dtype=x.dtype)
                out = layer(out, src_mask=src_mask)
            return self.out_norm(out)

        # 构建统一的 float additive mask (B*H, S, S)
        src_mask = torch.zeros(B * H, S, S, device=x.device, dtype=x.dtype)

        if has_bias:
            src_mask = src_mask + self.bias_encoder(**bias_indices)

        if pad_bias_3d is not None:
            src_mask = src_mask + pad_bias_3d

        out = self.encoder(x, mask=src_mask)
        out = self.out_norm(out)
        return out
