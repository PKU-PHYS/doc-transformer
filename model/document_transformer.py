import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Tuple, Dict, Any, Optional

from config import ModelConfig
from .json_parser import LeafNode
from .frozen_lm import FrozenLM
from .token_embedding import TokenEmbedding
from .transformer import GlobalTransformer
from .decode_head import DecodeHead

class DocumentTransformer(nn.Module):
    def __init__(self, config: ModelConfig, frozen_lm: FrozenLM):
        super().__init__()
        self.config = config
        self.frozen_lm = frozen_lm
        
        self.token_embedder = TokenEmbedding(config)
        self.transformer = GlobalTransformer(config)
        self.decode_head = DecodeHead(config)
        if config.multi_mask_k > 1:
            self.mask_query_offsets = nn.Parameter(torch.randn(config.multi_mask_k, config.d_model) * 0.05)
        else:
            self.mask_query_offsets = None
        self._last_multi_mask_state = None

    def set_target_scaler(self, shift: float, scale: float) -> None:
        """设置训练集目标分布仿射标定参数 (shift, scale)。"""
        self.decode_head.set_target_scaler(shift=shift, scale=scale)

    def set_target_mode(self, mode_value: float, mode_fraction: float, is_lower_boundary: bool = True) -> None:
        """设置训练集经验众数统计量（用于 quantile_crps / tobit_l1 自动众数机制，严格无验证/测试泄露）。"""
        self.decode_head.set_target_mode(
            mode_value=mode_value,
            mode_fraction=mode_fraction,
            is_lower_boundary=is_lower_boundary,
        )

    def set_hl_gauss_bounds(self, u_min: float, u_max: float) -> None:
        """设置辅助 HL-Gauss 分桶边界（asinh(z) 空间，仅训练集拟合）。"""
        self.decode_head.set_hl_gauss_bounds(u_min=u_min, u_max=u_max)

    def forward(self, 
                batched_leaves: List[List[LeafNode]], 
                padding_mask: Tensor,
                bias_indices: Optional[Dict[str, Tensor]] = None) -> Tensor:
        """
        batched_leaves: batch 中每个样本的叶子节点列表
        padding_mask: (B, max_len)
        bias_indices: Dict[str, Tensor]，每个 value 为 (B, max_len, max_len) 的结构关系信号
        """
        B = len(batched_leaves)
        device = padding_mask.device
        max_len = padding_mask.size(1)
        
        x_emb = torch.zeros((B, max_len, self.config.d_model), device=device)
        
        # 嵌入阶段关闭 autocast：手动张量赋值与 BF16 不兼容
        with torch.amp.autocast('cuda', enabled=False):
            # 展平整个 batch 的 leaves，一次性通过 token_embedder
            all_leaves = []
            batch_offsets = []  # (batch_idx, start_in_flat, count)
            for b, leaves in enumerate(batched_leaves):
                if leaves:
                    start = len(all_leaves)
                    all_leaves.extend(leaves)
                    batch_offsets.append((b, start, len(leaves)))
            
            if all_leaves:
                # 单次调用处理全部 leaves（内部已按类型分组批量化）
                all_embs = self.token_embedder(all_leaves, self.frozen_lm)
                # scatter 回 (B, max_len, d_model)
                for b, start, count in batch_offsets:
                    x_emb[b, :count, :] = all_embs[start:start + count]
                
        # Stochastic Input Leaf Dropout (仅训练时对非 [MASK]、非 <PAD> 叶子生效，防止捷径过拟合)
        eff_padding_mask = padding_mask
        if self.training and self.config.leaf_drop_prob > 0.0 and eff_padding_mask is not None:
            drop_mask = torch.rand((B, max_len), device=device) < self.config.leaf_drop_prob
            # 保护所有 [MASK] 叶子和每个样本至少保留非空上下文
            protect = eff_padding_mask.clone()
            for b, leaves in enumerate(batched_leaves):
                for idx, leaf in enumerate(leaves):
                    if leaf.value_type == "mask":
                        protect[b, idx] = True
            eff_padding_mask = eff_padding_mask | (drop_mask & ~protect)

        # Transformer 主干在外层 autocast 下运行
        self._last_multi_mask_state = None
        K = self.config.multi_mask_k
        if K > 1 and self.mask_query_offsets is not None:
            # 检测每个样本是否恰有 1 个 [MASK] 叶子；若满足则展开为 K 个互斥全深度查询
            mask_positions = []
            valid_single_mask = True
            for b, leaves in enumerate(batched_leaves):
                mpos = [idx for idx, lf in enumerate(leaves) if lf.value_type == "mask"]
                if len(mpos) != 1:
                    valid_single_mask = False
                    break
                mask_positions.append(mpos[0])
            if valid_single_mask and B > 0:
                extra_k = K - 1
                S_ext = max_len + extra_k
                offsets = self.mask_query_offsets.to(x_emb.dtype)  # (K, D)
                b_idx = torch.arange(B, device=device)
                mpos_t = torch.tensor(mask_positions, dtype=torch.long, device=device)
                base_mask_emb = x_emb[b_idx, mpos_t]  # (B, D)

                x_ext = torch.cat(
                    [x_emb, base_mask_emb.unsqueeze(1).expand(B, extra_k, -1) + offsets[1:].unsqueeze(0)],
                    dim=1,
                )
                x_ext = x_ext.clone()
                x_ext[b_idx, mpos_t] = base_mask_emb + offsets[0].unsqueeze(0)

                if eff_padding_mask is not None:
                    ext_pad = torch.cat(
                        [eff_padding_mask, torch.zeros(B, extra_k, dtype=torch.bool, device=device)],
                        dim=1,
                    )
                else:
                    ext_pad = None

                # 扩展 bias_indices：复制原 [MASK] 行列到附加查询位，保持完全一致的树/关系偏置
                bi_ext = None
                if bias_indices is not None:
                    bi_ext = {}
                    for name, val in bias_indices.items():
                        if name in (
                            "spatial_pair_feats", "spatial_dual_feats", "spatial_entity_valid",
                            "spatial_nbr_idx", "spatial_nbr_vec", "spatial_nbr_mask",
                        ):
                            bi_ext[name] = val
                        elif name == "leaf_entity_id":
                            bi_ext[name] = F.pad(val, (0, extra_k), value=-1)
                        elif val.ndim == 3 and val.size(1) == max_len and val.size(2) == max_len:
                            # (B, S, S) -> (B, S+extra_k, S+extra_k)
                            row_m = val[b_idx, mpos_t, :]  # (B, S)
                            col_m = val[b_idx, :, mpos_t]  # (B, S)
                            diag_m = val[b_idx, mpos_t, mpos_t]  # (B,)
                            full = torch.zeros(B, S_ext, S_ext, dtype=val.dtype, device=val.device)
                            full[:, :max_len, :max_len] = val
                            full[:, max_len:, :max_len] = row_m.unsqueeze(1).expand(B, extra_k, max_len)
                            full[:, :max_len, max_len:] = col_m.unsqueeze(2).expand(B, max_len, extra_k)
                            full[:, max_len:, max_len:] = diag_m.view(B, 1, 1).expand(B, extra_k, extra_k)
                            bi_ext[name] = full
                        else:
                            bi_ext[name] = val

                # 构造互斥注意力屏蔽：附加查询之间互不可见、附加查询不可见主查询、上下文不可见附加查询
                extra_bias = torch.zeros(B, 1, S_ext, S_ext, device=device, dtype=torch.float32)
                extra_bias[:, 0, :, max_len:] = -1e9
                extra_idx = torch.arange(max_len, S_ext, device=device)
                extra_bias[:, 0, extra_idx, extra_idx] = 0.0
                extra_bias[b_idx, 0, max_len:, mpos_t] = -1e9

                out_ext = self.transformer(
                    x_ext, padding_mask=ext_pad, bias_indices=bi_ext, extra_attn_bias=extra_bias
                )
                q0 = out_ext[b_idx, mpos_t].unsqueeze(1)  # (B, 1, D)
                q_rest = out_ext[:, max_len:, :]          # (B, K-1, D)
                self._last_multi_mask_state = (mask_positions, torch.cat([q0, q_rest], dim=1))
                return out_ext[:, :max_len, :]

        out = self.transformer(x_emb, padding_mask=eff_padding_mask,
                               bias_indices=bias_indices)
        return out
        
    def compute_loss(self, 
                     out: Tensor, 
                     batched_leaves: List[List[LeafNode]], 
                     target_masks: List[Dict[int, Any]],
                     hl_gauss_weight_override: Optional[float] = None) -> Tensor:
        """
        计算损失。
        target_masks: 长度为 B 的列表。
                      每个元素是一个 dict: {token_idx: (truth_val, truth_type)}
        """
        device = out.device

        num_reprs = []
        num_targets = []
        num_batch_indices = []

        bool_reprs = []
        bool_targets = []

        str_reprs = []
        str_targets = []

        for b, masks in enumerate(target_masks):
            for idx, (truth_val, truth_type) in masks.items():
                mask_repr = out[b, idx]  # (d_model,)

                if truth_type == "number":
                    num_reprs.append(mask_repr)
                    num_targets.append(float(truth_val))
                    num_batch_indices.append((b, idx))

                elif truth_type == "boolean":
                    bool_reprs.append(mask_repr)
                    bool_targets.append(1.0 if truth_val else 0.0)

                elif truth_type == "string":
                    str_reprs.append(mask_repr)
                    str_targets.append(truth_val)

        losses = []
        loss_weights = []
        zero_loss_term = torch.tensor(0.0, device=device)

        if num_reprs:
            num_reprs_t = torch.stack(num_reprs, dim=0)
            targets_t = torch.tensor(num_targets, dtype=torch.float32, device=device)

            # Check if native full-depth Multi-Query [MASK]_1..[MASK]_K state matches this batch
            mk_reprs = None
            if self.config.multi_mask_k > 1 and self._last_multi_mask_state is not None:
                mpos_list, all_mk = self._last_multi_mask_state
                if all(b < len(mpos_list) and idx == mpos_list[b] for b, idx in num_batch_indices):
                    mk_reprs = torch.stack([all_mk[b] for b, _ in num_batch_indices], dim=0)  # (N, K, D)

            if self.config.numeric_loss == "quantile_crps":
                if mk_reprs is not None:
                    num_loss = self.decode_head.compute_quantile_crps_loss(
                        mk_reprs, targets_t, is_multiquery=True
                    )
                else:
                    num_loss = self.decode_head.compute_quantile_crps_loss(
                        num_reprs_t, targets_t, is_multiquery=False
                    )
                losses.append(num_loss)
                loss_weights.append(len(num_reprs))

            elif self.config.numeric_loss in ("iqr_l1", "iqr_smooth_l1", "iqr_robust_l1", "tobit_l1"):
                shift = self.decode_head.target_shift.float()
                scale_iqr = self.decode_head.target_scale.float()
                z_true = (targets_t - shift) / scale_iqr

                def _tobit_or_smooth_l1(z_pred: Tensor, z_tgt: Tensor, is_mode_mask: Optional[Tensor]) -> Tensor:
                    if self.config.numeric_loss == "tobit_l1" and is_mode_mask is not None:
                        z_mode = self.decode_head.mode_z.float()
                        z_eff_mode = torch.maximum(z_pred, z_mode)
                        z_eff_nonmode = z_mode + F.leaky_relu(z_pred - z_mode, negative_slope=0.05)
                        z_eff = torch.where(is_mode_mask, z_eff_mode, z_eff_nonmode)
                        return F.smooth_l1_loss(
                            z_eff, z_tgt, beta=self.config.iqr_smooth_beta, reduction="none"
                        )
                    if self.config.numeric_loss == "iqr_l1":
                        return F.l1_loss(z_pred, z_tgt, reduction="none")
                    return F.smooth_l1_loss(
                        z_pred, z_tgt, beta=self.config.iqr_smooth_beta, reduction="none"
                    )

                tobit_is_mode = None
                if self.config.numeric_loss == "tobit_l1" and bool(self.decode_head.mode_active.item()):
                    tobit_is_mode = (targets_t - self.decode_head.mode_value.float()).abs() <= 1e-6

                if mk_reprs is not None and self.config.numeric_loss in ("iqr_l1", "iqr_smooth_l1", "tobit_l1"):
                    # Full-depth Multi-Query [MASK]_K: independent loss per member across all L layers
                    z_preds_k = self.decode_head.predict_number_normalized_multiquery(mk_reprs)  # (N, K)
                    z_true_k = z_true.unsqueeze(-1).expand_as(z_preds_k)
                    is_m_k = tobit_is_mode.unsqueeze(-1).expand_as(z_preds_k) if tobit_is_mode is not None else None
                    num_loss = _tobit_or_smooth_l1(z_preds_k, z_true_k, is_m_k).mean()
                elif self.config.decode_head_type == "tabm" and self.config.numeric_loss in ("iqr_l1", "iqr_smooth_l1", "tobit_l1"):
                    # TabM (ICLR 2025): independent loss per implicit ensemble member, NEVER loss-of-mean
                    z_preds_k = self.decode_head.predict_number_normalized_multi(num_reprs_t)  # (N, K)
                    z_true_k = z_true.unsqueeze(-1).expand_as(z_preds_k)
                    is_m_k = tobit_is_mode.unsqueeze(-1).expand_as(z_preds_k) if tobit_is_mode is not None else None
                    num_loss = _tobit_or_smooth_l1(z_preds_k, z_true_k, is_m_k).mean()
                elif self.config.numeric_loss in ("iqr_l1", "iqr_smooth_l1", "tobit_l1"):
                    z_preds = self.decode_head.predict_number_normalized(num_reprs_t)
                    num_loss = _tobit_or_smooth_l1(z_preds, z_true, tobit_is_mode).mean()
                else:
                    z_preds = self.decode_head.predict_number_normalized(num_reprs_t)
                    log_sigma = self.decode_head.predict_log_sigma(num_reprs_t)
                    per_sample = (
                        math.sqrt(2.0) * torch.abs(z_preds - z_true) * torch.exp(-log_sigma)
                        + log_sigma
                    )
                    num_loss = per_sample.mean()

                eff_hl_w = (
                    self.config.hl_gauss_weight
                    if hl_gauss_weight_override is None
                    else float(hl_gauss_weight_override)
                )
                if eff_hl_w > 0.0 and self.decode_head.hl_gauss_head is not None:
                    hl_loss = self.decode_head.compute_hl_gauss_loss(num_reprs_t, z_true)
                    num_loss = num_loss + eff_hl_w * hl_loss
                losses.append(num_loss)
                loss_weights.append(len(num_reprs))

            elif self.config.numeric_loss in ("huber", "l1"):
                preds_t = self.decode_head.predict_number(num_reprs_t)
                # 尾数空间 Loss：用真实值的量级 2^E 归一化 pred 和 target
                # clamp E 到 [E_min, E_max] 控制 scale 范围：
                #   E_min=0 → 小值/零值 scale=1，不放大梯度
                #   E_max=4 → 大值 scale≤16，适度归一化
                _, e_true = torch.frexp(targets_t)
                e_clamped = e_true.clamp(
                    self.config.loss_exponent_min,
                    self.config.loss_exponent_max,
                )
                scale = torch.pow(2.0, e_clamped.float())
                m_pred = preds_t / scale
                m_true = targets_t / scale
                s = self.config.loss_compression_scale
                k = self.config.loss_scale_power
                pred_loss_space = torch.arcsinh(m_pred / s) * s
                true_loss_space = torch.arcsinh(m_true / s) * s
                if self.config.numeric_loss == "huber":
                    per_sample = F.huber_loss(
                        pred_loss_space,
                        true_loss_space,
                        delta=self.config.numeric_huber_delta,
                        reduction="none",
                    )
                else:
                    per_sample = F.l1_loss(
                        pred_loss_space,
                        true_loss_space,
                        reduction="none",
                    )
                # scale^k 量级补偿：k=0 无补偿, k=1 均匀梯度, k>1 偏重大值
                if k != 0:
                    per_sample = per_sample * torch.pow(scale, k)
                losses.append(per_sample.mean())
                loss_weights.append(len(num_reprs))
            else:
                raise ValueError(f"Unknown numeric_loss: {self.config.numeric_loss!r}")

            # ── 零值分类 loss（独立于主 loss，detach 阻断梯度回流 backbone）──
            if self.config.use_zero_head:
                zero_logits = self.decode_head.predict_is_zero(num_reprs_t.detach())
                zero_labels = (targets_t.abs() < self.config.zero_threshold).float()
                # 非零样本加权：惩罚误杀（把非零判为零）
                sample_weights = torch.where(
                    zero_labels == 1.0,
                    torch.ones_like(zero_labels),
                    torch.full_like(zero_labels, self.config.zero_neg_weight),
                )
                zero_loss_term = F.binary_cross_entropy_with_logits(
                    zero_logits, zero_labels, weight=sample_weights, reduction="mean"
                )

        if bool_reprs:
            preds_t = self.decode_head.predict_boolean(torch.stack(bool_reprs, dim=0))
            targets_t = torch.tensor(bool_targets, dtype=torch.float32, device=device)
            losses.append(F.binary_cross_entropy_with_logits(preds_t, targets_t, reduction="mean"))
            loss_weights.append(len(bool_reprs))

        if str_reprs:
            preds_t = self.decode_head.predict_string(torch.stack(str_reprs, dim=0))  # (N_str, lm_dim)
            with torch.no_grad():
                targets_t = self.frozen_lm.encode(str_targets)  # (N_str, lm_dim)
            y = torch.ones(len(str_reprs), device=device)
            losses.append(F.cosine_embedding_loss(preds_t, targets_t, y, reduction="mean"))
            loss_weights.append(len(str_reprs))
            
        if losses:
            total_w = float(sum(loss_weights))
            weighted = sum(l * (w / total_w) for l, w in zip(losses, loss_weights))
            return weighted + zero_loss_term
        return torch.tensor(0.0, device=device, requires_grad=True)

    def predict_masked_numbers(
        self, out: Tensor, sample_mask_pairs: List[Tuple[int, int]]
    ) -> Tensor:
        """
        统一数值预测接口，自动兼容单 [MASK] 与全深度多查询 [MASK]_1..[MASK]_K 集成。
        sample_mask_pairs: List of (sample_idx, mask_pos)
        """
        if not sample_mask_pairs:
            return torch.zeros(0, device=out.device, dtype=torch.float32)
        if self.config.multi_mask_k > 1 and self._last_multi_mask_state is not None:
            mpos_list, all_mk = self._last_multi_mask_state
            if all(b < len(mpos_list) and pos == mpos_list[b] for b, pos in sample_mask_pairs):
                mk_batch = torch.stack([all_mk[b] for b, _ in sample_mask_pairs], dim=0)
                if self.config.numeric_loss == "quantile_crps":
                    return self.decode_head.predict_number_quantile_crps(mk_batch, is_multiquery=True)
                return self.decode_head.predict_number_multiquery(mk_batch)
        repr_batch = torch.stack([out[b, pos] for b, pos in sample_mask_pairs], dim=0)
        if self.config.numeric_loss == "quantile_crps":
            return self.decode_head.predict_number_quantile_crps(repr_batch, is_multiquery=False)
        return self.decode_head.predict_number(repr_batch)
