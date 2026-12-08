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

    def set_target_scaler(self, shift: float, scale: float) -> None:
        """设置训练集目标分布仿射标定参数 (shift, scale)。"""
        self.decode_head.set_target_scaler(shift=shift, scale=scale)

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
                
        # Transformer 主干在外层 autocast 下运行
        out = self.transformer(x_emb, padding_mask=padding_mask,
                               bias_indices=bias_indices)
        return out
        
    def compute_loss(self, 
                     out: Tensor, 
                     batched_leaves: List[List[LeafNode]], 
                     target_masks: List[Dict[int, Any]]) -> Tensor:
        """
        计算损失。
        target_masks: 长度为 B 的列表。
                      每个元素是一个 dict: {token_idx: (truth_val, truth_type)}
        """
        device = out.device

        num_reprs = []
        num_targets = []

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

                elif truth_type == "boolean":
                    bool_reprs.append(mask_repr)
                    bool_targets.append(1.0 if truth_val else 0.0)

                elif truth_type == "string":
                    str_reprs.append(mask_repr)
                    str_targets.append(truth_val)

        losses = []
        zero_loss_term = torch.tensor(0.0, device=device)

        if num_reprs:
            num_reprs_t = torch.stack(num_reprs, dim=0)
            targets_t = torch.tensor(num_targets, dtype=torch.float32, device=device)

            if self.config.numeric_loss == "iqr_l1":
                z_preds = self.decode_head.predict_number_normalized(num_reprs_t)
                shift = self.decode_head.target_shift.float()
                scale_iqr = self.decode_head.target_scale.float()
                z_true = (targets_t - shift) / scale_iqr
                per_sample = F.l1_loss(z_preds, z_true, reduction="none")
                losses.append(per_sample.mean())

            elif self.config.numeric_loss == "iqr_smooth_l1":
                z_preds = self.decode_head.predict_number_normalized(num_reprs_t)
                shift = self.decode_head.target_shift.float()
                scale_iqr = self.decode_head.target_scale.float()
                z_true = (targets_t - shift) / scale_iqr
                per_sample = F.smooth_l1_loss(
                    z_preds, z_true, beta=self.config.iqr_smooth_beta, reduction="none"
                )
                losses.append(per_sample.mean())

            elif self.config.numeric_loss == "iqr_robust_l1":
                z_preds = self.decode_head.predict_number_normalized(num_reprs_t)
                log_sigma = self.decode_head.predict_log_sigma(num_reprs_t)
                shift = self.decode_head.target_shift.float()
                scale_iqr = self.decode_head.target_scale.float()
                z_true = (targets_t - shift) / scale_iqr
                per_sample = (
                    math.sqrt(2.0) * torch.abs(z_preds - z_true) * torch.exp(-log_sigma)
                    + log_sigma
                )
                losses.append(per_sample.mean())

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

        if str_reprs:
            preds_t = self.decode_head.predict_string(torch.stack(str_reprs, dim=0))  # (N_str, lm_dim)
            with torch.no_grad():
                targets_t = self.frozen_lm.encode(str_targets)  # (N_str, lm_dim)
            y = torch.ones(len(str_reprs), device=device)
            losses.append(F.cosine_embedding_loss(preds_t, targets_t, y, reduction="mean"))
            
        if losses:
            # ⚠️ 待修:此处对 num/bool/str 三类 loss 做 unweighted mean,
            # 不按各类型的样本数加权。matbench 全是数值,只走 numeric loss,问题不显;
            # 混合列 tabular 任务会出现 "1 条 num + 100 条 str" 等权的不平衡。
            # 修复方向:按各类型实际样本数加权,或改为对所有 token 做 per-sample 平均。
            return sum(losses) / len(losses) + zero_loss_term
        return torch.tensor(0.0, device=device, requires_grad=True)
