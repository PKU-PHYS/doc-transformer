"""训练入口 — 支持表格数据的课程学习训练。

  Stage 0: 少行预热 (n_rows=2-3)
  Stage 1: 中等行数 (n_rows=5-8)
  Stage 2: 多行复杂推断 (n_rows=15-30)

特性：
  - 基于 loss 收敛自动切换阶段 (patience-based)
  - Loss 曲线自动保存为 PNG 图片
  - 定期保存 checkpoint (每 N epochs)
  - 支持 --resume 断点续训，含完整 RNG 状态恢复
"""

import os
import math
import time
import json
import random
import argparse
import functools
from dataclasses import asdict
import torch
import matplotlib
matplotlib.use("Agg")  # 无头模式
import matplotlib.pyplot as plt
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import ModelConfig, TrainConfig, MODEL_PRESETS, ARCH_PRESETS, get_configs
from model.frozen_lm import FrozenLM
from model.document_transformer import DocumentTransformer
from model.muon import HybridMuonAdamW
from data.base import collate_fn
from data.tabular import TabularDataset, TableLoader
from eval import evaluate
# Matbench imports are deferred to main() to avoid import overhead


SEED = 42


def _extract_train_numeric_targets(dataset):
    if hasattr(dataset, "_all_leaves") and hasattr(dataset, "_target_indices"):
        return [
            float(leaves[tidx].value)
            for leaves, tidx in zip(dataset._all_leaves, dataset._target_indices)
            if 0 <= tidx < len(leaves) and leaves[tidx].value_type == "number"
        ]
    elif hasattr(dataset, "loader") and hasattr(dataset.loader, "df") and hasattr(dataset.loader, "target_col"):
        tcol = dataset.loader.target_col
        if tcol in getattr(dataset.loader, "numeric_cols", []):
            return [float(v) for v in dataset.loader.df[tcol].dropna().tolist()]
        return []
    vals = []
    for idx in range(len(dataset)):
        masks = dataset[idx][1]
        for truth_val, truth_type in masks.values():
            if truth_type == "number":
                vals.append(float(truth_val))
    return vals


def fit_train_iqr_scaler(dataset):
    """Fit (median, IQR) strictly on training-split numeric targets (zero val/test leakage)."""
    import numpy as np
    vals = _extract_train_numeric_targets(dataset)
    if not vals:
        return 0.0, 1.0, 0
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    iqr = float(q75 - q25)
    if iqr <= 1e-12:
        std = float(np.std(arr))
        iqr = std if std > 1e-12 else 1.0
    return med, iqr, len(arr)


def fit_train_empirical_mode(dataset):
    """Detect the dominant exact empirical point-mass mode strictly on training targets."""
    import numpy as np
    vals = _extract_train_numeric_targets(dataset)
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    rounded = np.round(arr, decimals=9)
    uniq, counts = np.unique(rounded, return_counts=True)
    top_idx = int(np.argmax(counts))
    mode_val = float(uniq[top_idx])
    mode_frac = float(counts[top_idx]) / float(len(arr))
    return mode_val, mode_frac


def fit_train_hl_gauss_bounds(dataset, med: float, iqr: float):
    """Fit HL-Gauss asinh(z) bin bounds strictly on training-split numeric targets."""
    import numpy as np
    vals = _extract_train_numeric_targets(dataset)
    if not vals:
        return -3.0, 3.0
    arr = np.asarray(vals, dtype=np.float64)
    u = np.arcsinh((arr - med) / max(iqr, 1e-12))
    u_min = float(np.min(u))
    u_max = float(np.max(u))
    span = max(u_max - u_min, 1.0)
    pad = 0.1 * span
    return u_min - pad, u_max + pad


class ModelEMA:
    """Clean single-decay Exponential Moving Average over trainable parameters."""
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {
            name: p.detach().clone().float()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self._backup = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(p.detach().float(), 1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module):
        self._backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))

    @torch.no_grad()
    def restore(self, model: torch.nn.Module):
        if self._backup is None:
            return
        for name, p in model.named_parameters():
            if name in self._backup:
                p.data.copy_(self._backup[name])
        self._backup = None


def set_seed(seed: int):
    """设置所有随机源的种子，确保完全可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 强制 cuDNN 使用确定性算法（会略微降速 ~5%）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_states() -> dict:
    """捕获所有随机源的状态，用于 checkpoint 保存。"""
    states = {
        "python_rng": random.getstate(),
        "torch_rng": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda_rng"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: dict):
    """从 checkpoint 恢复所有随机源的状态。"""
    if "python_rng" in states:
        random.setstate(states["python_rng"])
    if "torch_rng" in states:
        # set_rng_state 要求 CPU ByteTensor；checkpoint 可能被 map_location 移到了 GPU
        torch.random.set_rng_state(states["torch_rng"].cpu().byte())
    if "cuda_rng" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu().byte() for s in states["cuda_rng"]])


def plot_loss_curves(all_logs: dict, save_dir: str):
    """绘制所有 Stage 的 loss 曲线并保存为 PNG。"""
    os.makedirs(save_dir, exist_ok=True)

    # ── 分阶段子图 ──
    fig, axes = plt.subplots(1, len(all_logs), figsize=(6 * len(all_logs), 5))
    if len(all_logs) == 1:
        axes = [axes]

    _PALETTE = ["#9C27B0", "#4CAF50", "#2196F3", "#FF9800", "#E91E63", "#00BCD4"]

    for idx, (ax, (stage_key, log)) in enumerate(zip(axes, all_logs.items())):
        losses = log["losses"]
        color = _PALETTE[idx % len(_PALETTE)]
        ax.plot(range(1, len(losses) + 1), losses, color=color, linewidth=1.5)
        ax.set_title(f'{log["stage"]}', fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Avg Loss")
        ax.grid(True, alpha=0.3)

        # 标注最低 loss
        if losses:
            min_loss = min(losses)
            min_epoch = losses.index(min_loss) + 1
            ax.annotate(f"min={min_loss:.4f}\nepoch {min_epoch}",
                        xy=(min_epoch, min_loss),
                        fontsize=8, color=color,
                        arrowprops=dict(arrowstyle="->", color=color),
                        xytext=(min_epoch + len(losses) * 0.1, min_loss * 1.2))

    plt.tight_layout()
    path = os.path.join(save_dir, "loss_per_stage.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Loss per stage plot: {path}")

    # ── 全局合并图 ──
    fig, ax = plt.subplots(figsize=(12, 5))
    global_epoch = 0
    stage_boundaries = []

    for idx, (stage_key, log) in enumerate(all_logs.items()):
        losses = log["losses"]
        color = _PALETTE[idx % len(_PALETTE)]
        epochs = list(range(global_epoch + 1, global_epoch + len(losses) + 1))
        ax.plot(epochs, losses, color=color, linewidth=1.5, label=log["stage"])
        stage_boundaries.append(global_epoch)
        global_epoch += len(losses)

    # 阶段分界线
    for boundary in stage_boundaries[1:]:
        ax.axvline(x=boundary + 0.5, color="#999", linestyle="--", alpha=0.5)

    ax.set_title("Training Loss — All Stages", fontsize=14, fontweight="bold")
    ax.set_xlabel("Global Epoch")
    ax.set_ylabel("Avg Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "loss_global.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Global loss plot: {path}")


@torch.no_grad()
def _log_sample_case(model, out, batched_leaves, batched_masks,
                     sample_idx=0, stage_name="", epoch=0, batch_idx=0):
    """诊断输出：展示一个样本的输入、mask、预测值和真实值。"""
    if sample_idx >= len(batched_leaves):
        return

    leaves = batched_leaves[sample_idx]
    masks = batched_masks[sample_idx]

    if not leaves or not masks:
        return

    print(f"\n  {'─'*60}")
    print(f"  🔍 Sample Case [{stage_name}] E{epoch:03d} B{batch_idx:04d}")
    print(f"  {'─'*60}")

    def _format_leaf(i, leaf, is_masked):
        path_str = ".".join(leaf.path)
        marker = "  🎯" if is_masked else ""
        if leaf.value_type == "number":
            val_str = f"{leaf.value:.4g}"
        elif leaf.value_type == "string":
            val_str = f'"{leaf.value[:20]}"' if len(str(leaf.value)) > 20 else f'"{leaf.value}"'
        else:
            val_str = str(leaf.value)
        return f"    [{i:3d}] {path_str:40s} = {val_str:15s} ({leaf.value_type}){marker}"

    # 按 group_ids 分行显示
    print(f"  Leaves ({len(leaves)} tokens):")
    current_group = None
    row_num = -1
    display_limit = min(len(leaves), 30)
    for i in range(display_limit):
        leaf = leaves[i]
        leaf_group = tuple(leaf.group_ids) if leaf.group_ids else ()
        if leaf_group != current_group:
            current_group = leaf_group
            row_num += 1
            print(f"    ── Row {row_num} ──")
        print(_format_leaf(i, leaf, i in masks))
    if len(leaves) > display_limit:
        print(f"    ... ({len(leaves) - display_limit} more tokens)")

    # 推断上下文
    def _find_context(target_leaf, target_idx):
        target_group = set(target_leaf.group_ids)
        args = []
        for i, l in enumerate(leaves):
            if i != target_idx and set(l.group_ids) & target_group:
                args.append(f"[{i}]")
        col_name = target_leaf.path[-1] if target_leaf.path else "?"
        return col_name, args

    # 显示 mask 预测 vs 真实值
    print(f"\n  🎯 Masked predictions ({len(masks)} masks):")
    sample_out = out[sample_idx]

    for idx, (truth_val, truth_type) in masks.items():
        mask_repr = sample_out[idx].unsqueeze(0)
        orig_leaf = leaves[idx]
        col_name, args = _find_context(orig_leaf, idx)

        prefix = f"{col_name}({','.join(args[:5])})=[{idx}]"

        if truth_type == "number":
            pred_raw = model.decode_head.predict_number(mask_repr).item()
            truth_f = float(truth_val)
            err = abs(pred_raw - truth_f)
            rel_err = err / (abs(truth_f) + 1e-8)
            if model.config.use_zero_head:
                zero_logit = model.decode_head.predict_is_zero(mask_repr).item()
                zero_tag = " → 0" if zero_logit > 0 else ""
                print(f"    {prefix} number: pred={pred_raw:12.4f}  true={truth_f:12.4f}  "
                      f"err={err:.4f} ({rel_err:.1%})  zero_logit={zero_logit:.3f}{zero_tag}")
            else:
                print(f"    {prefix} number: pred={pred_raw:12.4f}  true={truth_f:12.4f}  "
                      f"err={err:.4f} ({rel_err:.1%})")
        elif truth_type == "boolean":
            pred_logit = model.decode_head.predict_boolean(mask_repr).item()
            pred_bool = pred_logit > 0
            print(f"    {prefix}   bool: pred={pred_bool} (logit={pred_logit:.3f})  "
                  f"true={truth_val}")
        elif truth_type == "string":
            pred_emb = model.decode_head.predict_string(mask_repr)
            target_emb = model.frozen_lm.encode([truth_val])
            cos_sim = torch.nn.functional.cosine_similarity(pred_emb, target_emb).item()
            print(f"    {prefix} string: cos_sim={cos_sim:.4f}  true=\"{truth_val}\"")

    print(f"  {'─'*60}\n")





class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Groups similar-length documents into batches to eliminate padding waste (~1.5-1.8x speedup)
    while shuffling within mega-buckets and across batches every epoch for SGD/Muon variance."""
    def __init__(self, lengths, batch_size: int, shuffle: bool = True, bucket_mult: int = 16):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.bucket_mult = max(1, int(bucket_mult))

    def __iter__(self):
        n = len(self.lengths)
        if not self.shuffle:
            order = sorted(range(n), key=lambda i: self.lengths[i])
            for i in range(0, n, self.batch_size):
                yield order[i:i + self.batch_size]
            return
        # Shuffle all indices first, partition into mega-buckets, sort within each mega-bucket,
        # slice into length-matched batches, then shuffle batch order.
        indices = torch.randperm(n).tolist()
        mega = self.batch_size * self.bucket_mult
        batches = []
        for start in range(0, n, mega):
            chunk = indices[start:start + mega]
            chunk.sort(key=lambda i: self.lengths[i])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j:j + self.batch_size])
        batch_order = torch.randperm(len(batches)).tolist()
        for bi in batch_order:
            yield batches[bi]

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class PairedQuartileBucketBatchSampler(torch.utils.data.Sampler):
    """Length-matched micro-batches paired across all length quartiles per optimizer step.

    Eliminates both padding waste (each micro-batch comes from a single length quartile)
    and target/complexity batch correlation (each optimizer step accumulates exact
    sample-weighted gradients across all quartiles, matching i.i.d. full-batch gradients
    whenever the model has no BatchNorm).
    """

    def __init__(self, lengths, batch_size: int, n_quartiles: int = 4):
        self.lengths = list(lengths)
        self.batch_size = max(1, int(batch_size))
        self.n_quartiles = max(1, int(n_quartiles))
        self.last_step_plan = []
        self._last_num_mbs = 0

    @property
    def num_optimizer_steps(self) -> int:
        n = len(self.lengths)
        return (n + self.batch_size - 1) // self.batch_size if n > 0 else 0

    def __iter__(self):
        n = len(self.lengths)
        if n == 0:
            self.last_step_plan = []
            self._last_num_mbs = 0
            return iter([])

        n_steps = self.num_optimizer_steps
        q_cnt = min(self.n_quartiles, self.batch_size, n)

        # Random tie-breaking among equal-length documents every epoch
        tie_rank = torch.randperm(n).tolist()
        sorted_idx = sorted(range(n), key=lambda i: (self.lengths[i], tie_rank[i]))

        # Split into Q contiguous length-quartile pools and shuffle within each pool
        pools = []
        for q in range(q_cnt):
            st = (q * n) // q_cnt
            ed = ((q + 1) * n) // q_cnt
            pool = sorted_idx[st:ed]
            if len(pool) > 1:
                perm = torch.randperm(len(pool)).tolist()
                pool = [pool[p] for p in perm]
            pools.append(pool)

        # Build exactly n_steps optimizer steps, each taking a balanced slice from every quartile
        steps = []
        for s in range(n_steps):
            mbs = []
            for pool in pools:
                p_len = len(pool)
                st = (s * p_len) // n_steps
                ed = ((s + 1) * p_len) // n_steps
                if ed > st:
                    mbs.append(pool[st:ed])
            if mbs:
                steps.append(mbs)

        step_order = torch.randperm(len(steps)).tolist()
        ordered_steps = [steps[i] for i in step_order]
        self.last_step_plan = [
            (len(mbs), sum(len(mb) for mb in mbs))
            for mbs in ordered_steps
        ]
        flat_batches = [mb for mbs in ordered_steps for mb in mbs]
        self._last_num_mbs = len(flat_batches)
        return iter(flat_batches)

    def __len__(self) -> int:
        if self._last_num_mbs > 0:
            return self._last_num_mbs
        n = len(self.lengths)
        if n == 0:
            return 0
        q_cnt = min(self.n_quartiles, self.batch_size, n)
        return self.num_optimizer_steps * q_cnt


def train_stage(
    model: DocumentTransformer,
    frozen_lm: FrozenLM,
    stage_name: str,
    dataset,
    max_epochs: int,
    patience: int,
    train_config: TrainConfig,
    model_config: ModelConfig,
    checkpoint_dir: str = "checkpoints",
    writer=None,
    global_step: int = 0,
    checkpoint_interval: int = 5,
    resume_ckpt: dict = None,
    val_dataset=None,
    test_dataset=None,
    eval_test: bool = False,
    eval_test_final_only: bool = False,
    bucket_batching: bool = False,
    paired_bucket_batching: bool = False,
    eval_metric: str = "rmse",
    log_every: int = 50,
    eval_train_every: int = 1,
    sample_every: int = 1,
) -> dict:
    """
    训练单个 Stage，基于 loss plateau 自动结束。

    Args:
        dataset: 数据集实例 (TabularDataset 或 MatbenchDataset)
        max_epochs: 该 Stage 最大 epoch 数上限
        patience: 连续 N 个 epoch loss 不下降则视为收敛
        resume_ckpt: 恢复用的 checkpoint dict

    Returns:
        stage_log: 包含 loss 历史的 dict
    """
    device = train_config.device
    dataset_size = len(dataset)
    print(f"\n{'='*70}")
    print(f"  {stage_name}")
    print(f"  n_rows={getattr(dataset, 'n_rows', 1)}, dataset_size={dataset_size}")
    print(f"  max_epochs={max_epochs}, patience={patience}")
    print(f"{'='*70}\n")

    # weight decay 分组：bias / LayerNorm 等 1-D 参数，以及结构 bias 编码器，统一排除出 weight decay。
    # 1-D 参数（bias、norm 的 γ/β）是标定参数，按惯例不做 weight decay。
    # bias_encoder 整体免 weight decay（参数量极小、本质是加性偏置，正则无意义）。
    # path_encoder.h0 是 GRU 的可学习初始隐状态，本质是加性常数（bias 类），仅因形状为 3-D
    # 而漏过 ndim<=1 判据，显式排除。
    # 注：各编码器的有效学习率差异已在编码器内部用基底归一化（‖b‖²=1）统一处理。
    # 在此干净基线上，整个 bias_encoder 单独成组、施加 structural_bias_lr_mult 倍率：
    # 这是主动选定的工作点（让零初始化的注意力偏置赶在 backbone 锁死前建立），挂在编码器
    # 角色上而非单个信号，保持 schema-agnostic。bias_encoder 同时免 weight decay。
    bias_params, no_decay_params, decay_params, muon_params = [], [], [], []
    spatial_decay_params, spatial_no_decay_params = [], []
    use_muon = (train_config.optimizer == "muon")
    spatial_lr = train_config.spatial_lr
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_spatial_mixer = (
            ".multipole_mixer." in name
            or ".geo_mixer." in name
            or "multipole_radial_encoder" in name
            or "mp_u_readout_" in name
        )
        is_no_decay = (
            p.ndim <= 1
            or name.endswith(".h0")
            or name.endswith(".register_tokens")
            or name == "mask_query_offsets"
            or name.endswith(".mask_query_offsets")
            or "depth_mixers" in name
            or ".b_res" in name
            or ".lambda_" in name
        )
        if "bias_encoder" in name or "pair_to_biases" in name or "edge_to_bias" in name or "dynamic_bias_projs" in name or "reg_to_" in name or "tok_to_reg" in name:
            bias_params.append(p)
        elif spatial_lr is not None and is_spatial_mixer:
            if is_no_decay:
                spatial_no_decay_params.append(p)
            else:
                spatial_decay_params.append(p)
        elif is_no_decay:
            no_decay_params.append(p)
        elif (
            use_muon
            and p.ndim == 2
            and not is_spatial_mixer
            and (
                name.startswith("transformer.layers.")
                or name.startswith("transformer.encoder.")
                or name.startswith("transformer.frame_spatial_layers.")
            )
        ):
            muon_params.append(p)
        else:
            decay_params.append(p)
    param_groups = [
        {"params": decay_params, "weight_decay": train_config.weight_decay, "lr": train_config.lr, "use_muon": False},
        {"params": no_decay_params, "weight_decay": 0.0, "lr": train_config.lr, "use_muon": False},
    ]
    if spatial_decay_params:
        param_groups.append({
            "params": spatial_decay_params,
            "weight_decay": train_config.weight_decay,
            "lr": spatial_lr,
            "use_muon": False,
        })
    if spatial_no_decay_params:
        param_groups.append({
            "params": spatial_no_decay_params,
            "weight_decay": 0.0,
            "lr": spatial_lr,
            "use_muon": False,
        })
    if muon_params:
        param_groups.append({
            "params": muon_params,
            "weight_decay": train_config.weight_decay,
            "lr": train_config.muon_lr,
            "use_muon": True,
        })
    if bias_params:
        param_groups.append({
            "params": bias_params,
            "weight_decay": 0.0,
            "lr": train_config.lr * train_config.structural_bias_lr_mult,
            "use_muon": False,
        })
    if use_muon:
        optimizer = HybridMuonAdamW(param_groups, lr=train_config.lr, betas=train_config.betas)
        sp_info = (
            f", spatial_tensors={len(spatial_decay_params) + len(spatial_no_decay_params)}, spatial_lr={spatial_lr:.2e}"
            if spatial_lr is not None
            else ""
        )
        print(f"  🚀 Optimizer: HybridMuonAdamW (muon_tensors={len(muon_params)}, muon_lr={train_config.muon_lr:.2e}, adam_lr={train_config.lr:.2e}{sp_info})")
    else:
        optimizer = AdamW(param_groups, lr=train_config.lr, betas=train_config.betas)

    ema = ModelEMA(model, decay=train_config.ema_decay) if train_config.ema_decay > 0.0 else None
    if ema is not None:
        print(f"  🌊 ModelEMA enabled (decay={train_config.ema_decay})")
    
    # 预估总步数和 Warmup 步数
    # DataLoader 默认 drop_last=False,len(loader) 是 ceil,这里用 ceil 与之对齐,避免末尾 batch 在 LR=0 下空转
    steps_per_epoch = (dataset_size + train_config.batch_size - 1) // train_config.batch_size
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = min(625, total_steps // 10)  # 固定 1 epoch warmup，不随 max_epochs 膨胀
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=warmup_steps, 
        num_training_steps=total_steps
    )
    
    # BF16 混精度训练 — 提速 ~2x，动态范围与 FP32 相同
    # BF16 的指数位与 FP32 相同 → 无下溢问题 → 不需要 GradScaler
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    if use_amp:
        print(f"  ⚡ BF16 mixed precision enabled (GradScaler disabled — not needed for BF16)")

    # 恢复训练状态
    start_epoch = 0
    best_loss = float("inf")
    patience_counter = 0
    if resume_ckpt is not None:
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if "scaler" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler"])
        if "epoch" in resume_ckpt:
            start_epoch = resume_ckpt["epoch"]
        if "best_loss" in resume_ckpt:
            best_loss = resume_ckpt["best_loss"]
        if "global_step" in resume_ckpt:
            global_step = resume_ckpt["global_step"]
        
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        else:
            resume_steps = start_epoch * steps_per_epoch
            for _ in range(resume_steps):
                scheduler.step()
        if "rng_states" in resume_ckpt:
            set_rng_states(resume_ckpt["rng_states"])
        resumed_lr = optimizer.param_groups[0]["lr"]
        print(f"  🔄 Resumed: epoch={start_epoch}, best_loss={best_loss:.6f}, "
              f"global_step={global_step}, lr={resumed_lr:.2e}")

    stage_log = {
        "stage": stage_name,
        "losses": [],
        "epoch_times": [],
        "best_loss": best_loss,
        "best_val_metric": float("inf"),
        "best_val_epoch": 0,
        "stopped_at_epoch": 0,
        "reason": "",
    }

    _collate = functools.partial(collate_fn, max_tokens=model_config.max_tokens)
    use_length_eval_bucket = bool(bucket_batching or paired_bucket_batching)
    paired_sampler = None
    if paired_bucket_batching and hasattr(dataset, "_all_leaves"):
        train_lengths = [len(lv) for lv in dataset._all_leaves]
        paired_sampler = PairedQuartileBucketBatchSampler(
            train_lengths, train_config.batch_size, n_quartiles=4
        )
        loader = DataLoader(
            dataset,
            batch_sampler=paired_sampler,
            collate_fn=_collate,
            num_workers=train_config.num_workers,
        )
        print(
            f"  📦 Paired 4-quartile micro-batching enabled "
            f"(avg_len={sum(train_lengths)/max(1,len(train_lengths)):.1f}, "
            f"steps/ep={paired_sampler.num_optimizer_steps})"
        )
    elif bucket_batching and hasattr(dataset, "_all_leaves"):
        train_lengths = [len(lv) for lv in dataset._all_leaves]
        loader = DataLoader(
            dataset,
            batch_sampler=LengthBucketBatchSampler(train_lengths, train_config.batch_size, shuffle=True),
            collate_fn=_collate,
            num_workers=train_config.num_workers,
        )
        print(f"  📦 Length-bucketed batching enabled (avg_len={sum(train_lengths)/max(1,len(train_lengths)):.1f})")
    else:
        loader = DataLoader(
            dataset,
            batch_size=train_config.batch_size,
            shuffle=True,
            collate_fn=_collate,
            num_workers=train_config.num_workers,
        )

    val_loader = None
    if val_dataset is not None:
        if use_length_eval_bucket and hasattr(val_dataset, "_all_leaves"):
            val_lengths = [len(lv) for lv in val_dataset._all_leaves]
            val_loader = DataLoader(
                val_dataset,
                batch_sampler=LengthBucketBatchSampler(val_lengths, train_config.batch_size, shuffle=False),
                collate_fn=_collate,
                num_workers=0,
            )
        else:
            val_loader = DataLoader(
                val_dataset,
                batch_size=train_config.batch_size,
                shuffle=False,
                collate_fn=_collate,
                num_workers=0,
            )

    test_loader = None
    if eval_test and test_dataset is not None:
        if use_length_eval_bucket and hasattr(test_dataset, "_all_leaves"):
            test_lengths = [len(lv) for lv in test_dataset._all_leaves]
            test_loader = DataLoader(
                test_dataset,
                batch_sampler=LengthBucketBatchSampler(test_lengths, train_config.batch_size, shuffle=False),
                collate_fn=_collate,
                num_workers=0,
            )
        else:
            test_loader = DataLoader(
                test_dataset,
                batch_size=train_config.batch_size,
                shuffle=False,
                collate_fn=_collate,
                num_workers=0,
            )

    best_val_weights_cpu = None

    epoch = start_epoch - 1
    for epoch in range(start_epoch, max_epochs):
        epoch_start = time.time()

        model.train()
        epoch_loss = 0.0
        n_batches = 0

        # Cosine-annealed HL-Gauss auxiliary weight (captures early distributional basin without late entropy floor)
        eff_hl_weight = model_config.hl_gauss_weight
        if eff_hl_weight > 0.0 and model_config.hl_gauss_anneal_frac > 0.0:
            anneal_epochs = max(1.0, max_epochs * model_config.hl_gauss_anneal_frac)
            if epoch >= anneal_epochs:
                eff_hl_weight = 0.0
            else:
                eff_hl_weight = eff_hl_weight * 0.5 * (1.0 + math.cos(math.pi * (epoch / anneal_epochs)))

        last_out, last_leaves, last_masks = None, None, None
        batch_idx = 0

        if paired_sampler is not None:
            loader_iter = iter(loader)
            step_plan = list(paired_sampler.last_step_plan)
            total_epoch_steps = len(step_plan)
            for batch_idx, (n_mb, total_B) in enumerate(step_plan):
                optimizer.zero_grad()
                batch_loss = 0.0
                total_tok_sum = 0
                for _ in range(n_mb):
                    mb_leaves, mb_masks, mb_pad, mb_bias = next(loader_iter)
                    w_frac = len(mb_leaves) / float(total_B)
                    total_tok_sum += sum(len(l) for l in mb_leaves)
                    mb_pad_d = mb_pad.to(device)
                    mb_bias_d = {k: v.to(device) for k, v in mb_bias.items()}
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        out = model(mb_leaves, mb_pad_d, bias_indices=mb_bias_d)
                        mb_loss = model.compute_loss(
                            out, mb_leaves, mb_masks,
                            hl_gauss_weight_override=eff_hl_weight,
                        )
                    scaler.scale(mb_loss * w_frac).backward()
                    batch_loss += mb_loss.item() * w_frac
                    last_out, last_leaves, last_masks = out, mb_leaves, mb_masks

                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)

                epoch_loss += batch_loss
                n_batches += 1
                global_step += 1

                if writer is not None:
                    writer.add_scalar(f"{stage_name}/batch_loss", batch_loss, global_step)
                    writer.add_scalar(f"{stage_name}/lr", optimizer.param_groups[0]["lr"], global_step)
                    writer.add_scalar(f"{stage_name}/grad_norm", grad_norm.item(), global_step)

                should_log_batch = (
                    log_every > 0
                    and (batch_idx == 0 or (batch_idx + 1) % log_every == 0 or batch_idx + 1 == total_epoch_steps)
                )
                if should_log_batch:
                    avg_tokens = total_tok_sum / max(1, total_B)
                    lr_now = optimizer.param_groups[0]["lr"]
                    print(f"  [{time.strftime('%H:%M:%S')}] [{stage_name}] E{epoch+1:03d} "
                          f"B{batch_idx:04d}/{total_epoch_steps} "
                          f"Loss={batch_loss:.6f} "
                          f"tokens={avg_tokens:.0f} "
                          f"lr={lr_now:.2e}")

                scheduler.step()
        else:
            for batch_idx, (batched_leaves, batched_masks, padding_mask, bias_indices) in enumerate(loader):
                optimizer.zero_grad()

                # Auto micro-batch OOM guard ONLY on extreme large-S/N buckets (zero overhead on normal batches)
                cur_B = len(batched_leaves)
                cur_S = padding_mask.size(1)
                cur_N = int(bias_indices["spatial_nbr_idx"].size(1)) if "spatial_nbr_idx" in bias_indices else 0
                n_chunks = 1
                if bucket_batching and cur_B >= 16:
                    if cur_S > 320 or cur_N > 160:
                        n_chunks = 4
                    elif cur_S > 280 or cur_N > 96:
                        n_chunks = 2

                if n_chunks == 1:
                    padding_mask_d = padding_mask.to(device)
                    bias_indices_d = {k: v.to(device) for k, v in bias_indices.items()}
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                        out = model(batched_leaves, padding_mask_d, bias_indices=bias_indices_d)
                        loss = model.compute_loss(
                            out, batched_leaves, batched_masks,
                            hl_gauss_weight_override=eff_hl_weight,
                        )
                    scaler.scale(loss).backward()
                    batch_loss = loss.item()
                    last_out, last_leaves, last_masks = out, batched_leaves, batched_masks
                else:
                    chunk_sz = (cur_B + n_chunks - 1) // n_chunks
                    batch_loss = 0.0
                    for st in range(0, cur_B, chunk_sz):
                        ed = min(st + chunk_sz, cur_B)
                        w_frac = (ed - st) / float(cur_B)
                        mb_leaves = batched_leaves[st:ed]
                        mb_masks = batched_masks[st:ed]
                        mb_pad = padding_mask[st:ed].to(device)
                        mb_bias = {k: v[st:ed].to(device) for k, v in bias_indices.items()}
                        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                            out = model(mb_leaves, mb_pad, bias_indices=mb_bias)
                            mb_loss = model.compute_loss(
                                out, mb_leaves, mb_masks,
                                hl_gauss_weight_override=eff_hl_weight,
                            )
                        scaler.scale(mb_loss * w_frac).backward()
                        batch_loss += mb_loss.item() * w_frac
                        last_out, last_leaves, last_masks = out, mb_leaves, mb_masks

                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)

                epoch_loss += batch_loss
                n_batches += 1
                global_step += 1

                if writer is not None:
                    writer.add_scalar(f"{stage_name}/batch_loss", batch_loss, global_step)
                    writer.add_scalar(f"{stage_name}/lr", optimizer.param_groups[0]["lr"], global_step)
                    writer.add_scalar(f"{stage_name}/grad_norm", grad_norm.item(), global_step)

                should_log_batch = (
                    log_every > 0
                    and (batch_idx == 0 or (batch_idx + 1) % log_every == 0 or batch_idx + 1 == len(loader))
                )
                if should_log_batch:
                    avg_tokens = sum(len(l) for l in batched_leaves) / len(batched_leaves)
                    lr_now = optimizer.param_groups[0]["lr"]
                    print(f"  [{time.strftime('%H:%M:%S')}] [{stage_name}] E{epoch+1:03d} "
                          f"B{batch_idx:04d}/{len(loader)} "
                          f"Loss={batch_loss:.6f} "
                          f"tokens={avg_tokens:.0f} "
                          f"lr={lr_now:.2e}")

                scheduler.step()

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / max(n_batches, 1)
        stage_log["losses"].append(avg_loss)
        stage_log["epoch_times"].append(epoch_time)

        if device == "cuda":
            mem_alloc = torch.cuda.memory_allocated() / 1024**3
            mem_peak = torch.cuda.max_memory_allocated() / 1024**3
            mem_info = f"  GPU: {mem_alloc:.1f}G/peak {mem_peak:.1f}G"
        else:
            mem_info = ""

        if avg_loss < best_loss - 1e-5:
            best_loss = avg_loss
            patience_counter = 0
            improvement = "↓ new best"
        else:
            patience_counter += 1
            improvement = f"↔ no improve ({patience_counter}/{patience})"

        print(f"  [{stage_name}] E{epoch+1:03d} "
              f"AvgLoss={avg_loss:.6f} ({improvement}) "
              f"Time={epoch_time:.1f}s"
              f"{mem_info}")

        if sample_every > 0 and (epoch + 1) % sample_every == 0 and last_out is not None:
            _log_sample_case(model, last_out, last_leaves, last_masks,
                             sample_idx=0, stage_name=stage_name,
                             epoch=epoch+1, batch_idx=batch_idx)

        # ── Train 评估 ──
        train_score = None
        should_eval_train = (
            eval_train_every > 0
            and ((epoch + 1) % eval_train_every == 0 or epoch + 1 == max_epochs)
        )
        if should_eval_train:
            train_score = evaluate(model, loader, device, metric=eval_metric)
            train_metric_name = f"train_{eval_metric}"
            stage_log.setdefault(train_metric_name, []).append(train_score)
            if writer is not None:
                writer.add_scalar(f"{stage_name}/{train_metric_name}", train_score, epoch + 1)

        # ── Validation & Test 评估（启用 EMA 时使用 EMA 权重严格按 val 选点，不碰 held-out test）──
        val_score = None
        test_score = None
        if ema is not None and (val_loader is not None or test_loader is not None):
            ema.apply_to(model)
        try:
            if val_loader is not None:
                val_score = evaluate(model, val_loader, device, metric=eval_metric)
                val_metric_name = f"val_{eval_metric}"
                stage_log.setdefault(val_metric_name, []).append(val_score)
                if writer is not None:
                    writer.add_scalar(f"{stage_name}/{val_metric_name}", val_score, epoch + 1)
                if val_score < stage_log["best_val_metric"]:
                    stage_log["best_val_metric"] = val_score
                    stage_log["best_val_epoch"] = epoch + 1
                    if eval_test_final_only and test_loader is not None:
                        best_val_weights_cpu = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                    save_checkpoint(
                        model,
                        f"{stage_name}_best_val",
                        checkpoint_dir,
                        log=stage_log,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch + 1,
                        best_loss=best_loss,
                        stage_name=stage_name,
                        global_step=global_step,
                    )

            # ── Test 评估（必须显式 --eval-test；若启用 --eval-test-final-only 则训练期间完全盲测）──
            if test_loader is not None and not eval_test_final_only:
                test_score = evaluate(model, test_loader, device, metric=eval_metric)
                test_metric_name = f"test_{eval_metric}"
                stage_log.setdefault(test_metric_name, []).append(test_score)
                if stage_log["best_val_epoch"] == epoch + 1:
                    stage_log["test_at_best_val"] = test_score
                if writer is not None:
                    writer.add_scalar(f"{stage_name}/{test_metric_name}", test_score, epoch + 1)
        finally:
            if ema is not None and (val_loader is not None or test_loader is not None):
                ema.restore(model)

        score_parts = []
        if train_score is not None:
            score_parts.append(f"Train {eval_metric.upper()}: {train_score:.4f}")
        if val_score is not None:
            score_parts.append(f"Val {eval_metric.upper()}: {val_score:.4f}")
            if train_score is not None:
                score_parts.append(f"ValGap: {val_score - train_score:.4f}")
        if test_score is not None:
            score_parts.append(f"Test {eval_metric.upper()}: {test_score:.4f}")
            if train_score is not None:
                score_parts.append(f"TestGap: {test_score - train_score:.4f}")
        if score_parts:
            print("  🎯 " + "  |  ".join(score_parts))

        if writer is not None:
            writer.add_scalar(f"{stage_name}/epoch_avg_loss", avg_loss, epoch + 1)
            writer.add_scalar(f"{stage_name}/epoch_time", epoch_time, epoch + 1)
            writer.add_scalar(f"{stage_name}/best_loss", best_loss, epoch + 1)
            if device == "cuda":
                writer.add_scalar(f"{stage_name}/gpu_mem_GiB", mem_alloc, epoch + 1)
                writer.add_scalar(f"{stage_name}/gpu_peak_GiB", mem_peak, epoch + 1)
            writer.flush()

        if (epoch + 1) % checkpoint_interval == 0:
            save_checkpoint(model, f"{stage_name}_e{epoch+1}",
                            checkpoint_dir,
                            optimizer=optimizer, scheduler=scheduler,
                            scaler=scaler, epoch=epoch+1,
                            best_loss=best_loss, stage_name=stage_name,
                            global_step=global_step)

        if patience_counter >= patience:
            print(f"\n  ⏹️  {stage_name} converged! "
                  f"No improvement for {patience} epochs. "
                  f"Best loss: {best_loss:.6f}")
            stage_log["reason"] = f"converged (patience={patience})"
            break
    else:
        print(f"\n  ⏹️  {stage_name} reached max_epochs ({max_epochs}).")
        stage_log["reason"] = f"max_epochs ({max_epochs})"

    # 若启用 --eval-test-final-only，训练完全结束后一次性在 best_val 权重上盲测 test
    if eval_test_final_only and test_loader is not None:
        if best_val_weights_cpu is not None:
            saved_cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_val_weights_cpu, strict=True)
            final_test = evaluate(model, test_loader, device, metric=eval_metric)
            model.load_state_dict(saved_cur, strict=True)
        else:
            if ema is not None:
                ema.apply_to(model)
            try:
                final_test = evaluate(model, test_loader, device, metric=eval_metric)
            finally:
                if ema is not None:
                    ema.restore(model)
        stage_log["test_at_best_val"] = final_test
        print(
            f"  🏁 Final Blind Test {eval_metric.upper()} "
            f"(at best_val E{stage_log['best_val_epoch']}): {final_test:.4f}"
        )

    stage_log["best_loss"] = best_loss
    stage_log["stopped_at_epoch"] = epoch + 1

    return stage_log, global_step


_SKIP_PTH_SAVE = False


def save_checkpoint(model, name, checkpoint_dir, log=None,
                    optimizer=None, scheduler=None, scaler=None,
                    epoch=None, best_loss=None, stage_name=None,
                    global_step=None):
    """保存模型 checkpoint，含训练状态以支持 resume。"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    if _SKIP_PTH_SAVE:
        if log is not None:
            log_path = os.path.join(checkpoint_dir, f"{name}_log.json")
            with open(log_path, "w") as f:
                json.dump(log, f, indent=2)
        return
    ckpt_path = os.path.join(checkpoint_dir, f"{name}.pth")
    ckpt = {"model": model.state_dict()}
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if epoch is not None:
        ckpt["epoch"] = epoch
    if best_loss is not None:
        ckpt["best_loss"] = best_loss
    if stage_name is not None:
        ckpt["stage"] = stage_name
    if global_step is not None:
        ckpt["global_step"] = global_step
    ckpt["rng_states"] = get_rng_states()
    torch.save(ckpt, ckpt_path)
    print(f"  💾 Checkpoint: {ckpt_path}")
    if log is not None:
        log_path = os.path.join(checkpoint_dir, f"{name}_log.json")
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)
        print(f"  📄 Log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Document Transformer",
                                     allow_abbrev=False)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint .pth to resume from")
    parser.add_argument("--dataset", type=str, default="california_housing",
                        help="Dataset name (california_housing, matbench_dielectric, etc.)")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to custom CSV file (overrides --dataset)")
    parser.add_argument("--model-size", type=str, default="large",
                        choices=list(MODEL_PRESETS.keys()),
                        help=f"Model size preset ({', '.join(MODEL_PRESETS.keys())})")
    parser.add_argument("--arch", type=str, default="unified",
                        choices=list(ARCH_PRESETS.keys()),
                        help="Architecture preset: unified / dual_space / spatial_frame / spatial_hybrid / modern / modern_mhc / modern_fast / baseline")
    from data.matbench.configs import (
        register_args as register_matbench_args,
        validate_args as validate_matbench_args,
    )
    register_matbench_args(parser)
    parser.add_argument("--warm-restart", action="store_true", default=False,
                        help="With --resume: only load model weights, discard optimizer/scheduler/RNG")
    parser.add_argument("--matbench-split", type=str, default="official",
                        choices=["official", "random"],
                        help="[Matbench] Split strategy. official uses Matbench v0.1 folds")
    parser.add_argument("--matbench-fold", type=int, default=0,
                        help="[Matbench] Official fold number to use (default: 0)")
    parser.add_argument("--matbench-val-ratio", type=float, default=0.1,
                        help="[Matbench] Internal validation ratio carved only from official train+val")
    parser.add_argument("--eval-test", action="store_true", default=False,
                        help="Evaluate held-out test each epoch. Keep off during model selection.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override TrainConfig.batch_size")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Override ModelConfig.max_tokens (e.g. 384 for large-cell Full + N=128)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override TrainConfig.lr")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Override ModelConfig.dropout")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="Override TrainConfig.weight_decay")
    parser.add_argument("--structural-bias-lr-mult", type=float, default=None,
                        help="Override TrainConfig.structural_bias_lr_mult")
    parser.add_argument("--bias-is-group-fork", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable structural bias for array-instance group forks")
    parser.add_argument("--bias-first-diff", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable structural bias for common path prefix length")
    parser.add_argument("--bias-tree-dist", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable structural bias for LCA tree distance")
    parser.add_argument("--bias-same-parent", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable structural bias for sibling leaves with the same parent")
    parser.add_argument("--bias-shared-group-depth", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable structural bias for shared array-instance ancestors")
    parser.add_argument("--bias-same-path-template", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable structural bias for leaves with the same dict-key path template")
    parser.add_argument("--bias-value-type-pair", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable directional structural bias for query/key value-type pairs")
    parser.add_argument("--bias-same-string-value", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable schema-agnostic relational JOIN bias for exact string value matches")
    parser.add_argument("--bias-joined-group", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable universal 2-hop relational foreign-key entity JOIN bias")
    parser.add_argument("--bias-discrete-depths", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Use categorical embeddings for depth-like structural bias levels")
    parser.add_argument("--bias-discrete-depth-bins", type=int, default=None,
                        help="Number of bins for categorical depth-like structural bias levels")
    parser.add_argument("--per-layer-structural-bias", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Use independent per-layer structural bias projections sharing sinusoidal bases")
    parser.add_argument("--use-modern-block", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Use ModernDocEncoderLayer (RMSNorm + SwiGLU + native SDPA)")
    parser.add_argument("--use-qk-norm", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable per-head RMSNorm on Q and K (when --use-modern-block)")
    parser.add_argument("--use-gated-attn", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable NeurIPS 2025 Gated Attention Position G1 (when --use-modern-block)")
    parser.add_argument("--use-diff-attn", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable Differential Attention (Microsoft Research ICLR Oral)")
    parser.add_argument("--use-value-residual", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable ResFormer Layer-0 Value Residual (when --use-modern-block)")
    parser.add_argument("--use-attn-res", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable Kimi 2026 Attention Residuals over depth (when --use-modern-block)")
    parser.add_argument("--attn-res-blocks", type=int, default=None,
                        help="Number of Kimi Block AttnRes blocks (0=Full AttnRes; e.g. 4=Block AttnRes)")
    parser.add_argument("--attn-res-heads", type=int, default=None,
                        help="Number of MHAR depth-routing heads (1=scalar; e.g. 4=multi-head)")
    parser.add_argument("--use-mhc", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable DeepSeek Manifold-Constrained Hyper-Connections (mHC)")
    parser.add_argument("--mhc-streams", type=int, default=None,
                        help="Number of parallel residual streams for mHC (default 4)")
    parser.add_argument("--mhc-sinkhorn-iters", type=int, default=None,
                        help="Number of Sinkhorn-Knopp iterations for mHC doubly-stochastic projection")
    parser.add_argument("--use-spatial", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable Universal E(3)-Invariant Spatial Geometry Module (2-body radial + 3-body angular + GeoMP)")
    parser.add_argument("--use-spatial-pure-attn", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Use 100%% Pure-Transformer factorized spatial pair-value injection (no sidecar GNN)")
    parser.add_argument("--use-spatial-entity-norm", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable conditional entity-normalized Pair-Value injection (prevents global softmax dilution)")
    parser.add_argument("--use-spatial-dynamic-edge", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable layer-wise dynamic entity-edge co-evolution (updates N x N edge states every 2 layers)")
    parser.add_argument("--spatial-mode", type=str, default=None, choices=["pair", "frame", "dual_space", "geo_mixer", "multipole"],
                        help="Spatial geometry attention mode: pair, frame, dual_space, geo_mixer, or multipole (O(NK) l=1..4 spherical-multipole edge-node mixer)")
    parser.add_argument("--use-qk-temp", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable learnable per-head QK-Norm temperature scaling in ModernDocEncoderLayer")
    parser.add_argument("--spatial-k-neighbors", type=int, default=None,
                        help="Number of nearest spatial/periodic neighbors K in spatial-mode=frame (default 24)")
    parser.add_argument("--spatial-d-edge", type=int, default=None,
                        help="Edge embedding channels for SpatialGeometryEncoder (default 64)")
    parser.add_argument("--spatial-d-edge-mixer", type=int, default=None,
                        help="Persistent edge channels for MultipoleEdgeMixerLayer (default 32)")
    parser.add_argument("--spatial-d-geo", type=int, default=None,
                        help="Geometric message passing hidden dim (default 128)")
    parser.add_argument("--spatial-radial-mode", type=str, default=None,
                        choices=["cosine", "plateau"],
                        help="Radial basis & cutoff mode for multipole mixer: cosine (legacy 8+8) or plateau (16+16 sharp RBF + flat u<=0.65 cutoff)")
    parser.add_argument("--spatial-center-gate", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable center-conditioned 128D continuous filter + log-envelope attention in multipole mixer")
    parser.add_argument("--spatial-global-readout", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable supercell-invariant smooth LSE global equilibration state u feedback to nodes & document readout")
    parser.add_argument("--spatial-qeq", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable differentiable charge-neutral Latent-QEq equilibration inside MultipoleEdgeMixerLayer")
    parser.add_argument("--spatial-qeq-channels", type=int, default=None,
                        help="Number of latent charge channels for --spatial-qeq (default 12)")
    parser.add_argument("--spatial-split-ewald", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable on-the-fly FP32 GPU reciprocal-space Split-Ewald (requires --spatial-precompute knn_cell)")
    parser.add_argument("--spatial-attn-bias", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable live supercell-invariant 3D edge-to-SDPA attention bias into Main Transformer")
    parser.add_argument("--spatial-rev-edge", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable on-the-fly symmetric reverse-edge (rev_slot) bond coupling in MultipoleEdgeMixerLayer")
    parser.add_argument("--spatial-lr", type=float, default=None,
                        help="Dedicated AdamW learning rate for spatial mixer parameters (decoupled from lr and bias_lr)")
    parser.add_argument("--multi-mask-k", type=int, default=None,
                        help="Full-depth mutually-masked Multi-Query [MASK]_K implicit ensemble count (1=off)")
    parser.add_argument("--use-pairformer", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable lightweight AlphaFold3-style Document Pairformer (outer-product + triangle mult)")
    parser.add_argument("--pair-dim", type=int, default=None,
                        help="Pair representation channels when --use-pairformer")
    parser.add_argument("--drop-path-rate", type=float, default=None,
                        help="Override ModelConfig.drop_path_rate (Stochastic Depth)")
    parser.add_argument("--leaf-drop-prob", type=float, default=None,
                        help="Override ModelConfig.leaf_drop_prob (Stochastic Input Leaf Dropout)")
    parser.add_argument("--n-registers", type=int, default=None,
                        help="Number of global learnable register scratchpad tokens (Darcet et al. ICLR 2024)")
    parser.add_argument("--use-plr-numeric", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable PLR-Octave nonlinear numeric encoding")
    parser.add_argument("--use-mlp-text-proj", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable 2-layer MLP text projection on FrozenLM embeddings")
    parser.add_argument("--use-key-value-text", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Prefix string leaves with their JSON key ('key: value') before FrozenLM encoding")
    parser.add_argument("--use-countsketch-text", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable zero-init open-vocab CountSketch string ID residual encoder")
    parser.add_argument("--use-balanced-emb-norm", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Balance initial RMS scales across FrozenLM, path, mantissa, and exponent embeddings")
    parser.add_argument("--decode-head-type", type=str, default=None,
                        choices=["linear", "mlp", "tabm"],
                        help="Numeric decode head architecture")
    parser.add_argument("--tabm-k", type=int, default=None,
                        help="Number of parallel implicit ensemble heads for decode-head-type=tabm")
    parser.add_argument("--hl-gauss-weight", type=float, default=None,
                        help="Weight of auxiliary HL-Gauss distributional loss (0 disables)")
    parser.add_argument("--hl-gauss-bins", type=int, default=None,
                        help="Number of bins for auxiliary HL-Gauss distributional loss")
    parser.add_argument("--hl-gauss-anneal-frac", type=float, default=None,
                        help="Cosine-anneal HL-Gauss weight to 0 over first frac of epochs (0 disables)")
    parser.add_argument("--optimizer", type=str, default=None,
                        choices=["adamw", "muon"],
                        help="Optimizer choice: adamw or hybrid muon")
    parser.add_argument("--muon-lr", type=float, default=None,
                        help="Muon LR for 2D Transformer matrices when --optimizer muon")
    parser.add_argument("--ema-decay", type=float, default=None,
                        help="Single-decay ModelEMA evaluated on internal val (0 disables)")
    parser.add_argument("--max-cpu-workers", type=int, default=None,
                        help="Override TrainConfig.max_cpu_workers")
    parser.add_argument("--loss-exponent-min", type=int, default=None,
                        help="Override ModelConfig.loss_exponent_min")
    parser.add_argument("--loss-exponent-max", type=int, default=None,
                        help="Override ModelConfig.loss_exponent_max")
    parser.add_argument("--loss-scale-power", type=float, default=None,
                        help="Override ModelConfig.loss_scale_power")
    parser.add_argument("--loss-compression-scale", type=float, default=None,
                        help="Override ModelConfig.loss_compression_scale")
    parser.add_argument("--numeric-loss", type=str, default=None,
                        choices=["huber", "l1", "iqr_l1", "iqr_smooth_l1", "iqr_robust_l1", "quantile_crps", "tobit_l1"],
                        help="Override ModelConfig.numeric_loss")
    parser.add_argument("--iqr-smooth-beta", type=float, default=None,
                        help="Override ModelConfig.iqr_smooth_beta (for iqr_smooth_l1 / quantile_crps)")
    parser.add_argument("--quantile-mode-weight", type=float, default=None,
                        help="Override ModelConfig.quantile_mode_weight (for quantile_crps)")
    parser.add_argument("--run-tag", type=str, default=None,
                        help="Optional short tag appended to checkpoint/run directory name")
    parser.add_argument("--no-save-ckpt", action="store_true", default=False,
                        help="Skip writing .pth weights while preserving JSON logs")
    parser.add_argument("--numeric-path-film", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Modulate numeric value embeddings with their JSON path embeddings")
    parser.add_argument("--numeric-huber-delta", type=float, default=None,
                        help="Override ModelConfig.numeric_huber_delta")
    parser.add_argument("--use-zero-head", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable numeric zero auxiliary/classification head")
    parser.add_argument("--zero-threshold", type=float, default=None,
                        help="Override ModelConfig.zero_threshold")
    parser.add_argument("--zero-neg-weight", type=float, default=None,
                        help="Override ModelConfig.zero_neg_weight")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Override every stage max_epochs")
    parser.add_argument("--patience", type=int, default=None,
                        help="Override every stage patience")
    parser.add_argument("--seed", type=int, default=None,
                        help="Training seed (model init + batch shuffle) for independent ensemble "
                             "members; data split is fixed (loader seed 42) and unaffected")
    parser.add_argument("--checkpoint-interval", type=int, default=10,
                        help="Save training-state checkpoints every N epochs")
    parser.add_argument("--log-every", type=int, default=50,
                        help="Print one training batch every N batches (0 disables batch prints)")
    parser.add_argument("--sample-every", type=int, default=1,
                        help="Print one diagnostic sample every N epochs (0 disables sample prints)")
    parser.add_argument("--eval-train-every", type=int, default=1,
                        help="Evaluate train split every N epochs (0 disables train MAE)")
    parser.add_argument("--eval-test-final-only", action="store_true", default=False,
                        help="Keep test split 100%% blind during training; evaluate test ONCE at best_val epoch")
    parser.add_argument("--bucket-batching", action="store_true", default=False,
                        help="Group similar-length documents per batch to eliminate padding waste")
    parser.add_argument("--paired-bucket-batching", action="store_true", default=False,
                        help="Accumulate 4 length-quartile micro-batches per optimizer step (padding-free + i.i.d. gradients)")
    args = parser.parse_args()
    validate_matbench_args(args, parser)
    global _SKIP_PTH_SAVE
    _SKIP_PTH_SAVE = bool(args.no_save_ckpt)

    seed = args.seed if args.seed is not None else SEED
    set_seed(seed)

    model_config, train_config = get_configs(args.model_size, arch=args.arch)
    if args.batch_size is not None:
        train_config.batch_size = args.batch_size
    if args.max_tokens is not None:
        model_config.max_tokens = args.max_tokens
    if args.lr is not None:
        train_config.lr = args.lr
    if args.dropout is not None:
        model_config.dropout = args.dropout
    if args.weight_decay is not None:
        train_config.weight_decay = args.weight_decay
    if args.structural_bias_lr_mult is not None:
        train_config.structural_bias_lr_mult = args.structural_bias_lr_mult
    if args.bias_is_group_fork is not None:
        model_config.bias_is_group_fork = args.bias_is_group_fork
    if args.bias_first_diff is not None:
        model_config.bias_first_diff = args.bias_first_diff
    if args.bias_tree_dist is not None:
        model_config.bias_tree_dist = args.bias_tree_dist
    if args.bias_same_parent is not None:
        model_config.bias_same_parent = args.bias_same_parent
    if args.bias_shared_group_depth is not None:
        model_config.bias_shared_group_depth = args.bias_shared_group_depth
    if args.bias_same_path_template is not None:
        model_config.bias_same_path_template = args.bias_same_path_template
    if args.bias_value_type_pair is not None:
        model_config.bias_value_type_pair = args.bias_value_type_pair
    if args.bias_same_string_value is not None:
        model_config.bias_same_string_value = args.bias_same_string_value
    if args.bias_joined_group is not None:
        model_config.bias_joined_group = args.bias_joined_group
    if args.bias_discrete_depths is not None:
        model_config.bias_discrete_depths = args.bias_discrete_depths
    if args.bias_discrete_depth_bins is not None:
        model_config.bias_discrete_depth_bins = args.bias_discrete_depth_bins
    if args.per_layer_structural_bias is not None:
        model_config.per_layer_structural_bias = args.per_layer_structural_bias
    if args.use_modern_block is not None:
        model_config.use_modern_block = args.use_modern_block
    if args.use_qk_norm is not None:
        model_config.use_qk_norm = args.use_qk_norm
    if args.use_gated_attn is not None:
        model_config.use_gated_attn = args.use_gated_attn
    if args.use_diff_attn is not None:
        model_config.use_diff_attn = args.use_diff_attn
    if args.use_value_residual is not None:
        model_config.use_value_residual = args.use_value_residual
    if args.use_attn_res is not None:
        model_config.use_attn_res = args.use_attn_res
    if args.attn_res_blocks is not None:
        model_config.attn_res_blocks = args.attn_res_blocks
    if args.attn_res_heads is not None:
        model_config.attn_res_heads = args.attn_res_heads
    if args.use_mhc is not None:
        model_config.use_mhc = args.use_mhc
    if args.mhc_streams is not None:
        model_config.mhc_streams = args.mhc_streams
    if args.mhc_sinkhorn_iters is not None:
        model_config.mhc_sinkhorn_iters = args.mhc_sinkhorn_iters
    if args.use_spatial is not None:
        model_config.use_spatial = args.use_spatial
    if args.use_spatial_pure_attn is not None:
        model_config.use_spatial_pure_attn = args.use_spatial_pure_attn
    if args.use_spatial_entity_norm is not None:
        model_config.use_spatial_entity_norm = args.use_spatial_entity_norm
    if args.use_spatial_dynamic_edge is not None:
        model_config.use_spatial_dynamic_edge = args.use_spatial_dynamic_edge
    if args.spatial_mode is not None:
        model_config.spatial_mode = args.spatial_mode
    if args.use_qk_temp is not None:
        model_config.use_qk_temp = args.use_qk_temp
    if args.spatial_k_neighbors is not None:
        model_config.spatial_k_neighbors = args.spatial_k_neighbors
    if args.spatial_d_edge is not None:
        model_config.spatial_d_edge = args.spatial_d_edge
    if args.spatial_d_edge_mixer is not None:
        model_config.spatial_d_edge_mixer = args.spatial_d_edge_mixer
    if args.spatial_d_geo is not None:
        model_config.spatial_d_geo = args.spatial_d_geo
    if args.spatial_radial_mode is not None:
        model_config.spatial_radial_mode = args.spatial_radial_mode
    if args.spatial_center_gate is not None:
        model_config.spatial_center_gate = args.spatial_center_gate
    if args.spatial_global_readout is not None:
        model_config.spatial_global_readout = args.spatial_global_readout
    if args.spatial_qeq is not None:
        model_config.spatial_qeq = args.spatial_qeq
    if args.spatial_qeq_channels is not None:
        model_config.spatial_qeq_channels = args.spatial_qeq_channels
    if args.spatial_split_ewald is not None:
        model_config.spatial_split_ewald = args.spatial_split_ewald
        if args.spatial_split_ewald:
            model_config.spatial_qeq = True
    if args.spatial_attn_bias is not None:
        model_config.spatial_attn_bias = args.spatial_attn_bias
    if args.spatial_rev_edge is not None:
        model_config.spatial_rev_edge = args.spatial_rev_edge
    if args.spatial_lr is not None:
        train_config.spatial_lr = args.spatial_lr
    if args.multi_mask_k is not None:
        model_config.multi_mask_k = args.multi_mask_k
    if args.use_pairformer is not None:
        model_config.use_pairformer = args.use_pairformer
    if args.pair_dim is not None:
        model_config.pair_dim = args.pair_dim
    if args.drop_path_rate is not None:
        model_config.drop_path_rate = args.drop_path_rate
    if args.leaf_drop_prob is not None:
        model_config.leaf_drop_prob = args.leaf_drop_prob
    if args.n_registers is not None:
        model_config.n_registers = args.n_registers
    if args.use_plr_numeric is not None:
        model_config.use_plr_numeric = args.use_plr_numeric
    if args.use_mlp_text_proj is not None:
        model_config.use_mlp_text_proj = args.use_mlp_text_proj
    if args.use_key_value_text is not None:
        model_config.use_key_value_text = args.use_key_value_text
    if args.use_countsketch_text is not None:
        model_config.use_countsketch_text = args.use_countsketch_text
    if args.use_balanced_emb_norm is not None:
        model_config.use_balanced_emb_norm = args.use_balanced_emb_norm
    if args.decode_head_type is not None:
        model_config.decode_head_type = args.decode_head_type
    if args.tabm_k is not None:
        model_config.tabm_k = args.tabm_k
    if args.hl_gauss_weight is not None:
        model_config.hl_gauss_weight = args.hl_gauss_weight
    if args.hl_gauss_bins is not None:
        model_config.hl_gauss_bins = args.hl_gauss_bins
    if args.hl_gauss_anneal_frac is not None:
        model_config.hl_gauss_anneal_frac = args.hl_gauss_anneal_frac
    if args.optimizer is not None:
        train_config.optimizer = args.optimizer
    if args.muon_lr is not None:
        train_config.muon_lr = args.muon_lr
    if args.ema_decay is not None:
        train_config.ema_decay = args.ema_decay
    if args.max_cpu_workers is not None:
        train_config.max_cpu_workers = args.max_cpu_workers
    if args.loss_exponent_min is not None:
        model_config.loss_exponent_min = args.loss_exponent_min
    if args.loss_exponent_max is not None:
        model_config.loss_exponent_max = args.loss_exponent_max
    if args.loss_scale_power is not None:
        model_config.loss_scale_power = args.loss_scale_power
    if args.loss_compression_scale is not None:
        model_config.loss_compression_scale = args.loss_compression_scale
    if args.numeric_loss is not None:
        model_config.numeric_loss = args.numeric_loss
    if args.iqr_smooth_beta is not None:
        model_config.iqr_smooth_beta = args.iqr_smooth_beta
    if args.quantile_mode_weight is not None:
        model_config.quantile_mode_weight = args.quantile_mode_weight
    if args.numeric_path_film is not None:
        model_config.numeric_path_film = args.numeric_path_film
    if args.numeric_huber_delta is not None:
        model_config.numeric_huber_delta = args.numeric_huber_delta
    if args.use_zero_head is not None:
        model_config.use_zero_head = args.use_zero_head
    if args.zero_threshold is not None:
        model_config.zero_threshold = args.zero_threshold
    if args.zero_neg_weight is not None:
        model_config.zero_neg_weight = args.zero_neg_weight
    print(f"  📐 Model preset: {args.model_size} | arch: {args.arch}")

    is_matbench = args.dataset.startswith("matbench_")

    if is_matbench:
        from data.matbench import MatbenchLoader, MatbenchDataset
        from data.matbench.configs import get_matbench_config, build_dataset_options, build_cache_tag

        mb_config = get_matbench_config(args.dataset)
        eval_metric = mb_config.metric

        dataset_options = build_dataset_options(args, mb_config)

        print(f"Model: d={model_config.d_model}, L={model_config.n_layers}, "
              f"H={model_config.n_heads}, ff={model_config.d_ff}")
        print(f"Train: bs={train_config.batch_size}, lr={train_config.lr}, "
              f"weight_decay={train_config.weight_decay}, "
              f"bias_lr_mult={train_config.structural_bias_lr_mult}")
        print(f"Structural bias: group_fork={model_config.bias_is_group_fork}, "
              f"first_diff={model_config.bias_first_diff}, "
              f"tree_dist={model_config.bias_tree_dist}, "
              f"same_parent={model_config.bias_same_parent}, "
              f"shared_group_depth={model_config.bias_shared_group_depth}, "
              f"same_path_template={model_config.bias_same_path_template}, "
              f"value_type_pair={model_config.bias_value_type_pair}, "
              f"discrete_depths={model_config.bias_discrete_depths}, "
              f"discrete_depth_bins={model_config.bias_discrete_depth_bins}")
        print(f"Numeric loss: exponent=[{model_config.loss_exponent_min},"
              f"{model_config.loss_exponent_max}], scale_power={model_config.loss_scale_power}, "
              f"compression={model_config.loss_compression_scale}, "
              f"loss={model_config.numeric_loss}, "
              f"path_film={model_config.numeric_path_film}, "
              f"huber_delta={model_config.numeric_huber_delta}, "
              f"zero_head={model_config.use_zero_head}")
        print(f"Matbench task: {args.dataset} — {mb_config.description}")
        print(f"Eval metric: {eval_metric.upper()}")
        if dataset_options:
            print(f"Dataset options: {dataset_options}")

        mb_loader = MatbenchLoader(args.dataset,
                                   max_tokens=model_config.max_tokens,
                                   dataset_options=dataset_options,
                                   max_cpu_workers=train_config.max_cpu_workers,
                                   split_strategy=args.matbench_split,
                                   fold=args.matbench_fold,
                                   val_ratio=args.matbench_val_ratio,
                                   include_test_targets=args.eval_test)
        stages = mb_config.stages

    else:
        from data.tabular.configs import get_dataset_config
        ds_config = get_dataset_config(args.dataset)
        eval_metric = "rmse"

        print(f"Model: d={model_config.d_model}, L={model_config.n_layers}, "
              f"H={model_config.n_heads}, ff={model_config.d_ff}")
        print(f"Train: bs={train_config.batch_size}, lr={train_config.lr}, "
              f"weight_decay={train_config.weight_decay}, "
              f"bias_lr_mult={train_config.structural_bias_lr_mult}")
        print(f"Structural bias: group_fork={model_config.bias_is_group_fork}, "
              f"first_diff={model_config.bias_first_diff}, "
              f"tree_dist={model_config.bias_tree_dist}, "
              f"same_parent={model_config.bias_same_parent}, "
              f"shared_group_depth={model_config.bias_shared_group_depth}, "
              f"same_path_template={model_config.bias_same_path_template}, "
              f"value_type_pair={model_config.bias_value_type_pair}, "
              f"discrete_depths={model_config.bias_discrete_depths}, "
              f"discrete_depth_bins={model_config.bias_discrete_depth_bins}")
        print(f"Numeric loss: exponent=[{model_config.loss_exponent_min},"
              f"{model_config.loss_exponent_max}], scale_power={model_config.loss_scale_power}, "
              f"compression={model_config.loss_compression_scale}, "
              f"loss={model_config.numeric_loss}, "
              f"path_film={model_config.numeric_path_film}, "
              f"huber_delta={model_config.numeric_huber_delta}, "
              f"zero_head={model_config.use_zero_head}")
        print(f"Dataset config: n_rows={ds_config.n_rows}, "
              f"stages={len(ds_config.stages)}, task={ds_config.task_type}")

        if args.csv:
            print(f"\n  📂 Loading CSV: {args.csv}")
            full_loader = TableLoader.from_csv(args.csv)
        else:
            print(f"\n  📂 Loading dataset: {args.dataset}")
            full_loader = TableLoader.from_builtin(
                args.dataset, max_rows=ds_config.max_rows,
                target_col=ds_config.target_col,
            )

        print(f"  ✅ {full_loader.n_rows} rows × {full_loader.n_cols} cols")

        train_loader, test_loader = full_loader.split(test_ratio=0.2, seed=42)
        table_loader = train_loader

        print(f"  Numeric: {table_loader.numeric_cols}")
        print(f"  Target: {table_loader.target_col}")
        stages = ds_config.stages

    if args.max_epochs is not None or args.patience is not None:
        stages = [
            type(s)(
                name=s.name,
                max_epochs=args.max_epochs if args.max_epochs is not None else s.max_epochs,
                patience=args.patience if args.patience is not None else s.patience,
            )
            for s in stages
        ]

    device = train_config.device
    frozen_lm = FrozenLM(model_config.frozen_lm_name, device=device)
    model = DocumentTransformer(model_config, frozen_lm).to(device)

    resume_ckpt = None
    if args.resume:
        print(f"\n  🔄 Resuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if args.warm_restart:
            resume_ckpt = None
            print(f"  🔥 Warm restart: loaded weights only (fresh optimizer/scheduler)")
        else:
            resume_ckpt = ckpt
        print(f"  ✅ Loaded. epoch={ckpt.get('epoch', '?')}, "
              f"best_loss={ckpt.get('best_loss', '?')}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable params: {total_params:,} ({total_params/1e6:.1f}M)")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    opts_tag = ""
    if is_matbench:
        from data.matbench.configs import build_cache_tag
        opts_tag = build_cache_tag(dataset_options)
    run_name = f"{timestamp}_{args.dataset}{opts_tag}"
    if is_matbench:
        run_name += f"_f{args.matbench_fold}"
    if model_config.numeric_loss != "huber":
        run_name += f"_{model_config.numeric_loss}"
    if seed != SEED:
        run_name += f"_seed{seed}"
    if args.run_tag:
        run_name += f"_{args.run_tag}"
    if args.resume:
        run_name += "_resumed"
    checkpoint_dir = os.path.join(train_config.checkpoint_dir, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    print(f"Checkpoint dir: {checkpoint_dir}")

    run_metadata = {
        "seed": seed,
        "dataset": args.dataset,
        "model_size": args.model_size,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "cli_args": vars(args),
    }
    if is_matbench:
        run_metadata["dataset_options"] = dataset_options
        run_metadata["matbench_split"] = {
            "strategy": args.matbench_split,
            "fold": args.matbench_fold,
            "val_ratio": args.matbench_val_ratio,
            "eval_test": args.eval_test,
            "loader_metadata": getattr(mb_loader, "split_metadata", {}),
        }
    metadata_path = os.path.join(checkpoint_dir, "run_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(run_metadata, f, indent=2, sort_keys=True)
    print(f"  🧾 Run metadata: {metadata_path}")

    writer = SummaryWriter(log_dir=os.path.join("runs", run_name))
    print(f"  📊 TensorBoard: runs/{run_name}")
    print(f"     Launch: tensorboard --logdir runs/")

    writer.add_text("config/model", f"d={model_config.d_model}, L={model_config.n_layers}, "
                     f"H={model_config.n_heads}, ff={model_config.d_ff}")
    writer.add_text("config/train", f"bs={train_config.batch_size}, lr={train_config.lr}, "
                     f"weight_decay={train_config.weight_decay}, "
                     f"bias_lr_mult={train_config.structural_bias_lr_mult}, "
                     f"dataset={args.dataset}")
    writer.add_text(
        "config/structural_bias",
        f"is_group_fork={model_config.bias_is_group_fork}, "
        f"first_diff={model_config.bias_first_diff}, "
        f"tree_dist={model_config.bias_tree_dist}, "
        f"same_parent={model_config.bias_same_parent}, "
        f"shared_group_depth={model_config.bias_shared_group_depth}, "
        f"same_path_template={model_config.bias_same_path_template}, "
        f"value_type_pair={model_config.bias_value_type_pair}, "
        f"discrete_depths={model_config.bias_discrete_depths}, "
        f"discrete_depth_bins={model_config.bias_discrete_depth_bins}",
    )
    writer.add_text(
        "config/numeric_loss",
        f"loss_exponent_min={model_config.loss_exponent_min}, "
        f"loss_exponent_max={model_config.loss_exponent_max}, "
        f"loss_scale_power={model_config.loss_scale_power}, "
        f"loss_compression_scale={model_config.loss_compression_scale}, "
        f"numeric_loss={model_config.numeric_loss}, "
        f"iqr_smooth_beta={model_config.iqr_smooth_beta}, "
        f"numeric_path_film={model_config.numeric_path_film}, "
        f"numeric_huber_delta={model_config.numeric_huber_delta}, "
        f"use_zero_head={model_config.use_zero_head}, "
        f"zero_threshold={model_config.zero_threshold}, "
        f"zero_neg_weight={model_config.zero_neg_weight}",
    )
    if is_matbench:
        opts_str = ", ".join(f"{k}={v}" for k, v in sorted(dataset_options.items())) or "default"
        writer.add_text("config/dataset_options", opts_str)
        writer.add_text(
            "config/matbench_split",
            f"strategy={args.matbench_split}, fold={args.matbench_fold}, "
            f"val_ratio={args.matbench_val_ratio}, eval_test={args.eval_test}",
        )

    all_logs = {}

    global_step = 0
    for stage_idx, stage_cfg in enumerate(stages):
        if is_matbench:
            opts_tag = build_cache_tag(dataset_options)
            split_tag = f"{args.matbench_split}_f{args.matbench_fold}_val{args.matbench_val_ratio:g}"

            dataset = MatbenchDataset(
                docs=mb_loader.train_docs,
                max_tokens=model_config.max_tokens,
                cache_tag=f"{args.dataset}{opts_tag}_{split_tag}_train",
            )
            val_ds = MatbenchDataset(
                docs=mb_loader.val_docs,
                max_tokens=model_config.max_tokens,
                cache_tag=f"{args.dataset}{opts_tag}_{split_tag}_val",
            ) if mb_loader.val_docs else None
            test_ds = None
            if args.eval_test:
                test_ds = MatbenchDataset(
                    docs=mb_loader.test_docs,
                    max_tokens=model_config.max_tokens,
                    cache_tag=f"{args.dataset}{opts_tag}_{split_tag}_test",
                )
        else:
            dataset = TabularDataset(
                loader=table_loader,
                n_rows=ds_config.n_rows,
                max_tokens=model_config.max_tokens,
            )
            val_ds = None
            test_ds = TabularDataset(
                loader=test_loader,
                n_rows=ds_config.n_rows,
                max_tokens=model_config.max_tokens,
            )

        if stage_idx == 0 and model_config.numeric_loss in ("iqr_l1", "iqr_smooth_l1", "iqr_robust_l1", "quantile_crps", "tobit_l1") and not args.resume:
            med, iqr, n_fit = fit_train_iqr_scaler(dataset)
            model.set_target_scaler(shift=med, scale=iqr)
            print(f"  📏 Train-IQR target scaler (train-only, N={n_fit}): "
                  f"median={med:.6f}, iqr={iqr:.6f}")
            run_metadata["target_scaler"] = {"median": med, "iqr": iqr, "n_train": n_fit}
            if model_config.numeric_loss in ("quantile_crps", "tobit_l1"):
                mode_val, mode_frac = fit_train_empirical_mode(dataset)
                vals_tr = _extract_train_numeric_targets(dataset)
                is_lb = bool(vals_tr and mode_val <= min(vals_tr) + 1e-6)
                model.set_target_mode(mode_val, mode_frac, is_lower_boundary=is_lb)
                mode_active = bool(model.decode_head.mode_active.item())
                print(
                    f"  🎯 Train-only empirical mode ({model_config.numeric_loss}): "
                    f"mode={mode_val:.6f}, mass={100.0*mode_frac:.2f}%, lower_bound={is_lb} -> active={mode_active}"
                )
                run_metadata["target_mode"] = {
                    "mode_value": mode_val,
                    "mode_fraction": mode_frac,
                    "is_lower_boundary": is_lb,
                    "mode_active": mode_active,
                }
            if model_config.hl_gauss_weight > 0.0:
                u_min, u_max = fit_train_hl_gauss_bounds(dataset, med, iqr)
                model.set_hl_gauss_bounds(u_min, u_max)
                print(f"  📊 Train-only HL-Gauss asinh(z) bounds: [{u_min:.4f}, {u_max:.4f}] ({model_config.hl_gauss_bins} bins)")
                run_metadata["hl_gauss_bounds"] = {"u_min": u_min, "u_max": u_max}
            with open(metadata_path, "w") as f:
                json.dump(run_metadata, f, indent=2, sort_keys=True)

        stage_name = f"{args.dataset}_{stage_cfg.name}"
        log, global_step = train_stage(
            model=model,
            frozen_lm=frozen_lm,
            stage_name=stage_name,
            dataset=dataset,
            max_epochs=stage_cfg.max_epochs,
            patience=stage_cfg.patience,
            train_config=train_config,
            model_config=model_config,
            checkpoint_dir=checkpoint_dir,
            writer=writer,
            global_step=global_step,
            resume_ckpt=resume_ckpt if stage_idx == 0 else None,
            val_dataset=val_ds,
            test_dataset=test_ds,
            eval_test=args.eval_test if is_matbench else True,
            eval_test_final_only=args.eval_test_final_only,
            bucket_batching=args.bucket_batching,
            paired_bucket_batching=args.paired_bucket_batching,
            eval_metric=eval_metric,
            checkpoint_interval=args.checkpoint_interval,
            log_every=args.log_every,
            sample_every=args.sample_every,
            eval_train_every=args.eval_train_every,
        )
        save_checkpoint(model, f"{stage_cfg.name}_final", checkpoint_dir, log)
        all_logs[stage_cfg.name] = log

    log_path = os.path.join(checkpoint_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump(all_logs, f, indent=2)
    print(f"\n  📁 Log: {log_path}")

    plot_loss_curves(all_logs, checkpoint_dir)

    print(f"\n{'='*70}")
    print(f"  Training Complete!")
    print(f"{'='*70}")
    for name, log in all_logs.items():
        extra_val = ""
        if log.get("best_val_epoch", 0) > 0:
            extra_val = f" | best_val={log['best_val_metric']:.5f}@E{log['best_val_epoch']}"
            if "test_at_best_val" in log:
                extra_val += f" (passive_test={log['test_at_best_val']:.5f})"
        print(f"  {log['stage']:25s} | "
              f"epochs={log['stopped_at_epoch']:3d} | "
              f"best_loss={log['best_loss']:.6f}{extra_val} | {log['reason']}")
    print(f"{'='*70}\n")

    writer.close()


if __name__ == "__main__":
    main()
