from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_tokens: int = 256       # 截断阈值，单样本最大 token 数
    
    # Frozen LM 配置
    frozen_lm_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    frozen_lm_dim: int = 384    
    
    # Structural Bias 编码维度 (正弦编码 → 可学习投影)
    bias_encoding_dim: int = 32
    # Structural Bias 各信号开关 (训练/推理均生效)
    bias_is_group_fork: bool = True
    bias_first_diff: bool = True
    bias_tree_dist: bool = True
    bias_same_parent: bool = False
    bias_shared_group_depth: bool = False
    bias_same_path_template: bool = True
    bias_value_type_pair: bool = False
    # 通用关系型 JSON 外键 JOIN 信号：两个不同 string 叶子值完全相同时为 1
    bias_same_string_value: bool = False
    # 通用关系型 2-Hop 外键实体 JOIN 信号：两个不同数组实体内部存在相同字符串叶子时，两实体内任意叶子对为 1
    bias_joined_group: bool = False
    # 对 first_diff/tree_dist/shared_group_depth 这类小整数结构层级使用离散 embedding，
    # 而不是 sinusoidal continuous 投影。默认关闭以保持简洁。
    bias_discrete_depths: bool = False
    bias_discrete_depth_bins: int = 128
    # 每层独立的 StructuralBias 投影（共享基底，允许浅层局部绑定 / 中层跨实例关系 / 深层全局聚合）
    per_layer_structural_bias: bool = False

    # ── Modern Transformer Backbone ──
    # 开启后替换 nn.TransformerEncoderLayer 为 RMSNorm + SwiGLU + 原生 SDPA 现代架构
    use_modern_block: bool = False
    # Per-head RMSNorm on Q and K (仅 use_modern_block=True 生效)
    use_qk_norm: bool = True
    # Per-head learnable log-temperature after QK-Norm (zero-init -> exact 1.0x initial scale)
    use_qk_temp: bool = False
    # Gated Attention (Position G1, NeurIPS 2025 Best Paper): Y' = SDPA(Q,K,V) * sigmoid(X W_g)
    use_gated_attn: bool = True
    # Differential Attention (Microsoft Research ICLR Oral): 双 softmax 相减消除无关叶子背景噪声
    use_diff_attn: bool = False
    # Value Residual (ResFormer): 深层 V 与首层 V_0 残差融合，保留原始高精度数值/实体表征
    use_value_residual: bool = False
    # Attention Residuals (AttnRes, Kimi 2026): 用 depth-wise softmax 注意力替代静态残差累加
    use_attn_res: bool = False
    # Kimi Block AttnRes 分块数 (0=Full AttnRes; >0 如 4=分为 4 块大幅降低计算/显存开销)
    attn_res_blocks: int = 0
    # Multi-Head Attention Residuals (MHAR): 深度路由头数 (1=标量权重; >1 如 4 允许通道子空间独立路由深度)
    attn_res_heads: int = 1
    # DeepSeek mHC (Manifold-Constrained Hyper-Connections): N 条并行残差流 + Sinkhorn-Knopp 双随机流形约束
    use_mhc: bool = False
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 10
    # Universal E(3)-Invariant Spatial Geometry Module (2-body radial RBF + 3-body angular)
    use_spatial: bool = False
    # True = 100% Pure-Transformer Factorized Pair-Value Injection inside SDPA (zero sidecar GNN)
    # False = Hybrid sidecar GeometricMessagePassingLayer
    use_spatial_pure_attn: bool = False
    # Conditional entity-normalized Pair-Value injection: normalizes spatial attention mass per query
    # via m / (m + tau_h) so variable-N / long-JSON documents never dilute geometric edge signals.
    use_spatial_entity_norm: bool = False
    # Layer-wise dynamic entity-edge co-evolution: periodically updates compact (B, N, N, d_edge)
    # representations from Transformer entity hidden states and projects dynamic attention bias deltas.
    use_spatial_dynamic_edge: bool = False
    # Spatial attention mechanism:
    #   "pair"       = precomputed 40-dim pairwise geometry + factorized Pair-Value injection
    #   "frame"      = zero-histogram multi-image Periodic Potential + Attention-Weighted Dynamic Directional Moments
    #   "dual_space" = zero-histogram Real-Space Adaptive Frame + Exact Reciprocal Ewald/Yukawa/Bloch + Main-SDPA Pair-Value
    #   "geo_mixer"  = pure FlashAttention + O(NK) SO(3)-Equivariant Scalar-Vector Geometric Mixer (zero reciprocal space)
    #   "multipole"  = pure FlashAttention + Single-Gather O(NK) Spherical-Multipole (l=1..4) Edge-Node Mixer + Global Equilibration
    spatial_mode: str = "pair"
    spatial_k_neighbors: int = 24
    spatial_d_edge: int = 64
    spatial_d_edge_mixer: int = 32
    spatial_d_geo: int = 128
    spatial_d_vec: int = 64
    spatial_radial_mode: str = "cosine"
    spatial_center_gate: bool = False
    spatial_global_readout: bool = False
    # Differentiable charge-neutral Latent-QEq equilibration inside MultipoleEdgeMixerLayer
    spatial_qeq: bool = False
    spatial_qeq_channels: int = 12
    # On-the-fly FP32 GPU reciprocal-space Split-Ewald (requires raw frac_coords + lattice via knn_cell)
    spatial_split_ewald: bool = False
    # Live supercell-invariant 3D edge-to-SDPA attention bias into Main Transformer FlashAttention
    spatial_attn_bias: bool = False
    # On-the-fly symmetric reverse-edge (rev_slot) bond coupling inside MultipoleEdgeMixerLayer
    spatial_rev_edge: bool = False
    # Native Full-Depth Multi-Query [MASK]_1..[MASK]_K Implicit Ensembling ("Attention-Level TabM", 1=off)
    multi_mask_k: int = 1
    # Document Pairformer (AlphaFold3 启发): 轻量级动态 Pair 表征 (B,S,S,pair_dim) + 外积更新 + 三角乘法
    use_pairformer: bool = False
    pair_dim: int = 32
    # Stochastic Depth (DropPath) 线性递增上限 (0.0 关闭)
    drop_path_rate: float = 0.0
    # Stochastic Input Leaf Dropout: 训练时随机屏蔽部分非 [MASK] 输入叶子，防止捷径过拟合 (0.0 关闭)
    leaf_drop_prob: float = 0.0
    # Global Register Tokens (Darcet et al. ICLR 2024): 全局可学习草稿本 token 数 (0 关闭)
    n_registers: int = 0
    
    # 傅里叶特征 (数值编码用)
    n_fourier_feats: int = 64   # 频率数 k，映射后维度为 2k = 128
    fourier_learnable: bool = True # 频率参数是否参与梯度更新
    # PLR-Octave 非线性数值编码 ([sin, cos, m] -> Linear -> SiLU -> Linear + residual)
    use_plr_numeric: bool = False
    # 2 层非线性文本投影 (Linear -> RMSNorm -> SiLU -> Linear)，增强冻结 LM 对短符号的区分度
    use_mlp_text_proj: bool = False
    # 零参数上下文文本消歧：将 string 叶子编码为 "key: value"（如 "element: I"）消除短符号词义冲突
    use_key_value_text: bool = False
    # 通用零初始化 CountSketch 开放词表字符串 ID 残差支路 (H=2, M=1024, D_id=32, 零领域预计算)
    use_countsketch_text: bool = False
    countsketch_buckets: int = 1024
    countsketch_dim: int = 32
    # 均衡模态/路径尺度归一化：修复 FrozenLM (norm=1) 与 node_type_emb/exponent_embed (norm≈20) 的 20× 初始尺度失衡
    use_balanced_emb_norm: bool = False
    # 用 JSON path embedding 对数值 token 做字段条件化 FiLM 调制。
    # 零初始化，开启时训练初始行为等价于无调制数值编码。
    numeric_path_film: bool = False
    
    # 科学计数法解构 (Two-Octave Smooth Mantissa-Exponent Split)
    # 指数嵌入的覆盖范围 (bins = max - min + 1, offset = -min)
    exponent_min: int = -50     # 最小指数 → ~1e-15
    exponent_max: int = 49      # 最大指数 → ~5.6e14
    
    # ── Loss 尾数空间配置 ──
    # frexp 归一化时指数的 clamp 范围 (控制 scale = 2^E 的上下界)
    # 默认 min=max=0 → scale 恒为 1,等价关闭尾数归一化(loss 退化为 Huber on arcsinh)
    # 如需启用:E_min=0 → scale≥1 防小值/零值梯度被放大;E_max=4 → scale≤16 适度归一化大值
    loss_exponent_min: int = 0
    loss_exponent_max: int = 0
    # 量级补偿指数: loss *= scale^k
    # =0: 无补偿（大值梯度弱）; =1: 均匀梯度（对齐 MAE）; >1: 偏重大值
    loss_scale_power: float = 0.0
    # 额外压缩尺度: s·arcsinh(m/s)，=1 通用默认; >1 进一步放宽 (如特定区间任务可设 5.0)
    loss_compression_scale: float = 1.0
    # 逐样本数值 loss:
    #   "huber" / "l1": frexp + arcsinh 压缩空间 loss
    #   "iqr_l1": 训练集 median/IQR 标准化空间上的纯 L1 loss (零超参、尺度不变、无 Jensen 偏置)
    #   "iqr_smooth_l1": 训练集 median/IQR 标准化空间上的 Smooth-L1 loss (零点附近二次平滑、外围严格 L1)
    #   "iqr_robust_l1": 训练集 median/IQR 标准化空间上的 Laplace 异方差鲁棒 L1 loss
    #   "quantile_crps": 中位数锚定单调分位数 CRPS + 训练集自动检测经验众数点质量混合栏栅 (Exact Bayes-L1 混合 CDF 二分)
    numeric_loss: str = "huber"
    # Huber loss 的 L1/L2 转折点；仅 numeric_loss="huber" 时生效
    numeric_huber_delta: float = 1.0
    # iqr_smooth_l1 / quantile_crps 在标准化空间 z 上的平滑转折半径 (默认 0.02 IQR，>98% 区间严格等价纯 L1)
    iqr_smooth_beta: float = 0.02
    # quantile_crps 参数（仅 numeric_loss="quantile_crps" 生效）
    quantile_num_levels: int = 17
    quantile_softplus_beta: float = 5.0
    quantile_mode_weight: float = 0.25
    quantile_mode_threshold: float = 0.05
    # iqr_robust_l1 的 log_sigma 截断范围
    robust_log_sigma_min: float = -6.0
    robust_log_sigma_max: float = 4.0
    
    # ── 零值分类头 ──
    use_zero_head: bool = False     # 是否启用零值分类头
    zero_threshold: float = 0.01   # |target| < 此值视为"零值"（训练标签）
    zero_neg_weight: float = 1.0    # 非零样本在 BCE 中的权重（>1 惩罚误杀，即把非零判为零）

    # ── Decode Head & 辅助分布损失 ──
    # "linear": 原始单层线性头; "mlp": Residual SwiGLU MLP 头; "tabm": TabM 多头独立损失隐式集成
    decode_head_type: str = "linear"
    tabm_k: int = 16
    # 辅助 HL-Gauss 分布交叉熵权重 (在 asinh(z) 空间分桶，0.0 关闭)
    hl_gauss_weight: float = 0.0
    hl_gauss_bins: int = 64
    # 余弦退火 HL-Gauss 权重到 0 的训练进度比例 (0.0=不退火常数权重; e.g. 0.5=前 50% epoch 退火到 0)
    hl_gauss_anneal_frac: float = 0.0


@dataclass
class TrainConfig:
    batch_size: int = 160
    lr: float = 1e-4            # AdamW 学习率
    spatial_lr: Optional[float] = None  # 独立空间几何分支 AdamW 学习率（None 时沿用 lr，不放大 bias_lr）
    weight_decay: float = 0.01  # AdamW 权重衰减
    betas: tuple = (0.9, 0.95)  # AdamW 动量参数 (β1, β2)
    # 优化器选择: "adamw" 或 "muon" (Transformer 2D 权重用 Muon, 其余参数用 AdamW)
    optimizer: str = "adamw"
    muon_lr: float = 1e-3       # Muon 2D 矩阵学习率 (经 Moonlight 0.2*sqrt(max(m,n)) 标定)
    # 单衰减模型 EMA (0.0 关闭; e.g. 0.995 严格在内部验证集评估)
    ema_decay: float = 0.0
    # 结构 bias 编码器（整个 StructuralBiasEncoder）的 lr 倍率。
    # 各信号的基底已在编码器内归一化到 ‖b‖²=1（有效 lr 统一为 ~1×），此倍率是在该干净基线上
    # 主动选定的、统一施加的工作点——而非基底维数造成的偶然放大。
    # 动机：零初始化的 attention 偏置需赶在 backbone 锁死前长到决定性幅度（见赛跑/critical-period 假设）。
    # =1.0 关闭；恢复实验中 fork ≈20× 达到 0.188，故默认 20.0。挂在编码器角色上而非单个信号，保持 schema-agnostic。
    structural_bias_lr_mult: float = 20.0
    device: str = "cuda"
    num_workers: int = 0        # DataLoader 进程数 (0=主进程，避免 fork COW 开销)
    max_cpu_workers: int = 32   # 全局 CPU 密集型任务（如数据预处理）的最大进程数
    
    checkpoint_dir: str = "checkpoints"


# ═══════════════════════════════════════════════════════════════
# 模型预设 — 通过 --model-size 一键切换
# ═══════════════════════════════════════════════════════════════
#   内存瓶颈是注意力的 O(S²)，与 d_model 无关，因此 batch_size 不需要随模型变
#
#   Size   | d_model | layers | heads | d_ff  | dropout | weight_decay
#   -------|---------|--------|-------|-------|---------|-------------
#   small  |   192   |   4    |   4   |  768  |  0.10   |    0.01
#   medium |   384   |   6    |   6   | 1536  |  0.10   |    0.01
#   large  |   512   |   8    |   8   | 2048  |  0.10   |    0.01
#   xl     |   768   |  12    |  12   | 3072  |  0.10   |    0.01

MODEL_PRESETS = {
    "small": {
        "model": dict(d_model=192, n_layers=4, n_heads=4, d_ff=768, dropout=0.10),
        "train": dict(weight_decay=0.01),
    },
    "medium": {
        "model": dict(d_model=384, n_layers=6, n_heads=6, d_ff=1536, dropout=0.10),
        "train": dict(weight_decay=0.01),
    },
    "large": {
        "model": dict(d_model=512, n_layers=8, n_heads=8, d_ff=2048, dropout=0.10),
        "train": dict(weight_decay=0.01),
    },
    "xl": {
        "model": dict(d_model=768, n_layers=12, n_heads=12, d_ff=3072, dropout=0.10),
        "train": dict(weight_decay=0.01),
    },
}

# ═══════════════════════════════════════════════════════════════
# 架构预设 — 通过 --arch 一键切换语义化架构预设
# ═══════════════════════════════════════════════════════════════
_MODERN_CORE_MODEL = dict(
    use_modern_block=True,
    use_qk_norm=True,
    use_gated_attn=True,
    per_layer_structural_bias=True,
    bias_same_parent=True,
    bias_shared_group_depth=True,
    bias_value_type_pair=True,
    bias_same_string_value=True,
    bias_discrete_depths=True,
    use_value_residual=True,
    numeric_loss="iqr_smooth_l1",
)

ARCH_PRESETS = {
    # Legacy baseline DocumentTransformer (standard TransformerEncoderLayer + AdamW)
    "baseline": {
        "model": dict(),
        "train": dict(),
    },
    # Non-spatial modern backbone: ModernBlock (RMSNorm + SwiGLU + QK-Norm + GatedAttn G1)
    # + Per-Layer 8-Signal StructuralBias + Universal Foreign-Key JOIN + ResFormer Value Residual
    # + AttnRes + TabM(16) implicit ensemble + Hybrid Muon-AdamW + ModelEMA(0.995)
    "modern": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=True,
            decode_head_type="tabm",
            tabm_k=16,
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # DeepSeek mHC-4 (4 parallel doubly-stochastic Sinkhorn-Knopp residual streams) variant
    "modern_mhc": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=10,
            decode_head_type="tabm",
            tabm_k=16,
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # High-throughput modern variant (omits AttnRes/mHC; ~1.5x faster with Value Residual + Muon + EMA)
    "modern_fast": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=False,
            decode_head_type="tabm",
            tabm_k=16,
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # Hybrid sidecar geometric message passing + modern DocumentTransformer backbone
    "spatial_hybrid": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=True,
            use_spatial=True,
            spatial_d_edge=64,
            spatial_d_geo=128,
            decode_head_type="tabm",
            tabm_k=16,
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # Unified 100% Pure-Transformer spatial + relational + tree architecture:
    # Entity-Normalized Pair-Value Injection + Full-Depth Multi-Query [MASK]_K
    # + Residual SwiGLU Nonlinear Readout (handles both bounded and heavy-tailed targets)
    "unified": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=False,
            use_spatial=True,
            use_spatial_pure_attn=True,
            use_spatial_entity_norm=True,
            spatial_d_edge=64,
            multi_mask_k=8,
            decode_head_type="mlp",
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # Zero-histogram multi-image Periodic Potential + Attention-Weighted Dynamic Directional Moments
    # (no 40-dim histograms, no fixed cutoffs, no multi-image collision)
    "spatial_frame": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=False,
            use_spatial=True,
            spatial_mode="frame",
            spatial_k_neighbors=24,
            use_spatial_pure_attn=False,
            use_spatial_entity_norm=False,
            multi_mask_k=8,
            decode_head_type="mlp",
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # Dual-Space Unified Pure Transformer (Real-Space Adaptive Directional Frame
    # + Exact Reciprocal-Space Ewald/Yukawa/Bloch Green's Functions + Main-SDPA Pair-Value + Triangle Update):
    # ZERO 40-dim histograms, ZERO external oxidation-state Ewald hacks, full [MASK]<->geometry coupling.
    "dual_space": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=False,
            use_spatial=True,
            spatial_mode="dual_space",
            spatial_k_neighbors=24,
            use_spatial_pure_attn=True,
            use_spatial_entity_norm=True,
            spatial_d_edge=64,
            multi_mask_k=8,
            decode_head_type="mlp",
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # Universal O(NK) SO(3)-Equivariant Scalar-Vector Geometric Mixer + Pure FlashAttention:
    # Zero reciprocal space, zero `if periodic:`, zero O(NK^2) P_stack, zero manual Pair-Value SDPA.
    # Sequential inside ModernDocEncoderLayer before Main FlashAttention SDPA (full Muon + all-L [MASK] coupling).
    "geo_mixer": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_attn_res=False,
            use_spatial=True,
            spatial_mode="geo_mixer",
            spatial_k_neighbors=24,
            spatial_d_geo=128,
            spatial_d_vec=64,
            use_spatial_pure_attn=False,
            use_spatial_entity_norm=False,
            multi_mask_k=8,
            decode_head_type="mlp",
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
    # 4-Way Consensus Universal Document Transformer ("multipole_doc"):
    # Balanced RMSNorm + MLP Text Proj + PLR-Octave + Path-FiLM + Block-AttnRes(4,4) + R=4 Registers
    # + Per-Head Learnable QK-Temp + Single-Gather O(NK) l=1..4 Spherical-Multipole Edge-Node Mixer
    # + Supercell-Invariant O(N) Global Equilibration + 100% Native FlashAttention.
    "multipole_doc": {
        "model": dict(
            **_MODERN_CORE_MODEL,
            use_balanced_emb_norm=True,
            use_mlp_text_proj=True,
            use_plr_numeric=True,
            numeric_path_film=True,
            use_qk_temp=True,
            use_attn_res=True,
            attn_res_blocks=4,
            attn_res_heads=4,
            n_registers=4,
            use_spatial=True,
            spatial_mode="multipole",
            spatial_k_neighbors=24,
            spatial_d_geo=128,
            spatial_d_edge_mixer=32,
            use_spatial_pure_attn=False,
            use_spatial_entity_norm=False,
            multi_mask_k=8,
            decode_head_type="mlp",
        ),
        "train": dict(
            optimizer="muon",
            muon_lr=5e-4,
            ema_decay=0.995,
        ),
    },
}


def get_configs(size: str = "large", arch: str = "baseline"):
    """根据规模预设与架构预设返回 (ModelConfig, TrainConfig)。"""
    if size not in MODEL_PRESETS:
        raise ValueError(f"Unknown model size '{size}'. Choose from: {list(MODEL_PRESETS.keys())}")
    if arch not in ARCH_PRESETS:
        raise ValueError(f"Unknown arch preset '{arch}'. Choose from: {list(ARCH_PRESETS.keys())}")

    size_preset = MODEL_PRESETS[size]
    arch_preset = ARCH_PRESETS[arch]
    model_kwargs = {**size_preset["model"], **arch_preset["model"]}
    train_kwargs = {**size_preset["train"], **arch_preset["train"]}
    return ModelConfig(**model_kwargs), TrainConfig(**train_kwargs)
