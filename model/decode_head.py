import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from config import ModelConfig


class DecodeHead(nn.Module):
    """
    负责从 Transformer 输出的掩码位置提取预测值。

    支持三种数值解码头 (config.decode_head_type):
      - "linear": 单层线性头 (默认)
      - "mlp":    Residual SwiGLU MLP 头 (零初始化残差分支)
      - "tabm":   TabM (ICLR 2025) K-头秩-1 隐式集成解码器 (训练独立逐头计算 loss，推理取均值)

    可选辅助 HL-Gauss (ICML 2024) 分布分类头 (config.hl_gauss_weight > 0):
      在 asinh(z) 压缩标准化空间上构造高斯平滑直方图分布交叉熵，为 Transformer 主干提供稠密梯度。
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.decode_head_type = config.decode_head_type
        self.tabm_k = config.tabm_k

        # 数值预测：输出 1 维标量（启用 IQR 标准化时输出 z_hat，否则直接输出物理量 y_hat）
        if self.decode_head_type == "linear":
            self.num_head = nn.Linear(config.d_model, 1)
            nn.init.normal_(self.num_head.weight, std=0.001)
            nn.init.constant_(self.num_head.bias, 0.0)
        elif self.decode_head_type == "mlp":
            self.num_head = nn.Linear(config.d_model, 1)
            nn.init.normal_(self.num_head.weight, std=0.001)
            nn.init.constant_(self.num_head.bias, 0.0)
            hidden = max(64, config.d_model // 2)
            self.mlp_norm = nn.LayerNorm(config.d_model)
            self.mlp_gate = nn.Linear(config.d_model, hidden)
            self.mlp_up = nn.Linear(config.d_model, hidden)
            self.mlp_drop = nn.Dropout(config.dropout)
            self.mlp_out = nn.Linear(hidden, 1)
            nn.init.zeros_(self.mlp_out.weight)
            nn.init.zeros_(self.mlp_out.bias)
        elif self.decode_head_type == "tabm":
            K = config.tabm_k
            D = config.d_model
            hidden = max(64, D // 2)
            # TabM initialization: first adapter randomized around 1.0 to diversify members;
            # subsequent adapter initialized to exact 1.0 for stable early optimization.
            self.tabm_norm = nn.LayerNorm(D)
            self.tabm_r_in = nn.Parameter(1.0 + 0.1 * torch.randn(K, D))
            self.tabm_fc1 = nn.Linear(D, hidden)
            self.tabm_drop = nn.Dropout(config.dropout)
            self.tabm_r_mid = nn.Parameter(torch.ones(K, hidden))
            self.tabm_w_out = nn.Parameter(torch.randn(K, hidden) * 0.01)
            self.tabm_b_out = nn.Parameter(torch.zeros(K))
            self.tabm_w_skip = nn.Parameter(torch.randn(K, D) * 0.001)
            self.num_head = None
        else:
            raise ValueError(f"Unknown decode_head_type: {self.decode_head_type!r}")

        # 布尔预测：输出 1 维 logits
        self.bool_head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.bool_head.weight, std=0.01)

        # 文本预测：将 d_model 投射回 LM embedding 空间，然后算 cosine similarity 或 InfoNCE
        self.text_head = nn.Linear(config.d_model, config.frozen_lm_dim)
        nn.init.normal_(self.text_head.weight, std=0.01)

        # 零值分类：预测 target 是否 ≈ 0
        self.zero_head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.zero_head.weight, std=0.01)
        nn.init.constant_(self.zero_head.bias, 0.0)

        # 训练集目标分布仿射标定参数（默认 shift=0, scale=1 退化为恒等映射；随 state_dict 自动保存/恢复）
        self.register_buffer("target_shift", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("target_scale", torch.tensor(1.0, dtype=torch.float32))

        # 异方差偶然不确定度头（仅 iqr_robust_l1 时初始化，保证其他模式 RNG 完全一致）
        if config.numeric_loss == "iqr_robust_l1":
            self.log_sigma_head = nn.Linear(config.d_model, 1)
            nn.init.normal_(self.log_sigma_head.weight, std=0.001)
            nn.init.constant_(self.log_sigma_head.bias, 0.0)
        else:
            self.log_sigma_head = None

        # 辅助 HL-Gauss 分布头（仅 hl_gauss_weight > 0 时初始化）
        if config.hl_gauss_weight > 0.0:
            self.hl_gauss_bins = config.hl_gauss_bins
            self.hl_gauss_head = nn.Linear(config.d_model, config.hl_gauss_bins)
            nn.init.normal_(self.hl_gauss_head.weight, std=0.01)
            nn.init.constant_(self.hl_gauss_head.bias, 0.0)
            self.register_buffer("hl_u_min", torch.tensor(-3.0, dtype=torch.float32))
            self.register_buffer("hl_u_max", torch.tensor(3.0, dtype=torch.float32))
        else:
            self.hl_gauss_bins = 0
            self.hl_gauss_head = None

        # 原生全深度多查询 [MASK]_1..[MASK]_K 解码头
        # - decode_head_type == "linear": 纯线性内积读出
        # - decode_head_type == "mlp":    线性残差直连 + 共享 SwiGLU 非线性分支（零初始化输出，
        #                                 带 Dropout 正则化且无上界，适配重尾回归目标）
        self.multi_mask_k = config.multi_mask_k
        if config.multi_mask_k > 1:
            self.multi_mask_w = nn.Parameter(torch.randn(config.multi_mask_k, config.d_model) * 0.001)
            self.multi_mask_b = nn.Parameter(torch.zeros(config.multi_mask_k))
            if self.decode_head_type == "mlp":
                hidden = max(64, config.d_model // 2)
                self.multi_mask_mlp_out = nn.Parameter(torch.zeros(config.multi_mask_k, hidden))
            else:
                self.multi_mask_mlp_out = None
        else:
            self.multi_mask_w = None
            self.multi_mask_b = None
            self.multi_mask_mlp_out = None

    def set_target_scaler(self, shift: float, scale: float) -> None:
        scale_f = float(scale)
        if scale_f <= 0.0:
            raise ValueError(f"target_scale must be positive, got {scale_f}")
        self.target_shift.fill_(float(shift))
        self.target_scale.fill_(scale_f)

    def set_hl_gauss_bounds(self, u_min: float, u_max: float) -> None:
        """设置 asinh(z) 空间的 HL-Gauss 分桶边界（仅用训练集拟合）。"""
        if self.hl_gauss_head is None:
            return
        if u_max <= u_min + 1e-4:
            u_min, u_max = u_min - 1.0, u_max + 1.0
        self.hl_u_min.fill_(float(u_min))
        self.hl_u_max.fill_(float(u_max))

    def compute_hl_gauss_loss(self, x_mask: Tensor, z_true: Tensor) -> Tensor:
        """
        在 u = asinh(z) 空间计算 HL-Gauss (ICML 2024) 分布交叉熵损失。
        asinh(z) 在主体区间近线性、在重尾区对数压缩，使 64 桶同时兼顾主体精度与重尾覆盖。
        """
        if self.hl_gauss_head is None:
            return torch.tensor(0.0, device=x_mask.device)
        with torch.amp.autocast("cuda", enabled=False):
            logits = self.hl_gauss_head(x_mask.float())  # (N, B)
            B = self.hl_gauss_bins
            u_min = self.hl_u_min.float()
            u_max = self.hl_u_max.float()
            bin_width = (u_max - u_min) / B
            sigma = 0.75 * bin_width
            edges = torch.linspace(0.0, 1.0, B + 1, device=x_mask.device, dtype=torch.float32)
            edges = u_min + edges * (u_max - u_min)  # (B+1,)

            u_true = torch.asinh(z_true.float()).clamp(min=u_min, max=u_max)  # (N,)
            cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - u_true.unsqueeze(1)) / (math.sqrt(2.0) * sigma)))
            probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
            probs = probs / probs.sum(dim=-1, keepdim=True)
            log_probs = F.log_softmax(logits, dim=-1)
            return -(probs * log_probs).sum(dim=-1).mean()

    def predict_number_normalized_multi(self, x_mask: Tensor) -> Tensor:
        """
        仅 decode_head_type == 'tabm' 使用：返回全部 K 个隐式集成成员的标准化预测 (N_mask, K) (FP32)。
        """
        if self.decode_head_type != "tabm":
            return self.predict_number_normalized(x_mask).unsqueeze(-1)
        with torch.amp.autocast("cuda", enabled=False):
            x = x_mask.float()  # (N, D)
            x_n = self.tabm_norm(x)
            # (N, K, D) via rank-1 input adapter
            xk = x_n.unsqueeze(1) * self.tabm_r_in.unsqueeze(0)
            h = F.silu(self.tabm_fc1(xk))  # (N, K, H)
            h = self.tabm_drop(h) * self.tabm_r_mid.unsqueeze(0)
            out_mlp = (h * self.tabm_w_out.unsqueeze(0)).sum(dim=-1) + self.tabm_b_out.unsqueeze(0)  # (N, K)
            out_skip = torch.einsum("nd,kd->nk", x, self.tabm_w_skip)
            return out_mlp + out_skip

    def predict_number_normalized(self, x_mask: Tensor) -> Tensor:
        """
        x_mask: (N_mask, d_model)
        返回标准化空间标量 z_hat: (N_mask,) (FP32)
        """
        with torch.amp.autocast("cuda", enabled=False):
            x = x_mask.float()
            if self.decode_head_type == "linear":
                return self.num_head(x).squeeze(-1)
            elif self.decode_head_type == "mlp":
                h = self.mlp_norm(x)
                delta = self.mlp_out(self.mlp_drop(F.silu(self.mlp_gate(h)) * self.mlp_up(h)))
                return (self.num_head(x) + delta).squeeze(-1)
            elif self.decode_head_type == "tabm":
                return self.predict_number_normalized_multi(x).mean(dim=-1)
            raise ValueError(f"Unknown decode_head_type: {self.decode_head_type!r}")

    def predict_log_sigma(self, x_mask: Tensor) -> Tensor:
        """
        x_mask: (N_mask, d_model)
        返回截断后的异方差对数尺度 log_sigma: (N_mask,) (FP32)
        """
        if self.log_sigma_head is None:
            raise RuntimeError("log_sigma_head requires config.numeric_loss == 'iqr_robust_l1'")
        with torch.amp.autocast("cuda", enabled=False):
            raw = self.log_sigma_head(x_mask.float()).squeeze(-1)
            return raw.clamp(self.config.robust_log_sigma_min, self.config.robust_log_sigma_max)

    def predict_number_normalized_multiquery(self, x_mk: Tensor) -> Tensor:
        """
        x_mk: (N, K, d_model) -> 返回 K 个全深度独立查询头的标准化预测 (N, K) (FP32)
        """
        with torch.amp.autocast("cuda", enabled=False):
            x = x_mk.float()
            out = (
                torch.einsum("nkd,kd->nk", x, self.multi_mask_w.float())
                + self.multi_mask_b.float().unsqueeze(0)
            )
            if self.multi_mask_mlp_out is not None:
                h = self.mlp_norm(x)
                h = self.mlp_drop(F.silu(self.mlp_gate(h)) * self.mlp_up(h))
                out = out + torch.einsum("nkh,kh->nk", h, self.multi_mask_mlp_out.float())
            return out

    def predict_number_multiquery(self, x_mk: Tensor) -> Tensor:
        """返回 K 个全深度独立查询头在物理空间的集成均值预测 (N,) (FP32)。"""
        z_hat = self.predict_number_normalized_multiquery(x_mk).mean(dim=-1)
        return self.target_shift.float() + self.target_scale.float() * z_hat

    def predict_number(self, x_mask: Tensor) -> Tensor:
        """
        x_mask: (N_mask, d_model)
        返回原物理空间预测值 y_hat: (N_mask,) (FP32)
        """
        z_hat = self.predict_number_normalized(x_mask)
        return self.target_shift.float() + self.target_scale.float() * z_hat

    def predict_boolean(self, x_mask: Tensor) -> Tensor:
        """
        返回: (N_mask,) logits
        """
        return self.bool_head(x_mask).squeeze(-1)

    def predict_string(self, x_mask: Tensor) -> Tensor:
        """
        返回: (N_mask, frozen_lm_dim)
        """
        return self.text_head(x_mask)

    def predict_is_zero(self, x_mask: Tensor) -> Tensor:
        """
        x_mask: (N_mask, d_model)
        返回: (N_mask,) logits
          > 0 表示预测为零值 (sigmoid > 0.5)
          < 0 表示预测为非零值
        """
        return self.zero_head(x_mask).squeeze(-1)
