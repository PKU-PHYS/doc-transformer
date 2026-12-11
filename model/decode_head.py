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

        # 中位数锚定单调分位数 CRPS + 通用经验众数点质量混合栏栅（仅 numeric_loss == "quantile_crps" 初始化）
        if config.numeric_loss == "quantile_crps":
            m_q = int(config.quantile_num_levels)
            if m_q < 3 or m_q % 2 == 0:
                raise ValueError(f"quantile_num_levels must be an odd integer >= 3, got {m_q}")
            self.quantile_m = m_q
            self.quantile_half = (m_q - 1) // 2
            self.quantile_beta = float(config.quantile_softplus_beta)
            taus = (torch.arange(m_q, dtype=torch.float32) + 0.5) / float(m_q)
            self.register_buffer("quantile_taus", taus)
            # 经验众数点质量状态（随 state_dict 自动保存/加载，严格仅在训练集拟合）
            self.register_buffer("mode_active", torch.tensor(False, dtype=torch.bool))
            self.register_buffer("mode_value", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("mode_z", torch.tensor(0.0, dtype=torch.float32))
            # 步长增量头与众数概率头：兼容单 [MASK] 与 multi_mask_k > 1
            n_spread = 2 * self.quantile_half
            if config.multi_mask_k > 1:
                self.q_delta_w = nn.Parameter(torch.zeros(config.multi_mask_k, config.d_model, n_spread))
                self.q_delta_b = nn.Parameter(torch.full((config.multi_mask_k, n_spread), -0.4))
                self.q_mode_w = nn.Parameter(torch.randn(config.multi_mask_k, config.d_model) * 0.001)
                self.q_mode_b = nn.Parameter(torch.zeros(config.multi_mask_k))
                self.q_delta_head = None
                self.q_mode_head = None
            else:
                self.q_delta_head = nn.Linear(config.d_model, n_spread)
                nn.init.zeros_(self.q_delta_head.weight)
                nn.init.constant_(self.q_delta_head.bias, -0.4)
                self.q_mode_head = nn.Linear(config.d_model, 1)
                nn.init.normal_(self.q_mode_head.weight, std=0.001)
                nn.init.constant_(self.q_mode_head.bias, 0.0)
                self.q_delta_w = None
                self.q_delta_b = None
                self.q_mode_w = None
                self.q_mode_b = None
        elif config.numeric_loss == "tobit_l1":
            # 通用左边界删失 Leaky-Tobit-L1（零新增参数，自动检测下界众数点质量）
            self.quantile_m = 0
            self.quantile_half = 0
            self.quantile_beta = 5.0
            self.q_delta_head = None
            self.q_mode_head = None
            self.q_delta_w = None
            self.q_delta_b = None
            self.q_mode_w = None
            self.q_mode_b = None
            self.register_buffer("mode_active", torch.tensor(False, dtype=torch.bool))
            self.register_buffer("mode_value", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("mode_z", torch.tensor(0.0, dtype=torch.float32))
        else:
            self.quantile_m = 0
            self.quantile_half = 0
            self.quantile_beta = 5.0
            self.q_delta_head = None
            self.q_mode_head = None
            self.q_delta_w = None
            self.q_delta_b = None
            self.q_mode_w = None
            self.q_mode_b = None

    def set_target_scaler(self, shift: float, scale: float) -> None:
        scale_f = float(scale)
        if scale_f <= 0.0:
            raise ValueError(f"target_scale must be positive, got {scale_f}")
        self.target_shift.fill_(float(shift))
        self.target_scale.fill_(scale_f)
        if hasattr(self, "mode_z"):
            self.mode_z.fill_((float(self.mode_value.item()) - float(shift)) / scale_f)

    def set_target_mode(self, mode_value: float, mode_fraction: float, is_lower_boundary: bool = True) -> None:
        """
        根据训练集目标经验众数占比自动决定是否启用点质量混合栏栅 / 左边界删失（零领域硬编码）。
        """
        if not hasattr(self, "mode_active"):
            return
        active = bool(float(mode_fraction) >= float(self.config.quantile_mode_threshold))
        if self.config.numeric_loss == "tobit_l1":
            active = active and bool(is_lower_boundary)
        self.mode_active.fill_(active)
        self.mode_value.fill_(float(mode_value))
        scale_f = max(float(self.target_scale.item()), 1e-12)
        shift_f = float(self.target_shift.item())
        self.mode_z.fill_((float(mode_value) - shift_f) / scale_f)
        if self.quantile_m > 0 and active and 0.0 < float(mode_fraction) < 1.0:
            prior_logit = math.log(float(mode_fraction) / (1.0 - float(mode_fraction)))
            with torch.no_grad():
                if self.q_mode_b is not None:
                    self.q_mode_b.fill_(prior_logit)
                elif self.q_mode_head is not None:
                    self.q_mode_head.bias.fill_(prior_logit)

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
        """返回 K 个全深度独立查询头在物理空间的集成预测 (N,) (FP32)。"""
        z_k = self.predict_number_normalized_multiquery(x_mk)
        if self.config.numeric_loss == "tobit_l1" and bool(self.mode_active.item()):
            # Median across K queries before clamping avoids Jensen positive smearing on boundary mode
            z_hat = torch.maximum(z_k.median(dim=-1).values, self.mode_z.float())
        else:
            z_hat = z_k.mean(dim=-1)
        return self.target_shift.float() + self.target_scale.float() * z_hat

    def predict_number(self, x_mask: Tensor) -> Tensor:
        """
        x_mask: (N_mask, d_model)
        返回原物理空间预测值 y_hat: (N_mask,) (FP32)
        """
        z_hat = self.predict_number_normalized(x_mask)
        if self.config.numeric_loss == "tobit_l1" and bool(self.mode_active.item()):
            z_hat = torch.maximum(z_hat, self.mode_z.float())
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

    def _assemble_monotonic_quantiles(self, q_mid: Tensor, deltas_raw: Tensor) -> Tensor:
        """
        从锚定中位数 q_mid (...,) 与 2*half 维步长对数 deltas_raw (..., 2*half) 构造严格单调分位数 (..., M)。
        """
        half = self.quantile_half
        lo_raw, hi_raw = deltas_raw.split(half, dim=-1)
        lo_steps = F.softplus(lo_raw, beta=self.quantile_beta) * 0.25
        hi_steps = F.softplus(hi_raw, beta=self.quantile_beta) * 0.25
        # q_{mid - j} = q_mid - sum_{r=1}^j lo_steps[..., r-1], 从左到右按升序排列
        q_lo = q_mid.unsqueeze(-1) - torch.cumsum(lo_steps, dim=-1).flip(-1)
        q_hi = q_mid.unsqueeze(-1) + torch.cumsum(hi_steps, dim=-1)
        return torch.cat([q_lo, q_mid.unsqueeze(-1), q_hi], dim=-1)

    def predict_quantiles_and_mode_normalized(
        self, x_repr: Tensor, is_multiquery: bool = False
    ) -> tuple[Tensor, Tensor]:
        """
        返回标准化空间单调分位数与众数概率 logits:
          - is_multiquery=True:  x_repr (N, K, D) -> quantiles (N, K, M), mode_logits (N, K)
          - is_multiquery=False: x_repr (N, D)    -> quantiles (N, 1, M), mode_logits (N, 1)
        全部在 FP32 下执行以保证分位数严格单调与数值精度。
        """
        if self.quantile_m <= 0:
            raise RuntimeError("predict_quantiles_and_mode_normalized requires numeric_loss == 'quantile_crps'")
        with torch.amp.autocast("cuda", enabled=False):
            x = x_repr.float()
            if is_multiquery:
                q_mid = self.predict_number_normalized_multiquery(x)  # (N, K)
                deltas_raw = torch.einsum("nkd,kdm->nkm", x, self.q_delta_w.float()) + self.q_delta_b.float().unsqueeze(0)
                mode_logits = torch.einsum("nkd,kd->nk", x, self.q_mode_w.float()) + self.q_mode_b.float().unsqueeze(0)
            else:
                q_mid = self.predict_number_normalized(x).unsqueeze(1)  # (N, 1)
                deltas_raw = self.q_delta_head(x).unsqueeze(1)          # (N, 1, 2*half)
                mode_logits = self.q_mode_head(x)                       # (N, 1)
            quantiles = self._assemble_monotonic_quantiles(q_mid, deltas_raw)
            return quantiles, mode_logits

    def compute_quantile_crps_loss(
        self,
        x_repr: Tensor,
        targets_raw: Tensor,
        is_multiquery: bool = False,
    ) -> Tensor:
        """
        计算中位数锚定平滑 Pinball CRPS + （自动激活时）经验众数 BCE 混合栏栅损失。
        全部在 FP32 执行；即使整批样本全为众数也严格无 NaN。
        """
        with torch.amp.autocast("cuda", enabled=False):
            shift = self.target_shift.float()
            scale = self.target_scale.float()
            y_raw = targets_raw.float()
            z_true = (y_raw - shift) / scale  # (N,)

            quantiles, mode_logits = self.predict_quantiles_and_mode_normalized(
                x_repr, is_multiquery=is_multiquery
            )  # (N, K, M), (N, K)
            taus = self.quantile_taus.float().view(1, 1, -1)  # (1, 1, M)
            err = z_true.view(-1, 1, 1) - quantiles           # (N, K, M)
            abs_err = err.abs()
            beta = max(float(self.config.iqr_smooth_beta), 1e-6)
            huber_mag = torch.where(abs_err < beta, 0.5 * (err * err) / beta, abs_err - 0.5 * beta)
            pinball_w = torch.where(err >= 0.0, taus, 1.0 - taus)
            # 乘 2.0 使 tau=0.5 处梯度尺度与 iqr_smooth_l1 完全对齐
            per_sample_crps = (2.0 * huber_mag * pinball_w).mean(dim=(-2, -1))  # (N,)

            if bool(self.mode_active.item()):
                tol = max(1e-7, 1e-7 * float(scale.item()))
                is_mode = ((y_raw - self.mode_value.float()).abs() <= tol).float()  # (N,)
                is_mode_k = is_mode.unsqueeze(-1).expand_as(mode_logits)
                bce_loss = F.binary_cross_entropy_with_logits(
                    mode_logits, is_mode_k, reduction="mean"
                )
                non_mode_mask = 1.0 - is_mode
                # 按 N_total 归一避免小批全众数时 0/0 NaN 及方差爆炸
                cont_loss = (per_sample_crps * non_mode_mask).sum() / float(max(1, y_raw.numel()))
                return cont_loss + float(self.config.quantile_mode_weight) * bce_loss

            return per_sample_crps.mean()

    @staticmethod
    def bayes_l1_from_quantile_mixture(
        quantiles: Tensor,
        taus: Tensor,
        mode_probs: Tensor | None = None,
        mode_z: Tensor | None = None,
        n_bisect: int = 16,
    ) -> Tensor:
        """
        对 K 成员分位数混合分布（可选带位于 mode_z 的点质量 p_k）做全向量化二分，
        求数学上严格的 Bayes-L1 (MAE) 最优估计（即混合 CDF 的 0.5 分位数）。

        Args:
            quantiles: (N, K, M) 严格单调递增分位数
            taus:      (M,) 分位水平 (0 < tau_0 < ... < tau_{M-1} < 1)
            mode_probs: 可选 (N, K) 点质量概率 p_k ∈ [0, 1]
            mode_z:     可选标量点质量位置 z_mode
            n_bisect:   二分迭代步数 (16 步精度 < range / 65536)
        Returns:
            z_star: (N,) 混合分布严格中位数
        """
        N, K, M = quantiles.shape
        # 在两端外推 tau=0 与 tau=1 的端点构造连续分段线性 CDF
        left_gap = (quantiles[..., 1:2] - quantiles[..., 0:1]).clamp(min=1e-4)
        right_gap = (quantiles[..., -1:] - quantiles[..., -2:-1]).clamp(min=1e-4)
        q_ext = torch.cat([quantiles[..., 0:1] - left_gap, quantiles, quantiles[..., -1:] + right_gap], dim=-1)  # (N,K,M+2)
        q_left = q_ext[..., :-1]   # (N, K, M+1)
        q_right = q_ext[..., 1:]   # (N, K, M+1)
        q_span = (q_right - q_left).clamp(min=1e-6)

        tau_ext = torch.cat([
            taus.new_zeros(1),
            taus,
            taus.new_ones(1),
        ], dim=0)  # (M+2,)
        dtau = (tau_ext[1:] - tau_ext[:-1]).view(1, 1, -1)  # (1, 1, M+1)

        def _mix_cdf(z: Tensor) -> Tensor:
            # z: (N,) -> return F_mix(z): (N,)
            z_exp = z.view(N, 1, 1)
            frac = ((z_exp - q_left) / q_span).clamp(0.0, 1.0)
            f_cont = (frac * dtau).sum(dim=-1)  # (N, K)
            if mode_probs is not None and mode_z is not None:
                step = (z.unsqueeze(-1) >= mode_z).to(f_cont.dtype)  # (N, 1)
                f_k = mode_probs * step + (1.0 - mode_probs) * f_cont
            else:
                f_k = f_cont
            return f_k.mean(dim=-1)

        lo = q_ext[..., 0].amin(dim=-1) - 1e-4
        hi = q_ext[..., -1].amax(dim=-1) + 1e-4
        if mode_probs is not None and mode_z is not None:
            mz = mode_z.expand_as(lo)
            lo = torch.minimum(lo, mz - 1e-4)
            hi = torch.maximum(hi, mz + 1e-4)

        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            cdf_mid = _mix_cdf(mid)
            hi = torch.where(cdf_mid >= 0.5, mid, hi)
            lo = torch.where(cdf_mid < 0.5, mid, lo)

        z_star = 0.5 * (lo + hi)
        if mode_probs is not None and mode_z is not None:
            # 离散点质量处精确吸附：若 F_mix(mode_z^-) < 0.5 <= F_mix(mode_z) 则严格返回 mode_z
            mz_vec = mode_z.expand(N)
            cdf_left = _mix_cdf(mz_vec - 1e-5)
            cdf_at = _mix_cdf(mz_vec)
            at_mode = (cdf_left < 0.5) & (cdf_at >= 0.5)
            z_star = torch.where(at_mode, mz_vec, z_star)
        return z_star

    def predict_number_quantile_crps(
        self, x_repr: Tensor, is_multiquery: bool = False
    ) -> Tensor:
        """返回物理空间严格 Bayes-L1 最优预测 (N,) (FP32)。"""
        with torch.amp.autocast("cuda", enabled=False):
            quantiles, mode_logits = self.predict_quantiles_and_mode_normalized(
                x_repr, is_multiquery=is_multiquery
            )
            if bool(self.mode_active.item()):
                mode_probs = torch.sigmoid(mode_logits)
                mode_z = self.mode_z.float()
            else:
                mode_probs = None
                mode_z = None
            z_star = self.bayes_l1_from_quantile_mixture(
                quantiles, self.quantile_taus.float(), mode_probs=mode_probs, mode_z=mode_z
            )
            return self.target_shift.float() + self.target_scale.float() * z_star
