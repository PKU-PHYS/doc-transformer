import torch
import torch.nn as nn
from torch import Tensor
from config import ModelConfig

class DecodeHead(nn.Module):
    """
    负责从 Transformer 输出的掩码位置提取预测值
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # 数值预测：输出 1 维标量（启用 IQR 标准化时输出 z_hat，否则直接输出物理量 y_hat）
        self.num_head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.num_head.weight, std=0.001)
        nn.init.constant_(self.num_head.bias, 0.0)
        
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

    def set_target_scaler(self, shift: float, scale: float) -> None:
        scale_f = float(scale)
        if scale_f <= 0.0:
            raise ValueError(f"target_scale must be positive, got {scale_f}")
        self.target_shift.fill_(float(shift))
        self.target_scale.fill_(scale_f)

    def predict_number_normalized(self, x_mask: Tensor) -> Tensor:
        """
        x_mask: (N_mask, d_model)
        返回标准化空间标量 z_hat: (N_mask,) (FP32)
        """
        with torch.amp.autocast("cuda", enabled=False):
            return self.num_head(x_mask.float()).squeeze(-1)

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
