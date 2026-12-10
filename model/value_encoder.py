import hashlib
import math
import torch
import torch.nn as nn
from torch import Tensor


class CountSketchStringEncoder(nn.Module):
    """
    通用零初始化开放词表 CountSketch 字符串 ID 残差编码器（H=2 独立带符号哈希表）。
    - 使用跨进程/跨平台完全确定性的 blake2b 哈希（带内存缓存，零热路径开销）。
    - 输出投影严格零初始化：训练第 0 步与纯 FrozenLM 完全等价；训练中端到端为任意高频短符号
      （化学元素、空间群、股票代码、氨基酸残基、传感器 ID 等）学出零预计算的稠密身份流形。
    """

    def __init__(self, d_model: int, num_buckets: int = 1024, id_dim: int = 32):
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.id_dim = int(id_dim)
        self.inv_sqrt_h = 1.0 / math.sqrt(2.0)
        self.table0 = nn.Embedding(self.num_buckets, self.id_dim)
        self.table1 = nn.Embedding(self.num_buckets, self.id_dim)
        self.out_proj = nn.Linear(self.id_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self._hash_cache: dict[str, tuple[int, int, float, float]] = {}

    def _hash_string(self, s: str) -> tuple[int, int, float, float]:
        cached = self._hash_cache.get(s)
        if cached is not None:
            return cached
        digest = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
        idx0 = int.from_bytes(digest[0:2], "little") % self.num_buckets
        idx1 = int.from_bytes(digest[2:4], "little") % self.num_buckets
        s0 = 1.0 if (digest[4] & 1) == 0 else -1.0
        s1 = 1.0 if (digest[5] & 1) == 0 else -1.0
        val = (idx0, idx1, s0, s1)
        if len(self._hash_cache) < 65536:
            self._hash_cache[s] = val
        return val

    def forward(self, raw_strings: list[str], device: torch.device) -> Tensor:
        if not raw_strings:
            return torch.zeros(0, self.out_proj.out_features, device=device)
        idx0_l, idx1_l, s0_l, s1_l = [], [], [], []
        for s in raw_strings:
            i0, i1, s0, s1 = self._hash_string(str(s))
            idx0_l.append(i0)
            idx1_l.append(i1)
            s0_l.append(s0)
            s1_l.append(s1)
        idx0_t = torch.tensor(idx0_l, dtype=torch.long, device=device)
        idx1_t = torch.tensor(idx1_l, dtype=torch.long, device=device)
        s0_t = torch.tensor(s0_l, dtype=torch.float32, device=device).unsqueeze(-1)
        s1_t = torch.tensor(s1_l, dtype=torch.float32, device=device).unsqueeze(-1)
        h_id = (s0_t * self.table0(idx0_t) + s1_t * self.table1(idx1_t)) * self.inv_sqrt_h
        return self.out_proj(h_id)


class FourierFeatureEncoder(nn.Module):
    """
    傅里叶特征映射，消除标准 MLP 的谱偏见。
    将一维标量展开为高频正余弦特征，然后再投影回 d_model。
    
    在双倍程平滑 Mantissa-Exponent 架构中，此编码器处理归一化连续尾数 m ∈ (-1, 1)。
    可选 PLR (Piecewise/Periodic Linear Representation, Gorishniy et al. NeurIPS):
      将 [sin, cos, m] 经过带残差跳连的 2 层 SiLU 非线性变换，支持局部化凸峰与精确单调线性。
    """
    def __init__(self, n_feats: int, d_model: int, learnable: bool = True, use_plr: bool = False):
        super().__init__()
        self.use_plr = use_plr
        if learnable:
            # 对数均匀分布初始化频率，为 m ∈ [-1, 1] 优化
            # [0.1, 100]: 最低频率捕捉宏观趋势，最高频率区分 0.50 和 0.51 的微小差异
            freqs = 10.0 ** torch.empty(n_feats).uniform_(-1, 2)
            self.freqs = nn.Parameter(freqs) 
        else:
            freqs = 10.0 ** torch.linspace(-1, 2, n_feats)
            self.register_buffer('freqs', freqs)
            
        in_dim = (2 * n_feats + 1) if use_plr else (2 * n_feats)
        self.proj = nn.Linear(in_dim, d_model)

        # ── 有效学习率归一化 ──
        # fourier 特征 ‖b‖² = n_feats（每个频率 sin²+cos²=1）。固定基底 + 线性投影下，
        # 输出空间有效 lr ∝ ‖b‖²+1，使尾数相对最小参数化(Embedding)被隐式放大 ~(n_feats+1)×。
        # 把基底缩放到 ‖b‖²=1，使其有效 lr 与指数 Embedding 同量级，消除该隐藏自由度。
        self.feat_scale = (n_feats + (1.0 if use_plr else 0.0)) ** -0.5
        # 同步把 proj 权重 init 放大 1/feat_scale，使初始输出幅值不变 → 只改学习动力学，不改 init 分布。
        with torch.no_grad():
            self.proj.weight.mul_(1.0 / self.feat_scale)

        if use_plr:
            self.plr_out = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.plr_out.weight)
            nn.init.zeros_(self.plr_out.bias)
        else:
            self.plr_out = None

    def forward(self, x: Tensor) -> Tensor:
        # x shape: (N,) -> (N, 1)
        x_col = x.unsqueeze(-1)
        angles = x_col * self.freqs  # (N, 1) * (n_feats) -> (N, n_feats)
        if self.use_plr:
            fourier = torch.cat([angles.sin(), angles.cos(), x_col], dim=-1)
        else:
            fourier = torch.cat([angles.sin(), angles.cos()], dim=-1) # (N, 2*n_feats)
        fourier = fourier * self.feat_scale  # 归一化到 ‖b‖²=1（见 __init__）
        h = self.proj(fourier) # (N, d_model)
        if self.plr_out is not None:
            return h + self.plr_out(torch.nn.functional.silu(h))
        return h


class ValueEncoder(nn.Module):
    """
    统一的值编码器入口。
    根据叶子节点的类型调用不同的子编码器。
    
    数值编码采用双倍程 C^1 三角平滑插值 (Two-Octave Smooth Mantissa-Exponent Blending)：
      u = log2(|x| + 2^exponent_min),  e0 = floor(u),  alpha = u - e0 ∈ [0, 1)
      theta = (pi / 2) * alpha
      V_num = [cos²(theta)*Fourier(m0) + sin²(theta)*Fourier(m1)]
            + [cos(theta)*Embedding(e0) + sin(theta)*Embedding(e1)]
    消除硬 frexp 在 2^k 倍程边界与零点处的断崖跳变，同时严格维持 ‖b‖²=1 有效学习率标定。
    """
    def __init__(self, d_model: int, frozen_lm_dim: int, n_fourier_feats: int, fourier_learnable: bool,
                 exponent_min: int = -50, exponent_max: int = 49,
                 numeric_path_film: bool = False,
                 use_plr_numeric: bool = False,
                 use_mlp_text_proj: bool = False,
                 balanced_norm: bool = False,
                 use_countsketch_text: bool = False,
                 countsketch_buckets: int = 1024,
                 countsketch_dim: int = 32):
        super().__init__()
        self.numeric_path_film = numeric_path_film
        self.balanced_norm = balanced_norm
        self.text_rms_scale = (frozen_lm_dim ** 0.5) if balanced_norm else 1.0
        
        # ── 数值型编码：平滑双倍程尾数 + 正交指数嵌入 ──
        self.mantissa_encoder = FourierFeatureEncoder(
            n_feats=n_fourier_feats, 
            d_model=d_model, 
            learnable=fourier_learnable,
            use_plr=use_plr_numeric,
        )
        # 指数嵌入表：从 exponent_min/max 派生 bins 数和 offset
        n_exponent_bins = exponent_max - exponent_min + 1
        if n_exponent_bins < 2:
            raise ValueError(f"ValueEncoder requires at least 2 exponent bins, got {n_exponent_bins}")
        self.exponent_embed = nn.Embedding(n_exponent_bins, d_model)
        if balanced_norm:
            # 将尾数、指数、文本投影统一到相近 RMS 尺度，避免 exponent_embed 20× 淹没尾数与文本
            self.m_norm = nn.LayerNorm(d_model)
            self.e_norm = nn.LayerNorm(d_model)
        else:
            self.m_norm = None
            self.e_norm = None
        self.n_exponent_bins = n_exponent_bins
        self.exponent_offset = -exponent_min  # E=0 映射到 index -exponent_min
        if numeric_path_film:
            self.numeric_path_film_proj = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.numeric_path_film_proj.weight)
            nn.init.zeros_(self.numeric_path_film_proj.bias)
        else:
            self.numeric_path_film_proj = None
        
        # 文本型编码：先用 FrozenLM 得到特征，这里再做线性或 2 层非线性投影
        if use_mlp_text_proj:
            self.text_proj = nn.Sequential(
                nn.Linear(frozen_lm_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.text_proj = nn.Linear(frozen_lm_dim, d_model)
        if use_countsketch_text:
            self.countsketch_encoder = CountSketchStringEncoder(
                d_model=d_model,
                num_buckets=countsketch_buckets,
                id_dim=countsketch_dim,
            )
        else:
            self.countsketch_encoder = None
        
        # 布尔型编码：简单的 0/1 标量投影
        self.bool_proj = nn.Linear(1, d_model)
        
        # 掩码向量
        self.mask_token = nn.Parameter(torch.randn(d_model))
        
    def forward(self, node_types: list[str], raw_values: list, lm_embeddings: Tensor = None,
                path_context: Tensor = None) -> Tensor:
        """
        对一批混合类型的值进行编码。
        node_types: 长度为 N 的列表，如 ["number", "string", "mask", ...]
        raw_values: 长度为 N 的原始值列表，如 [2.1, "TiO2", "[MASK]", ...]
        lm_embeddings: 如果该 batch 中有 string，需在外部先用 FrozenLM 算出 (N_str, lm_dim) 传入。
                       如果没有 string，可传 None。
        path_context: 可选 (N, d_model) 路径上下文；启用 numeric_path_film 时只调制 number token。
        返回: (N, d_model) 的特征表示
        """
        N = len(node_types)
        device = self.mask_token.device
        out = torch.zeros(N, self.mask_token.size(0), device=device)
        
        # 为了高效处理，将不同类型分组
        num_indices = []
        num_vals = []
        
        str_indices = []
        
        bool_indices = []
        bool_vals = []
        
        mask_indices = []
        
        for i, (t, v) in enumerate(zip(node_types, raw_values)):
            if t == "number":
                num_indices.append(i)
                num_vals.append(float(v))
            elif t == "string":
                str_indices.append(i)
            elif t == "boolean":
                bool_indices.append(i)
                bool_vals.append(1.0 if v else 0.0)
            elif t == "mask":
                mask_indices.append(i)
            else:
                raise ValueError(f"Unknown value type: {t}")
                
        # ── 数值型：双倍程 C^1 三角平滑插值 ──
        if num_indices:
            raw64 = torch.tensor(num_vals, dtype=torch.float64, device=device)
            raw64 = torch.nan_to_num(raw64, nan=0.0, posinf=1e6, neginf=-1e6)

            eps = 2.0 ** (-self.exponent_offset)          # 2^exponent_min，防 log2(0)
            min_e0 = float(-self.exponent_offset)
            max_e0 = float(self.n_exponent_bins - 2 - self.exponent_offset) + (1.0 - 1e-9)
            u = torch.log2(raw64.abs() + eps).clamp(min=min_e0, max=max_e0)
            e0 = torch.floor(u)
            alpha = (u - e0).to(torch.float32).unsqueeze(-1)  # ∈ [0, 1)

            theta = alpha * (0.5 * torch.pi)
            c0, s1 = torch.cos(theta), torch.sin(theta)
            w0, w1 = c0.square(), s1.square()

            m0 = (raw64 * torch.exp2(-e0) * 0.5).to(torch.float32)  # ∈ (-1, 1)
            m1 = m0 * 0.5                                           # ∈ (-0.5, 0.5)
            idx0 = (e0.long() + self.exponent_offset).clamp(0, self.n_exponent_bins - 2)
            idx1 = idx0 + 1

            m_emb = w0 * self.mantissa_encoder(m0) + w1 * self.mantissa_encoder(m1)
            e_emb = c0 * self.exponent_embed(idx0) + s1 * self.exponent_embed(idx1)
            if self.m_norm is not None:
                m_emb = self.m_norm(m_emb)
                e_emb = self.e_norm(e_emb)
            num_emb = m_emb + e_emb

            if self.numeric_path_film:
                if path_context is None:
                    raise ValueError("numeric_path_film requires path_context.")
                film_params = self.numeric_path_film_proj(path_context[num_indices])
                scale_delta, shift = film_params.chunk(2, dim=-1)
                num_emb = num_emb * (1.0 + torch.tanh(scale_delta)) + shift
            out[num_indices] = num_emb.to(out.dtype)
            
        if str_indices:
            if lm_embeddings is None:
                raise ValueError("String nodes found but lm_embeddings is None.")
            if lm_embeddings.shape[0] != len(str_indices):
                raise ValueError(f"lm_embeddings 数量 ({lm_embeddings.shape[0]}) 与字符串节点数量 ({len(str_indices)}) 不符")
            # 注意：lm_embeddings 是已经在 GPU 上的张量
            str_in = lm_embeddings * self.text_rms_scale if self.balanced_norm else lm_embeddings
            str_emb = self.text_proj(str_in)
            if self.countsketch_encoder is not None:
                str_raw = [raw_values[i] for i in str_indices]
                str_emb = str_emb + self.countsketch_encoder(str_raw, device=device)
            out[str_indices] = str_emb.to(out.dtype)
            
        if bool_indices:
            bool_tensor = torch.tensor(bool_vals, dtype=torch.float32, device=device).unsqueeze(1) # (N_bool, 1)
            out[bool_indices] = self.bool_proj(bool_tensor).to(out.dtype)
            
        if mask_indices:
            out[mask_indices] = self.mask_token.to(out.dtype).expand(len(mask_indices), -1)
            
        return out
