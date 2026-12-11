import torch
import torch.nn as nn
from torch import Tensor
from typing import List

from .json_parser import LeafNode
from .frozen_lm import FrozenLM
from .value_encoder import ValueEncoder
from .path_encoder import GRUPathEncoder
from config import ModelConfig

class TokenEmbedding(nn.Module):
    """
    负责将所有解析出的 LeafNode 转化为 (N, d_model) 的最终 token embedding。
    
    最终嵌入 = 值编码 + 路径编码（不再包含组嵌入，组信息由结构偏置在注意力层提供）
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_model = config.d_model
        self.frozen_lm_dim = config.frozen_lm_dim
        
        self.balanced_norm = config.use_balanced_emb_norm
        self.value_encoder = ValueEncoder(
            d_model=config.d_model,
            frozen_lm_dim=config.frozen_lm_dim,
            n_fourier_feats=config.n_fourier_feats,
            fourier_learnable=config.fourier_learnable,
            exponent_min=config.exponent_min,
            exponent_max=config.exponent_max,
            numeric_path_film=config.numeric_path_film,
            use_plr_numeric=config.use_plr_numeric,
            use_mlp_text_proj=config.use_mlp_text_proj,
            balanced_norm=config.use_balanced_emb_norm,
            use_countsketch_text=config.use_countsketch_text,
            countsketch_buckets=config.countsketch_buckets,
            countsketch_dim=config.countsketch_dim,
        )
        
        self.path_encoder = GRUPathEncoder(
            frozen_lm_dim=config.frozen_lm_dim,
            d_model=config.d_model,
            balanced_norm=config.use_balanced_emb_norm,
        )
        if self.balanced_norm:
            self.val_out_norm = nn.LayerNorm(config.d_model)
            self.path_out_norm = nn.LayerNorm(config.d_model)
        else:
            self.val_out_norm = None
            self.path_out_norm = None
        self.use_key_value_text = bool(getattr(config, "use_key_value_text", False))

    def forward(self, leaves: List[LeafNode], frozen_lm: FrozenLM) -> Tensor:
        """
        leaves: Batch 内展平的叶子节点列表，长度为 N
        返回: (N, d_model) 的张量
        """
        N = len(leaves)
        device = self.value_encoder.mask_token.device
        if N == 0:
            return torch.zeros(0, self.d_model, device=device)
            
        # ── 第一步：收集所有需要 FrozenLM 编码的唯一文本 ──
        all_unique_texts = set()
        str_values = []
        str_indices = []
        
        for i, leaf in enumerate(leaves):
            if leaf.value_type == "string":
                s_text = f"{leaf.path[-1]}: {leaf.value}" if (self.use_key_value_text and leaf.path) else leaf.value
                all_unique_texts.add(s_text)
                str_values.append(s_text)
                str_indices.append(i)
            for p in leaf.path:
                all_unique_texts.add(p)
        
        # 一次性编码所有唯一文本，构建查找表
        if all_unique_texts:
            unique_list = list(all_unique_texts)
            unique_embs = frozen_lm.encode(unique_list)  # (K, lm_dim) — 单次调用
            text_to_idx = {t: j for j, t in enumerate(unique_list)}
        else:
            unique_embs = None
            text_to_idx = {}

        # ── 第二步：对 batch 内唯一 (path, path_types) 去重后运行一次 GRUPathEncoder ──
        # GRUPathEncoder 无 dropout，对唯一路径跑一次再按索引广播与逐叶重复计算严格数学等价
        unique_paths = []
        path_key_to_idx = {}
        leaf_to_path_idx = []
        for leaf in leaves:
            key = (tuple(leaf.path), tuple(leaf.path_types))
            u_idx = path_key_to_idx.get(key)
            if u_idx is None:
                u_idx = len(unique_paths)
                path_key_to_idx[key] = u_idx
                unique_paths.append(key)
            leaf_to_path_idx.append(u_idx)

        U = len(unique_paths)
        lm_dim = frozen_lm.dim()
        max_path_len = max((len(p) for p, _ in unique_paths), default=0)

        types_data = []
        lens_data = []
        row_indices = []
        col_indices = []
        emb_indices = []
        for u_idx, (p_texts, p_types) in enumerate(unique_paths):
            L = len(p_types)
            lens_data.append(L)
            types_data.extend(p_types)
            types_data.extend([0] * (max_path_len - L))  # padding
            for j, text in enumerate(p_texts):
                row_indices.append(u_idx)
                col_indices.append(j)
                emb_indices.append(text_to_idx[text])

        path_types = torch.tensor(types_data, dtype=torch.long, device=device
                                  ).reshape(U, max_path_len)
        valid_lens = torch.tensor(lens_data, dtype=torch.long, device=device)
        path_text_embs = torch.zeros(U, max_path_len, lm_dim, device=device)
        if row_indices:
            path_text_embs[row_indices, col_indices] = unique_embs[emb_indices]

        path_depths = torch.zeros(U, max_path_len, dtype=torch.long, device=device)
        unique_path_embs = self.path_encoder(path_text_embs, path_depths, path_types, valid_lens)
        leaf_path_idx_t = torch.tensor(leaf_to_path_idx, dtype=torch.long, device=device)
        path_embs = unique_path_embs[leaf_path_idx_t]

        # ── 第三步：值编码 ──
        if str_values:
            lm_value_embs = unique_embs[[text_to_idx[s] for s in str_values]]
        else:
            lm_value_embs = None

        node_types = [l.value_type for l in leaves]
        raw_values = [l.value for l in leaves]
        if self.path_out_norm is not None:
            path_embs = self.path_out_norm(path_embs)
        val_embs = self.value_encoder(
            node_types,
            raw_values,
            lm_embeddings=lm_value_embs,
            path_context=path_embs if self.value_encoder.numeric_path_film else None,
        )
        if self.val_out_norm is not None:
            val_embs = self.val_out_norm(val_embs)
        
        # ── 最终求和（值 + 路径，组信息由结构偏置在注意力层提供）──
        return val_embs + path_embs
