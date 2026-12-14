"""
Matbench 数据集 — 嵌套 JSON 晶体结构的 mask-predict。

优化：
  - 初始化时预解析所有文档为 LeafNode 序列（避免 __getitem__ 重复解析）
  - 预计算 target 叶子索引
  - 预计算 structural_bias 字典（路径在训练中不变，无需每 batch 重算）
  - 支持磁盘缓存（跳过首次解析和 structural_bias 计算开销）

与 TabularDataset 的核心区别：
  - 每个样本的结构不同（site 数量不同）
  - 无 BallTree / 邻居：每个 structure 自包含全部信息
  - 路径深度更深 (2-4 层 vs tabular 的 2 层)
  - structural bias 天然区分不同 site（同一 sites 数组的不同元素）
"""

import os
import warnings
import pickle
import pathlib
import torch
from typing import List, Dict, Any, Tuple
from torch.utils.data import Dataset
from model.json_parser import LeafNode, JSONParser
from data.base import compute_single_structural_bias


class MatbenchDataset(Dataset):
    """
    Matbench 晶体结构数据集（预解析版）。

    初始化时一次性将所有 JSON doc 解析为 LeafNode 序列，
    并预计算每个样本的 structural_bias 字典。
    __getitem__ 只做 mask + 返回，速度极快。

    支持缓存：解析结果和 structural_bias 存到磁盘，下次直接加载。
    """

    def __init__(self, docs: list, max_tokens: int = 512,
                 target_key: str = "target",
                 cache_tag: str = None):
        """
        Args:
            docs: JSON dict 列表
            max_tokens: 最大 token 数
            target_key: 预测目标的 key 名
            cache_tag: 缓存标识 (e.g., "matbench_mp_gap_train")，
                       设为 None 则不缓存
        """
        self.max_tokens = max_tokens
        self.target_key = target_key

        # ── 尝试加载预解析缓存 ──
        cache_path = self._cache_path(cache_tag) if cache_tag else None

        if cache_path and cache_path.exists():
            print(f"    💾 Loading pre-parsed cache: {cache_path.name}")
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            self._all_leaves = cached["all_leaves"]
            self._target_indices = cached["target_indices"]
            self._all_structural_bias = cached["all_structural_bias"]
            self._n_truncated = cached["n_truncated"]
            print(f"    ✅ {len(self._all_leaves)} samples loaded from cache")
            if self._structural_bias_cache_missing_signals():
                print("    🔁 Cached structural bias is missing new signals; recomputing")
                self._precompute_structural_bias()
                self._save_cache(cache_path)
        else:
            # ── 预解析所有文档 ──
            print(f"    ⏳ Pre-parsing {len(docs)} documents...")
            self._all_leaves = []
            self._target_indices = []
            self._n_truncated = 0
            self._raw_spatial_feats = []
            self._raw_spatial_knn = []
            self._raw_spatial_dual = []
            self._raw_spatial_cell = []

            for i, doc in enumerate(docs):
                sp_feats = doc.get("_spatial_pair_feats") if isinstance(doc, dict) else None
                sp_knn = doc.get("_spatial_knn") if isinstance(doc, dict) else None
                sp_dual = doc.get("_spatial_dual_feats") if isinstance(doc, dict) else None
                sp_cell = doc.get("_spatial_cell") if isinstance(doc, dict) else None
                if isinstance(doc, dict) and any(k.startswith("_spatial") for k in doc):
                    parse_doc = {k: v for k, v in doc.items() if not k.startswith("_spatial")}
                else:
                    parse_doc = doc

                parser = JSONParser()
                leaves = parser.parse(
                    parse_doc, ["crystal"], [0], [JSONParser._key_hash("crystal")], []
                )

                # 截断前先定位 target leaf(structure_to_json 把 target 放在最后一个 key,
                # 朴素截断必砍掉它)
                orig_target_idx = -1
                for j, leaf in enumerate(leaves):
                    # target 一定在根级: path == ["crystal", target_key],长度为 2。
                    # 加深度约束跳过任何同名嵌套字段,避免取错位置。
                    if len(leaf.path) == 2 and leaf.path[-1] == target_key:
                        orig_target_idx = j
                        break

                # 截断: 保护 target leaf 与 spatial_sites 叶子不被砍掉（防止产生 nbr_idx 引用到的幽灵全 0 实体）
                if len(leaves) > max_tokens:
                    self._n_truncated += 1
                    warnings.warn(
                        f"Document {i} has {len(leaves)} tokens, exceeding "
                        f"max_tokens={max_tokens}. Truncating to {max_tokens} "
                        f"(target and spatial_sites leaves preserved if fitting).",
                        stacklevel=2,
                    )
                    spatial_indices = [
                        j for j, lf in enumerate(leaves)
                        if len(lf.path) >= 3 and lf.path[1] == "spatial_sites"
                    ]
                    keep_set = set(spatial_indices)
                    if orig_target_idx >= 0:
                        keep_set.add(orig_target_idx)
                    if len(keep_set) <= max_tokens:
                        # 保留全部 spatial_sites 与 target，并用前面的非空间特征叶子填满剩余预算
                        budget_other = max_tokens - len(keep_set)
                        chosen = []
                        other_taken = 0
                        for j in range(len(leaves)):
                            if j in keep_set:
                                chosen.append(j)
                            elif other_taken < budget_other:
                                chosen.append(j)
                                other_taken += 1
                        leaves = [leaves[j] for j in chosen]
                        target_idx = chosen.index(orig_target_idx) if orig_target_idx >= 0 else -1
                    elif orig_target_idx < 0:
                        leaves = leaves[:max_tokens]
                        target_idx = -1
                    elif orig_target_idx < max_tokens:
                        leaves = leaves[:max_tokens]
                        target_idx = orig_target_idx
                    else:
                        target_leaf = leaves[orig_target_idx]
                        leaves = leaves[:max_tokens - 1] + [target_leaf]
                        target_idx = max_tokens - 1
                else:
                    target_idx = orig_target_idx

                self._all_leaves.append(leaves)
                self._target_indices.append(target_idx)
                self._raw_spatial_feats.append(sp_feats)
                self._raw_spatial_knn.append(sp_knn)
                self._raw_spatial_dual.append(sp_dual)
                self._raw_spatial_cell.append(sp_cell)

                if (i + 1) % 10000 == 0:
                    print(f"      ... {i+1}/{len(docs)} parsed")

            print(f"    ✅ Pre-parsed {len(self._all_leaves)} documents")

            # ── 预计算 structural_bias (+ 可选 3D 空间成对几何张量与叶子实体映射) ──
            self._precompute_structural_bias()
            self._raw_spatial_feats = None
            self._raw_spatial_knn = None
            self._raw_spatial_dual = None
            self._raw_spatial_cell = None

            # ── 保存缓存 ──
            if cache_path:
                self._save_cache(cache_path)

        # ── 统一汇总报告(cache hit / miss 两条路径均走这里)──
        n_target_missing = sum(1 for t in self._target_indices if t < 0)
        if self._n_truncated > 0:
            warnings.warn(
                f"{self._n_truncated}/{len(self._all_leaves)} documents were truncated "
                f"to max_tokens={max_tokens} (target leaf preserved, other fields dropped).",
                stacklevel=2,
            )
        if n_target_missing > 0:
            warnings.warn(
                f"{n_target_missing}/{len(self._all_leaves)} documents have no "
                f"'{target_key}' key — these samples will raise at __getitem__.",
                stacklevel=2,
            )

    def _precompute_structural_bias(self):
        """预计算所有样本的 structural_bias 字典，各信号存为 int8 节省内存。"""
        n = len(self._all_leaves)
        print(f"    ⏳ Precomputing structural bias for {n} samples...")
        raw_sp = getattr(self, "_raw_spatial_feats", None)
        raw_knn = getattr(self, "_raw_spatial_knn", None)
        raw_dual = getattr(self, "_raw_spatial_dual", None)
        raw_cell = getattr(self, "_raw_spatial_cell", None)
        has_any_pair = raw_sp is not None and any(x is not None for x in raw_sp)
        has_any_knn = raw_knn is not None and any(x is not None for x in raw_knn)
        has_any_dual = raw_dual is not None and any(x is not None for x in raw_dual)
        has_any_cell = raw_cell is not None and any(x is not None for x in raw_cell)
        has_any_spatial = has_any_pair or has_any_knn or has_any_dual or has_any_cell
        from model.spatial import SPATIAL_FEAT_DIM, DUAL_PAIR_DIM

        k_nbr_default = 24
        if has_any_knn:
            for x in raw_knn:
                if x is not None and x[0].size(0) > 0:
                    k_nbr_default = int(x[0].size(1))
                    break

        self._all_structural_bias = []
        for i, leaves in enumerate(self._all_leaves):
            sb = compute_single_structural_bias(leaves)
            if has_any_spatial:
                sp_feats = raw_sp[i] if (raw_sp is not None and i < len(raw_sp)) else None
                sp_knn = raw_knn[i] if (raw_knn is not None and i < len(raw_knn)) else None
                sp_dual = raw_dual[i] if (raw_dual is not None and i < len(raw_dual)) else None
                n_ent = 0
                if sp_knn is not None and sp_knn[0].size(0) > 0:
                    n_ent = int(sp_knn[0].size(0))
                elif sp_dual is not None and sp_dual.size(0) > 0:
                    n_ent = int(sp_dual.size(0))
                elif sp_feats is not None and sp_feats.size(0) > 0:
                    n_ent = int(sp_feats.size(0))
                leaf_ent = torch.full((len(leaves),), -1, dtype=torch.int16)
                if n_ent > 0:
                    gid_to_eidx: Dict[int, int] = {}
                    for li, lf in enumerate(leaves):
                        if len(lf.path) >= 3 and lf.path[1] == "spatial_sites" and lf.path_types[2] == 1:
                            gid = int(lf.path_ids[2])
                            eidx = gid_to_eidx.get(gid)
                            if eidx is None:
                                eidx = len(gid_to_eidx)
                                gid_to_eidx[gid] = eidx
                            if eidx < n_ent:
                                leaf_ent[li] = eidx
                    if len(gid_to_eidx) != n_ent:
                        raise ValueError(
                            f"Ghost-atom mismatch on sample {i}: mapped {len(gid_to_eidx)} spatial_sites "
                            f"entities in truncated leaves (max_tokens={len(leaves)}) but spatial tensor has "
                            f"n_ent={n_ent}. Increase max_tokens or reduce max_spatial_sites."
                        )
                if has_any_pair:
                    if sp_feats is not None and sp_feats.size(0) > 0:
                        sb["spatial_pair_feats"] = sp_feats
                    else:
                        sb["spatial_pair_feats"] = torch.zeros((0, 0, SPATIAL_FEAT_DIM), dtype=torch.float16)
                if has_any_dual:
                    if sp_dual is not None and sp_dual.size(0) > 0:
                        sb["spatial_dual_feats"] = sp_dual
                    else:
                        sb["spatial_dual_feats"] = torch.zeros((0, 0, DUAL_PAIR_DIM), dtype=torch.float16)
                if has_any_knn:
                    if sp_knn is not None and sp_knn[0].size(0) > 0:
                        sb["spatial_nbr_idx"], sb["spatial_nbr_vec"], sb["spatial_nbr_mask"] = sp_knn
                    else:
                        sb["spatial_nbr_idx"] = torch.zeros((0, k_nbr_default), dtype=torch.int16)
                        sb["spatial_nbr_vec"] = torch.zeros((0, k_nbr_default, 3), dtype=torch.float16)
                        sb["spatial_nbr_mask"] = torch.zeros((0, k_nbr_default), dtype=torch.bool)
                if has_any_cell:
                    sp_cell = raw_cell[i] if (raw_cell is not None and i < len(raw_cell)) else None
                    if sp_cell is not None and sp_cell[0].size(0) > 0:
                        sb["spatial_frac_coords"], sb["spatial_lattice"] = sp_cell
                    else:
                        sb["spatial_frac_coords"] = torch.zeros((0, 3), dtype=torch.float32)
                        sb["spatial_lattice"] = torch.zeros((3, 3), dtype=torch.float32)
                sb["leaf_entity_id"] = leaf_ent
            self._all_structural_bias.append(sb)
            if (i + 1) % 10000 == 0:
                print(f"      ... {i+1}/{n}")
        # 估算内存占用
        total_bytes = sum(
            sum(v.nelement() * v.element_size() for v in sb.values())
            for sb in self._all_structural_bias
        )
        print(f"    ✅ Structural bias precomputed ({total_bytes / 1024 / 1024:.1f} MB in memory)")

    def _structural_bias_cache_missing_signals(self) -> bool:
        """旧缓存可能只有早期三路 bias；缺核心信号时用已缓存 leaves 重新生成。"""
        if not self._all_structural_bias:
            return True
        # joined_group 可在 GPU 端动态派生，故无需强制重建已存在的旧缓存
        expected = set(compute_single_structural_bias([]).keys()) - {"joined_group"}
        sample = self._all_structural_bias[: min(128, len(self._all_structural_bias))]
        return any(not expected.issubset(set(sb.keys())) for sb in sample)

    def _save_cache(self, cache_path):
        """保存解析结果和 fork_bias 到磁盘缓存。"""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "all_leaves": self._all_leaves,
            "target_indices": self._target_indices,
            "all_structural_bias": self._all_structural_bias,
            "n_truncated": self._n_truncated,
        }
        tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
        with open(tmp_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        size_mb = cache_path.stat().st_size / 1024 / 1024
        print(f"    💾 Cached: {cache_path.name} ({size_mb:.1f} MB)")

    def _cache_path(self, cache_tag: str):
        if not cache_tag:
            return None
        cache_dir = pathlib.Path(__file__).parent / "cache"
        return cache_dir / f"{cache_tag}_t{self.max_tokens}_parsed.pkl"

    def __len__(self):
        return len(self._all_leaves)

    def __getitem__(self, idx) -> Tuple[List[LeafNode], Dict[int, Any], Dict[str, torch.Tensor]]:
        # ── 复制预解析的叶子（避免修改原数据）──
        leaves = list(self._all_leaves[idx])
        target_idx = self._target_indices[idx]
        structural_bias = self._all_structural_bias[idx]

        # ── Mask target ──
        target_masks = {}

        if target_idx >= 0 and target_idx < len(leaves):
            orig = leaves[target_idx]
            target_masks[target_idx] = (orig.value, orig.value_type)
            leaves[target_idx] = LeafNode(
                value="[MASK]", value_type="mask",
                path=orig.path, path_types=orig.path_types,
                path_ids=orig.path_ids, group_ids=orig.group_ids,
            )
        else:
            raise RuntimeError(
                f"Sample {idx}: target leaf not found (target_idx={target_idx}). "
                f"This document is missing the '{self.target_key}' key entirely "
                f"(截断逻辑会保护 target leaf,所以这里不再是截断引起的)。"
                f"Check the upstream loader (structure_to_json) for documents without targets."
            )

        return leaves, target_masks, structural_bias
