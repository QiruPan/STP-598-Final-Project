# graph_feature_encoder.py
# -*- coding: utf-8 -*-
"""
轻量级 CPG 图编码器：
- 输入为 code_feature_extractor.extract_semantic_features 返回的 graph 字段：
  {
    "nodes": [{"id":..., "label":..., "type":..., "name":..., "code":...}, ...],
    "edges": [{"src":..., "dst":..., "etype":...}, ...]
  }
- 输出为固定维度结构向量，用于和文本向量一起做相似度计算。
"""

from typing import Dict, Any, List
import numpy as np
import hashlib


class HashGraphEncoder:
    def __init__(self, out_dim: int = 128):
        self.out_dim = out_dim

    def _hash(self, token: str) -> int:
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.out_dim

    def encode(self, graph: Dict[str, Any]) -> np.ndarray:
        vec = np.zeros(self.out_dim, dtype="float32")
        if not graph:
            return vec

        nodes: List[Dict[str, Any]] = graph.get("nodes") or []
        edges: List[Dict[str, Any]] = graph.get("edges") or []

        # 节点：label / type / name 做 bag-of-words 哈希
        for n in nodes:
            label = (n.get("label") or "").strip()
            ntype = (n.get("type") or "").strip()
            name = (n.get("name") or "").strip()

            if label:
                vec[self._hash("NODE_LABEL:" + label)] += 1.0
            if ntype:
                vec[self._hash("NODE_TYPE:" + ntype)] += 1.0
            if name:
                vec[self._hash("NODE_NAME:" + name)] += 1.0

        # 边：etype 做 bag-of-words 哈希
        for e in edges:
            etype = (e.get("etype") or "").strip()
            if etype:
                vec[self._hash("EDGE_TYPE:" + etype)] += 1.0

        # L2 归一化
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec
