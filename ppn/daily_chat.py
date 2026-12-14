"""轻量日常对话引擎：意图纹理聚合 + 检索式回复。

思路（完全沿用项目"神经网络无非描述关系"的路线，零 CUDA、零训练）：
  1. 每个意图 -> 把它的所有问法纹理 + 回复纹理聚合成一张"意图纹理"
  2. 用户说话 -> 编码成纹理 -> 与意图纹理做图像相关，取最相似的意图
  3. 从该意图的回复库里挑一条返回（可随机，避免每次都一样）

相比逐 (问法,回复) 建索引，按意图聚合避免了"同义回复互相抢票"的问题，
命中率显著更高。整个过程只有哈希投影 + 图像相关，没有反向传播。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .codec import HybridCodec
from .texture import TextureLayer


class DailyChat:
    def __init__(self, size: int = 24, codec=None, seed: int = 0):
        self.size = size
        self.codec = codec or HybridCodec(size=size)
        self.rng = random.Random(seed)
        self._intent_tex: dict[str, np.ndarray] = {}
        self._responses: dict[str, list[str]] = {}
        self._patterns: dict[str, list[str]] = {}
        self._categories: dict[str, str] = {}

    @staticmethod
    def _flatten(tex: TextureLayer) -> np.ndarray:
        return tex.data.reshape(-1).astype(np.float32)

    def fit(self, data: dict) -> "DailyChat":
        """从 daily_chat.json 建库：每个意图聚合成一张纹理。"""
        self._intent_tex, self._responses, self._patterns, self._categories = {}, {}, {}, {}
        intents = {m["intent"]: m for m in data["intents"]}
        for p in data["train"]:
            it = p["intent"]
            self._responses.setdefault(it, [])
            self._patterns.setdefault(it, [])
            self._categories.setdefault(it, p.get("category", ""))
            if p["a"] not in self._responses[it]:
                self._responses[it].append(p["a"])
            if p["q"] not in self._patterns[it]:
                self._patterns[it].append(p["q"])

        for it, pats in self._patterns.items():
            # 意图纹理 = 所有问法纹理之和（并集式聚合，见过的说法都融进去）
            acc = np.zeros(self.size * self.size * 4, np.float32)
            for q in pats:
                acc += self._flatten(TextureLayer.from_text(q, self.codec, name="q"))
            # L2 归一化，便于余弦比较
            norm = float(np.linalg.norm(acc)) + 1e-8
            self._intent_tex[it] = acc / norm
        return self

    def _score(self, query: str) -> list[tuple[str, float]]:
        vec = self._flatten(TextureLayer.from_text(query, self.codec, name="query"))
        vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
        scores = [(it, float(tex @ vec)) for it, tex in self._intent_tex.items()]
        return sorted(scores, key=lambda x: -x[1])

    def reply(self, query: str, topk: int = 1) -> dict:
        """返回一条自然回复。topk>1 时从得分最高的 topk 个意图里加权随机。"""
        ranked = self._score(query)
        if not ranked:
            return {"answer": "我还没学会这个，换个说法试试？", "intent": "fallback",
                    "score": 0.0, "category": ""}
        if topk > 1:
            pool = ranked[:topk]
            weights = np.array([max(s, 1e-3) for _, s in pool], np.float64)
            weights /= weights.sum()
            it = str(self.rng.choices([i for i, _ in pool], weights=weights.tolist(), k=1)[0])
        else:
            it = ranked[0][0]
        ans = self.rng.choice(self._responses.get(it, ["嗯嗯，我懂了。"]))
        # 轻量个性化：从用户话里提到的人名，替换回复中的占位名字
        name = self._extract_name(query)
        if name and it in ("self_intro", "name_user"):
            import re
            ans = re.sub(r"小明|小红|张三|李四", name, ans)
        score = next((s for i, s in ranked if i == it), 0.0)
        return {"answer": ans, "intent": it, "score": round(score, 4),
                "category": self._categories.get(it, "")}

    @staticmethod
    def _extract_name(query: str) -> str:
        for n in ("小明", "小红", "张三", "李四"):
            if n in query:
                return n
        return ""

    def predict_intent(self, query: str) -> tuple[str, float]:
        ranked = self._score(query)
        return (ranked[0][0], ranked[0][1]) if ranked else ("fallback", 0.0)

    def stats(self) -> dict:
        return {"engine": "daily_chat", "trainable_params": 0,
                "n_intents": len(self._intent_tex),
                "n_patterns": sum(len(v) for v in self._patterns.values()),
                "n_responses": sum(len(v) for v in self._responses.values()),
                "size": self.size}
