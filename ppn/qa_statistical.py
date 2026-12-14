"""纯统计问答引擎（零训练、零反向传播）。

完全贯彻"神经网络无非描述关系"：
  1. 每段文本 -> 一张 RGBA 纹理（确定性编码，无参数）
  2. 问题与答案纹理 -> 纹理化层组合，得到"关系指纹"
  3. 检索时把问题编码成纹理，与库中所有指纹做图像相关匹配
  4. 返回相关度最高的答案

整个过程只有哈希、计数、卷积/相关——都是统计学与经典图像算子，
不涉及任何可学习权重，也不需要 GPU/NPU，纯 CPU 就能跑。
"""
from __future__ import annotations

import numpy as np

from .codec import HybridCodec, ByteGridCodec
from .texture import TextureLayer
from .operators import correlate


class StatisticalQA:
    def __init__(self, size: int = 24, codec=None, match: str = "cos",
                 relation_mode: str = "gate"):
        """
        Parameters
        ----------
        size : 纹理边长
        codec : 文本编码器，默认 HybridCodec
        match : 相关匹配方法 'cos' / 'hist' / 'cct coeff'
        relation_mode : 问答关系合成方式，见 TextureLayer.compose
        """
        self.size = size
        self.codec = codec or HybridCodec(size=size)
        self.match = match
        self.relation_mode = relation_mode
        self._qa_tex: list[np.ndarray] = []
        self._answers: list[str] = []
        self._meta: list[dict] = []

    @staticmethod
    def _flatten(tex: np.ndarray) -> np.ndarray:
        return tex.reshape(-1)

    def fit(self, pairs: list[dict]) -> "StatisticalQA":
        """建库：把每个 (问题,答案) 对编码成一张关系纹理并展平存储。"""
        self._qa_tex, self._answers, self._meta = [], [], []
        for p in pairs:
            q = TextureLayer.from_text(p["q"], self.codec, name="q")
            a = TextureLayer.from_text(p["a"], self.codec, name="a")
            relation = q.compose(a, mode=self.relation_mode)
            self._qa_tex.append(self._flatten(relation.data))
            self._answers.append(p["a"])
            self._meta.append(p)
        return self

    def retrieve(self, query: str, topk: int = 3) -> list[dict]:
        """检索：问题 -> 纹理 -> 与库中关系纹理做图像相关，返回 top-k 答案。"""
        if not self._qa_tex:
            raise RuntimeError("call fit() first")
        q = TextureLayer.from_text(query, self.codec, name="query")
        vec = self._flatten(q.data)
        bank = np.stack(self._qa_tex)
        # 批量余弦（numpy 一句搞定，等价于图像互相关的展平形式）
        if self.match == "cos":
            denom = np.linalg.norm(bank, axis=1) * np.linalg.norm(vec) + 1e-8
            scores = bank @ vec / denom
        elif self.match == "hist":
            scores = np.array([
                correlate(pair.reshape(self.size, self.size, 4).astype(np.float32),
                          q.data, method="hist") for pair in self._qa_tex
            ])
        else:
            scores = np.array([
                correlate(pair.reshape(self.size, self.size, 4).astype(np.float32),
                          q.data, method="cct coeff") for pair in self._qa_tex
            ])
        idx = np.argsort(-scores)[:topk]
        return [{"answer": self._answers[i], "score": float(scores[i]),
                 "meta": self._meta[i]} for i in idx]

    def answer(self, query: str, topk: int = 1) -> str:
        res = self.retrieve(query, topk=topk)
        return res[0]["answer"] if res else ""

    def stats(self) -> dict:
        return {"engine": "statistical", "trainable_params": 0,
                "library_size": len(self._qa_tex), "codec": type(self.codec).__name__,
                "size": self.size, "match": self.match}
