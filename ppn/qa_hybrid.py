"""混合问答引擎：纹理表示 + 少量可学习读出层（纯 numpy 训练，零框架）。

反驳"纯统计不够用"的方案：主干仍是纹理化关系编码（无参数），
只在末端加一层可学习读出网络，学习"问题纹理 × 候选答案纹理"的匹配分。
参数量很小，纯 numpy 手写反向传播，CPU 秒级训练；
读出层的权重矩阵可编码回 RGBA 纹理，形成"每层网络都是一层图片"的闭环。

训练目标：给定问题，从候选中挑正确答案（softmax 排序损失）。
"""
from __future__ import annotations

import numpy as np

from .codec import HybridCodec
from .texture import TextureLayer
from .qa_statistical import StatisticalQA


class TextureReadout:
    """两层读出网络：D -> H -> 1，输入是 (问题,答案) 纹理交互特征。"""

    def __init__(self, dim: int, hidden: int = 64, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((dim, hidden)) * np.sqrt(2.0 / dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.w2 = (rng.standard_normal(hidden) * (0.1 / np.sqrt(hidden))).astype(np.float32)
        self.b2 = np.float32(0.0)
        self.dim = dim
        self.hidden = hidden

    def forward(self, x: np.ndarray, cache: bool = False):
        x = np.asarray(x, np.float32)
        z = np.maximum(x @ self.W1 + self.b1, 0.0)   # ReLU
        out = z @ self.w2 + self.b2
        if cache:
            self._cache = (x, z)
        return out

    def backward(self, grad_out: np.ndarray, lr: float = 0.05):
        """手写反向传播（单个样本的标量损失梯度）。"""
        x, z = self._cache
        g = float(np.asarray(grad_out).reshape(-1)[0])
        dz = g * self.w2 * (z > 0)   # 用更新前的 w2
        self.W1 -= lr * np.outer(x, dz)
        self.b1 -= lr * dz
        self.w2 -= lr * g * z
        self.b2 -= lr * g

    def as_textures(self) -> tuple[TextureLayer, TextureLayer]:
        """把两层权重编码成 RGBA 图片——闭环演示。"""
        return (TextureLayer.from_weights(self.W1, name="readout.W1"),
                TextureLayer.from_weights(self.w2.reshape(1, -1), name="readout.w2"))

    @property
    def n_params(self) -> int:
        return self.W1.size + self.b1.size + self.w2.size + 1


class HybridQA:
    def __init__(self, size: int = 24, hidden: int = 64, codec=None, seed: int = 7):
        self.size = size
        self.codec = codec or HybridCodec(size=size)
        self.hidden = hidden
        self.base = StatisticalQA(size=size, codec=self.codec, match="cos")
        self.readout = None
        self._train_pairs: list[dict] = []
        self.seed = seed
        self._scale = 1.0

    @staticmethod
    def _q_vec(text: str, codec) -> np.ndarray:
        return TextureLayer.from_text(text, codec, name="q").flatten()

    @classmethod
    def _pair_vec(cls, qvec: np.ndarray, avec: np.ndarray) -> np.ndarray:
        """交互特征：拼接 + 逐元素积。逐元素积就是"像素级关系"的对齐。"""
        return np.concatenate([qvec, avec, qvec * avec]).astype(np.float32)

    def fit(self, pairs: list[dict], epochs: int = 15, lr: float = 0.08,
            batch_size: int = 16, negatives: int = 4, seed: int = 42) -> "HybridQA":
        """对比排序训练：给定问题，正确 answer 得分应高于随机答案。"""
        self.base.fit(pairs)
        self._train_pairs = list(pairs)
        rng = np.random.default_rng(seed)

        q_vecs = np.stack([self._q_vec(p["q"], self.codec) for p in pairs])
        a_vecs = np.stack([self._q_vec(p["a"], self.codec) for p in pairs])
        self._scale = float(np.std(np.concatenate([q_vecs, a_vecs]))) + 1e-6
        q_vecs, a_vecs = q_vecs / self._scale, a_vecs / self._scale

        dim = self._pair_vec(q_vecs[0], a_vecs[0]).shape[0]
        self.readout = TextureReadout(dim, self.hidden, seed=self.seed)
        n = len(pairs)

        for ep in range(epochs):
            order = rng.permutation(n)
            total_loss, seen = 0.0, 0
            for start in range(0, n, batch_size):
                batch = order[start:start + batch_size]
                W1g = np.zeros_like(self.readout.W1)
                b1g = np.zeros_like(self.readout.b1)
                w2g = np.zeros_like(self.readout.w2)
                b2g = np.float32(0.0)
                for idx in batch:
                    cand = [idx] + [int(rng.integers(0, n)) for _ in range(negatives)]
                    xs = np.stack([self._pair_vec(q_vecs[idx], a_vecs[j]) for j in cand])
                    scores = np.array([self.readout.forward(x, cache=False) for x in xs],
                                      dtype=np.float32)
                    scores -= scores.max()
                    probs = np.exp(scores) / np.exp(scores).sum()
                    total_loss += float(-np.log(probs[0] + 1e-8))
                    seen += 1
                    ds = probs.copy()
                    ds[0] -= 1.0
                    for j, x in enumerate(xs):
                        self.readout.forward(x, cache=True)
                        _, z = self.readout._cache
                        g = np.float32(ds[j])
                        b2g += g
                        w2g += g * z
                        dz = (g * self.readout.w2) * (z > 0)
                        W1g += np.outer(x, dz)
                        b1g += dz
                inv = 1.0 / max(len(batch), 1)
                self.readout.W1 -= lr * W1g * inv
                self.readout.b1 -= lr * b1g * inv
                self.readout.w2 -= lr * w2g * inv
                self.readout.b2 -= lr * b2g * inv
            if ep == 0 or ep == epochs - 1:
                print(f"  [hybrid] epoch {ep+1}/{epochs} loss={total_loss/max(seen,1):.4f}")
        return self

    def retrieve(self, query: str, topk: int = 3) -> list[dict]:
        if self.readout is None:
            raise RuntimeError("call fit() first")
        qvec = self._q_vec(query, self.codec) / self._scale
        bank = self._a_vecs()
        feats = [self._pair_vec(qvec, avec) for avec in bank]
        scores = np.array([float(self.readout.forward(f)) for f in feats], dtype=np.float32)
        idx = np.argsort(-scores)[:topk]
        return [{"answer": self._train_pairs[i]["a"], "score": float(scores[i]),
                 "meta": self._train_pairs[i]} for i in idx]

    def _a_vecs(self) -> list[np.ndarray]:
        if not hasattr(self, "_cache_a"):
            self._cache_a = [self._q_vec(p["a"], self.codec) / self._scale
                             for p in self._train_pairs]
        return self._cache_a

    def answer(self, query: str, topk: int = 1) -> str:
        res = self.retrieve(query, topk=topk)
        return res[0]["answer"] if res else ""

    def stats(self) -> dict:
        return {"engine": "hybrid", "trainable_params": self.readout.n_params if self.readout else 0,
                "library_size": len(self._train_pairs), "codec": type(self.codec).__name__,
                "size": self.size, "hidden": self.hidden}
