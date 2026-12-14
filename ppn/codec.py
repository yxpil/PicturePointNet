"""确定性 文本 -> RGBA 纹理 编码（零学习参数）。

灵感：Count-Min Sketch / 哈希技巧。把一段文本拆成字节或字符 n-gram 信号，
用三个独立哈希函数把它们投影到 RGB 三个通道，Alpha 记录该像素的命中频次
（即门控强度）。明度 = luma(R,G,B) * Alpha，作为"权重幅值"。

性质：
  * 确定性：同样的文本永远得到同样的纹理，无需训练。
  * 关系保留：共享 n-gram 的文本会在相同像素上叠加，产生相近纹理。
  * 纯统计：不调用任何框架，只用 numpy 的加法与取模。
"""
from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter

import numpy as np

RGBA = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _stable_hash(key: str, seed: int) -> int:
    """跨进程稳定的哈希（不用 Python 内置的随机化 hash）。"""
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8, person=b"ppn" + bytes([seed % 255]))
    return int.from_bytes(h.digest(), "little")


def _coords(key: str, size: int, seed: int) -> tuple[int, int]:
    h = _stable_hash(key, seed)
    return (h >> 3) % size, h % size


def normalize(text: str) -> str:
    """NFKC 归一化 + 去空白 + 小写。中文不受大小写影响。"""
    text = unicodedata.normalize("NFKC", text)
    return "".join(text.split()).lower()


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec.601 明度，返回 0..1。"""
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


class ByteGridCodec:
    """字节级投影：把 UTF-8 字节流按 sketch 投影到 RGBA。

    R/G/B 分别来自三个不同 seed 的哈希投影（同一个 token 落在三个不同像素，
    相当于三路并行特征），Alpha 是三路命中的合并频次，经 log 压缩后当门控。

    Parameters
    ----------
    size : int  纹理边长（size x size x 4）
    ngram : int 字节 n-gram 长度，1=单字节，2=相邻字节对
    """

    def __init__(self, size: int = 32, ngram: int = 2):
        if size <= 0 or ngram <= 0:
            raise ValueError("size and ngram must be positive")
        self.size = size
        self.ngram = ngram

    def _signals(self, text: str) -> Counter:
        data = normalize(text).encode("utf-8")
        n = self.ngram
        if len(data) < n:
            data = data + b"\x00" * (n - len(data))
        grams = [bytes(data[i:i + n]) for i in range(len(data) - n + 1)]
        return Counter(g.hex() for g in grams)

    def encode(self, text: str) -> np.ndarray:
        sig = self._signals(text)
        size = self.size
        r = np.zeros((size, size), dtype=np.float32)
        g = np.zeros((size, size), dtype=np.float32)
        b = np.zeros((size, size), dtype=np.float32)
        hits = np.zeros((size, size), dtype=np.float32)
        total = sum(sig.values()) or 1

        for key, count in sig.items():
            w = count / total
            # token 值本身编码进 RGB（不同 seed -> 不同通道、不同落点）
            val = _stable_hash(key, 0) % 256 / 255.0
            xr, yr = _coords(key, size, 1)
            xg, yg = _coords(key, size, 2)
            xb, yb = _coords(key, size, 3)
            r[yr, xr] += w * val
            g[yg, xg] += w * (1.0 - val)
            b[yb, xb] += w * ((val * 137) % 1.0)
            for x, y in ((xr, yr), (xg, yg), (xb, yb)):
                hits[y, x] += w

        # 频次 -> 门控：log 压缩避免高频 token 淹没整张图
        alpha = np.log1p(hits * 8.0)
        alpha = alpha / (alpha.max() + 1e-8)
        rgba = np.stack([r, g, b, alpha], axis=-1).astype(np.float32)
        return np.clip(rgba, 0.0, 1.0)


class NgramStatsCodec:
    """字符 n-gram 共现统计 -> 纹理。

    直接把"字符 i 与字符 j 相邻出现过多少次"画进一张共现矩阵纹理：
    像素 (i,j) 的明度就是关系强度，Alpha 是归一化频次。这是最直白的
    "像素点之间的关系 = 神经网络连接"的可视化，也天然是统计式的。
    """

    def __init__(self, size: int = 32, ngram: int = 2, topk: int = 512):
        self.size = size
        self.ngram = ngram
        self.topk = topk

    def _chars(self, text: str) -> list[str]:
        s = normalize(text)
        return list(s) if s else ["\x00"]

    def encode(self, text: str) -> np.ndarray:
        size = self.size
        chars = self._chars(text)
        pairs = Counter()
        for i in range(len(chars) - 1):
            pairs[(chars[i], chars[i + 1])] += 1
        if not pairs:
            pairs[(chars[0], chars[0])] = 1

        # 取最高频字符对，稳定排序保证确定性
        top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:self.topk]
        r = np.zeros((size, size), dtype=np.float32)
        g = np.zeros((size, size), dtype=np.float32)
        b = np.zeros((size, size), dtype=np.float32)
        total = sum(pairs.values())

        for (a, c), count in top:
            # 字符码 -> 坐标，共现矩阵直接当纹理
            x = ord(a[0]) % size
            y = ord(c[0]) % size
            w = count / total
            r[y, x] += w
            g[(y + 1) % size, x] += w * 0.7      # 邻域扩散 = 一阶关系
            g[y, (x + 1) % size] += w * 0.7
            b[(y * 3 + 1) % size, (x * 5 + 2) % size] += w * 0.4  # 二阶关系

        peak = max(r.max(), g.max(), b.max(), 1e-8)
        r, g, b = r / peak, g / peak, b / peak
        alpha = np.log1p((r + g + b) * 4.0)
        alpha /= alpha.max() + 1e-8
        return np.clip(np.stack([r, g, b, alpha], -1), 0.0, 1.0).astype(np.float32)


class HybridCodec:
    """拼接字节投影与字符共现统计，取两者之长。

    输出仍是单张 RGBA 纹理：把两个子纹理 resize 到半尺寸后
    在通道维拼成 4 通道（各占 2 通道再混合），默认各取一半信息。
    """

    def __init__(self, size: int = 32, ngram: int = 2, mix: float = 0.5):
        self.size = size
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.byte_codec = ByteGridCodec(size=size, ngram=ngram)
        self.stat_codec = NgramStatsCodec(size=size, ngram=ngram)

    def encode(self, text: str) -> np.ndarray:
        a = self.byte_codec.encode(text)
        c = self.stat_codec.encode(text)
        # 元素级加权混合，保持 4 通道语义一致
        tex = self.mix * a + (1.0 - self.mix) * c
        return np.clip(tex, 0.0, 1.0).astype(np.float32)
