"""RGBA 纹理化层：把神经网络的一层抽象成一张图片。

映射约定（贯穿全项目）：
    R, G, B  -> 该像素的三个特征分量
    Alpha   -> 连接门控 / 存在概率（0 = 无连接，1 = 强连接）
    明度 L  -> 权重幅值 |w| = luma(R,G,B) * Alpha

一层 = 一张 HxWx4 的图；像素 = 神经元；像素邻接 = 连接拓扑。
"""
from __future__ import annotations

import numpy as np

from .codec import ByteGridCodec, HybridCodec, luma


class TextureLayer:
    """一层网络，本体内就是一张 RGBA 浮点纹理，取值 0..1。"""

    def __init__(self, rgba: np.ndarray, name: str = "layer"):
        rgba = np.asarray(rgba, dtype=np.float32)
        if rgba.ndim != 3 or rgba.shape[-1] != 4:
            raise ValueError(f"expected HxWx4, got {rgba.shape}")
        self.data = np.clip(rgba, 0.0, 1.0)
        self.name = name

    # ---------- 构造 ----------
    @classmethod
    def from_text(cls, text: str, codec=None, name: str = "text") -> "TextureLayer":
        codec = codec or HybridCodec()
        return cls(codec.encode(text), name=name)

    @classmethod
    def from_weights(cls, weights: np.ndarray, name: str = "weights") -> "TextureLayer":
        """把任意二维权重矩阵编码进一张纹理。

        R = 归一化权重，G = 行方向梯度，B = 列方向梯度，A = 幅值门控。
        这样权重矩阵本身也是"一层图片"，闭环。
        """
        w = np.asarray(weights, dtype=np.float32)
        if w.ndim == 1:
            w = w.reshape(-1, 1)
        if w.ndim != 2:
            raise ValueError("weights must be 1D or 2D")
        rng = np.max(np.abs(w)) + 1e-8
        wn = (w + rng) / (2 * rng)
        gy = np.abs(np.diff(wn, axis=0, prepend=wn[:1]))
        gx = np.abs(np.diff(wn, axis=1, prepend=wn[:, :1]))
        magnitude = np.abs(w) / rng
        rgba = np.stack([wn, gy, gx, magnitude], -1)
        return cls(rgba, name=name)

    # ---------- 视图 ----------
    @property
    def rgb(self) -> np.ndarray:
        return self.data[..., :3]

    @property
    def alpha(self) -> np.ndarray:
        return self.data[..., 3]

    @property
    def luminance(self) -> np.ndarray:
        """明度 = 权重幅值图。"""
        return luma(self.rgb) * self.alpha

    @property
    def shape(self):
        return self.data.shape

    # ---------- 门控 ----------
    def gated(self, threshold: float = 0.0) -> np.ndarray:
        """按 alpha 门控的激活图：低于阈值的连接被切断。"""
        gate = (self.alpha > threshold).astype(np.float32)
        return self.rgb * gate[..., None]

    def compose(self, other: "TextureLayer", mode: str = "hadamard") -> "TextureLayer":
        """两层组合：像素级关系合成，模拟层间信号传递。"""
        self._check_compatible(other)
        if mode == "hadamard":
            data = self.data * other.data
        elif mode == "add":
            data = np.clip(self.data + other.data, 0.0, 1.0)
        elif mode == "gate":
            data = self.data * other.alpha[..., None]
        else:
            raise ValueError(f"unknown compose mode: {mode}")
        return TextureLayer(data, name=f"{self.name}x{other.name}")

    def _check_compatible(self, other: "TextureLayer") -> None:
        if self.data.shape != other.data.shape:
            raise ValueError(f"shape mismatch: {self.shape} vs {other.shape}")

    def flatten(self, include_alpha: bool = True) -> np.ndarray:
        """展平成向量，可作下游读出层输入。"""
        arr = self.data if include_alpha else self.rgb
        return arr.reshape(-1)

    def to_uint8(self) -> np.ndarray:
        return (np.clip(self.data, 0, 1) * 255).astype(np.uint8)

    def save(self, path: str) -> None:
        """保存纹理为图片。优先 Pillow，缺失时用零依赖 BMP 兜底。"""
        try:
            from PIL import Image
            Image.fromarray(self.to_uint8(), "RGBA").save(path)
            return
        except ImportError:
            pass
        # 零依赖 BMP 兜底（24 位 RGB，丢弃 alpha 通道以便任意看图软件打开）
        rgb = self.to_uint8()[..., :3]
        h, w, _ = rgb.shape
        import struct
        row_pad = (4 - (w * 3) % 4) % 4
        data = bytearray()
        for row in rgb[::-1]:
            data.extend(row.tobytes())
            data.extend(b"\x00" * row_pad)
        header = struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54)
        dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(data), 2835, 2835, 0, 0)
        with open(path, "wb") as f:
            f.write(header + dib + bytes(data))

    def __repr__(self) -> str:
        return f"TextureLayer(name={self.name!r}, shape={self.shape})"


def weights_to_layers(weights_by_layer: list[np.ndarray], size: int = 32) -> list[TextureLayer]:
    """把一叠权重矩阵变成一叠图片层——'每层网络都是一层图片'的直接实现。

    权重尺寸不一致时 resize 到统一 size（双线性），便于堆叠与可视化。
    """
    layers = []
    for i, w in enumerate(weights_by_layer):
        w = np.asarray(w, dtype=np.float32)
        if w.shape != (size, size):
            try:
                import cv2
                w = cv2.resize(w, (size, size), interpolation=cv2.INTER_LINEAR)
            except ImportError:
                idx_y = np.linspace(0, w.shape[0] - 1, size).astype(int)
                idx_x = np.linspace(0, w.shape[1] - 1, size).astype(int)
                w = w[np.ix_(idx_y, idx_x)]
        layers.append(TextureLayer.from_weights(w, name=f"L{i}"))
    return layers
