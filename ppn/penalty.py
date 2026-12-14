"""把「算错」画成一张 RGB 图——惩罚纹理（PenaltyTexture）。

MathCodec 的图是**输入层**：R = a 的数位，G = b 的数位，B = 运算符。
惩罚纹理画的是**结果层**，三个通道各有颜色语义：

    R 通道 = 模型预测的数位   （红：它答成什么）
    G 通道 = 真值数位         （绿：它本该是什么）
    B 通道 = 误差幅度         （蓝：|pred - truth| / 9，错得越远越亮）
    A 通道 = 有效位掩码

颜色叠出来的含义很直白：
    红绿重合 -> 黄   = 这一位答对了
    红绿分离         = 错在哪一位，一眼看到
    蓝色越亮         = 错得有多离谱

它既是「算错惩罚」的可视化，也是惩罚训练里统计错题的载体：
把一批罚单图按通道平均，就得到逐位的错误分布（红色斑块 = 常错位）。
"""
from __future__ import annotations

import numpy as np

from .math_texture import N_CLASSES, OUT_DIGITS

BAND = 4  # 每个结果数位占的列带宽度


class PenaltyTexture:
    """算错惩罚纹理：R=预测、G=真值、B=误差幅度、A=有效位。"""

    def __init__(self, size: int = 32, out_digits: int = OUT_DIGITS,
                 n_classes: int = N_CLASSES):
        self.size = size
        self.out_digits = out_digits
        self.n_classes = n_classes

    def _cols(self, i: int) -> tuple[int, int]:
        c0 = 2 + BAND * i          # 6 位 * 4 列 = 24，左右各留 2 / 6 列空白
        return c0, c0 + BAND

    def encode(self, pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
        """(pred digits, truth digits) -> (size, size, 4) 惩罚纹理。"""
        tex = np.zeros((self.size, self.size, 4), np.float32)
        for i in range(self.out_digits):
            p, t = int(pred[i]), int(truth[i])
            if t < 0:
                continue
            c0, c1 = self._cols(i)
            if 0 <= p < self.n_classes:
                tex[p, c0:c1, 0] = 1.0
            if 0 <= t < self.n_classes:
                tex[t, c0:c1, 1] = 1.0
                tex[t, c0:c1, 2] = min(abs(p - t) / 9.0, 1.0)
            tex[0:self.n_classes, c0:c1, 3] = 1.0
        return tex

    def decode(self, tex: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """从图里读回 (pred, truth, amp)，用于自检与可视化标注。"""
        n = self.out_digits
        pred = np.zeros(n, np.int64)
        truth = np.zeros(n, np.int64)
        amp = np.zeros(n, np.float32)
        for i in range(n):
            c0, c1 = self._cols(i)
            r = tex[0:self.n_classes, c0:c1, 0].max(axis=1)
            g = tex[0:self.n_classes, c0:c1, 1].max(axis=1)
            b = tex[0:self.n_classes, c0:c1, 2].max()
            pred[i] = int(r.argmax()) if r.max() > 0 else 0
            truth[i] = int(g.argmax())
            amp[i] = float(b)
        return pred, truth, amp

    def is_correct(self, tex: np.ndarray) -> bool:
        pred, truth, _ = self.decode(tex)
        return bool((pred == truth).all())

    def error_map(self, texs: list[np.ndarray]) -> np.ndarray:
        """一批罚单 -> 平均错误图 (size,size,3)：红=常错位、蓝=常错位且幅度大。"""
        if not texs:
            return np.zeros((self.size, self.size, 3), np.float32)
        stack = np.stack(texs).astype(np.float32).mean(axis=0)
        return stack[..., :3]
