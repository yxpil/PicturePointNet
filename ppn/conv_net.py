"""卷积 / n-gram 图片层：老显卡也能跑的「RGBA 图片 → RGBA 图片」卷积。

用户点破的一点：前馈、池化层本质就是卷积和 n-gram——局部像素块加权求和、权重共享。
这一版把这件事做成正经的图片层，并且**每层可以有不同的尺寸和不同的卷积核**：

    PatchConv2d     共享卷积核 k×k（4 通道进、4 通道出），stride 可 >1 直接把图缩小：
                    z[p] = Σ_{i,j} x[p·stride + (i,j)] @ W[i,j] + b (+ P[p] 位置偏置)
                    a = tanh(z) → 可选邻居颜色关系传播 → y = 0.5(tanh(g)+1)
                    参数量 = k²·16 + 4 (+ 位置偏置 oh·ow·4)
                    不做位置偏置时是平移等变的纯卷积（老显卡/老框架的标准 Conv2d）；
                    加位置偏置 P 后每个输出位置知道"我在哪"，颜色纹理的哈希落点才可分。

    LocalPatch2d    位置专属 n-gram：每个像素拥有自己的 k×k 卷积核读 k×k 像素块
                    z[h,w] = Σ_{i,j} x[patch] @ W[h,w,i,j] + b[h,w] → tanh → squash
                    参数量 = oh·ow·(k²·16 + 4)；k=1 就是逐像素前馈，k=3 就是 3×3 九元 n-gram。

    两者都继承 PictureLayer（forward/backward），可以直接塞进 PictureStack：
        PictureStack([("conv", {"k": 3, "stride": 2, "pos": True}),
                      ("conv", {"k": 3, "stride": 2, "pos": True}),
                      ("conv", {"k": 3, "pos": True})], size=16, n_classes=7)
        → 16×16 →卷积 s2→ 8×8 →卷积 s2→ 4×4 →卷积→ 4×4 →读出
    每层尺寸不同、卷积核可不同（2×2 / 3×3 / 5×5）、参数共享，手写反向传播 + Adam。

自检：python -m ppn.conv_net
"""
from __future__ import annotations

import numpy as np

from .pixel_net import _DIRS, _rgb_cos, _shift
from .picture_layers import PictureLayer, _squash


def _out_len(size: int, k: int, stride: int, padding: int) -> int:
    """标准卷积输出边长 floor((size + 2·pad - k)/stride) + 1。"""
    n = (size + 2 * padding - k) // stride + 1
    if n <= 0:
        raise ValueError(f"size={size} k={k} stride={stride} pad={padding} 输出边长 <= 0")
    return n


def _sl(i: int, stride: int, out: int) -> slice:
    """第 i 个卷积偏移在输入上的采样切片（长度恰为 out）。"""
    return slice(i, i + stride * out, stride)


# --------------------------------------------------------------------------
# 1. 共享卷积层（位置可选感知）
# --------------------------------------------------------------------------
class PatchConv2d(PictureLayer):
    """共享卷积核的 RGBA 图片卷积层：图内 k×k 局部块 → 一个输出像素颜色。

    输入 (B,H,W,4)，输出 (B,oh,ow,4)。
      W: (k,k,4,4) 共享卷积核（4 进 4 出，所以输出仍是 RGBA 图）
      b: (4) 共享偏置；P: (oh,ow,4) 位置偏置（pos=True 时才有，每个输出像素一个）
      gamma>0 时再叠一次邻居颜色关系传播（在输出网格上按输入中心颜色相似度加权）
    """

    kind = "conv"

    def __init__(self, size: int, k: int = 3, stride: int = 1, padding: int | None = None,
                 gamma: float = 0.0, pos: bool = False, act: str = "tanh", seed: int = 0):
        if act not in ("tanh", "linear"):
            raise ValueError("act must be 'tanh' or 'linear'")
        self.k = int(k)
        self.stride = int(stride)
        self.padding = (self.k // 2) if padding is None else int(padding)
        out = _out_len(int(size), self.k, self.stride, self.padding)
        super().__init__(size, gamma)
        self._out = out
        self.pos = bool(pos)
        self.act = act
        rng = np.random.default_rng(seed)
        scale = 0.75 / np.sqrt(self.k * self.k * 4)
        self.W = (rng.standard_normal((self.k, self.k, 4, 4)) * scale * 3.0).astype(np.float32)
        self.b = np.zeros(4, np.float32)
        self.P = (rng.standard_normal((out, out, 4)) * 0.05).astype(np.float32) if self.pos else None

    def out_size(self) -> int:
        return self._out

    def params(self) -> dict[str, np.ndarray]:
        d = {"W": self.W, "b": self.b}
        if self.P is not None:
            d["P"] = self.P
        return d

    def summary(self) -> dict:
        d = super().summary()
        d.update({"k": self.k, "stride": self.stride, "padding": self.padding,
                  "pos": self.pos, "kernel_params": int(self.W.size + self.b.size),
                  "pos_params": int(0 if self.P is None else self.P.size)})
        return d

    def _pad_x(self, x: np.ndarray) -> np.ndarray:
        p = self.padding
        if p:
            return np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        return x

    def _center(self, xp: np.ndarray, b: int, oh: int, ow: int, st: int) -> np.ndarray:
        off = (self.k - 1) // 2
        return xp[:, _sl(off, st, oh), _sl(off, st, ow), :]

    def forward(self, x: np.ndarray, cache: bool = False):
        B = x.shape[0]
        oh = ow = self._out
        st = self.stride
        xp = self._pad_x(x)
        z = np.broadcast_to(self.b[None, None, None, :], (B, oh, ow, 4)).astype(np.float32).copy()
        if self.P is not None:
            z += self.P[None]
        for i in range(self.k):
            ys = _sl(i, st, oh)
            for j in range(self.k):
                xs = xp[:, ys, _sl(j, st, ow), :]
                z += np.einsum("bhwi,ik->bhwk", xs, self.W[i, j])
        a = np.tanh(z)
        if self.gamma > 0:
            c = self._center(xp, B, oh, ow, st)
            s = [_rgb_cos(c, _shift(c, dy, dx)) for dy, dx in _DIRS]
            msg = np.zeros_like(a)
            for si, (dy, dx) in zip(s, _DIRS):
                msg += si[..., None] * _shift(a, dy, dx)
            g = a + (self.gamma / 4.0) * msg
        else:
            s, g = None, a
        if self.act == "linear":
            y, t = (0.5 * (g + 1.0)).astype(np.float32), None
        else:
            y, t = _squash(g)
        if cache:
            return y, (x.shape, xp, a, s, t)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        shape, xp, a, s, t = cache
        B, H, W, _ = shape
        oh = ow = self._out
        st, p = self.stride, self.padding
        if t is None:
            dg = (dy * 0.5).astype(np.float32)
        else:
            dg = (dy * 0.5 * (1.0 - t * t)).astype(np.float32)
        da = dg.copy()
        if self.gamma > 0 and s is not None:
            for d, (sdy, sdx) in enumerate(_DIRS):
                da += (self.gamma / 4.0) * _shift(s[d][..., None] * dg, -sdy, -sdx)
        dz = (da * (1.0 - a * a)).astype(np.float32)
        dW = np.zeros_like(self.W)
        dxp = np.zeros_like(xp)
        for i in range(self.k):
            ys = _sl(i, st, oh)
            for j in range(self.k):
                xs = xp[:, ys, _sl(j, st, ow), :]
                dW[i, j] = np.einsum("bhwi,bhwk->ik", xs, dz)
                dxp[:, ys, _sl(j, st, ow), :] += np.einsum("bhwk,ik->bhwi", dz, self.W[i, j])
        if p:
            dx = dxp[:, p:p + H, p:p + W, :]
        else:
            dx = dxp
        grads = {"W": dW.astype(np.float32), "b": dz.sum((0, 1, 2)).astype(np.float32)}
        if self.P is not None:
            grads["P"] = dz.sum(0).astype(np.float32)
        return dx.astype(np.float32), grads


# --------------------------------------------------------------------------
# 2. 位置专属 n-gram 层（每像素自己的 k×k 卷积核）
# --------------------------------------------------------------------------
class LocalPatch2d(PictureLayer):
    """位置专属 n-gram 卷积层：每个输出像素 p 有自己的 k×k 卷积核读 k×k 颜色块。

      hidden=0：z[h,w] = Σ_{i,j} x[patch] @ W[h,w,i,j] + b[h,w] → tanh → squash
      hidden>0：z1 = Σ_{i,j} x[patch] @ W1[h,w,i,j] + b1 → tanh → a1
                z2 = a1 @ W2[h,w] + b2 → tanh → 可选颜色关系传播 → squash
      参数量 = oh·ow·(k²·16 + 4)（hidden=0）
             = oh·ow·(k²·4·hidden + hidden + hidden·4 + 4)（hidden>0）
      k=1 就是逐像素前馈（PixelNet 风格），k=3 = 9 元局部 n-gram。
    stride>1 时图直接缩小（每 stride 步读一个 k×k 块）。
    """

    kind = "ngram"

    def __init__(self, size: int, k: int = 3, stride: int = 1, padding: int | None = None,
                 gamma: float = 0.0, hidden: int = 0, act: str = "tanh", seed: int = 0):
        if act not in ("tanh", "linear"):
            raise ValueError("act must be 'tanh' or 'linear'")
        self.k = int(k)
        self.stride = int(stride)
        self.padding = (self.k // 2) if padding is None else int(padding)
        self.hidden = int(hidden)
        self.act = act
        out = _out_len(int(size), self.k, self.stride, self.padding)
        super().__init__(size, gamma)
        self._out = out
        rng = np.random.default_rng(seed)
        scale = 0.75 / np.sqrt(self.k * self.k * 4)
        if self.hidden <= 0:
            self.W = (rng.standard_normal((out, out, self.k, self.k, 4, 4)) * scale).astype(np.float32)
            self.b = np.zeros((out, out, 4), np.float32)
        else:
            h = self.hidden
            self.W1 = (rng.standard_normal((out, out, self.k, self.k, 4, h)) * scale).astype(np.float32)
            self.b1 = np.zeros((out, out, h), np.float32)
            self.W2 = (rng.standard_normal((out, out, h, 4)) * (0.6 / np.sqrt(h))).astype(np.float32)
            self.b2 = np.zeros((out, out, 4), np.float32)

    def out_size(self) -> int:
        return self._out

    def params(self) -> dict[str, np.ndarray]:
        if self.hidden <= 0:
            return {"W": self.W, "b": self.b}
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def summary(self) -> dict:
        d = super().summary()
        d.update({"k": self.k, "stride": self.stride, "padding": self.padding,
                  "hidden": self.hidden, "kernel_params": int(self.n_params)})
        return d

    def _pad_x(self, x: np.ndarray) -> np.ndarray:
        p = self.padding
        if p:
            return np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        return x

    def forward(self, x: np.ndarray, cache: bool = False):
        B = x.shape[0]
        oh = ow = self._out
        st = self.stride
        xp = self._pad_x(x)
        if self.hidden <= 0:
            z = np.broadcast_to(self.b[None], (B, oh, ow, 4)).astype(np.float32).copy()
            for i in range(self.k):
                ys = _sl(i, st, oh)
                for j in range(self.k):
                    xs = xp[:, ys, _sl(j, st, ow), :]
                    z += np.einsum("bhwi,hwik->bhwk", xs, self.W[:, :, i, j])
            a = np.tanh(z)
            a1 = None
        else:
            z1 = np.broadcast_to(self.b1[None], (B, oh, ow, self.hidden)).astype(np.float32).copy()
            for i in range(self.k):
                ys = _sl(i, st, oh)
                for j in range(self.k):
                    xs = xp[:, ys, _sl(j, st, ow), :]
                    z1 += np.einsum("bhwi,hwik->bhwk", xs, self.W1[:, :, i, j])
            a1 = np.tanh(z1)
            z2 = np.einsum("bhwk,hwkc->bhwc", a1, self.W2) + self.b2[None]
            a = np.tanh(z2)
        if self.gamma > 0:
            off = (self.k - 1) // 2
            c = xp[:, _sl(off, st, oh), _sl(off, st, ow), :]
            s = [_rgb_cos(c, _shift(c, dy, dx)) for dy, dx in _DIRS]
            msg = np.zeros_like(a)
            for si, (dy, dx) in zip(s, _DIRS):
                msg += si[..., None] * _shift(a, dy, dx)
            g = a + (self.gamma / 4.0) * msg
        else:
            s, g = None, a
        if self.act == "linear":
            y, t = (0.5 * (g + 1.0)).astype(np.float32), None
        else:
            y, t = _squash(g)
        if cache:
            return y, (x.shape, xp, a1, a, s, t)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        shape, xp, a1, a, s, t = cache
        B, H, W, _ = shape
        oh = ow = self._out
        st, p = self.stride, self.padding
        if t is None:
            dg = (dy * 0.5).astype(np.float32)
        else:
            dg = (dy * 0.5 * (1.0 - t * t)).astype(np.float32)
        da = dg.copy()
        if self.gamma > 0 and s is not None:
            for d, (sdy, sdx) in enumerate(_DIRS):
                da += (self.gamma / 4.0) * _shift(s[d][..., None] * dg, -sdy, -sdx)
        dz2 = (da * (1.0 - a * a)).astype(np.float32)
        if self.hidden <= 0:
            dW = np.zeros_like(self.W)
            dxp = np.zeros_like(xp)
            for i in range(self.k):
                ys = _sl(i, st, oh)
                for j in range(self.k):
                    xs = xp[:, ys, _sl(j, st, ow), :]
                    dW[:, :, i, j] = np.einsum("bhwi,bhwk->hwik", xs, dz2)
                    dxp[:, ys, _sl(j, st, ow), :] += np.einsum("bhwk,hwik->bhwi", dz2, self.W[:, :, i, j])
            db = dz2.sum(0).astype(np.float32)
            dx = dxp[:, p:p + H, p:p + W, :] if p else dxp
            return dx.astype(np.float32), {"W": dW.astype(np.float32), "b": db}
        # hidden>0
        dW2 = np.einsum("bhwk,bhwc->hwkc", a1, dz2).astype(np.float32)
        db2 = dz2.sum(0).astype(np.float32)
        da1 = np.einsum("bhwc,hwkc->bhwk", dz2, self.W2)
        dz1 = (da1 * (1.0 - a1 * a1)).astype(np.float32)
        dW1 = np.zeros_like(self.W1)
        dxp = np.zeros_like(xp)
        for i in range(self.k):
            ys = _sl(i, st, oh)
            for j in range(self.k):
                xs = xp[:, ys, _sl(j, st, ow), :]
                dW1[:, :, i, j] = np.einsum("bhwi,bhwk->hwik", xs, dz1)
                dxp[:, ys, _sl(j, st, ow), :] += np.einsum("bhwk,hwik->bhwi", dz1, self.W1[:, :, i, j])
        db1 = dz1.sum(0).astype(np.float32)
        dx = dxp[:, p:p + H, p:p + W, :] if p else dxp
        return dx.astype(np.float32), {"W1": dW1.astype(np.float32), "b1": db1,
                                      "W2": dW2, "b2": db2}


__all__ = ["PatchConv2d", "LocalPatch2d"]


# --------------------------------------------------------------------------
# 自检
# --------------------------------------------------------------------------
def _grad_check() -> None:
    rng = np.random.default_rng(0)
    from .picture_layers import PictureStack
    for spec_name, spec in (
        ("conv3-pos-stride2", [("conv", {"k": 3, "stride": 2, "pos": True, "gamma": 0.4})]),
        ("conv5-rel-stride1", [("conv", {"k": 5, "stride": 1, "gamma": 0.5})]),
        ("ngram3", [("ngram", {"k": 3, "gamma": 0.4})]),
        ("ngram3-hidden4", [("ngram", {"k": 3, "gamma": 0.4, "hidden": 4})]),
        ("ngram2-stride2", [("ngram", {"k": 2, "stride": 2, "padding": 0})]),
    ):
        net = PictureStack(spec, size=8, n_classes=3, seed=5)
        net.W_out *= 0.05            # 小读出权重，避免 softmax 饱和把数值梯度压成 0
        x = rng.random((2, 8, 8, 4)).astype(np.float32)
        y = np.array([0, 2], np.int64)
        pics, caches = net.forward_layers(x, cache=True)
        probs = net._softmax(net._readout(pics[-1]))
        onehot = np.eye(3, dtype=np.float32)[y]
        dlogits = ((probs - onehot) / len(x)).astype(np.float32)
        grads, _ = net._backward(pics, caches, dlogits)

        def loss_now():
            ps, _ = net.forward_layers(x, cache=False)
            p = net._softmax(net._readout(ps[-1]))
            return float(-np.log(p[np.arange(len(x)), y] + 1e-9).mean())

        worst, eps = 0.0, 1e-3
        for name, P in net.params().items():
            flat, gflat = P.reshape(-1), grads[name].reshape(-1)
            for idx in rng.choice(flat.size, size=min(4, flat.size), replace=False):
                old = flat[idx].copy()
                flat[idx] = old + eps
                lp = loss_now()
                flat[idx] = old - eps
                lm = loss_now()
                flat[idx] = old
                worst = max(worst, abs((lp - lm) / (2 * eps) - float(gflat[idx])))
        print(f"[gradcheck] {spec_name:18s} out={net.out_size} max_abs_err={worst:.2e}")
        assert worst < 3e-2, f"gradient mismatch {spec_name}: {worst}"


if __name__ == "__main__":
    _grad_check()
    from .codec import HybridCodec
    rng = np.random.default_rng(0)
    codec = HybridCodec(size=16)
    texts = rng.choice(["你好", "怎么去火车站", "我失恋了", "来一份牛肉面"], size=64)
    lm = {"你好": 0, "怎么去火车站": 1, "我失恋了": 2, "来一份牛肉面": 3}
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    y = np.array([lm[t] for t in texts], np.int64)
    from .picture_layers import PictureStack
    spec = [("conv", {"k": 3, "pos": True, "gamma": 0.5}),
            ("conv", {"k": 3, "stride": 2, "pos": True, "gamma": 0.5}),
            ("ngram", {"k": 3, "gamma": 0.5})]
    net = PictureStack(spec, size=16, n_classes=4, seed=0)
    print(f"[selftest] {net.describe()} params={net.n_params}")
    net.fit(X, y, epochs=60, batch=16, lr=1e-2, verbose=False)
    acc = net.exact_match(X, y)
    assert acc > 0.9, f"conv/ngram stack should overfit 64 samples, got {acc}"
    print(f"[selftest] train_acc={acc:.4f} loss={net.loss_history[0]:.3f}->{net.loss_history[-1]:.3f}")
