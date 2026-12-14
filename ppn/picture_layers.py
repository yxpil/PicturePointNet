"""图片层抽象（Picture Layers）：前馈、池化、颜色关系……都只是一种「图片 → 图片」的层。

v0.6.0 的 PixelNet 是「一张图里每个像素一个小网络」，v0.7.0 的 LayeredPixelNet 把同一种层
（逐像素 4→4 前馈 + 邻域颜色关系）叠了几遍。这一版把「层」本身抽象出来：

    每个层都吃一张 (h, w, 4) 的 RGBA 图片、吐一张 (h', w', 4) 的 RGBA 图片
    （RGB = 特征，A = 门控；取值范围 0..1，所以输出永远还能当图片画出来）

    前馈层   PixelFeedForward    每像素独立 4→4 小网络 z=x[p]W[p]+b[p] → tanh
                                 → +γ/4 Σ s_d shift_d(·)（邻居颜色关系）→ 0.5(tanh+1)   仍是 h×w
    共享前馈 SharedFeedForward   同一套 4→4 权重给所有像素（1×1 卷积）                 仍是 h×w，20 参
    颜色关系 ColorRelationLayer  y=(1-γ)x + γ/4 Σ s_d shift_d(x)，s_d=cos_rgb(x[p],x[nb])  0 参
    平均池化 AvgPool2d           每 2×2 像素块（逐通道）取均值 → 图缩小一半             0 参
    最大池化 MaxPool2d           每 2×2 像素块（逐通道）取最大 → 图缩小一半             0 参
    读出     (PictureStack 末尾)  Σ_{h,w} x_L[h,w] @ W_out + b_out

于是「搭一个多层神经网络」就只是「按顺序加几张图片的事情」：

    PictureStack([("ff", {}), ("avgpool", {}), ("ff", {}), ("avgpool", {}), ("ff", {})])

    16×16 输入图 →前馈→ 16×16 图 →平均池化→ 8×8 图 →前馈→ 8×8 图 →平均池化→ 4×4 图 →前馈→ 4×4 图 →读出

所有层都手写 forward / backward（纯 numpy + Adam），数值梯度自检见 __main__。
注意：像素邻域权重 s_d = cos_rgb(x[p], x[nb]) 由输入颜色决定，对所有参数是常数
（stop-gradient），所以反向传播只沿线性权重与门控走，与 v0.6.0/v0.7.0 一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .pixel_net import _DIRS, _rgb_cos, _shift


# --------------------------------------------------------------------------
# 0. 层基类
# --------------------------------------------------------------------------
class PictureLayer:
    """图片层的统一接口：forward(x) -> y，backward(dy, cache) -> (dx, grads)。

    x, y 均为 (B, h, w, 4) 的 RGBA 图片张量；grads 是 {参数名: 梯度数组}。
    """

    kind = "layer"

    def __init__(self, size: int, gamma: float = 0.0):
        self.size = int(size)
        self.gamma = float(gamma)

    def out_size(self) -> int:
        return self.size

    def params(self) -> dict[str, np.ndarray]:
        return {}

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.params().values()))

    def summary(self) -> dict:
        return {"kind": self.kind, "name": type(self).__name__, "size": self.size,
                "out_size": self.out_size(), "gamma": round(self.gamma, 3),
                "n_params": self.n_params}

    def forward(self, x: np.ndarray, cache: bool = False):
        raise NotImplementedError

    def backward(self, dy: np.ndarray, cache: tuple):
        raise NotImplementedError


def _squash(g: np.ndarray):
    """tanh 再线性拉到 0..1：层输出仍是 RGBA 图片的取值范围（比 sigmoid 压缩少一半）。"""
    t = np.tanh(g)
    return (0.5 * (t + 1.0)).astype(np.float32), t


# --------------------------------------------------------------------------
# 1. 前馈层（逐像素独立 4→4 小网络 + 邻域颜色关系）
# --------------------------------------------------------------------------
class PixelFeedForward(PictureLayer):
    """前馈层：每个像素一套独立的 4→4 小网络，加上按颜色相似度传播的邻居响应。

    z = x[p] @ W[p] + b[p]        (逐像素、不共享权重；W[p] 形状 4×4，in→out)
    a = tanh(z)
    g = a + γ/4 · Σ_d s_d(p) · shift_d(a)      s_d = cos_rgb(x[p], x[nb_d])
    y = 0.5·(tanh(g)+1)                        下一张 RGBA 图，仍是 h×w
    参数量 = h·w·(4·4 + 4) = h·w·20
    """

    kind = "ff"

    def __init__(self, size: int, gamma: float = 0.5, seed: int = 0):
        super().__init__(size, gamma)
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((size, size, 4, 4)) * 0.6).astype(np.float32)
        self.b = np.zeros((size, size, 4), np.float32)

    def params(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b}

    def forward(self, x: np.ndarray, cache: bool = False):
        z = np.einsum("bhwi,hwik->bhwk", x, self.W) + self.b[None]
        a = np.tanh(z)
        if self.gamma > 0:
            s = [_rgb_cos(x, _shift(x, dy, dx)) for dy, dx in _DIRS]
            msg = sum(si[..., None] * _shift(a, dy, dx)
                      for si, (dy, dx) in zip(s, _DIRS))
            g = a + (self.gamma / 4.0) * msg
        else:
            s, g = None, a
        y, t = _squash(g)
        if cache:
            return y, (x, a, s, t)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        x, a, s, t = cache
        dg = dy * 0.5 * (1.0 - t * t)
        da = dg.copy()
        if self.gamma > 0:
            for d, (sdy, sdx) in enumerate(_DIRS):
                da += (self.gamma / 4.0) * _shift(s[d][..., None] * dg, -sdy, -sdx)
        dz = da * (1.0 - a * a)
        dW = np.einsum("bhwi,bhwk->hwik", x, dz)
        db = dz.sum(0)
        dx = np.einsum("bhwk,hwik->bhwi", dz, self.W)
        return dx, {"W": dW.astype(np.float32), "b": db.astype(np.float32)}


# --------------------------------------------------------------------------
# 2. 共享前馈层（1×1 卷积：同一套 4→4 权重给所有像素）
# --------------------------------------------------------------------------
class SharedFeedForward(PictureLayer):
    """共享前馈层：所有像素共用同一套 4→4 权重（常规 1×1 卷积），只有 20 个参数。"""

    kind = "shared"

    def __init__(self, size: int, gamma: float = 0.5, seed: int = 0):
        super().__init__(size, gamma)
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((4, 4)) * 0.6).astype(np.float32)
        self.b = np.zeros(4, np.float32)

    def params(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b}

    def forward(self, x: np.ndarray, cache: bool = False):
        z = np.einsum("bhwi,ik->bhwk", x, self.W) + self.b[None, None, None]
        a = np.tanh(z)
        if self.gamma > 0:
            s = [_rgb_cos(x, _shift(x, dy, dx)) for dy, dx in _DIRS]
            msg = sum(si[..., None] * _shift(a, dy, dx)
                      for si, (dy, dx) in zip(s, _DIRS))
            g = a + (self.gamma / 4.0) * msg
        else:
            s, g = None, a
        y, t = _squash(g)
        if cache:
            return y, (x, a, s, t)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        x, a, s, t = cache
        dg = dy * 0.5 * (1.0 - t * t)
        da = dg.copy()
        if self.gamma > 0:
            for d, (sdy, sdx) in enumerate(_DIRS):
                da += (self.gamma / 4.0) * _shift(s[d][..., None] * dg, -sdy, -sdx)
        dz = da * (1.0 - a * a)
        dW = np.einsum("bhwi,bhwk->ik", x, dz)
        db = dz.sum((0, 1, 2))
        dx = np.einsum("bhwk,ik->bhwi", dz, self.W)
        return dx, {"W": dW.astype(np.float32), "b": db.astype(np.float32)}


# --------------------------------------------------------------------------
# 3. 颜色关系层（无参数，只按邻居颜色相似度混合）
# --------------------------------------------------------------------------
class ColorRelationLayer(PictureLayer):
    """颜色关系层：每张图内按邻域 RGB 余弦 s_d 把 4 通道一起混合，零参数。

    y[p] = (1-γ)·x[p] + γ · ¼ Σ_d s_d(p) · x[nb_d(p)]
    是凸组合，所以输出自然仍在 0..1（仍是合法 RGBA 图片），可以做纯关系网络。
    """

    kind = "rel"

    def __init__(self, size: int, gamma: float = 0.5):
        super().__init__(size, gamma)

    def forward(self, x: np.ndarray, cache: bool = False):
        s = [_rgb_cos(x, _shift(x, dy, dx)) for dy, dx in _DIRS]
        msg = sum(si[..., None] * _shift(x, dy, dx)
                  for si, (dy, dx) in zip(s, _DIRS)) / 4.0
        y = ((1.0 - self.gamma) * x + self.gamma * msg).astype(np.float32)
        if cache:
            return y, (s,)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        (s,) = cache
        dx = (1.0 - self.gamma) * dy
        for d, (sdy, sdx) in enumerate(_DIRS):
            dx = dx + (self.gamma / 4.0) * _shift(s[d][..., None] * dy, -sdy, -sdx)
        return dx.astype(np.float32), {}


# --------------------------------------------------------------------------
# 4. 池化层（平均 / 最大）：图片缩小一半，零参数
# --------------------------------------------------------------------------
class AvgPool2d(PictureLayer):
    """平均池化层：每 k×k 像素块逐通道求平均，图片 h×w → (h/k)×(w/k)。零参数。"""

    kind = "avgpool"

    def __init__(self, size: int, k: int = 2):
        if size % k:
            raise ValueError(f"size {size} not divisible by pool k={k}")
        super().__init__(size, 0.0)
        self.k = int(k)
        self._out = size // k

    def out_size(self) -> int:
        return self._out

    def summary(self) -> dict:
        d = super().summary()
        d["k"] = self.k
        return d

    def forward(self, x: np.ndarray, cache: bool = False):
        B, H, W, C = x.shape
        k = self.k
        y = x.reshape(B, H // k, k, W // k, k, C).mean(axis=(2, 4)).astype(np.float32)
        if cache:
            return y, (x.shape,)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        (shape,) = cache
        k = self.k
        dx = np.repeat(np.repeat(dy, k, axis=1), k, axis=2) / float(k * k)
        return dx.astype(np.float32), {}


class MaxPool2d(PictureLayer):
    """最大池化层：每 k×k 像素块逐通道取最大，图片 h×w → (h/k)×(w/k)。零参数。"""

    kind = "maxpool"

    def __init__(self, size: int, k: int = 2):
        if size % k:
            raise ValueError(f"size {size} not divisible by pool k={k}")
        super().__init__(size, 0.0)
        self.k = int(k)
        self._out = size // k

    def out_size(self) -> int:
        return self._out

    def summary(self) -> dict:
        d = super().summary()
        d["k"] = self.k
        return d

    def forward(self, x: np.ndarray, cache: bool = False):
        B, H, W, C = x.shape
        k = self.k
        # (B, oh, k, ow, k, C) -> (B, oh, ow, C, k*k)
        blocks = (x.reshape(B, H // k, k, W // k, k, C)
                   .transpose(0, 1, 3, 5, 2, 4).reshape(B, H // k, W // k, C, k * k))
        idx = blocks.argmax(-1)
        y = np.take_along_axis(blocks, idx[..., None], axis=-1)[..., 0].astype(np.float32)
        if cache:
            return y, (x.shape, idx)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        (shape, idx) = cache
        k = self.k
        B, H, W, C = shape
        db = np.zeros((B, H // k, W // k, C, k * k), np.float32)
        np.put_along_axis(db, idx[..., None], dy[..., None].astype(np.float32), axis=-1)
        # (B, oh, ow, C, kh, kw) -> (B, oh, kh, ow, kw, C)
        dx = (db.reshape(B, H // k, W // k, C, k, k)
                .transpose(0, 1, 4, 2, 5, 3).reshape(B, H, W, C))
        return dx.astype(np.float32), {}


_LAYER_TOKENS = {
    "ff": PixelFeedForward,
    "shared": SharedFeedForward,
    "rel": ColorRelationLayer,
    "avgpool": AvgPool2d,
    "maxpool": MaxPool2d,
}
# 卷积 / n-gram 图片层（ppn.conv_net）按需惰性加载，避免循环导入
_EXTRA_LAYER_TOKENS = {"conv": "PatchConv2d", "ngram": "LocalPatch2d"}


def make_layer(token, size: int, seed: int = 0) -> PictureLayer:
    """按名字造一层：'ff' / 'shared' / 'rel' / 'avgpool' / 'maxpool'，或 (name, kwargs)。"""
    name, kw = (token, {}) if isinstance(token, str) else (token[0], dict(token[1] or {}))
    name = str(name).lower()
    if name in _EXTRA_LAYER_TOKENS:
        from . import conv_net
        cls = getattr(conv_net, _EXTRA_LAYER_TOKENS[name])
        extra = {"gamma": float(kw.get("gamma", 0.5))}
        for key in ("k", "stride", "padding", "pos", "hidden", "act"):
            if key in kw:
                extra[key] = kw[key]
        return cls(size, seed=int(seed), **extra)
    if name not in _LAYER_TOKENS:
        raise ValueError(f"unknown picture layer {name!r}; choose from "
                         f"{sorted(list(_LAYER_TOKENS) + list(_EXTRA_LAYER_TOKENS))}")
    kw = dict(kw)
    if name in ("avgpool", "maxpool"):
        return _LAYER_TOKENS[name](size, k=int(kw.get("k", 2)))
    if name == "rel":
        return _LAYER_TOKENS[name](size, gamma=float(kw.get("gamma", 0.5)))
    return _LAYER_TOKENS[name](size, gamma=float(kw.get("gamma", 0.5)), seed=int(seed))


def _norm_spec(spec) -> list[list]:
    """把 spec 规范成可 JSON 序列化的 [[name, {kwargs}], ...]。"""
    out = []
    for tok in spec:
        if isinstance(tok, str):
            out.append([tok, {}])
        else:
            out.append([str(tok[0]), dict(tok[1] or {})])
    return out


# --------------------------------------------------------------------------
# 5. 图片栈：把若干图片层顺序叠起来 + 求和读出
# --------------------------------------------------------------------------
class PictureStack:
    """用若干「图片层」叠成的前馈网络：每一层的输入输出都是 RGBA 图片。

    例子：
        net = PictureStack([("ff", {"gamma": 0.5}), ("avgpool", {}),
                            ("ff", {}), ("avgpool", {}), ("ff", {})],
                           size=16, n_classes=7)
        pics, caches = net.forward_layers(x, cache=True)
        # pics[0] 输入 16×16，pics[1] 前馈后 16×16，pics[2] 池化后 8×8，
        # pics[3] 前馈后 8×8，pics[4] 池化后 4×4，pics[5] 前馈后 4×4
        logits = net._readout(pics[-1])     # Σ_{h,w} 最后一张图 @ W_out + b_out

    参数命名：l{i}.W / l{i}.b（第 i 层）+ 读出 W_out / b_out。手写 backward + Adam。
    """

    def __init__(self, spec, size: int = 16, n_classes: int = 7, seed: int = 0):
        self.spec = _norm_spec(spec)
        self.size = int(size)
        self.n_classes = int(n_classes)
        self.layers: list[PictureLayer] = []
        cur = int(size)
        for i, tok in enumerate(self.spec):
            lay = make_layer(tok, cur, seed=seed * 100 + i)
            self.layers.append(lay)
            cur = lay.out_size()
        self.out_size = cur                      # 最后一张图的边长
        rng = np.random.default_rng(seed + 97)
        self.W_out = (rng.standard_normal((4, self.n_classes)) * 0.3).astype(np.float32)
        self.b_out = np.zeros(self.n_classes, np.float32)
        self._adam_state: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []
        self.val_history: list[float] = []

    # ---------------- 结构与参数 ----------------
    def arch_summary(self) -> list[dict]:
        """逐层清单：层名、输入/输出图片边长、参数量；末尾附读出层。"""
        rows, cur = [], self.size
        for i, lay in enumerate(self.layers):
            d = lay.summary()
            d.update({"index": i, "in_size": cur})
            rows.append(d)
            cur = lay.out_size()
        rows.append({"index": len(self.layers), "kind": "readout", "name": "Readout",
                     "in_size": cur, "out_size": 0, "gamma": 0.0,
                     "n_params": int(self.W_out.size + self.b_out.size)})
        return rows

    def describe(self) -> str:
        parts = []
        cur = self.size
        for lay in self.layers:
            nxt = lay.out_size()
            tag = {"ff": "FF", "shared": "SharedFF", "rel": "Rel",
                   "avgpool": "AvgPool", "maxpool": "MaxPool",
                   "conv": "Conv", "ngram": "Ngram"}.get(lay.kind, type(lay).__name__)
            if lay.kind == "conv":
                tag += f" k{lay.k} s{lay.stride}" + ("+pos" if getattr(lay, "pos", False) else "")
            elif lay.kind == "ngram":
                tag += f" k{lay.k} s{lay.stride}"
            if lay.gamma > 0 and lay.kind in ("ff", "shared", "rel", "conv", "ngram"):
                tag += f"(γ={lay.gamma:g})"
            if nxt != cur:
                parts.append(f"{tag} {cur}×{cur}→{nxt}×{nxt}")
            else:
                parts.append(f"{tag} {cur}×{cur}")
            cur = nxt
        parts.append(f"Readout {cur}×{cur}")
        return " → ".join(parts)

    def params(self) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {"W_out": self.W_out, "b_out": self.b_out}
        for i, lay in enumerate(self.layers):
            for k, v in lay.params().items():
                d[f"l{i}.{k}"] = v
        return d

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.params().values()))

    def layer_params(self) -> int:
        return int(sum(lay.n_params for lay in self.layers))

    def _set_param(self, name: str, value: np.ndarray) -> None:
        if name == "W_out":
            self.W_out = value
            return
        if name == "b_out":
            self.b_out = value
            return
        head, key = name.split(".", 1)
        setattr(self.layers[int(head[1:])], key, value)

    # ---------------- 前向 / 反向 ----------------
    def forward_layers(self, x: np.ndarray, cache: bool = False):
        """返回 (pictures, caches)：pictures[0] 是输入图，之后每过一层多一张图。"""
        x = np.asarray(x, np.float32)
        pictures = [x]
        caches: list[tuple] = []
        cur = x
        for lay in self.layers:
            if cache:
                cur, c = lay.forward(cur, cache=True)
                caches.append(c)
            else:
                cur = lay.forward(cur, cache=False)
            pictures.append(cur)
        return pictures, caches

    def _readout(self, last: np.ndarray) -> np.ndarray:
        feat = last.sum(axis=(1, 2))                       # 全图求和池化：逐像素响应相加
        return feat @ self.W_out + self.b_out[None]

    def _backward(self, pictures: list[np.ndarray], caches: list[tuple],
                  dlogits: np.ndarray):
        last = pictures[-1]
        feat = last.sum(axis=(1, 2))
        grads: dict[str, np.ndarray] = {
            "W_out": np.einsum("bi,bc->ic", feat, dlogits).astype(np.float32),
            "b_out": dlogits.sum(0).astype(np.float32),
        }
        dfeat = dlogits @ self.W_out.T
        dx = np.broadcast_to(dfeat[:, None, None, :], last.shape).astype(np.float32).copy()
        for i in range(len(self.layers) - 1, -1, -1):
            dx, g = self.layers[i].backward(dx, caches[i])
            for k, v in g.items():
                grads[f"l{i}.{k}"] = v
        return grads, dx

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(-1, keepdims=True) + 1e-12)

    # ---------------- 推理 ----------------
    def proba(self, X: np.ndarray, batch: int = 128) -> np.ndarray:
        out = []
        for s in range(0, len(X), batch):
            pics, _ = self.forward_layers(X[s:s + batch], cache=False)
            out.append(self._softmax(self._readout(pics[-1])))
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.n_classes), np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.proba(X).argmax(-1)

    def exact_match(self, X: np.ndarray, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float((self.predict(X) == y).mean())

    # ---------------- 训练 ----------------
    def _adam(self, grads: dict[str, np.ndarray], lr: float,
              beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        cur_params = self.params()
        for k, g in grads.items():
            m, v, t = self._adam_state.get(k, (np.zeros_like(g), np.zeros_like(g), 0))
            t += 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g * g)
            mhat = m / (1 - beta1 ** t)
            vhat = v / (1 - beta2 ** t)
            self._set_param(k, (cur_params[k] - lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32))
            self._adam_state[k] = (m, v, t)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30, batch: int = 64,
            lr: float = 8e-3, Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
            verbose: bool = False, lr_final: float | None = None,
            restore_best: bool = False) -> "PictureStack":
        """训练。lr_final 给出时按余弦从 lr 退火到 lr_final；restore_best 时回滚到验证最好的一轮。"""
        rng = np.random.default_rng(1234)
        n = len(X)
        y = np.asarray(y, np.int64)
        best_val, best_epoch, best_snapshot = -1.0, 0, None
        for ep in range(epochs):
            if lr_final is None:
                lr_ep = lr
            else:
                lr_ep = lr_final + 0.5 * (lr - lr_final) * (
                    1.0 + np.cos(np.pi * ep / max(epochs, 1)))
            order = rng.permutation(n)
            tot_loss, correct, seen = 0.0, 0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], y[idx]
                pics, caches = self.forward_layers(xb, cache=True)
                probs = self._softmax(self._readout(pics[-1]))
                bsz = len(idx)
                onehot = np.zeros_like(probs)
                onehot[np.arange(bsz), yb] = 1.0
                tot_loss += float(-np.log(probs[np.arange(bsz), yb] + 1e-9).sum())
                correct += int((probs.argmax(-1) == yb).sum())
                seen += bsz
                dlogits = ((probs - onehot) / max(bsz, 1)).astype(np.float32)
                grads, _ = self._backward(pics, caches, dlogits)
                self._adam(grads, float(lr_ep))
            self.loss_history.append(tot_loss / max(seen, 1))
            self.acc_history.append(correct / max(seen, 1))
            if Xval is not None:
                v = self.exact_match(Xval, yval)
                self.val_history.append(v)
                if v > best_val:
                    best_val, best_epoch = v, ep + 1
                    if restore_best:
                        best_snapshot = {k: p.copy() for k, p in self.params().items()}
            if verbose and (ep == 0 or (ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
                msg = (f"  [stack] epoch {ep + 1:3d}/{epochs} loss={self.loss_history[-1]:.4f} "
                       f"train_acc={self.acc_history[-1]:.4f}")
                if self.val_history:
                    msg += f" val_acc={self.val_history[-1]:.4f} lr={lr_ep:.2g}"
                print(msg)
        self.best_val = float(best_val)
        self.best_epoch = int(best_epoch)
        if restore_best and best_snapshot is not None:
            for k, v in best_snapshot.items():
                self._set_param(k, v)
        return self

    # ---------------- 存取 ----------------
    def save(self, path: str | Path) -> None:
        d = {"spec": np.array(json.dumps(self.spec, ensure_ascii=True)),
             "size": np.array(self.size), "n_classes": np.array(self.n_classes),
             "W_out": self.W_out, "b_out": self.b_out}
        for i, lay in enumerate(self.layers):
            for k, v in lay.params().items():
                d[f"l{i}.{k}"] = v
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str | Path) -> "PictureStack":
        d = np.load(path)
        net = cls(json.loads(str(d["spec"])), size=int(d["size"]),
                  n_classes=int(d["n_classes"]))
        net.W_out, net.b_out = d["W_out"], d["b_out"]
        for i, lay in enumerate(net.layers):
            for k in lay.params():
                setattr(lay, k, d[f"l{i}.{k}"])
        return net


# --------------------------------------------------------------------------
# 6. 自检：数值梯度 + 小样本过拟合
# --------------------------------------------------------------------------
def _grad_check() -> None:
    """每个层的每种情况都真的参与一次：ff(γ>0)、avgpool、ff(γ=0)、maxpool、rel、shared。"""
    spec = [["ff", {"gamma": 0.6}], ["avgpool", {}], ["ff", {"gamma": 0.0}],
            ["maxpool", {}], ["rel", {"gamma": 0.5}], ["shared", {"gamma": 0.5}]]
    net = PictureStack(spec, size=8, n_classes=3, seed=3)
    rng = np.random.default_rng(0)
    x = rng.random((2, 8, 8, 4)).astype(np.float32)
    y = np.array([0, 2], np.int64)
    pics, caches = net.forward_layers(x, cache=True)
    assert pics[-1].shape == (2, 2, 2, 4), pics[-1].shape
    probs = net._softmax(net._readout(pics[-1]))
    onehot = np.eye(3, dtype=np.float32)[y]
    dlogits = ((probs - onehot) / len(x)).astype(np.float32)
    grads, _ = net._backward(pics, caches, dlogits)

    def loss_now():
        ps, _ = net.forward_layers(x, cache=False)
        p = net._softmax(net._readout(ps[-1]))
        return float(-np.log(p[np.arange(len(x)), y] + 1e-9).mean())

    eps = 1e-3
    worst = 0.0
    for name, P in net.params().items():
        flat = P.reshape(-1)
        gflat = grads[name].reshape(-1)
        for idx in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            old = flat[idx].copy()
            flat[idx] = old + eps
            lp = loss_now()
            flat[idx] = old - eps
            lm = loss_now()
            flat[idx] = old
            worst = max(worst, abs((lp - lm) / (2 * eps) - float(gflat[idx])))
    print(f"[gradcheck] {len(net.layers)} kinds of picture layers, max_abs_err={worst:.2e}")
    assert worst < 3e-2, f"gradient mismatch: {worst}"


if __name__ == "__main__":
    _grad_check()
    # 自检：小样本过拟合（前馈 + 池化 + 前馈 + 池化 + 前馈）
    from .codec import HybridCodec
    rng = np.random.default_rng(0)
    codec = HybridCodec(size=16)
    texts = rng.choice(["你好", "怎么去火车站", "我失恋了", "来一份牛肉面"], size=64)
    lm = {"你好": 0, "怎么去火车站": 1, "我失恋了": 2, "来一份牛肉面": 3}
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    y = np.array([lm[t] for t in texts], np.int64)
    spec = [["ff", {"gamma": 0.5}], ["avgpool", {}], ["ff", {"gamma": 0.5}],
            ["avgpool", {}], ["ff", {"gamma": 0.5}]]
    net = PictureStack(spec, size=16, n_classes=4, seed=0)
    print(f"[selftest] {net.describe()}  params={net.n_params}")
    net.fit(X, y, epochs=80, batch=16, lr=1e-2, verbose=False)
    acc = net.exact_match(X, y)
    assert acc > 0.9, f"stack should overfit 64 tiny samples, got {acc}"
    print(f"[selftest] train_acc={acc:.4f} loss={net.loss_history[0]:.3f}->{net.loss_history[-1]:.3f}")
    print("[selftest] arch:", " | ".join(
        f"{r['name']}({r['in_size']}→{r['out_size']},{r['n_params']}p)" for r in net.arch_summary()))
