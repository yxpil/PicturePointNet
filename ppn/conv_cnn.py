"""多通道卷积图片网络：一层 = 一组 RGBA 图片（每 4 个通道是一张图），层与层尺寸不同。

单图 4 通道（RGBA）的卷积层容量有限，这一版把「一层一张图」推广成「一层一叠图」：
  - 每个通道组 4 个通道仍是一张 RGBA 图片（RGB=特征，A=门控），可以直接画出来；
  - MultiPatchConv2d 做标准 k×k 卷积：Cin → Cout（Cin/Cout 都是 4 的倍数），
    stride 改变图尺寸，pos=True 时每个输出位置加一组位置偏置 P（oh×ow×Cout）；
  - 2×2 最大/平均池化把图片尺寸减半（通道数不变）；
  - 求和读出：logits = Σ_{h,w} (x_L[h,w] - 0.5) @ W_out + b_out。

典型结构（16×16 输入）：4→16→池化 8×8→16→24→池化 4×4→24→读出。
手写 forward / backward + Adam（纯 numpy），数值梯度见 __main__；每层可换尺寸、换卷积核大小。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .pixel_net import _DIRS, _shift
from .picture_layers import AvgPool2d, MaxPool2d, PictureLayer
from .conv_net import _out_len, _sl


def _group_cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """按 RGBA 图组（每 4 通道一组）算 RGB 余弦，返回 (...,G)；C=4 时就是普通 rgb_cos。"""
    C = a.shape[-1]
    G = C // 4
    ar = a.reshape(*a.shape[:-1], G, 4)[..., :3]
    br = b.reshape(*b.shape[:-1], G, 4)[..., :3]
    num = (ar * br).sum(-1)
    den = np.linalg.norm(ar, axis=-1) * np.linalg.norm(br, axis=-1) + eps
    return np.clip(num / den, 0.0, 1.0).astype(np.float32)


def _expand_groups(s: np.ndarray) -> np.ndarray:
    """(...,G) -> (...,4G)：每组的相似度复制给该组 4 个通道。"""
    return np.repeat(s, 4, axis=-1)


class MultiPatchConv2d(PictureLayer):
    """多通道（多张 RGBA 图）共享卷积层：Cin → Cout 个通道，每 4 通道一张图。

      z = Σ_{i,j} shift(x,(i,j)) @ W[i,j] + b + P（位置偏置，可选）
      a = tanh(z) → 可选邻域颜色关系传播（按每组 RGB 余弦）→ y = 0.5(tanh(g)+1)
    参数量 = k²·Cin·Cout + Cout + (oh·ow·Cout if pos)。
    """

    kind = "conv"

    def __init__(self, size: int, in_ch: int, out_ch: int, k: int = 3, stride: int = 1,
                 padding: int | None = None, gamma: float = 0.0, pos: bool = True,
                 act: str = "tanh", seed: int = 0):
        if in_ch % 4 or out_ch % 4:
            raise ValueError("in_ch / out_ch 必须是 4 的倍数（每 4 通道 = 一张 RGBA 图）")
        if act not in ("tanh", "linear"):
            raise ValueError("act must be 'tanh' or 'linear'")
        self.in_ch, self.out_ch = int(in_ch), int(out_ch)
        self.k = int(k)
        self.stride = int(stride)
        self.padding = (self.k // 2) if padding is None else int(padding)
        out = _out_len(int(size), self.k, self.stride, self.padding)
        super().__init__(size, gamma)
        self._out = out
        self.pos = bool(pos)
        self.act = act
        rng = np.random.default_rng(seed)
        scale = 0.9 / np.sqrt(self.k * self.k * self.in_ch)
        self.W = (rng.standard_normal((self.k, self.k, self.in_ch, self.out_ch)) * scale).astype(np.float32)
        self.b = np.zeros(self.out_ch, np.float32)
        self.P = (rng.standard_normal((out, out, self.out_ch)) * 0.05).astype(np.float32) if self.pos else None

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
                  "in_ch": self.in_ch, "out_ch": self.out_ch,
                  "in_pictures": self.in_ch // 4, "out_pictures": self.out_ch // 4,
                  "pos": self.pos, "act": self.act})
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
        z = np.broadcast_to(self.b[None, None, None, :], (B, oh, ow, self.out_ch)).astype(np.float32).copy()
        if self.P is not None:
            z += self.P[None]
        for i in range(self.k):
            ys = _sl(i, st, oh)
            for j in range(self.k):
                xs = xp[:, ys, _sl(j, st, ow), :]
                z += np.einsum("bhwi,ik->bhwk", xs, self.W[i, j])
        a = np.tanh(z)
        if self.gamma > 0:
            off = (self.k - 1) // 2
            c = xp[:, _sl(off, st, oh), _sl(off, st, ow), :]
            # 输入图组中心像素的 RGB 余弦（对输入各组取平均）作邻居权重，对参数 stop-grad
            sg = [_group_cos(c, _shift(c, dy, dx)).mean(-1) for dy, dx in _DIRS]
            msg = np.zeros_like(a)
            for si, (dy, dx) in zip(sg, _DIRS):
                msg += si[..., None] * _shift(a, dy, dx)
            g = a + (self.gamma / 4.0) * msg
        else:
            sg, g = None, a
        if self.act == "linear":
            y, t = (0.5 * (g + 1.0)).astype(np.float32), None
        else:
            t = np.tanh(g)
            y = (0.5 * (t + 1.0)).astype(np.float32)
        if cache:
            return y, (x.shape, xp, a, sg, t)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        shape, xp, a, sg, t = cache
        B, H, W, _ = shape
        oh = ow = self._out
        st, p = self.stride, self.padding
        dg = (dy * 0.5).astype(np.float32) if t is None else (dy * 0.5 * (1.0 - t * t)).astype(np.float32)
        da = dg.copy()
        if self.gamma > 0 and sg is not None:
            for d, (sdy, sdx) in enumerate(_DIRS):
                da += (self.gamma / 4.0) * _shift(sg[d][..., None] * dg, -sdy, -sdx)
        dz = (da * (1.0 - a * a)).astype(np.float32)
        dW = np.zeros_like(self.W)
        dxp = np.zeros_like(xp)
        for i in range(self.k):
            ys = _sl(i, st, oh)
            for j in range(self.k):
                xs = xp[:, ys, _sl(j, st, ow), :]
                dW[i, j] = np.einsum("bhwi,bhwk->ik", xs, dz)
                dxp[:, ys, _sl(j, st, ow), :] += np.einsum("bhwk,ik->bhwi", dz, self.W[i, j])
        dx = dxp[:, p:p + H, p:p + W, :] if p else dxp
        grads = {"W": dW.astype(np.float32), "b": dz.sum((0, 1, 2)).astype(np.float32)}
        if self.P is not None:
            grads["P"] = dz.sum(0).astype(np.float32)
        return dx.astype(np.float32), grads


def _norm_spec(spec) -> list[list]:
    out = []
    for tok in spec:
        if isinstance(tok, str):
            out.append([tok, {}])
        else:
            out.append([str(tok[0]), dict(tok[1] or {})])
    return out


class ConvPictureNet:
    """多通道卷积图片网络：每层是一叠 RGBA 图，层与层尺寸可以不同。"""

    def __init__(self, spec, size: int = 16, in_ch: int = 4, n_classes: int = 7, seed: int = 0):
        self.spec = _norm_spec(spec)
        self.size = int(size)
        self.in_ch = int(in_ch)
        self.n_classes = int(n_classes)
        self.layers: list[PictureLayer] = []
        cur_size, cur_ch = self.size, self.in_ch
        for i, (name, kw) in enumerate(self.spec):
            name = name.lower()
            kw = dict(kw)
            if name == "conv":
                out_ch = int(kw.pop("out", 16))
                lay = MultiPatchConv2d(cur_size, cur_ch, out_ch,
                                       k=int(kw.get("k", 3)), stride=int(kw.get("stride", 1)),
                                       padding=kw.get("padding", None),
                                       gamma=float(kw.get("gamma", 0.0)),
                                       pos=bool(kw.get("pos", True)),
                                       act=str(kw.get("act", "tanh")),
                                       seed=seed * 100 + i)
                cur_ch = out_ch
            elif name in ("maxpool", "avgpool"):
                cls = MaxPool2d if name == "maxpool" else AvgPool2d
                lay = cls(cur_size, k=int(kw.get("k", 2)))
            else:
                raise ValueError(f"unknown conv-net layer {name!r}")
            self.layers.append(lay)
            cur_size = lay.out_size()
        self.out_size = cur_size
        self.out_ch = cur_ch
        rng = np.random.default_rng(seed + 97)
        head_std = 0.4 / np.sqrt(max(self.out_ch * self.out_size * self.out_size, 1))
        self.W_out = (rng.standard_normal((self.out_ch, self.n_classes)) * head_std).astype(np.float32)
        self.b_out = np.zeros(self.n_classes, np.float32)
        self._adam_state: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []
        self.val_history: list[float] = []
        self.best_val = 0.0
        self.best_epoch = 0

    # ---------------- 结构与参数 ----------------
    def arch_summary(self) -> list[dict]:
        rows, cur_size, cur_ch = [], self.size, self.in_ch
        for i, lay in enumerate(self.layers):
            d = lay.summary()
            d.update({"index": i, "in_size": cur_size, "in_ch": cur_ch,
                      "out_ch": (lay.out_ch if isinstance(lay, MultiPatchConv2d) else cur_ch)})
            rows.append(d)
            cur_size = lay.out_size()
            if isinstance(lay, MultiPatchConv2d):
                cur_ch = lay.out_ch
        rows.append({"index": len(self.layers), "kind": "readout", "name": "Readout",
                     "in_size": cur_size, "in_ch": cur_ch, "out_size": 0,
                     "n_params": int(self.W_out.size + self.b_out.size)})
        return rows

    def describe(self) -> str:
        parts, cur_size, cur_ch = [], self.size, self.in_ch
        for lay in self.layers:
            nxt = lay.out_size()
            if isinstance(lay, MultiPatchConv2d):
                tag = (f"Conv{cur_ch}→{lay.out_ch} k{lay.k}s{lay.stride}"
                       + ("+pos" if lay.pos else "")
                       + (f" γ={lay.gamma:g}" if lay.gamma > 0 else ""))
            elif isinstance(lay, MaxPool2d):
                tag = f"MaxPool{lay.k}"
            else:
                tag = f"AvgPool{lay.k}"
            parts.append(f"{tag} {cur_size}×{cur_size}" + (f"→{nxt}×{nxt}" if nxt != cur_size else ""))
            cur_size = nxt
            if isinstance(lay, MultiPatchConv2d):
                cur_ch = lay.out_ch
        parts.append(f"Readout {cur_size}×{cur_size}×{cur_ch}")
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

    def _features(self, last: np.ndarray) -> np.ndarray:
        return (last - 0.5).sum(axis=(1, 2))       # 0.5 是 squash 输出的中心：先减再求和防 logits 饱和

    def _readout(self, last: np.ndarray) -> np.ndarray:
        return self._features(last) @ self.W_out + self.b_out[None]

    def _backward(self, pictures: list[np.ndarray], caches: list[tuple], dlogits: np.ndarray):
        last = pictures[-1]
        feat = self._features(last)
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
            restore_best: bool = False) -> "ConvPictureNet":
        rng = np.random.default_rng(1234)
        n = len(X)
        y = np.asarray(y, np.int64)
        best_val, best_snapshot = -1.0, None
        for ep in range(epochs):
            if lr_final is None:
                lr_ep = lr
            else:
                lr_ep = lr_final + 0.5 * (lr - lr_final) * (1.0 + np.cos(np.pi * ep / max(epochs, 1)))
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
                    best_val = v
                    self.best_epoch = ep + 1
                    if restore_best:
                        best_snapshot = {k: p.copy() for k, p in self.params().items()}
            if verbose and (ep == 0 or (ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
                msg = (f"  [convnet] epoch {ep + 1:3d}/{epochs} loss={self.loss_history[-1]:.4f} "
                       f"train_acc={self.acc_history[-1]:.4f} lr={lr_ep:.2g}")
                if self.val_history:
                    msg += f" val_acc={self.val_history[-1]:.4f}"
                print(msg)
        self.best_val = float(best_val)
        if restore_best and best_snapshot is not None:
            for k, v in best_snapshot.items():
                self._set_param(k, v)
        return self

    # ---------------- 存取 ----------------
    def save(self, path: str | Path) -> None:
        d = {"spec": np.array(json.dumps(self.spec, ensure_ascii=True)),
             "size": np.array(self.size), "in_ch": np.array(self.in_ch),
             "n_classes": np.array(self.n_classes),
             "W_out": self.W_out, "b_out": self.b_out}
        for i, lay in enumerate(self.layers):
            for k, v in lay.params().items():
                d[f"l{i}.{k}"] = v
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str | Path) -> "ConvPictureNet":
        d = np.load(path)
        net = cls(json.loads(str(d["spec"])), size=int(d["size"]), in_ch=int(d["in_ch"]),
                  n_classes=int(d["n_classes"]))
        net.W_out, net.b_out = d["W_out"], d["b_out"]
        for i, lay in enumerate(net.layers):
            for k in lay.params():
                setattr(lay, k, d[f"l{i}.{k}"])
        return net


__all__ = ["MultiPatchConv2d", "ConvPictureNet"]


def _grad_check() -> None:
    rng = np.random.default_rng(0)
    spec = [("conv", {"out": 8, "k": 3, "stride": 1, "gamma": 0.4, "pos": True}),
            ("maxpool", {"k": 2}),
            ("conv", {"out": 8, "k": 3, "stride": 2, "padding": 1, "gamma": 0.0, "pos": False}),
            ("avgpool", {"k": 2})]
    net = ConvPictureNet(spec, size=8, in_ch=4, n_classes=3, seed=5)
    net.W_out *= 0.05
    x = rng.random((2, 8, 8, 4)).astype(np.float32)
    y = np.array([0, 2], np.int64)
    pics, caches = net.forward_layers(x, cache=True)
    assert pics[-1].shape == (2, 1, 1, 8), pics[-1].shape
    probs = net._softmax(net._readout(pics[-1]))
    onehot = np.eye(3, dtype=np.float32)[y]
    dlogits = ((probs - onehot) / len(x)).astype(np.float32)
    grads, _ = net._backward(pics, caches, dlogits)

    def loss_now():
        ps, _ = net.forward_layers(x, cache=False)
        p = net._softmax(net._readout(ps[-1]))
        return float(-np.log(p[np.arange(len(x)), y] + 1e-9).mean())

    eps, worst = 1e-3, 0.0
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
    print(f"[gradcheck] multichannel conv net ({net.describe()}) max_abs_err={worst:.2e}")
    assert worst < 3e-2, f"gradient mismatch: {worst}"


if __name__ == "__main__":
    _grad_check()
    from .codec import HybridCodec
    rng = np.random.default_rng(0)
    codec = HybridCodec(size=16)
    texts = rng.choice(["你好", "怎么去火车站", "我失恋了", "来一份牛肉面"], size=64)
    lm = {"你好": 0, "怎么去火车站": 1, "我失恋了": 2, "来一份牛肉面": 3}
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    y = np.array([lm[t] for t in texts], np.int64)
    spec = [("conv", {"out": 12, "k": 3, "pos": True}),
            ("maxpool", {"k": 2}),
            ("conv", {"out": 16, "k": 3, "pos": True}),
            ("maxpool", {"k": 2}),
            ("conv", {"out": 16, "k": 3, "pos": True})]
    net = ConvPictureNet(spec, size=16, n_classes=4, seed=0)
    print(f"[selftest] {net.describe()} params={net.n_params}")
    net.fit(X, y, epochs=60, batch=16, lr=1e-2, verbose=False)
    acc = net.exact_match(X, y)
    assert acc > 0.9, f"conv net should overfit 64 samples, got {acc}"
    print(f"[selftest] train_acc={acc:.4f} loss={net.loss_history[0]:.3f}->{net.loss_history[-1]:.3f}")
