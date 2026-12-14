"""多层图片网络（LayeredPixelNet）+ 层间点与点关系解剖（LayerAnatomy）。

v0.6.0 的 PixelNet 是「一张图里每个像素一个小网络」；这里把它叠成真正的多层：

    第 l 层本身就是一张 RGBA 图 (H,W,4)：RGB = 特征，A = 门控
    图内：每个像素 p 拥有自己的 4→4 小网络 W_l[p]；
          邻居按颜色相似度 s_d(p)=cos_rgb(x_l[p], x_l[nb]) 传递响应
    层间：同位置竖直连接 = 该像素自己的小网络；
          任意一点 p（第 l 层）到任意一点 q（第 l+1 层）的关系
          R_l[p,q] = cos_rgb(x_l[p], x_{l+1}[q])   （N×N 关系矩阵，N=H*W）

前向（每层）：
    u = x_l @ W_l[p] + b_l[p]          # 逐像素小网络，不共享权重
    a = tanh(u)
    g = a + gamma/4 * Σ_d s_d * shift_d(a)
    x_{l+1} = sigmoid(g)               # 下一张 RGBA 图（4 通道）
    logits = sum_{h,w}(x_L[h,w]) @ W_out + b_out

s_d 由输入纹理颜色决定（对参数是常数，stop-gradient），所以反向传播只沿 a/W 走，
和 v0.6.0 的 PixelNet 一样是手写 backward + Adam，数值梯度自检见 __main__。

LayerAnatomy 提供「解剖」视图：
  - layers(x):       每层的 RGBA 图
  - point_relation(): 相邻两层之间的 N×N 点对点颜色关系矩阵（对角线=同位置上下层）
  - neighbor_affinity(): 每层图内的邻域颜色亲和
  - influence():     逐层反传梯度（每个像素对最终类别的影响图）
  - dissect():       上述统计 + 通道绑定 4×4 + 探针像素的上下层连接，可 JSON 化
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .pixel_net import _DIRS, _rgb_cos, _shift


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


class LayeredPixelNet:
    """多层图片网络：每层一张 (H,W,4) 纹理，逐像素 4→4 小网络 + 邻域颜色关系。

    depth 层隐藏纹理，参数量 = depth * H*W * (4*4 + 4) + 4*C + C。
    gamma=0 关掉图内颜色关系传播（消融用）。
    """

    def __init__(self, depth: int = 2, size: int = 16, n_classes: int = 7,
                 hidden: int = 4, gamma: float = 0.5, seed: int = 0):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth, self.size, self.n_classes = int(depth), int(size), int(n_classes)
        self.hidden = int(hidden)          # 每层输出通道数，固定 4 才能始终是 RGBA 图
        if self.hidden != 4:
            raise ValueError("hidden must be 4 so every layer stays an RGBA picture")
        self.gamma = float(gamma)
        rng = np.random.default_rng(seed)
        self.W = [(rng.standard_normal((size, size, 4, 4)) * 0.6).astype(np.float32)
                  for _ in range(self.depth)]
        self.b = [np.zeros((size, size, 4), np.float32) for _ in range(self.depth)]
        self.W_out = (rng.standard_normal((4, self.n_classes)) * 0.3).astype(np.float32)
        self.b_out = np.zeros(self.n_classes, np.float32)
        self._adam_state: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []
        self.val_history: list[float] = []

    # ---------------- 参数工具 ----------------
    def params(self) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {"W_out": self.W_out, "b_out": self.b_out}
        for l in range(self.depth):
            d[f"W{l}"] = self.W[l]
            d[f"b{l}"] = self.b[l]
        return d

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.params().values()))

    def _set_param(self, name: str, value: np.ndarray) -> None:
        if name == "W_out":
            self.W_out = value
        elif name == "b_out":
            self.b_out = value
        elif name[0] == "W":
            self.W[int(name[1:])] = value
        elif name[0] == "b":
            self.b[int(name[1:])] = value
        else:
            raise KeyError(name)

    # ---------------- 单层前向 / 反向 ----------------
    def _layer_forward(self, x: np.ndarray, l: int, cache: bool = False):
        """x: (B,H,W,4) -> y: (B,H,W,4)（下一张 RGBA 图）"""
        z = np.einsum("bhwi,hwik->bhwk", x, self.W[l]) + self.b[l][None]
        a = np.tanh(z)
        if self.gamma > 0:
            s = [_rgb_cos(x, _shift(x, dy, dx)) for dy, dx in _DIRS]   # 常数关系权重
            msg = sum(si[..., None] * _shift(a, dy, dx)
                      for si, (dy, dx) in zip(s, _DIRS))
            g = a + (self.gamma / 4.0) * msg
        else:
            s, g = None, a
        t = np.tanh(g)
        y = 0.5 * (t + 1.0)          # 层输出仍是 0..1 的 RGBA 图；比 sigmoid 少一半压缩
        if cache:
            return y, (x, z, a, g, y, s, t)
        return y

    def _layer_backward(self, l: int, c: tuple, dy: np.ndarray):
        x, z, a, g, y, s, t = c
        dg = dy * 0.5 * (1.0 - t * t)
        da = dg.copy()
        if self.gamma > 0:
            for d, (sdy, sdx) in enumerate(_DIRS):
                # g[p] 用了 a[nb_d(p)]：把梯度还给那个邻居（关系权重视为常数）
                da += (self.gamma / 4.0) * _shift(s[d][..., None] * dg, -sdy, -sdx)
        dz = da * (1.0 - a * a)
        dW = np.einsum("bhwi,bhwk->hwik", x, dz)
        db = dz.sum(0)
        dx = np.einsum("bhwk,hwik->bhwi", dz, self.W[l])
        return dx, dW, db

    # ---------------- 整体前向 / 反向 ----------------
    def forward_layers(self, x: np.ndarray, cache: bool = False):
        """返回 (layers, caches)：layers[l] 是第 l 张图，layers[0]=输入纹理。"""
        x = np.asarray(x, np.float32)
        layers = [x]
        caches: list[tuple] = []
        cur = x
        for l in range(self.depth):
            if cache:
                cur, c = self._layer_forward(cur, l, cache=True)
                caches.append(c)
            else:
                cur = self._layer_forward(cur, l, cache=False)
            layers.append(cur)
        return layers, caches

    def _readout(self, last: np.ndarray) -> np.ndarray:
        feat = last.sum(axis=(1, 2))                      # (B,4) 全图求和池化（逐像素响应相加）
        return feat @ self.W_out + self.b_out[None]

    def _backward(self, layers: list[np.ndarray], caches: list[tuple], dlogits: np.ndarray):
        last = layers[-1]
        feat = last.sum(axis=(1, 2))
        grads: dict[str, np.ndarray] = {
            "W_out": np.einsum("bi,bc->ic", feat, dlogits),
            "b_out": dlogits.sum(0),
        }
        dfeat = dlogits @ self.W_out.T                     # (B,4)
        dx = np.broadcast_to(dfeat[:, None, None, :], last.shape).astype(np.float32).copy()
        dxs = [None] * (self.depth + 1)
        dxs[self.depth] = dx
        for l in range(self.depth - 1, -1, -1):
            dx, dW, db = self._layer_backward(l, caches[l], dx)
            grads[f"W{l}"], grads[f"b{l}"] = dW, db
            dxs[l] = dx
        return grads, dxs

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(-1, keepdims=True) + 1e-12)

    # ---------------- 推理 ----------------
    def proba(self, X: np.ndarray, batch: int = 128) -> np.ndarray:
        out = []
        for s in range(0, len(X), batch):
            layers, _ = self.forward_layers(X[s:s + batch], cache=False)
            out.append(self._softmax(self._readout(layers[-1])))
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
        for k, g in grads.items():
            m, v, t = self._adam_state.get(k, (np.zeros_like(g), np.zeros_like(g), 0))
            t += 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g * g)
            mhat = m / (1 - beta1 ** t)
            vhat = v / (1 - beta2 ** t)
            cur = self.params()[k]
            self._set_param(k, (cur - lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32))
            self._adam_state[k] = (m, v, t)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 20, batch: int = 64,
            lr: float = 8e-3, Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
            verbose: bool = True) -> "LayeredPixelNet":
        rng = np.random.default_rng(1234)
        n = len(X)
        y = np.asarray(y, np.int64)
        for ep in range(epochs):
            order = rng.permutation(n)
            tot_loss, correct, seen = 0.0, 0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], y[idx]
                layers, caches = self.forward_layers(xb, cache=True)
                probs = self._softmax(self._readout(layers[-1]))
                bsz = len(idx)
                onehot = np.zeros_like(probs)
                onehot[np.arange(bsz), yb] = 1.0
                tot_loss += float(-np.log(probs[np.arange(bsz), yb] + 1e-9).sum())
                correct += int((probs.argmax(-1) == yb).sum())
                seen += bsz
                dlogits = ((probs - onehot) / max(bsz, 1)).astype(np.float32)
                grads, _ = self._backward(layers, caches, dlogits)
                self._adam(grads, lr)
            self.loss_history.append(tot_loss / max(seen, 1))
            self.acc_history.append(correct / max(seen, 1))
            if Xval is not None:
                self.val_history.append(self.exact_match(Xval, yval))
            if verbose and (ep == 0 or (ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
                msg = (f"  [layered d={self.depth}] epoch {ep+1:3d}/{epochs} "
                       f"loss={self.loss_history[-1]:.4f} train_acc={self.acc_history[-1]:.4f}")
                if self.val_history:
                    msg += f" val_acc={self.val_history[-1]:.4f}"
                print(msg)
        return self

    # ---------------- 存取 ----------------
    def save(self, path: str | Path) -> None:
        d = {"depth": np.array(self.depth), "size": np.array(self.size),
             "hidden": np.array(self.hidden), "gamma": np.array(self.gamma),
             "n_classes": np.array(self.n_classes),
             "W_out": self.W_out, "b_out": self.b_out}
        for l in range(self.depth):
            d[f"W{l}"], d[f"b{l}"] = self.W[l], self.b[l]
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str | Path) -> "LayeredPixelNet":
        d = np.load(path)
        net = cls(depth=int(d["depth"]), size=int(d["size"]), n_classes=int(d["n_classes"]),
                  hidden=int(d["hidden"]), gamma=float(d["gamma"]))
        net.W_out, net.b_out = d["W_out"], d["b_out"]
        for l in range(net.depth):
            net.W[l], net.b[l] = d[f"W{l}"], d[f"b{l}"]
        return net

    def layer_params(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))


# --------------------------------------------------------------------------
# 解剖：层间点对点关系、图内邻域亲和、逐层影响图、探针像素
# --------------------------------------------------------------------------
class LayerAnatomy:
    """把多层图片网络「拆开看」：每一层长什么样、上下层哪些点连着、谁影响了谁。"""

    def __init__(self, net: LayeredPixelNet):
        self.net = net

    # ---- 基础视图 ----
    def layers(self, x: np.ndarray) -> list[np.ndarray]:
        """单样本 x:(H,W,4) -> [第0层输入, 第1层, ..., 第L层]，每层 (H,W,4)。"""
        layers, _ = self.net.forward_layers(np.asarray(x, np.float32)[None], cache=False)
        return [t[0] for t in layers]

    @staticmethod
    def point_relation(a_tex: np.ndarray, b_tex: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """相邻两层任意点对的关系矩阵 R[p,q] = cos_rgb(a[p], b[q])，形状 (N,N)，N=H*W。"""
        A = np.asarray(a_tex, np.float32)[..., :3].reshape(-1, 3)
        B = np.asarray(b_tex, np.float32)[..., :3].reshape(-1, 3)
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + eps)
        return np.clip(A @ B.T, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def neighbor_affinity(tex: np.ndarray) -> np.ndarray:
        """图内邻域颜色亲和 (H,W)：四个方向 RGB 余弦的均值。"""
        x = np.asarray(tex, np.float32)
        return np.mean([_rgb_cos(x, _shift(x, dy, dx)) for dy, dx in _DIRS], axis=0)

    @staticmethod
    def channel_binding(a_tex: np.ndarray, b_tex: np.ndarray) -> np.ndarray:
        """上下层通道绑定 4×4：C[i,j] = corr(第l层通道 i, 第l+1层通道 j)。"""
        A = np.asarray(a_tex, np.float32).reshape(-1, 4)
        B = np.asarray(b_tex, np.float32).reshape(-1, 4)
        A = (A - A.mean(0)) / (A.std(0) + 1e-8)
        B = (B - B.mean(0)) / (B.std(0) + 1e-8)
        return np.clip((A.T @ B) / len(A), -1.0, 1.0).astype(np.float32)

    def influence(self, x: np.ndarray, cls: int | None = None):
        """逐层反传：返回 (dxs, probs, cls)。

        dxs[l] 形状 (H,W,4)：最终类别分数对第 l 层纹理每个像素的梯度。
        对第 0 层就是「输入图每个像素对答案的影响」；往后看影响怎么在层间扩散。
        """
        x = np.asarray(x, np.float32)
        layers, caches = self.net.forward_layers(x[None], cache=True)
        logits = self.net._readout(layers[-1])
        probs = self.net._softmax(logits)[0]
        c = int(probs.argmax() if cls is None else cls)
        dlogits = np.zeros_like(logits)
        dlogits[0, c] = 1.0
        _, dxs = self.net._backward(layers, caches, dlogits.astype(np.float32))
        return [d[0] for d in dxs], probs, c

    # ---- 汇总解剖报告（JSON 友好） ----
    def dissect(self, x: np.ndarray, probe: tuple[int, int] | None = None,
                topk: int = 3) -> dict:
        x = np.asarray(x, np.float32)
        L = self.net.depth
        layers = self.layers(x)
        dxs, probs, cls = self.influence(x)
        N = self.net.size * self.net.size

        layer_stats = []
        for l, t in enumerate(layers):
            rgb = t[..., :3]
            layer_stats.append({
                "layer": l,
                "rgb_mean": round(float(rgb.mean()), 4),
                "rgb_std": round(float(rgb.std()), 4),
                "gate_mean": round(float(t[..., 3].mean()), 4),
                "gate_active_frac": round(float((t[..., 3] > 0.5).mean()), 4),
                "neighbor_affinity": round(float(self.neighbor_affinity(t).mean()), 4),
                "influence_l1": round(float(np.abs(dxs[l]).mean()), 5),
            })

        transitions = []
        R0 = None
        for l in range(L):
            R = self.point_relation(layers[l], layers[l + 1])
            if l == 0:
                R0 = R
            diag = float(np.diag(R).mean())
            off = float((R.sum() - np.trace(R)) / (N * (N - 1)))
            transitions.append({
                "from_layer": l, "to_layer": l + 1,
                "same_point_mean_cos": round(diag, 4),
                "any_point_mean_cos": round(off, 4),
                "same_over_any": round(diag / (off + 1e-8), 2),
                "channel_binding": [[round(float(v), 3) for v in row]
                                    for row in self.channel_binding(layers[l], layers[l + 1])],
            })

        # 影响图的扩散程度：归一化空间熵（越大越分散）
        infl = []
        for l in range(L + 1):
            m = np.abs(dxs[l]).mean(-1)
            p = m / (m.sum() + 1e-12)
            ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(N))
            infl.append({"layer": l, "spread_entropy": round(ent, 4),
                         "top_pixel": [int(v) for v in np.unravel_index(int(m.argmax()), m.shape)]})

        # 探针像素：默认取第 0 层影响最大的点
        probe_out = None
        if R0 is not None:
            if probe is None:
                m0 = np.abs(dxs[0]).mean(-1)
                probe = tuple(int(v) for v in np.unravel_index(int(m0.argmax()), m0.shape))
            ph, pw = probe
            pidx = ph * self.net.size + pw
            row = R0[pidx]
            order = np.argsort(-row)
            nbrs = []
            for j in order:
                qh, qw = divmod(int(j), self.net.size)
                if (qh, qw) == (ph, pw):
                    continue
                nbrs.append({"pixel": [qh, qw], "cos": round(float(row[j]), 4)})
                if len(nbrs) >= topk:
                    break
            probe_out = {
                "pixel": [ph, pw],
                "input_color": [round(float(v), 3) for v in x[ph, pw, :3]],
                "weight_glyphs": [
                    [[round(float(v), 3) for v in r] for r in self.net.W[l][ph, pw]]
                    for l in range(L)
                ],
                "top_related_in_layer1": nbrs,
            }

        return {
            "depth": L, "n_pixels": N, "n_params": self.net.n_params,
            "pred_cls": int(cls), "probs": [round(float(v), 4) for v in probs],
            "layers": layer_stats, "transitions": transitions,
            "influence_spread": infl, "probe": probe_out,
        }


def _grad_check() -> None:
    rng = np.random.default_rng(0)
    for gamma in (0.0, 0.6):
        net = LayeredPixelNet(depth=2, size=4, n_classes=3, hidden=4, gamma=gamma, seed=1)
        x = rng.random((2, 4, 4, 4)).astype(np.float32)
        y = np.array([0, 2], np.int64)
        layers, caches = net.forward_layers(x, cache=True)
        probs = net._softmax(net._readout(layers[-1]))
        onehot = np.eye(3, dtype=np.float32)[y]
        dlogits = ((probs - onehot) / len(x)).astype(np.float32)
        grads, _ = net._backward(layers, caches, dlogits)

        def loss_now():
            ls, _ = net.forward_layers(x, cache=False)
            p = net._softmax(net._readout(ls[-1]))
            return float(-np.log(p[np.arange(len(x)), y] + 1e-9).mean())

        eps = 1e-3
        worst = 0.0
        for name, P in net.params().items():
            flat = P.reshape(-1)
            gflat = grads[name].reshape(-1)
            for idx in rng.choice(flat.size, size=min(5, flat.size), replace=False):
                old = flat[idx].copy()
                flat[idx] = old + eps
                lp = loss_now()
                flat[idx] = old - eps
                lm = loss_now()
                flat[idx] = old
                worst = max(worst, abs((lp - lm) / (2 * eps) - float(gflat[idx])))
        print(f"[gradcheck] depth=2 gamma={gamma:.1f} max_abs_err={worst:.2e}")
        assert worst < 2e-2, f"gradient mismatch gamma={gamma}: {worst}"


if __name__ == "__main__":
    import json
    _grad_check()
    # 自检：2 层小网络在 4 类小样本（64 条）上应能过拟合
    from .codec import HybridCodec
    rng = np.random.default_rng(0)
    codec = HybridCodec(size=10)
    texts = rng.choice(["你好", "怎么去火车站", "我失恋了", "来一份牛肉面"], size=64)
    lm = {"你好": 0, "怎么去火车站": 1, "我失恋了": 2, "来一份牛肉面": 3}
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    y = np.array([lm[t] for t in texts])
    net = LayeredPixelNet(depth=2, size=10, n_classes=4, seed=0)
    net.fit(X, y, epochs=60, batch=16, lr=1e-2, verbose=False)
    assert net.exact_match(X, y) > 0.9, "2-layer net should overfit 64 tiny samples"
    print(f"[selftest] depth=2 params={net.n_params} train_acc={net.exact_match(X, y):.4f} "
          f"loss={net.loss_history[0]:.3f}->{net.loss_history[-1]:.3f}")
    an = LayerAnatomy(net)
    rep = an.dissect(X[0])
    print("[selftest] anatomy:", json.dumps({k: rep[k] for k in
                                             ("depth", "transitions", "influence_spread")},
                                            ensure_ascii=False)[:300])
