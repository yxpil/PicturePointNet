"""像素级网络组（Pixel Network）+ 颜色关系（Color Relation）。

把"一层一张图"再推进一档：

    每个像素 = 一个独立的小网络（4 个颜色输入 -> 4 个颜色输出）
    像素之间 = 用颜色相似度互相传递消息（图内颜色关系）
    图与图之间 = 4x4 通道关系矩阵（颜色即关系，直接可画）

三件事：

1. ColorRelation
   - pixel_affinity: 图内每个像素与上/下/左/右邻居的 RGB 余弦相似度
   - channel_matrix: 两张图之间的 4x4 通道互相关系数（跨图关系）
   - relation_rgb:   把 4x4 关系矩阵渲染成一张 4x4 彩色小块

2. PixelNet（可训练，手写反向传播 + Adam）
   - 每个像素一套独立权重 W_p (4x4) + b_p (4)，不共享卷积核
   - 前向：逐像素颜色混合 -> 激活 -> 按邻居颜色相似度传播（颜色关系）-> 全局求和读出
   - mode="shared" 时所有像素共享同一套 W/b（常规 1x1 卷积），作参数量对照
   - 数值梯度自检见 __main__

3. PixelColorRetriever（零参数）
   - 每领域一张原型纹理（训练样本均值）
   - 查询：纹理余弦 / 逐像素颜色匹配 + 跨图通道关系矩阵融合
   - 域内检索：返回同领域最相似训练问法的回答
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .codec import HybridCodec
from .texture import TextureLayer


# --------------------------------------------------------------------------
# 邻域搬运：nb(arr, dy, dx)[..., h, w, :] = arr[..., h-dy, w-dx, :]，越界为 0
# --------------------------------------------------------------------------
def _shift(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(arr)
    H, W = arr.shape[-3], arr.shape[-2]
    ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
    xs, xd = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
    out[..., ys, xs, :] = arr[..., yd, xd, :]
    return out


_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))          # 上 下 左 右
_OPP = {0: 1, 1: 0, 2: 3, 3: 2}


def _rgb_cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """逐位置的 RGB 余弦相似度（只取前 3 通道，非负）。"""
    ar, br = a[..., :3], b[..., :3]
    num = (ar * br).sum(-1)
    den = np.linalg.norm(ar, axis=-1) * np.linalg.norm(br, axis=-1) + eps
    return np.clip(num / den, 0.0, 1.0).astype(np.float32)


class ColorRelation:
    """颜色关系：像素与像素、图与图之间的连接都用颜色相似度表达。"""

    @staticmethod
    def channel_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """跨图关系矩阵 C[i,j] = corr(图A的通道i, 图B的通道j)，形状 4x4，范围 [-1,1]。"""
        A = np.asarray(a, np.float32).reshape(-1, 4)
        B = np.asarray(b, np.float32).reshape(-1, 4)
        A = A - A.mean(0, keepdims=True)
        B = B - B.mean(0, keepdims=True)
        A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-8)
        B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-8)
        return np.clip(A.T @ B, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def pixel_affinity(x: np.ndarray) -> np.ndarray:
        """图内关系：返回 (H,W,4) 的邻居相似度（上/下/左/右）。"""
        x = np.asarray(x, np.float32)
        return np.stack([_rgb_cos(x, _shift(x, dy, dx)) for dy, dx in _DIRS], axis=-1)

    @staticmethod
    def relation_rgb(M: np.ndarray) -> np.ndarray:
        """4x4 关系矩阵 -> 4x4x3 颜色块。

        16 个通道对 (i,j) 各占一个色相（R-R 红、R-G 橙...），
        |corr| 决定明度，负相关换成互补冷色相——颜色本身就是「哪两个通道、多强、正负」。
        """
        import colorsys
        M = np.asarray(M, np.float32)
        h, w = M.shape
        m = float(np.abs(M).max()) or 1.0
        rgb = np.zeros((h, w, 3), np.float32)
        for i in range(h):
            for j in range(w):
                v = float(M[i, j]) / m
                t = min(abs(v), 1.0)
                hue = ((i * w + j) / float(h * w)) % 1.0
                if v >= 0:
                    r, g, b = colorsys.hsv_to_rgb(hue, 0.82, 0.28 + 0.72 * t)
                else:
                    r, g, b = colorsys.hsv_to_rgb((hue + 0.5) % 1.0, 0.45, 0.22 + 0.55 * t)
                rgb[i, j] = (r, g, b)
        return np.clip(rgb, 0.0, 1.0)


# --------------------------------------------------------------------------
# 可训练：每个像素一个 4->4 小网络 + 邻域颜色关系传播
# --------------------------------------------------------------------------
class PixelNet:
    """像素级网络组分类器。

    前向：
        z[b,h,w,:] = x[b,h,w,:] @ W[h,w] + b[h,w]       # 每个像素独立小网络
        a = tanh(z)
        a_rel = a + gamma/4 * sum_d s_d * shift_d(a)     # s_d = RGB 余弦（视为常数关系）
        logits[b,:] = sum_{h,w} a_rel[b,h,w,:] @ W_out + b_out

    mode="per_pixel"：W 形状 (H,W,4,4)、b (H,W,4)，每像素独立；
    mode="shared"：W (4,4)、b (4) 全图共享（常规 1x1 卷积），作参数量对照。
    """

    def __init__(self, size: int = 16, n_classes: int = 7, mode: str = "per_pixel",
                 hidden: int = 4, gamma: float = 0.5, seed: int = 0):
        if mode not in ("per_pixel", "shared"):
            raise ValueError("mode must be 'per_pixel' or 'shared'")
        self.size, self.n_classes, self.mode = size, n_classes, mode
        self.hidden, self.gamma = hidden, float(gamma)
        rng = np.random.default_rng(seed)
        if mode == "per_pixel":
            self.W = (rng.standard_normal((size, size, 4, hidden)) * 0.6).astype(np.float32)
            self.b = np.zeros((size, size, hidden), np.float32)
        else:
            self.W = (rng.standard_normal((4, hidden)) * 0.8).astype(np.float32)
            self.b = np.zeros(hidden, np.float32)
        self.W_out = (rng.standard_normal((hidden, n_classes)) * 0.3).astype(np.float32)
        self.b_out = np.zeros(n_classes, np.float32)
        self._adam_state: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []
        self.val_history: list[float] = []

    # ---------------- 参数工具 ----------------
    def params(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b, "W_out": self.W_out, "b_out": self.b_out}

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.params().values()))

    # ---------------- 前向 / 反向 ----------------
    def _forward(self, x: np.ndarray, cache: bool = False):
        """x: (B,H,W,4) -> logits (B,C)"""
        if self.mode == "per_pixel":
            z = np.einsum("bhwi,hwik->bhwk", x, self.W) + self.b[None]
        else:
            z = np.einsum("bhwi,ik->bhwk", x, self.W) + self.b[None]
        a = np.tanh(z)
        # 邻域颜色关系传播（s 用当前 a 的 RGB，stop-gradient）
        if self.gamma > 0:
            # 关系权重 s 由输入纹理的颜色决定（像素间 RGB 余弦），对参数是常数；
            # 消息本体是邻居小网络的输出 a，这样"颜色决定连接、网络传递响应"。
            ns = [_shift(a, dy, dx) for dy, dx in _DIRS]
            xs = [_shift(x, dy, dx) for dy, dx in _DIRS]
            s = [_rgb_cos(x, xn) for xn in xs]
            msg = sum(si[..., None] * nb for si, nb in zip(s, ns))
            a_rel = a + (self.gamma / 4.0) * msg
        else:
            ns = s = None
            a_rel = a
        logits = np.einsum("bhwk,kc->bc", a_rel, self.W_out) + self.b_out[None]
        if cache:
            return logits, (x, z, a, a_rel, ns, s)
        return logits

    def _backward(self, cache, dlogits: np.ndarray):
        x, z, a, a_rel, ns, s = cache
        grads = {}
        grads["W_out"] = np.einsum("bhwk,bc->kc", a_rel, dlogits)
        grads["b_out"] = dlogits.sum(0)
        da_rel = np.einsum("bc,kc->bk", dlogits, self.W_out)[:, None, None, :] * np.ones_like(a_rel)
        # 反传邻居关系传播
        da = da_rel.copy()
        if self.gamma > 0:
            for d, (dy, dx) in enumerate(_DIRS):
                # a_rel[p] 用了 a[nb_d(p)]；把梯度还给那个邻居
                contrib = s[d][..., None] * da_rel
                da += (self.gamma / 4.0) * _shift(contrib, -dy, -dx)
        dz = da * (1.0 - a * a)
        if self.mode == "per_pixel":
            grads["W"] = np.einsum("bhwi,bhwk->hwik", x, dz)
            grads["b"] = dz.sum(0)
        else:
            grads["W"] = np.einsum("bhwi,bhwk->ik", x, dz)
            grads["b"] = dz.sum((0, 1, 2))
        return grads

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(-1, keepdims=True) + 1e-12)

    def proba(self, X: np.ndarray, batch: int = 256) -> np.ndarray:
        out = []
        for s in range(0, len(X), batch):
            out.append(self._softmax(self._forward(X[s:s + batch])))
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.n_classes), np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.proba(X).argmax(-1)

    def exact_match(self, X: np.ndarray, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float((self.predict(X) == y).mean())

    def _adam(self, grads: dict[str, np.ndarray], lr: float, beta1=0.9, beta2=0.999, eps=1e-8):
        for k, g in grads.items():
            m, v, t = self._adam_state.get(k, (np.zeros_like(g), np.zeros_like(g), 0))
            t += 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g * g)
            mhat = m / (1 - beta1 ** t)
            vhat = v / (1 - beta2 ** t)
            setattr(self, k, getattr(self, k) - lr * mhat / (np.sqrt(vhat) + eps))
            self._adam_state[k] = (m, v, t)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 20, batch: int = 64,
            lr: float = 8e-3, Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
            verbose: bool = True) -> "PixelNet":
        rng = np.random.default_rng(1234)
        n = len(X)
        y = np.asarray(y, np.int64)
        for ep in range(epochs):
            order = rng.permutation(n)
            tot_loss, correct, seen = 0.0, 0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], y[idx]
                logits, cache = self._forward(xb, cache=True)
                probs = self._softmax(logits)
                bsz = len(idx)
                onehot = np.zeros_like(probs)
                onehot[np.arange(bsz), yb] = 1.0
                tot_loss += float(-np.log(probs[np.arange(bsz), yb] + 1e-9).sum())
                correct += int((probs.argmax(-1) == yb).sum())
                seen += bsz
                dlogits = (probs - onehot) / max(bsz, 1)
                grads = self._backward(cache, dlogits.astype(np.float32))
                self._adam(grads, lr)
            self.loss_history.append(tot_loss / max(seen, 1))
            self.acc_history.append(correct / max(seen, 1))
            if Xval is not None:
                self.val_history.append(self.exact_match(Xval, yval))
            if verbose and (ep == 0 or (ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
                msg = (f"  [pixelnet:{self.mode}] epoch {ep+1:3d}/{epochs} "
                       f"loss={self.loss_history[-1]:.4f} train_acc={self.acc_history[-1]:.4f}")
                if self.val_history:
                    msg += f" val_acc={self.val_history[-1]:.4f}"
                print(msg)
        return self

    # ---------------- 存取 ----------------
    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, mode=np.array(self.mode), size=np.array(self.size),
                            hidden=np.array(self.hidden), gamma=np.array(self.gamma),
                            n_classes=np.array(self.n_classes), W=self.W, b=self.b,
                            W_out=self.W_out, b_out=self.b_out)

    @classmethod
    def load(cls, path: str | Path) -> "PixelNet":
        d = np.load(path)
        net = cls(size=int(d["size"]), n_classes=int(d["n_classes"]), mode=str(d["mode"]),
                  hidden=int(d["hidden"]), gamma=float(d["gamma"]))
        net.W, net.b = d["W"], d["b"]
        net.W_out, net.b_out = d["W_out"], d["b_out"]
        return net

    # ---------------- 解释视图 ----------------
    def weight_sign_map(self) -> np.ndarray:
        """每个像素一个小网络 -> 一张 (H,W,3) 颜色图：红=正权重占优，蓝=负权重占优，亮=强。"""
        if self.mode == "shared":
            w = np.broadcast_to(self.W, (self.size, self.size, *self.W.shape))
        else:
            w = self.W
        strength = np.abs(w).mean(axis=(-1, -2))                 # (H,W)
        signed = w.mean(axis=(-1, -2))                           # (H,W)
        t = strength / (strength.max() + 1e-8)
        img = np.zeros((*strength.shape, 3), np.float32)
        pos = signed >= 0
        img[..., 0] = np.where(pos, 0.25 + 0.75 * t, 0.12 + 0.2 * t)
        img[..., 2] = np.where(pos, 0.12 + 0.2 * t, 0.25 + 0.75 * t)
        img[..., 1] = 0.15 + 0.25 * t
        return np.clip(img, 0, 1)

    def output_texture(self, x: np.ndarray) -> np.ndarray:
        """单样本前向后的响应图 (H,W,4)（经 sigmoid 压到 0..1 便于显示）。"""
        logits, cache = self._forward(x[None], cache=True)
        a_rel = cache[3][0]
        return np.clip((np.tanh(a_rel) + 1) / 2, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------
# 零参数：原型纹理 + 域内检索（颜色关系参与打分）
# --------------------------------------------------------------------------
class PixelColorRetriever:
    """多领域对话路由 + 域内检索，零训练参数。

    领域原型 = 该领域训练问题的平均纹理（L2 归一化）。
    打分（mode）：
      - "cosine": 整图纹理余弦（与 DailyChat 同口径的零参数基线）
      - "fusion": 纹理余弦 + lam * 颜色关系指纹余弦
        （关系指纹 = 该图 4x4 通道自相关矩阵展平，是一张图自己的"颜色关系图"）
    """

    def __init__(self, size: int = 16, lam: float = 0.1):
        self.size = size
        self.lam = float(lam)
        self.codec = HybridCodec(size=size)
        self._proto: dict[str, np.ndarray] = {}
        self._rel_proto: dict[str, np.ndarray] = {}
        self._train_tex: dict[str, np.ndarray] = {}
        self._train_qa: dict[str, list[tuple[str, str]]] = {}
        self.domains: list[str] = []

    @staticmethod
    def _rel_fp(tex: np.ndarray) -> np.ndarray:
        return ColorRelation.channel_matrix(tex, tex).reshape(-1)

    def _encode(self, text: str) -> np.ndarray:
        return self.codec.encode(text).astype(np.float32)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._encode(t) for t in texts]).astype(np.float32)

    def fit(self, data: dict) -> "PixelColorRetriever":
        self._proto, self._rel_proto, self._train_tex, self._train_qa = {}, {}, {}, {}
        self.domains = list(data["domains"])
        for dom in self.domains:
            rows = [r for r in data["train"] if r["domain"] == dom]
            texs = self._encode_batch([r["q"] for r in rows])
            proto = texs.mean(0)
            self._proto[dom] = proto / (np.linalg.norm(proto) + 1e-8)
            # 领域"关系指纹" = 各样本 4x4 通道自相关矩阵的均值（通道间关系是颜色性的）
            fp = np.stack([self._rel_fp(t) for t in texs]).mean(0)
            self._rel_proto[dom] = fp / (np.linalg.norm(fp) + 1e-8)
            self._train_tex[dom] = texs
            self._train_qa[dom] = [(r["q"], r["a"]) for r in rows]
        return self

    def score_domains(self, query: str, mode: str = "cosine") -> list[tuple[str, float]]:
        q = self._encode(query)
        qn = q / (np.linalg.norm(q) + 1e-8)
        rq = self._rel_fp(q)
        rq = rq / (np.linalg.norm(rq) + 1e-8)
        out = []
        for dom in self.domains:
            p = self._proto[dom]
            cos = float(qn.reshape(-1) @ p.reshape(-1))
            if mode == "cosine":
                out.append((dom, cos))
            elif mode == "fusion":
                rel = float(rq @ self._rel_proto[dom])
                out.append((dom, cos + self.lam * rel))
            else:
                raise ValueError(f"unknown mode {mode}")
        return sorted(out, key=lambda x: -x[1])

    def predict_domain(self, query: str, mode: str = "cosine") -> tuple[str, float]:
        ranked = self.score_domains(query, mode=mode)
        return ranked[0] if ranked else ("fallback", 0.0)

    def reply(self, query: str, mode: str = "cosine", domain: str | None = None) -> dict:
        """返回域内最相似训练问法的回答；domain 可被外部路由器（如 PixelNet）指定。"""
        if domain is None:
            dom, score = self.predict_domain(query, mode=mode)
        else:
            dom = domain
            score = next((s for d, s in self.score_domains(query, mode=mode) if d == dom), 0.0)
        if dom not in self._train_tex:
            return {"domain": "fallback", "answer": "我还没学会这个领域。", "score": 0.0,
                    "match_q": "", "relation": None}
        q = self._encode(query)
        qn = q.reshape(-1) / (np.linalg.norm(q) + 1e-8)
        T = self._train_tex[dom].reshape(len(self._train_tex[dom]), -1)
        Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-8)
        best = int(np.argmax(Tn @ qn))
        match_q, match_a = self._train_qa[dom][best]
        rel = ColorRelation.channel_matrix(q, self._proto[dom])
        return {"domain": dom, "answer": match_a, "score": round(score, 4),
                "match_q": match_q, "relation": rel}

    def stats(self) -> dict:
        return {"engine": "pixel_color_retriever", "trainable_params": 0,
                "n_domains": len(self.domains), "size": self.size,
                "n_train": sum(len(v) for v in self._train_qa.values())}


# --------------------------------------------------------------------------
# 自检：数值梯度 + 小样本过拟合
# --------------------------------------------------------------------------
def _grad_check() -> None:
    rng = np.random.default_rng(0)
    for mode in ("per_pixel", "shared"):
        net = PixelNet(size=5, n_classes=3, mode=mode, gamma=0.7, seed=1)
        x = rng.random((2, 5, 5, 4)).astype(np.float32)
        y = np.array([0, 2], np.int64)
        logits, cache = net._forward(x, cache=True)
        probs = net._softmax(logits)
        onehot = np.eye(3, dtype=np.float32)[y]
        dlogits = ((probs - onehot) / len(x)).astype(np.float32)
        grads = net._backward(cache, dlogits)

        def loss_now():
            lg = net._forward(x, cache=False)
            p = net._softmax(lg)
            return float(-np.log(p[np.arange(len(x)), y] + 1e-9).mean())

        eps = 1e-3
        worst = 0.0
        for name in ("W", "b", "W_out", "b_out"):
            P = getattr(net, name)
            flat = P.reshape(-1)
            gflat = grads[name].reshape(-1)
            for idx in rng.choice(flat.size, size=min(6, flat.size), replace=False):
                old = flat[idx].copy()
                flat[idx] = old + eps
                lp = loss_now()
                flat[idx] = old - eps
                lm = loss_now()
                flat[idx] = old
                num = (lp - lm) / (2 * eps)
                worst = max(worst, abs(num - float(gflat[idx])))
        print(f"[gradcheck] mode={mode:9s} max_abs_err={worst:.2e}")
        assert worst < 2e-2, f"gradient mismatch in {mode}: {worst}"


if __name__ == "__main__":
    _grad_check()
    # 小样本过拟合自检：3 类 × 24 条，10 个 epoch 应接近 1.0
    rng = np.random.default_rng(0)
    codec = HybridCodec(size=12)
    texts = rng.choice(["你好", "怎么去火车站", "我失恋了", "来一份牛肉面", "有折扣吗", "你是谁"], size=72)
    label_map = {"你好": 0, "怎么去火车站": 1, "我失恋了": 2, "来一份牛肉面": 3, "有折扣吗": 4, "你是谁": 5}
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    y = np.array([label_map[t] for t in texts])
    net = PixelNet(size=12, n_classes=6, mode="per_pixel", gamma=0.5, seed=0)
    net.fit(X, y, epochs=25, batch=16, lr=1e-2, verbose=False)
    print(f"[selftest] params={net.n_params} train_acc={net.exact_match(X, y):.4f} "
          f"loss={net.loss_history[0]:.3f}->{net.loss_history[-1]:.3f}")
