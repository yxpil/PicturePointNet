"""数学运算的纹理化学习：位对齐图片 + 图像算子读特征 + 少量可学习读出。

为什么不能复用 codec.HybridCodec？
    哈希投影完全不保序——"12" 和 "13" 会落在毫无关系的像素上。
    用它做算术，模型只能查表，见过的算式才会算，泛化率恒为 0。

这里的做法（仍然坚持"每层是一张图"）：
    1. MathCodec 把 (a, op, b) 画成一张 32x32 的 RGBA 纹理，按数位对齐：
         列带 0-11   -> a 的个/十/百位，行号 = 该位的值 0..9
         列带 12-15  -> 运算符 one-hot
         列带 16-27  -> b 的个/十/百位
       通道语义：R = a 的数位激活，G = b 的数位激活，B = 运算符，A = 有效掩码。
       于是"进位"在图上就是相邻列带、同行带内的邻接关系——图像算子能直接看到。

    2. 用图像算子（区域最大池化）从这张图里"读"出数位，得到 64 维特征。
       这一步没有任何学习参数，纯粹是老图像接口。

    3. MathNet 是唯一可学习的部分：64 -> 96 -> 96 -> 6位 x 19类 的读出网络，
       纯 numpy 手写前向/反向 + Adam。权重矩阵同样可以编码回 RGBA 纹理。

这样既保留了"统计 + 图像算子"的主干，也让算术有机会真正被"学"会，
而不是被背下来。
"""
from __future__ import annotations

import numpy as np

OPS = "+-*/"
N_VALUES = 10          # 单个数位的 10 种取值
MAX_DIGITS = 3         # 操作数最多 3 位（0..999）
OUT_DIGITS = 6         # 结果最多 6 位（999*999=998001）
N_CLASSES = 19         # 每位 0..18，多余位给进位留余量


class MathCodec:
    """把算式画成位对齐的 RGBA 纹理，并用图像算子从图中读出特征。"""

    def __init__(self, size: int = 32):
        self.size = size
        self.in_dim = N_VALUES * MAX_DIGITS * 2 + len(OPS)  # 64

    # ---------- 列带布局 ----------
    @staticmethod
    def _a_cols(digit: int) -> tuple[int, int]:
        return 4 * digit, 4 * digit + 4

    @staticmethod
    def _b_cols(digit: int) -> tuple[int, int]:
        return 16 + 4 * digit, 20 + 4 * digit

    @staticmethod
    def _op_cols() -> tuple[int, int]:
        return 12, 16

    def encode(self, a: int, op: str, b: int) -> np.ndarray:
        """算式 -> (size,size,4) 纹理。同一个算式永远得到同一张图。"""
        if op not in OPS:
            raise ValueError(f"unsupported op: {op}")
        tex = np.zeros((self.size, self.size, 4), np.float32)

        for d in range(MAX_DIGITS):
            v = (a // (10 ** d)) % N_VALUES
            c0, c1 = self._a_cols(d)
            tex[v, c0:c1, 0] = 1.0          # R: a 的数位
            tex[v, c0:c1, 3] = 1.0          # A: 有效掩码

            w = (b // (10 ** d)) % N_VALUES
            c0, c1 = self._b_cols(d)
            tex[w, c0:c1, 1] = 1.0          # G: b 的数位
            tex[w, c0:c1, 3] = 1.0

        oi = OPS.index(op)
        c0, c1 = self._op_cols()
        tex[oi, c0:c1, 2] = 1.0             # B: 运算符
        tex[oi, c0:c1, 3] = 1.0
        return tex

    def encode_text(self, expr: str) -> np.ndarray:
        """'12+34' -> 纹理。"""
        a, op, b = parse_expr(expr)
        return self.encode(a, op, b)

    def extract(self, tex: np.ndarray, mode: str = "digit") -> np.ndarray:
        """图像算子读特征：区域最大池化，把图上的亮块还原成数位响应。

        这一步无学习参数——就是对每个列带做 `block.max(axis=1)`，
        本质是模板匹配：哪一行亮，就说明该位取什么值。

        mode="pairwise" 时额外附加**数位对关系特征**：把 a 的第 i 位与
        b 的第 j 位的和统计成直方图（9 个位对 × 19 个和值）。
        这是"关系优先"的直接体现——乘法难学不是因为参数不够，
        而是因为纯数位 one-hot 里没有"两个位如何相互作用"的信息。
        """
        feats = []
        for d in range(MAX_DIGITS):
            c0, c1 = self._a_cols(d)
            feats.append(tex[0:N_VALUES, c0:c1, 0].max(axis=1))
        for d in range(MAX_DIGITS):
            c0, c1 = self._b_cols(d)
            feats.append(tex[0:N_VALUES, c0:c1, 1].max(axis=1))
        c0, c1 = self._op_cols()
        feats.append(tex[0:len(OPS), c0:c1, 2].max(axis=1))
        base = np.concatenate(feats).astype(np.float32)
        if mode == "digit":
            return base

        da = base[0:MAX_DIGITS * N_VALUES].reshape(MAX_DIGITS, N_VALUES)
        db = base[MAX_DIGITS * N_VALUES:2 * MAX_DIGITS * N_VALUES].reshape(MAX_DIGITS, N_VALUES)
        hist = np.zeros(MAX_DIGITS * MAX_DIGITS * N_CLASSES, np.float32)
        for i in range(MAX_DIGITS):
            for j in range(MAX_DIGITS):
                for vi in range(N_VALUES):
                    if da[i, vi] <= 0.0:
                        continue
                    for vj in range(N_VALUES):
                        if db[j, vj] <= 0.0:
                            continue
                        hist[(i * MAX_DIGITS + j) * N_CLASSES + vi + vj] = 1.0
        return np.concatenate([base, hist])

    @property
    def in_dim_pairwise(self) -> int:
        return self.in_dim + MAX_DIGITS * MAX_DIGITS * N_CLASSES

    def features(self, expr: str, mode: str = "digit") -> np.ndarray:
        return self.extract(self.encode_text(expr), mode=mode)


def parse_expr(expr: str) -> tuple[int, str, int]:
    """解析 '12+34' / '99*99' 这类简单二元算式。"""
    for op in OPS:
        idx = expr.find(op, 1)      # 跳过可能的负号
        if idx > 0:
            a, b = expr[:idx], expr[idx + 1:]
            return int(a), op, int(b)
    raise ValueError(f"cannot parse expression: {expr}")


def digits_of(value: int, n_digits: int = OUT_DIGITS) -> np.ndarray:
    """整数 -> 低位在前的结果数位数组，超范围返回 -1 表示溢出。"""
    if value < 0:
        return np.full(n_digits, -1, np.int64)
    out = np.zeros(n_digits, np.int64)
    for i in range(n_digits):
        out[i] = (value // (10 ** i)) % 10
    if value >= 10 ** n_digits:
        out[:] = -1
    return out


def value_of(digits: np.ndarray) -> int:
    """数位数组 -> 整数（低位在前）。"""
    v = 0
    for i, d in enumerate(digits):
        if d < 0:
            return -1
        v += int(d) * (10 ** i)
    return v


def apply_op(a: int, op: str, b: int) -> int | None:
    """按项目约定计算结果；除法只接受整除，减法只接受非负结果。"""
    if op == "+":
        return a + b
    if op == "-":
        return a - b if a >= b else None
    if op == "*":
        return a * b
    if op == "/":
        return a // b if b != 0 and a % b == 0 else None
    return None


class MathNet:
    """唯一可学习的部分：数位特征 -> 结果各位的分类网络（纯 numpy）。

    结构 64 -> 96 -> 96 -> OUT_DIGITS x N_CLASSES，ReLU + 每位独立 softmax。
    每个输出位单独做交叉熵，等价于"逐位写出答案"。
    """

    def __init__(self, in_dim: int = 64, hidden: int = 96,
                 out_digits: int = OUT_DIGITS, n_classes: int = N_CLASSES,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.out_digits = out_digits
        self.n_classes = n_classes
        self.W1 = (rng.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = (rng.standard_normal((hidden, hidden)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros(hidden, np.float32)
        self.W3 = (rng.standard_normal((hidden, out_digits * n_classes))
                   * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b3 = np.zeros(out_digits * n_classes, np.float32)

        # Adam 状态
        self._m = {}
        self._v = {}
        self._t = 0
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []
        self.weight_history: list[np.ndarray] = []   # 算错惩罚：逐样本 loss 权重
        self.err_history: list[float] = []           # 每轮整题算错率（训练集）

    # ---------------- 前向 ----------------
    def _forward(self, x: np.ndarray, cache: bool = False):
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(z2, 0.0)
        logits = (h2 @ self.W3 + self.b3).reshape(-1, self.out_digits, self.n_classes)
        if cache:
            self._cache = (x, z1, h1, z2, h2, logits)
        return logits

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        m = logits.max(axis=-1, keepdims=True)
        e = np.exp(logits - m)
        return e / (e.sum(axis=-1, keepdims=True) + 1e-9)

    # ---------------- 训练 ----------------
    @property
    def n_params(self) -> int:
        return sum(a.size for a in (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3))

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int = 30, batch: int = 128,
            lr: float = 3e-3, val: tuple[np.ndarray, np.ndarray] | None = None,
            verbose: bool = True, sample_weight: np.ndarray | None = None,
            penalty: float = 0.0, penalty_cap: float = 8.0,
            penalty_decay: float = 0.9) -> "MathNet":
        """X: (N,64) 特征；Y: (N,OUT_DIGITS) 每位的真值（-1 表示该样本溢出，跳过）。

        penalty > 0 启用「算错惩罚」：每轮结束后把整题算错的样本的 loss 权重
        乘 (1+penalty)，算对的乘 penalty_decay 回落，上限 penalty_cap。
        惩罚不是另加一个损失项，而是**压到重写这张图的力度上**——
        错题在下一轮的反向传播里权重更大，梯度更用力地改权重图。
        """
        rng = np.random.default_rng(1234)
        n = len(X)
        w = np.ones(n, np.float32) if sample_weight is None else \
            np.asarray(sample_weight, np.float32).copy()
        for ep in range(epochs):
            order = rng.permutation(n)
            tot_loss, wsum, correct, seen = 0.0, 0.0, 0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], Y[idx]
                wb = w[idx][:, None]                          # (B,1) 样本权重
                logits = self._forward(xb, cache=True)
                x, z1, h1, z2, h2, lg = self._cache
                probs = self._softmax(lg)

                mask = (yb >= 0).astype(np.float32)           # (B, D)
                onehot = np.zeros_like(probs)
                safe = np.where(yb >= 0, yb, 0)
                np.put_along_axis(onehot, safe[..., None], 1.0, axis=-1)
                # 未定义位（溢出）不参与损失
                per = -np.log(np.take_along_axis(probs, safe[..., None], axis=-1)[..., 0] + 1e-9)
                denom = max(float((mask * wb).sum()), 1e-9)
                tot_loss += float((per * mask * wb).sum())
                wsum += denom
                seen += int(mask.sum())
                pred = probs.argmax(axis=-1)
                correct += int(((pred == safe) & (mask > 0)).sum())

                # 逐位 softmax 的反向：(p - y) / (B*D)，按样本权重加权
                dl = (probs - onehot) * mask[..., None] * wb[..., None]
                dl /= denom
                dl = dl.reshape(len(idx), -1).astype(np.float32)

                gW3 = h2.T @ dl
                gb3 = dl.sum(axis=0)
                dh2 = (dl @ self.W3.T) * (z2 > 0)
                gW2 = h1.T @ dh2
                gb2 = dh2.sum(axis=0)
                dh1 = (dh2 @ self.W2.T) * (z1 > 0)
                gW1 = x.T @ dh1
                gb1 = dh1.sum(axis=0)

                self._adam({"W1": (self.W1, gW1), "b1": (self.b1, gb1),
                            "W2": (self.W2, gW2), "b2": (self.b2, gb2),
                            "W3": (self.W3, gW3), "b3": (self.b3, gb3)}, lr)
            self.loss_history.append(tot_loss / max(wsum, 1.0))
            self.acc_history.append(correct / max(seen, 1))

            # 整题算错率（每轮算一次，既做曲线也做惩罚权重依据）
            pred_all = self.predict_digits(X)
            wrong = ~(((pred_all == np.where(Y >= 0, Y, 0)) | (Y < 0)).all(axis=1))
            self.err_history.append(float(wrong.mean()))
            if penalty > 0.0:
                # 算错惩罚：整题错（任一位错）的样本下轮权重放大，对的回落
                w = w * np.where(wrong, 1.0 + penalty, penalty_decay).astype(np.float32)
                w = np.clip(w, 0.25, penalty_cap)
                w /= w.mean()
                self.weight_history.append(w.copy())

            if verbose and (ep == 0 or (ep + 1) % max(epochs // 6, 1) == 0 or ep == epochs - 1):
                msg = f"  [math] epoch {ep+1:3d}/{epochs} loss={self.loss_history[-1]:.4f} " \
                      f"digit_acc={self.acc_history[-1]:.4f}"
                if val is not None:
                    msg += f" val_exact={self.exact_match(*val):.4f}"
                print(msg)
        return self

    def _adam(self, grads: dict, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self._t += 1
        for name, (param, g) in grads.items():
            g = np.asarray(g, np.float32)
            m = self._m.get(name)
            v = self._v.get(name)
            if m is None:
                m = np.zeros_like(param)
                v = np.zeros_like(param)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * (g * g)
            self._m[name], self._v[name] = m, v
            mh = m / (1 - b1 ** self._t)
            vh = v / (1 - b2 ** self._t)
            param -= (lr * mh / (np.sqrt(vh) + eps)).astype(param.dtype)

    # ---------------- 推理 ----------------
    def predict_digits(self, X: np.ndarray) -> np.ndarray:
        """(N,64) -> (N,OUT_DIGITS) 每位预测值。"""
        probs = self._softmax(self._forward(np.asarray(X, np.float32)))
        return probs.argmax(axis=-1).astype(np.int64)

    def predict_values(self, X: np.ndarray) -> np.ndarray:
        d = self.predict_digits(X)
        return np.array([value_of(row) for row in d], np.int64)

    def exact_match(self, X: np.ndarray, Y: np.ndarray) -> float:
        """整题全对率：所有有效位都预测正确。"""
        if len(X) == 0:
            return 0.0
        pred = self.predict_digits(X)
        mask = Y >= 0
        ok = ((pred == np.where(mask, Y, 0)) | ~mask).all(axis=1)
        return float(ok.mean())

    def as_textures(self):
        """权重 -> RGBA 纹理，维持"每层是一张图"的闭环。"""
        from .texture import TextureLayer
        return [TextureLayer.from_weights(self.W1, name="math.W1"),
                TextureLayer.from_weights(self.W2, name="math.W2"),
                TextureLayer.from_weights(self.W3, name="math.W3")]


class TableLookupBaseline:
    """纯统计查表基线：把算式当字符串做最近邻检索，从不训练。

    用来量化"哈希编码 + 检索"这条路在算术上的天花板——
    见过就能答，没见过就是 0，这正是泛化的反面。
    """

    def __init__(self, codec=None, size: int = 24):
        from .codec import HybridCodec
        from .texture import TextureLayer
        self.codec = codec or HybridCodec(size=size)
        self._tex = None
        self._Y = None
        self._TL = TextureLayer

    def fit(self, exprs: list[str], values: list[int]) -> "TableLookupBaseline":
        mats = [self._TL.from_text(e, self.codec, name="expr").flatten() for e in exprs]
        self._tex = np.stack(mats)
        self._tex /= np.linalg.norm(self._tex, axis=1, keepdims=True) + 1e-8
        self._Y = np.array(values, np.int64)
        return self

    def predict_values(self, exprs: list[str]) -> np.ndarray:
        mats = np.stack([self._TL.from_text(e, self.codec, name="expr").flatten() for e in exprs])
        mats /= np.linalg.norm(mats, axis=1, keepdims=True) + 1e-8
        sims = mats @ self._tex.T
        return self._Y[sims.argmax(axis=1)]
