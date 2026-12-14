"""用图像算子做精确算术：关系被画出来，答案就被算出来。

和 math_texture.MathNet 的分工：
    MathNet   —— 学习式：从位对齐纹理里"读"数位，靠反向传播拟合规则。
                 能内插（heldout 高），不能外推（超范围归零）。
    math_ops  —— 算子式：不训练、无参数，把小学算术的算法本身写成图像运算链。
                 既然关系真的被画成了图，它就能精确外推。

三步图像运算（全部是老接口里就有的东西）：
    1. 外积图   partial_product_image  a 的数位行 ⊗ b 的数位行 -> 3x3 部分积图
                                           （秩 1 外积，等价于两个一维模板的相关）
    2. 对角折叠 diagonal_fold          沿反对角线做移位累加，把部分积压成一列
                                           （就是"移位 + 相加"的 bank，和 box filter 同族）
    3. 进位卷积 propagate_carry        在数位行上跑一次 [1,10] 的因果卷积：满十进一

加/减用的是同一套折叠与进位，只是折叠前不需要外积（列带直接对齐）。
除法用长除：把除数乘单个商位（单位乘法）、比较、带借位相减，逐位落下商。

这一层刻意不含任何可学习参数——它的存在是为了说明"表达能力"和"学习能力"是两件事：
图像足以表达算术（外推 100%），但把这份表达"学"出来是另一回事（MathNet 外推 0%）。
"""
from __future__ import annotations

import numpy as np

from .math_texture import MAX_DIGITS, OUT_DIGITS, MathCodec, parse_expr

# 单个数位的取值范围
BASE = 10


def _digits_low(n: int, width: int = MAX_DIGITS) -> list[int]:
    """低位在前的数位行。"""
    return [(n // (BASE ** d)) % BASE for d in range(width)]


def _to_low(digits_high: list[int], width: int = OUT_DIGITS) -> list[int]:
    """高位在前的数位行 -> 定长低位在前。"""
    padded = [0] * (width - len(digits_high)) + list(digits_high)
    return list(reversed(padded[-width:]))


def _strip(row: list[int]) -> list[int]:
    """去掉高位前导零（至少保留一位）。"""
    i = 0
    while i < len(row) - 1 and row[i] == 0:
        i += 1
    return row[i:]


class PictureArithmetic:
    """把四则运算写成图像运算链，零参数、可精确外推。"""

    def __init__(self, max_digits: int = MAX_DIGITS, out_digits: int = OUT_DIGITS,
                 size: int = 32):
        self.max_digits = max_digits
        self.out_digits = out_digits
        self.codec = MathCodec(size=size)
        self.n_params = 0            # 天生冻结：没有任何权重可改
        self.frozen = True

    # ---------------- 1. 外积图 ----------------
    @staticmethod
    def partial_product_image(da: np.ndarray, db: np.ndarray) -> np.ndarray:
        """a 的数位行 ⊗ b 的数位行 -> 部分积图（D×D，每个格子是 a_i·b_j）。"""
        return np.outer(da, db)

    # ---------------- 2. 对角折叠 ----------------
    @staticmethod
    def diagonal_fold(partial: np.ndarray) -> list[int]:
        """沿反对角线移位累加：第 k 列 = Σ_{i+j=k} P[i,j]。"""
        d = partial.shape[0]
        cols = [0] * (2 * d - 1)
        for i in range(d):
            for j in range(d):
                cols[i + j] += int(partial[i, j])
        return cols

    # ---------------- 3. 进位卷积 ----------------
    @staticmethod
    def propagate_carry(cols: list[int], out_digits: int) -> list[int]:
        """满十进一：在数位行上跑一次 [1,10] 因果卷积。低位在前。"""
        out, carry = [], 0
        for k in range(len(cols) + 1):
            v = (cols[k] if k < len(cols) else 0) + carry
            out.append(v % BASE)
            carry = v // BASE
        if any(out[out_digits:]):
            raise OverflowError("result exceeds output digits")
        return out[:out_digits]

    @staticmethod
    def align_cols(da: list[int], db: list[int], sign: int = 1) -> list[int]:
        """加/减：按列带对齐后逐列合并（减法的借位在 propagate 里处理）。"""
        return [a + sign * b for a, b in zip(da, db)]

    @staticmethod
    def _values(digits_low: list[int]) -> int:
        return sum(int(d) * BASE ** i for i, d in enumerate(digits_low))

    # ---------------- 四则运算 ----------------
    def add(self, a: int, b: int) -> int:
        cols = self.align_cols(_digits_low(a), _digits_low(b), +1)
        return self._values(self.propagate_carry(cols, self.out_digits + 1))

    def sub(self, a: int, b: int) -> int | None:
        """借位用"逐列补齐到 10 的补数"实现；结果为负时返回 None。"""
        if a < b:
            return None
        cols = self.align_cols(_digits_low(a), _digits_low(b), -1)
        out, borrow = [], 0
        for v in cols:
            v -= borrow
            if v < 0:
                v += BASE
                borrow = 1
            else:
                borrow = 0
            out.append(v)
        if borrow:
            return None
        return self._values(out)

    def mul(self, a: int, b: int) -> int:
        """部分积分解：外积图 -> 对角折叠 -> 进位卷积。"""
        da = np.asarray(_digits_low(a), np.int64)
        db = np.asarray(_digits_low(b), np.int64)
        partial = self.partial_product_image(da, db)
        cols = self.diagonal_fold(partial)
        return self._values(self.propagate_carry(cols, self.out_digits))

    # -------- 长除：只允许自然数、且必须整除 --------
    @staticmethod
    def _row_mul_small(row: list[int], q: int) -> list[int]:
        """数位行（高位在前）× 单个商位 -> 数位行（高位在前，带进位）。"""
        out, carry = [], 0
        for v in reversed(row):
            t = v * q + carry
            out.append(t % BASE)
            carry = t // BASE
        while carry:
            out.append(carry % BASE)
            carry //= BASE
        return list(reversed(out)) or [0]

    @staticmethod
    def _row_cmp(x: list[int], y: list[int]) -> int:
        xs, ys = _strip(x), _strip(y)
        if len(xs) != len(ys):
            return 1 if len(xs) > len(ys) else -1
        for i, j in zip(xs, ys):
            if i != j:
                return 1 if i > j else -1
        return 0

    @staticmethod
    def _row_sub(x: list[int], y: list[int]) -> list[int]:
        """x >= y 时逐位相减（高位在前，带借位）。"""
        n = max(len(x), len(y))
        x = [0] * (n - len(x)) + x
        y = [0] * (n - len(y)) + y
        out, borrow = [], 0
        for i in range(n - 1, -1, -1):
            v = x[i] - y[i] - borrow
            if v < 0:
                v += BASE
                borrow = 1
            else:
                borrow = 0
            out.append(v)
        return list(reversed(out))

    def div(self, a: int, b: int) -> int | None:
        """长除：逐位落下，试商 9..0，单位乘 + 比较 + 相减。不整除返回 None。"""
        if b == 0 or a < b:
            return 0 if a == 0 and b != 0 else None
        b_row = _strip(_digits_low(b)[::-1])
        rem = [0]
        quot = []
        for d in _strip(_digits_low(a)[::-1]):
            rem = _strip(rem + [d])
            q = 0
            for cand in range(9, -1, -1):
                if self._row_cmp(rem, self._row_mul_small(b_row, cand)) >= 0:
                    q = cand
                    break
            if q:
                rem = _strip(self._row_sub(rem, self._row_mul_small(b_row, q)))
            quot.append(q)
        if any(rem):
            return None                      # 有剩余：不整除
        return self._values(_to_low(_strip(quot), self.out_digits))

    # ---------------- 统一入口 ----------------
    def compute(self, a: int, op: str, b: int) -> tuple[int | None, dict]:
        """返回 (结果, 过程)。过程里带纹理与部分积图，供可视化。"""
        trace: dict = {"a": a, "op": op, "b": b,
                       "texture": self.codec.encode(a, op, b)}
        if not (0 <= a < 10 ** self.max_digits and 0 <= b < 10 ** self.max_digits):
            trace["error"] = f"operand out of {self.max_digits}-digit range"
            return None, trace

        if op == "+":
            value = self.add(a, b)
        elif op == "-":
            value = self.sub(a, b)
        elif op == "*":
            da = np.asarray(_digits_low(a), np.int64)
            db = np.asarray(_digits_low(b), np.int64)
            partial = self.partial_product_image(da, db)
            trace["partial"] = partial
            trace["cols"] = self.diagonal_fold(partial)
            if a * b >= 10 ** self.out_digits:
                trace["error"] = "product exceeds output digits"
                return None, trace
            value = self.mul(a, b)
        elif op == "/":
            value = self.div(a, b)
            if value is None and b != 0:
                trace["error"] = "not divisible"
        else:
            trace["error"] = f"unsupported op: {op}"
            return None, trace

        trace["value"] = value
        return value, trace

    def answer(self, expr: str) -> tuple[int | None, dict]:
        a, op, b = parse_expr(expr)
        return self.compute(a, op, b)

    def stats(self) -> dict:
        return {"engine": "picture_ops", "trainable_params": 0, "frozen": True,
                "ops": "+-*/", "max_digits": self.max_digits,
                "out_digits": self.out_digits}


def verify(seed: int = 0, n: int = 400) -> dict:
    """自检：随机算式与 Python 整数运算逐条比对。"""
    rng = np.random.default_rng(seed)
    eng = PictureArithmetic()
    stats = {op: {"ok": 0, "fail": 0, "skip": 0} for op in "+-*/"}
    for _ in range(n):
        op = str(rng.choice(list("+-*/")))
        a = int(rng.integers(0, 1000))
        b = int(rng.integers(0, 1000))
        if op == "-" and a < b:
            a, b = b, a
        if op == "/":
            b = int(rng.integers(1, 100))
            a = int(rng.integers(0, 999 // b + 1)) * b
        got, _ = eng.compute(a, op, b)
        if op == "/" and b and a % b:
            stats[op]["skip"] += 1
            continue
        want = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if b else None}[op]
        if want is not None and want >= 10 ** eng.out_digits:
            stats[op]["skip"] += 1
            continue
        if got == want:
            stats[op]["ok"] += 1
        else:
            stats[op]["fail"] += 1
            print(f"  mismatch {a}{op}{b}: got {got} want {want}")
    return stats


if __name__ == "__main__":
    print(verify())
