"""用代码批量生成四则运算数据集（三档划分，用于检验"学会"还是"背下"）。

划分逻辑：
    train        训练用，a,b 在范围内随机取
    heldout      同分布但**组合在训练集里从未出现** -> 检验内插泛化
    extrapolate  a,b 超出训练范围              -> 检验外推泛化

生成结果写 data/math_data.json。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OPS = {"+": "add", "-": "sub", "*": "mul", "/": "div"}
TRAIN_RANGE = 100       # 训练操作数范围 0..99
EXTRAP_RANGE = (100, 1000)   # 外推操作数范围 100..999
N_EXTRAP = 800


def all_pairs(op: str, lo: int = 0, hi: int = TRAIN_RANGE) -> list[tuple[int, int]]:
    """枚举某个运算在范围内的全部合法操作数对。

    除法单独处理：在 [lo,hi) 内直接枚举 (a,b) 只能得到几百个整除对，
    样本太少会让训练不公平。改成枚举商 q 与除数 b，令 a=q*b，
    这样 a 仍落在同一范围内，但组合数放大到几千。
    """
    if op == "/":
        # 被除数放宽到三位数、除数保持 2..99，样本量才够训练；
        # 外推档改用三位数除数（见 sample_extrap），量级在训练中从未出现。
        seen, out = set(), []
        for b in range(2, hi):
            for q in range(1, 1000 // b + 1):
                a = q * b
                if a >= 1000 or a < lo:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                out.append((a, b))
        return out

    out = []
    for a in range(lo, hi):
        for b in range(lo, hi):
            if op == "-" and a < b:
                continue
            out.append((a, b))
    return out


def make_record(a: int, op: str, b: int) -> dict:
    if op == "+":
        r = a + b
    elif op == "-":
        r = a - b
    elif op == "*":
        r = a * b
    else:
        r = a // b
    return {"expr": f"{a}{op}{b}", "a": a, "op": op, "b": b,
            "result": r, "op_name": OPS[op]}


def sample_extrap(op: str, rng: np.random.Generator, n: int = N_EXTRAP) -> list[dict]:
    lo, hi = EXTRAP_RANGE
    recs = []
    tries = 0
    while len(recs) < n and tries < n * 40:
        tries += 1
        a = int(rng.integers(lo, hi))
        b = int(rng.integers(lo, hi))
        if op == "-" and a < b:
            continue
        if op == "/":
            # 外推：除数换成三位数（训练里除数最多两位），被除数仍三位
            b = int(rng.integers(100, 1000))
            q = int(rng.integers(1, max(999 // b, 1) + 1))
            a = q * b
            if a < 100 or a >= 1000:
                continue
        recs.append(make_record(a, op, b))
    return recs


def main() -> None:
    rng = np.random.default_rng(20261215)
    data: dict[str, dict[str, list[dict]]] = {}
    summary = {}

    for op, name in OPS.items():
        pairs = all_pairs(op)
        rng.shuffle(pairs)
        n_train = int(len(pairs) * 0.8)
        train_pairs, held_pairs = pairs[:n_train], pairs[n_train:]
        train = [make_record(a, op, b) for a, b in train_pairs]
        held = [make_record(a, op, b) for a, b in held_pairs]
        extra = sample_extrap(op, rng)
        data[name] = {"train": train, "heldout": held, "extrapolate": extra}
        summary[name] = {k: len(v) for k, v in data[name].items()}

    out = ROOT / "data" / "math_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"written: {out}  ({out.stat().st_size/1024:.0f} KB)")
    for name, s in summary.items():
        print(f"  {name:4s} train={s['train']:5d}  heldout={s['heldout']:5d}  extrapolate={s['extrapolate']:4d}")
    # 抽样展示
    print("\nsamples:")
    for name in OPS.values():
        for split in ("train", "extrapolate"):
            r = data[name][split][0]
            print(f"  [{name}/{split}] {r['expr']} = {r['result']}")


if __name__ == "__main__":
    main()
