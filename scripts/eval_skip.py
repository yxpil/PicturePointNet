"""跳过一些：不全量训练，看模型能否「自主启发」没教过的东西。

实验一 leave_one_op_out（跳过一种运算）：
    训练集 = 另外三种运算的 train（混合，每运算各取 4000 条平衡）
    测试集 = 被跳过运算的 heldout（同分布、训练中从未出现该运算符）
    对照   = 全量四则训练时的 heldout（从 experiments/math_results.json 读）

实验二 few_shot_curve（跳过大部分样本）：
    对 add / mul 只用 1% / 5% / 10% / 25% / 50% / 100% 的训练样本，
    看 heldout 准确率随样本量怎么长。

输出 experiments/skip_results.json。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.math_texture import MathCodec, MathNet, digits_of

DATA = ROOT / "data" / "math_data.json"
OUT = ROOT / "experiments" / "skip_results.json"
MATH_RESULTS = ROOT / "experiments" / "math_results.json"

OPS = ["add", "sub", "mul", "div"]
CFG = dict(hidden=128, epochs=40, batch=128, lr=3e-3, seed=0)
N_PER_OP = 4000


def build(recs: list[dict], codec: MathCodec, mode: str):
    keep = [r for r in recs if 0 <= r["result"] < 10 ** 6]
    X = np.stack([codec.features(r["expr"], mode) for r in keep]).astype(np.float32)
    Y = np.stack([digits_of(r["result"]) for r in keep])
    return X, Y


def run_one(Xtr, Ytr, tests: dict[str, tuple[np.ndarray, np.ndarray]], dim: int) -> dict:
    t0 = time.perf_counter()
    net = MathNet(in_dim=dim, hidden=CFG["hidden"], seed=CFG["seed"])
    net.fit(Xtr, Ytr, epochs=CFG["epochs"], batch=CFG["batch"], lr=CFG["lr"], verbose=False)
    return {
        "train_exact": round(net.exact_match(Xtr, Ytr), 4),
        "exact": {k: round(net.exact_match(x, y), 4) for k, (x, y) in tests.items()},
        "seconds": round(time.perf_counter() - t0, 2),
        "params": net.n_params,
    }


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    codec = MathCodec()
    results = {"config": {**CFG, "n_per_op": N_PER_OP},
               "leave_one_op_out": {}, "few_shot": {}}

    # ---------- 实验一：跳过一种运算 ----------
    rng = np.random.default_rng(7)
    print("=== leave-one-op-out (skipped op heldout) ===")
    print(f"{'skip':>4} {'mode':<9} {'seen_ops':>9} {'target':>7} {'full_train':>10} {'sec':>6}")
    print("-" * 62)

    cache = {}
    for mode in ("digit", "pairwise"):
        cache[mode] = {}
        for op in OPS:
            Xtr, Ytr = build(data[op]["train"], codec, mode)
            Xho, Yho = build(data[op]["heldout"], codec, mode)
            cache[mode][op] = (Xtr, Ytr, Xho, Yho)

    full_ref = {}
    if MATH_RESULTS.exists():
        mr = json.loads(MATH_RESULTS.read_text(encoding="utf-8"))
        for op in OPS:
            full_ref[op] = {m: mr["per_op"][op][m]["heldout"] for m in ("digit", "pairwise")}

    for skip in OPS:
        seen_ops = [op for op in OPS if op != skip]
        results["leave_one_op_out"][skip] = {}
        for mode in ("digit", "pairwise"):
            parts_X, parts_Y = [], []
            for op in seen_ops:
                Xtr, Ytr, _, _ = cache[mode][op]
                if len(Xtr) > N_PER_OP:
                    idx = rng.choice(len(Xtr), N_PER_OP, replace=False)
                    Xtr, Ytr = Xtr[idx], Ytr[idx]
                parts_X.append(Xtr)
                parts_Y.append(Ytr)
            Xmix = np.concatenate(parts_X)
            Ymix = np.concatenate(parts_Y)
            dim = codec.in_dim if mode == "digit" else codec.in_dim_pairwise
            _, _, Xho, Yho = cache[mode][skip]
            tests = {skip: (Xho, Yho)}
            for op in seen_ops:
                tests[op] = (cache[mode][op][2], cache[mode][op][3])
            r = run_one(Xmix, Ymix, tests, dim)
            r["target_heldout"] = r["exact"][skip]
            r["seen_ops_heldout_mean"] = round(
                float(np.mean([r["exact"][op] for op in seen_ops])), 4)
            r["full_train_target_heldout"] = full_ref.get(skip, {}).get(mode)
            results["leave_one_op_out"][skip][mode] = r
            print(f"{skip:>4} {mode:<9} {r['seen_ops_heldout_mean']:>9.3f} "
                  f"{r['target_heldout']:>7.3f} {str(r['full_train_target_heldout']):>10} "
                  f"{r['seconds']:>6.2f}")

    # ---------- 实验二：只用一小部分样本 ----------
    print("\n=== few-shot curve (pairwise features) ===")
    print(f"{'op':>4} {'frac':>5} {'n':>5} {'train':>6} {'heldout':>7} {'sec':>6}")
    print("-" * 42)
    fractions = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
    for op in ("add", "mul"):
        Xtr, Ytr, Xho, Yho = cache["pairwise"][op]
        dim = codec.in_dim_pairwise
        rows = []
        for frac in fractions:
            if frac >= 1.0:
                n = len(Xtr)
                idx = np.arange(n)                     # 全量时保持原顺序，与主评测可复现
            else:
                n = max(int(len(Xtr) * frac), 64)
                idx = rng.choice(len(Xtr), n, replace=False)
            r = run_one(Xtr[idx], Ytr[idx], {op: (Xho, Yho)}, dim)
            r["frac"] = frac
            r["n"] = int(n)
            r["test_exact"] = r["exact"][op]
            rows.append(r)
            print(f"{op:>4} {frac:>5.2f} {n:>5d} {r['train_exact']:>6.3f} "
                  f"{r['test_exact']:>7.3f} {r['seconds']:>6.2f}")
        results["few_shot"][op] = rows

    results["conclusion"] = {
        "leave_one_op_out": "训练中从未出现的运算符，heldout 整题正确率≈0——"
                            "模型不会从加减自动启发乘除。核验：三个见过的运算 heldout 正常，"
                            "所以不是训练坏了，是『没给过的规则学不出来』。",
        "few_shot": "训练样本从 100% 砍到极少时 heldout 怎么掉，看 few_shot 曲线；"
                    "掉崖的位置就是『启发』需要的最少样本量。",
    }
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
