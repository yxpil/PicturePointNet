"""算错惩罚训练评测：答错 -> 下一轮 loss 权重更大 -> 更用力地改写权重图。

对照两种训练：
    baseline  普通交叉熵（每样本权重 1）
    penalty   算错惩罚：每轮末整题算错的样本权重 x(1+penalty)，算对的 x0.9 回落，
              权重夹在 [0.25, 8] 并归一；固定 seed，其余超参完全相同。

四则 x 两种特征（digit / pairwise），输出 experiments/penalty_results.json。
"""
from __future__ import annotations

import json
import sys
import time

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.math_texture import MathCodec, MathNet, digits_of, value_of

DATA = ROOT / "data" / "math_data.json"
OUT = ROOT / "experiments" / "penalty_results.json"

OPS = ["add", "sub", "mul", "div"]
OP_LABEL = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
CFG = dict(hidden=128, epochs=40, batch=128, lr=3e-3)
PENALTY = dict(penalty=1.0, penalty_cap=8.0, penalty_decay=0.9)


def build(recs: list[dict], codec: MathCodec, mode: str):
    keep = [r for r in recs if 0 <= r["result"] < 10 ** 6]
    X = np.stack([codec.features(r["expr"], mode) for r in keep]).astype(np.float32)
    Y = np.stack([digits_of(r["result"]) for r in keep])
    return X, Y, keep


def wrong_mask(pred: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return ~(((pred == np.where(Y >= 0, Y, 0)) | (Y < 0)).all(axis=1))


def run(cache: dict, codec: MathCodec, mode: str, penalty: float) -> dict:
    Xtr, Ytr, _ = cache["train"]
    Xho, Yho, ho_recs = cache["heldout"]
    Xex, Yex, _ = cache["extrapolate"]
    dim = codec.in_dim if mode == "digit" else codec.in_dim_pairwise

    t0 = time.perf_counter()
    net = MathNet(in_dim=dim, hidden=CFG["hidden"], seed=0)
    pkw = {**PENALTY, "penalty": penalty}
    net.fit(Xtr, Ytr, epochs=CFG["epochs"], batch=CFG["batch"], lr=CFG["lr"],
            verbose=False, **pkw)
    fit_s = time.perf_counter() - t0

    pred_ho = net.predict_digits(Xho)
    pred_ex = net.predict_digits(Xex)
    wrong_idx = np.where(wrong_mask(pred_ho, Yho))[0]

    cases = []
    for i in wrong_idx[:4]:
        r = ho_recs[int(i)]
        cases.append({
            "expr": r["expr"],
            "truth": r["result"],
            "pred": int(value_of(pred_ho[int(i)])),
            "pred_digits": [int(v) for v in pred_ho[int(i)]],
            "truth_digits": [int(v) for v in Yho[int(i)]],
        })
    right_idx = np.where(~wrong_mask(pred_ho, Yho))[0]
    for i in right_idx[:1]:
        r = ho_recs[int(i)]
        cases.append({
            "expr": r["expr"],
            "truth": r["result"],
            "pred": int(value_of(pred_ho[int(i)])),
            "pred_digits": [int(v) for v in pred_ho[int(i)]],
            "truth_digits": [int(v) for v in Yho[int(i)]],
        })

    def sub(arr: np.ndarray, n: int = 12) -> list[float]:
        step = max(len(arr) // n, 1)
        return [round(float(v), 4) for v in arr[::step]][:n]

    last_w = net.weight_history[-1] if net.weight_history else None
    return {
        "method": "MathNet + wrong-answer penalty" if penalty > 0 else "MathNet baseline (CE)",
        "penalty": penalty,
        "in_dim": dim,
        "hidden": CFG["hidden"],
        "trainable_params": net.n_params,
        "train": round(net.exact_match(Xtr, Ytr), 4),
        "heldout": round(net.exact_match(Xho, Yho), 4),
        "extrapolate": round(net.exact_match(Xex, Yex), 4),
        "fit_seconds": round(fit_s, 2),
        "final_train_err": round(net.err_history[-1], 4),
        "err_curve": sub(net.err_history),
        "loss_curve": sub(net.loss_history),
        "weight_stats": None if last_w is None else {
            "min": round(float(last_w.min()), 3),
            "max": round(float(last_w.max()), 3),
            "ratio": round(float(last_w.max() / last_w.min()), 2),
            "n_upweighted": int((last_w > 1.05).sum()),
        },
        "wrong_cases": cases,
    }


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    codec = MathCodec()
    results = {
        "config": {"hidden": CFG["hidden"], "epochs": CFG["epochs"],
                   "batch": CFG["batch"], "lr": CFG["lr"],
                   **{f"penalty_{k}": v for k, v in PENALTY.items()},
                   "seed": 0},
        "per_op": {},
    }

    print(f"{'op':>4} {'mode':<9} {'method':<32} {'train':>6} {'held':>6} {'extra':>6} {'sec':>6}")
    print("-" * 78)
    for op in OPS:
        recs = data[op]
        cache = {split: build(recs[split], codec, "digit")
                 for split in ("train", "heldout", "extrapolate")}
        cache_pw = {split: build(recs[split], codec, "pairwise")
                    for split in ("train", "heldout", "extrapolate")}
        rows = {}
        for mode, c in (("digit", cache), ("pairwise", cache_pw)):
            base = run(c, codec, mode, 0.0)
            pen = run(c, codec, mode, 1.0)
            rows[mode] = {"baseline": base, "penalty": pen}
            for r in (base, pen):
                print(f"{op:>4} {mode:<9} {r['method']:<32} {r['train']:>6.3f} "
                      f"{r['heldout']:>6.3f} {r['extrapolate']:>6.3f} {r['fit_seconds']:>6.2f}")
        results["per_op"][op] = rows

    # 摘要：惩罚对 heldout / extrapolate 的净变化
    delta = {}
    for op in OPS:
        for mode in ("digit", "pairwise"):
            b = results["per_op"][op][mode]["baseline"]
            p = results["per_op"][op][mode]["penalty"]
            delta[f"{op}/{mode}"] = {
                "heldout": round(p["heldout"] - b["heldout"], 4),
                "extrapolate": round(p["extrapolate"] - b["extrapolate"], 4),
                "final_train_err": round(p["final_train_err"] - b["final_train_err"], 4),
            }
    results["delta_penalty_minus_baseline"] = delta

    # ---------- 惩罚强度扫描：是力度不对，还是方向就不对？----------
    sw_op, sw_mode = "mul", "pairwise"
    recs = data[sw_op]
    c = {split: build(recs[split], codec, sw_mode)
         for split in ("train", "heldout", "extrapolate")}
    sweep = []
    print("\n--- penalty strength sweep: mul/pairwise ---")
    for pen in (0.1, 0.25, 0.5, 1.0):
        r = run(c, codec, sw_mode, pen)
        sweep.append({"penalty": pen, "train": r["train"], "heldout": r["heldout"],
                      "final_train_err": r["final_train_err"]})
        print(f"  penalty={pen:<5} train={r['train']:.3f} heldout={r['heldout']:.3f} "
              f"train_err={r['final_train_err']:.3f}")

    # 更长训练：惩罚是不是只是拖慢了收敛？
    long_runs = {}
    Xtr, Ytr, _ = c["train"]
    Xho, Yho, _ = c["heldout"]
    for name, pen in (("baseline", 0.0), ("penalty", 1.0)):
        net = MathNet(in_dim=codec.in_dim_pairwise, hidden=CFG["hidden"], seed=0)
        pkw = {**PENALTY, "penalty": pen}
        net.fit(Xtr, Ytr, epochs=80, batch=CFG["batch"], lr=CFG["lr"],
                verbose=False, **pkw)
        long_runs[name] = {
            "train": round(net.exact_match(Xtr, Ytr), 4),
            "heldout": round(net.exact_match(Xho, Yho), 4),
            "final_train_err": round(net.err_history[-1], 4),
            "err_curve": [round(float(v), 4) for v in net.err_history[::8]],
        }
        print(f"  epochs=80 {name:<9} train={long_runs[name]['train']:.3f} "
              f"heldout={long_runs[name]['heldout']:.3f} "
              f"train_err={long_runs[name]['final_train_err']:.3f}")
    results["penalty_sweep"] = {"op": sw_op, "mode": sw_mode, "epochs_40": sweep,
                                "epochs_80": long_runs}

    results["conclusion"] = {
        "rule": "wrong (any digit off) -> loss weight x2 (+penalty=1.0) next epoch; "
                "correct -> x0.9 decay; clipped [0.25, 8], renormalized",
        "meaning": "惩罚不改表达能力和外推边界；它把反向传播的力度重新分配给算错的题。"
                   "能不能提升 heldout，看数据不说谎。",
    }
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n--- delta (penalty - baseline) ---")
    for k, v in delta.items():
        print(f"  {k:<12} heldout {v['heldout']:+.4f}  extra {v['extrapolate']:+.4f}  "
              f"train_err {v['final_train_err']:+.4f}")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
