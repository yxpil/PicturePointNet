"""乘法题量实验：把题量从 2 千堆到 10 万，看模型能否"学会建立关系"。

背景（见 README 数学章节）：
    两位乘法的全部组合是 100x100=10000 对，80% 训练集 = 8000 题「给满」了，
    pairwise 特征（数位对的和直方图）在 heldout 上停在 33.7%。
    想再堆题量，只能扩大操作数空间 -> 三位数 0..999，共 100 万对可用。

本脚本做四件事：
    A. 数据量曲线（sum 特征，现有 33.7% 那套）
       三位数乘法题 n = 2,000 / 10,000 / 100,000，heldout 固定 4000 道
       与训练集严格不相交的未见组合。锚点 = 两位 8000 题（复现 33.7%）。
    B. 把「关系」画进特征（outer 特征）
       在 sum 特征上再加外积图取值直方图：对每个数位对 (i,j) 统计 a_i * b_j
       的取值（0..81，3x3 对 = 738 维）。这正是 ppn/math_ops.py 里"外积图"的
       扁平化：让模型直接看见每个部分积，不必自己去学 9x9 乘法表。
    C. 限制定义域（半区）：训练与 heldout 只用 a,b<500（25 万对里抽 10 万），
       另测 500..999 的 range 集，看高位数字从未见过时能迁移多少。
    D. 多给参数（hidden 192）跑满量级，看「学不会」是容量问题还是表示问题。

输出 experiments/math_scale_results.json（含逐轮曲线与逐位准确率）。
支持 --resume（复用已有结果行，只跑新增配置）与 --long（长训练 150 epochs）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.math_texture import MAX_DIGITS, N_CLASSES, N_VALUES, OUT_DIGITS, MathCodec, MathNet, digits_of

DATA = ROOT / "data" / "math_data.json"
OUT = ROOT / "experiments" / "math_scale_results.json"

HIDDEN = 96
BATCH = 128
LR = 3e-3
EPOCHS = 40
SEED = 0
N_HELDOUT = 4000

# 旧命名 -> 新命名（改脚本后复用已跑出的结果行）
ALIAS = {"mul-half-100k-outer": "mul-3d-100k-outer-half"}


# ---------------- 向量化特征（与 MathCodec.extract 数学等价） ----------------
def _digits(x: np.ndarray) -> np.ndarray:
    """(N,) 整数 -> (N,3) 低位在前的数位，int64（不能用 int8：100*百位会溢出）。"""
    x = np.asarray(x, np.int64)
    return np.stack([(x // (10 ** d)) % 10 for d in range(MAX_DIGITS)], axis=1).astype(np.int64)


def featurize(da: np.ndarray, db: np.ndarray, op_idx: int = 2, mode: str = "sum") -> np.ndarray:
    """批量特征：base(64) [+ sum 直方图 171] [+ 外积取值直方图 738]。mode: sum | outer。"""
    B = da.shape[0]
    bi = np.arange(B)[:, None]
    base = np.zeros((B, 2, MAX_DIGITS, N_VALUES), np.float32)
    base[bi, 0, np.arange(MAX_DIGITS)[None, :], da] = 1.0
    base[bi, 1, np.arange(MAX_DIGITS)[None, :], db] = 1.0
    op = np.zeros((B, 4), np.float32)
    op[:, op_idx] = 1.0
    parts = [base.reshape(B, -1), op]

    pi = np.arange(MAX_DIGITS)[None, :, None]
    pj = np.arange(MAX_DIGITS)[None, None, :]
    s = da[:, :, None].astype(np.int32) + db[:, None, :].astype(np.int32)      # (B,3,3) 0..18
    hsum = np.zeros((B, MAX_DIGITS, MAX_DIGITS, N_CLASSES), np.float32)
    hsum[np.arange(B)[:, None, None], pi, pj, s] = 1.0
    parts.append(hsum.reshape(B, -1))
    if mode == "outer":
        p = da[:, :, None].astype(np.int32) * db[:, None, :].astype(np.int32)  # (B,3,3) 0..81
        hprod = np.zeros((B, MAX_DIGITS, MAX_DIGITS, 82), np.float32)
        hprod[np.arange(B)[:, None, None], pi, pj, p] = 1.0
        parts.append(hprod.reshape(B, -1))
    return np.concatenate(parts, axis=1)


def in_dim(mode: str) -> int:
    d = 2 * MAX_DIGITS * N_VALUES + 4
    d += MAX_DIGITS * MAX_DIGITS * N_CLASSES
    if mode == "outer":
        d += MAX_DIGITS * MAX_DIGITS * 82
    return d


def per_digit_acc(net: MathNet, X: np.ndarray, Y: np.ndarray) -> list[float]:
    """低位在前的各位准确率（6 位），整题全对 = 各位全对。"""
    pred = net.predict_digits(X)
    mask = Y >= 0
    safe = np.where(mask, Y, 0)
    out = []
    for d in range(OUT_DIGITS):
        m = mask[:, d]
        out.append(round(float(((pred[:, d] == safe[:, d]) & m).sum() / max(int(m.sum()), 1)), 4))
    return out


# ---------------- 训练循环（与 MathNet.fit 同公式，特征按批现算以省内存） ----------------
def train(name: str, da_tr: np.ndarray, db_tr: np.ndarray, y_tr: np.ndarray,
          da_ho: np.ndarray, db_ho: np.ndarray, y_ho: np.ndarray,
          mode: str, epochs: int = EPOCHS, hidden: int = HIDDEN,
          extra_eval: dict | None = None, note: str = "") -> dict:
    dim = in_dim(mode)
    net = MathNet(in_dim=dim, hidden=hidden, seed=SEED)
    X_ho = featurize(da_ho, db_ho, mode=mode)
    extra_x = {k: featurize(v[0], v[1], mode=mode) for k, v in (extra_eval or {}).items()}
    rng = np.random.default_rng(1234)
    n = len(da_tr)
    t0 = time.perf_counter()
    curve = []
    for ep in range(epochs):
        order = rng.permutation(n)
        tot, seen, correct = 0.0, 0, 0
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            xb = featurize(da_tr[idx], db_tr[idx], mode=mode)
            yb = y_tr[idx]
            logits = net._forward(xb, cache=True)
            x, z1, h1, z2, h2, lg = net._cache
            probs = net._softmax(lg)
            mask = (yb >= 0).astype(np.float32)
            onehot = np.zeros_like(probs)
            safe = np.where(yb >= 0, yb, 0)
            np.put_along_axis(onehot, safe[..., None], 1.0, axis=-1)
            per = -np.log(np.take_along_axis(probs, safe[..., None], axis=-1)[..., 0] + 1e-9)
            denom = max(float(mask.sum()), 1e-9)
            tot += float((per * mask).sum())
            seen += int(mask.sum())
            correct += int(((probs.argmax(-1) == safe) & (mask > 0)).sum())
            dl = (probs - onehot) * mask[..., None]
            dl /= denom
            dl = dl.reshape(len(idx), -1).astype(np.float32)
            gW3 = h2.T @ dl
            gb3 = dl.sum(axis=0)
            dh2 = (dl @ net.W3.T) * (z2 > 0)
            gW2 = h1.T @ dh2
            gb2 = dh2.sum(axis=0)
            dh1 = (dh2 @ net.W2.T) * (z1 > 0)
            gW1 = x.T @ dh1
            gb1 = dh1.sum(axis=0)
            net._adam({"W1": (net.W1, gW1), "b1": (net.b1, gb1),
                       "W2": (net.W2, gW2), "b2": (net.b2, gb2),
                       "W3": (net.W3, gW3), "b3": (net.b3, gb3)}, LR)
        net.loss_history.append(tot / max(seen, 1))
        net.acc_history.append(correct / max(seen, 1))
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            ho = net.exact_match(X_ho, y_ho)
            curve.append({"epoch": ep + 1, "train_digit": round(net.acc_history[-1], 4),
                          "heldout_exact": round(ho, 4)})
            print(f"  [{name}] ep={ep + 1:3d} digit={net.acc_history[-1]:.4f} heldout={ho:.4f} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
    sub = min(len(da_tr), 5000)
    train_exact = net.exact_match(featurize(da_tr[:sub], db_tr[:sub], mode=mode), y_tr[:sub])
    ho_exact = net.exact_match(X_ho, y_ho)
    ho_digits = per_digit_acc(net, X_ho, y_ho)
    row = {
        "name": name, "mode": mode, "n_train": int(n), "in_dim": int(dim),
        "hidden": hidden, "trainable_params": net.n_params, "epochs": epochs,
        "batch": BATCH, "lr": LR, "note": note,
        "train_exact": round(float(train_exact), 4),
        "heldout_exact": round(float(ho_exact), 4),
        "heldout_digit_acc": ho_digits,
        "digit_acc_train": round(float(net.acc_history[-1]), 4),
        "train_seconds": round(time.perf_counter() - t0, 1),
        "curve": curve,
    }
    for k, X in extra_x.items():
        row[f"{k}_exact"] = round(float(net.exact_match(X, extra_eval[k][2])), 4)
        row[f"{k}_digit_acc"] = per_digit_acc(net, X, extra_eval[k][2])
    print(f"[{name}] train_exact={row['train_exact']:.4f} heldout={row['heldout_exact']:.4f} "
          f"heldout_digits={ho_digits} params={net.n_params} hidden={hidden} "
          f"in_dim={dim} {row['train_seconds']}s", flush=True)
    return row


def sample_3d(n: int, rng: np.random.Generator, lo: int = 0, hi: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """在 [lo,hi) 三位数对里无放回抽 n 个 (a,b)。"""
    span = hi - lo
    codes = rng.choice(span * span, size=n, replace=False)
    return _digits(codes // span + lo), _digits(codes % span + lo)


def values_of(da: np.ndarray, db: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N,3) 数位 -> (a,b,y) 其中 y 为 6 位结果。"""
    a = da[:, 0].astype(np.int64) + 10 * da[:, 1].astype(np.int64) + 100 * da[:, 2].astype(np.int64)
    b = db[:, 0].astype(np.int64) + 10 * db[:, 1].astype(np.int64) + 100 * db[:, 2].astype(np.int64)
    y = np.stack([digits_of(int(x) * int(z)) for x, z in zip(a, b)])
    assert a.min() >= 0 and b.min() >= 0 and int(y.min()) >= 0, "target corruption"
    return a, b, y


def main() -> None:
    t_all = time.perf_counter()
    resume = "--resume" in sys.argv
    long_flag = "--long" in sys.argv or resume
    existing: dict = {}
    if resume and OUT.exists():
        old = json.loads(OUT.read_text(encoding="utf-8"))
        existing = {r["name"]: r for r in old["runs"]}

    results: dict = {
        "config": {"hidden": HIDDEN, "batch": BATCH, "lr": LR, "epochs": EPOCHS, "seed": SEED,
                   "n_heldout": N_HELDOUT, "long_epochs": 150 if long_flag else None,
                   "modes": {"sum": "base64 + 数位对和直方图 171",
                             "outer": "base64 + 数位对和 171 + 数位对外积取值直方图 9x82=738"}},
        "runs": [],
    }

    def add(name: str, fn):
        key = name if name in existing else ALIAS.get(name)
        if key is not None and key in existing:
            row = dict(existing[key])
            print(f"[cached] {name}", flush=True)
            results["runs"].append(row)
        else:
            results["runs"].append(fn())

    # ---------- 特征等价性自检：向量化 == MathCodec ----------
    codec = MathCodec()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    tr = data["mul"]["train"]
    ho = data["mul"]["heldout"]
    rng_chk = np.random.default_rng(0)
    for _ in range(16):
        r = tr[int(rng_chk.integers(0, len(tr)))]
        want = codec.extract(codec.encode(r["a"], "*", r["b"]), mode="pairwise").astype(np.float32)
        got = featurize(_digits(np.array([r["a"]])), _digits(np.array([r["b"]])), mode="sum")[0]
        assert want.shape == got.shape and np.allclose(want, got, atol=1e-6)
    results["feature_parity_check"] = "vectorized == MathCodec.extract(pairwise) on 16 samples (mul)"

    # ---------- 锚点：两位 8000 题（复现 33.7%） ----------
    ytr = np.stack([digits_of(r["result"]) for r in tr])
    yho = np.stack([digits_of(r["result"]) for r in ho])
    dash_tr = _digits(np.array([r["a"] for r in tr])); db_tr = _digits(np.array([r["b"] for r in tr]))
    dash_ho = _digits(np.array([r["a"] for r in ho])); db_ho = _digits(np.array([r["b"] for r in ho]))
    add("mul-2d-8000-sum", lambda: train("mul-2d-8000-sum", dash_tr, db_tr, ytr, dash_ho, db_ho, yho, "sum",
                                         note="anchor: 现有 33.7% 口径（两位 8000 题，sum 特征）"))

    # ---------- 三位数全域：题量 x 特征 ----------
    rng = np.random.default_rng(20261215)
    keep_sets = {}
    for n in (2000, 10000, 100000):
        da, db = sample_3d(n, rng)
        _, _, y = values_of(da, db)
        used = set((int(x) * 1000 + int(z)) for x, z in zip(
            da[:, 0] + 10 * da[:, 1] + 100 * da[:, 2], db[:, 0] + 10 * db[:, 1] + 100 * db[:, 2]))
        picks = []
        while len(picks) < N_HELDOUT:
            for c in rng.integers(0, 1_000_000, size=N_HELDOUT * 2):
                c = int(c)
                if c not in used:
                    used.add(c); picks.append(c)
                    if len(picks) >= N_HELDOUT:
                        break
        ha = np.array([c // 1000 for c in picks]); hb = np.array([c % 1000 for c in picks])
        da_h, db_h = _digits(ha), _digits(hb)
        _, _, y_h = values_of(da_h, db_h)
        keep_sets[n] = (da, db, y, da_h, db_h, y_h)
        for mode in ("sum", "outer"):
            nm = f"mul-3d-{n // 1000}k-{mode}"
            add(nm, lambda nm=nm, da=da, db=db, y=y, da_h=da_h, db_h=db_h, y_h=y_h, mode=mode:
                train(nm, da, db, y, da_h, db_h, y_h, mode,
                      note="三位全域 0..999 随机抽样；heldout 与训练集严格不相交"))

    # ---------- 半区：训练/heldout 只用 a,b<500，另测 500..999 ----------
    print("[half] 半区数据准备 ...", flush=True)
    rng2 = np.random.default_rng(777)
    codes = rng2.choice(500 * 500, size=100000, replace=False)
    da_all, db_all = _digits(codes // 500), _digits(codes % 500)
    _, _, y_all = values_of(da_all, db_all)
    used = np.zeros(500 * 500, bool); used[codes] = True
    free = np.flatnonzero(~used)
    lo_codes = rng2.choice(free, size=N_HELDOUT, replace=False)
    da_l, db_l = _digits(lo_codes // 500), _digits(lo_codes % 500)
    _, _, y_l = values_of(da_l, db_l)
    hcodes = rng2.choice(500 * 500, size=N_HELDOUT, replace=False)
    da_r, db_r = _digits(hcodes // 500 + 500), _digits(hcodes % 500 + 500)
    _, _, y_r = values_of(da_r, db_r)
    extra = {"range_500_999": (da_r, db_r, y_r)}
    half_note = "半区 a,b<500（heldout 从剩余 15 万组合抽、排除训练集）；range=500..999 高位 5..9 未见"
    for n in (2000, 10000, 100000):
        for mode in ("sum", "outer"):
            nm = f"mul-half-{n // 1000}k-{mode}"
            add(nm, lambda nm=nm, n=n, mode=mode:
                train(nm, da_all[:n], db_all[:n], y_all[:n], da_l, db_l, y_l, mode,
                      extra_eval=extra, note=half_note))

    # ---------- 容量检验：全域 10 万题 outer，hidden 192 ----------
    da, db, y, da_h, db_h, y_h = keep_sets[100000]
    add("mul-3d-100k-outer-h192", lambda: train(
        "mul-3d-100k-outer-h192", da, db, y, da_h, db_h, y_h, "outer", hidden=192,
        note="容量检验：hidden 96->192，参数约 2 倍"))

    # ---------- 长训练 150 epochs（多过几遍数据） ----------
    if long_flag:
        for n in (10000, 100000):
            da, db, y, da_h, db_h, y_h = keep_sets[n]
            nm = f"mul-3d-{n // 1000}k-outer-long"
            add(nm, lambda nm=nm, da=da, db=db, y=y, da_h=da_h, db_h=db_h, y_h=y_h:
                train(nm, da, db, y, da_h, db_h, y_h, "outer", epochs=150,
                      note="长训练 150 epochs"))
        add("mul-half-10k-outer-long", lambda: train(
            "mul-half-10k-outer-long", da_all[:10000], db_all[:10000], y_all[:10000],
            da_l, db_l, y_l, "outer", epochs=150, extra_eval=extra, note="半区 1 万题长训练 150 epochs"))

    results["total_seconds"] = round(time.perf_counter() - t_all, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT}  total={results['total_seconds']}s")
    print(f"{'run':<28}{'n':>8}{'mode':>7}{'hid':>5}{'train':>8}{'heldout':>9}")
    for r in results["runs"]:
        print(f"{r['name']:<28}{r['n_train']:>8}{r['mode']:>7}{r['hidden']:>5}"
              f"{r['train_exact']:>8.3f}{r['heldout_exact']:>9.3f}")


if __name__ == "__main__":
    main()
