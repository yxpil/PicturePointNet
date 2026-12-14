"""把神经网络训练直接画成图片——最终直观版。

读出层 W1 形状 (6912, 36)：36 个隐藏神经元，每个神经元 6912 个权重。
6912 = 96 x 72，所以每个神经元本就可摊成一张 96x72 的权重图片。

本脚本展示 6 个神经元的四张图：
  训练前 |W| / 训练后 |W| / 训练改写量 |ΔW| / 反向传播梯度 |dW|
统一热力色标（暗->红->亮），让"训练如何重写神经元"一眼可见。
输出 experiments/textures/training_weights.png。
"""
import sys
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppn.qa_hybrid import HybridQA, TextureReadout

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
OUT = ROOT / "experiments" / "textures"
RH, RW = 96, 72          # 96*72 = 6912 = 每个神经元的权重数


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def heat_img(vec, vmax, S=150):
    """6912 维权重 -> 96x72 热力图（暗->红->亮）。"""
    a = np.abs(np.asarray(vec, np.float32).reshape(RH, RW))
    v = np.clip(a / max(vmax, 1e-9), 0, 1) ** 0.45   # gamma 提亮暗部
    rgb = np.zeros((RH, RW, 3), np.uint8)
    rgb[..., 0] = (25 + v * 230).astype(np.uint8)
    rgb[..., 1] = (18 + np.clip(v - 0.5, 0, 1) * 240).astype(np.uint8)
    rgb[..., 2] = (18 + np.clip(v - 0.75, 0, 1) * 240).astype(np.uint8)
    return Image.fromarray(rgb, "RGB").resize((S, S), Image.Resampling.BILINEAR)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = json.loads((ROOT / "data" / "qa_pairs.json").read_text(encoding="utf-8"))["train"][:200]

    hq = HybridQA(size=24, hidden=36, seed=7)
    rng = np.random.default_rng(42)
    q_vecs = np.stack([hq._q_vec(p["q"], hq.codec) for p in pairs])
    a_vecs = np.stack([hq._q_vec(p["a"], hq.codec) for p in pairs])
    scale = float(np.std(np.concatenate([q_vecs, a_vecs]))) + 1e-6
    q_vecs, a_vecs = q_vecs / scale, a_vecs / scale
    dim = hq._pair_vec(q_vecs[0], a_vecs[0]).shape[0]
    ro = TextureReadout(dim, 36, seed=7)

    W_before = ro.W1.copy()
    last_grad = np.zeros_like(ro.W1)
    losses = []
    EPOCHS, LR, NEG = 12, 0.08, 4
    n = len(pairs)

    for ep in range(EPOCHS):
        order = rng.permutation(n)
        tot, seen = 0.0, 0
        for start in range(0, n, 16):
            batch = order[start:start + 16]
            W1g = np.zeros_like(ro.W1); b1g = np.zeros_like(ro.b1)
            w2g = np.zeros_like(ro.w2); b2g = np.float32(0.0)
            for idx in batch:
                cand = [idx] + [int(rng.integers(0, n)) for _ in range(NEG)]
                xs = np.stack([hq._pair_vec(q_vecs[idx], a_vecs[j]) for j in cand])
                scores = np.array([ro.forward(x, cache=False) for x in xs], np.float32)
                scores -= scores.max()
                probs = np.exp(scores) / np.exp(scores).sum()
                tot += float(-np.log(probs[0] + 1e-8)); seen += 1
                ds = probs.copy(); ds[0] -= 1.0
                for j, x in enumerate(xs):
                    ro.forward(x, cache=True); _, z = ro._cache
                    g = np.float32(ds[j]); b2g += g; w2g += g * z
                    dz = (g * ro.w2) * (z > 0)
                    W1g += np.outer(x, dz); b1g += dz
            last_grad = W1g / max(len(batch), 1)
            inv = 1.0 / max(len(batch), 1)
            ro.W1 -= LR * W1g * inv; ro.b1 -= LR * b1g * inv
            ro.w2 -= LR * w2g * inv; ro.b2 -= LR * b2g * inv
        losses.append(tot / max(seen, 1))

    W_after = ro.W1.copy()
    delta = W_after - W_before
    vmax_w = float(np.abs(np.concatenate([W_before.ravel(), W_after.ravel()])).max())
    vmax_d = float(np.abs(delta).max())
    vmax_g = float(np.percentile(np.abs(last_grad), 99.5))  # 抗离群值

    S, cols, gap, label_h = 138, 6, 16, 42
    row_h = S + label_h + gap
    title_h = 84
    rows = [
        ("① 训练前：随机初始化的神经元", W_before, vmax_w),
        ("② 训练后：反向传播改写后的神经元", W_after, vmax_w),
        ("③ 训练改写量 |ΔW| = 后 − 前", delta, vmax_d),
        ("④ 反向传播梯度 dW（最后一次更新）", last_grad, vmax_g),
    ]
    W = gap + cols * (S + gap)
    H = title_h + len(rows) * row_h + 36
    canvas = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    d.text((gap, 8), "神经网络训练出的图片：每个神经元 = 一张 96×72 权重图", fill=(20, 20, 20), font=font(26))
    d.text((gap, 42), "W1 (6912×36) = 36 个神经元 × 6912 权重；6912 = 96×72。亮度 = |权重|，暗→红→亮。下图为前 6 个神经元。",
           fill=(90, 90, 90), font=font(15))

    for r, (lab, mat, vmax) in enumerate(rows):
        y = title_h + r * row_h
        d.text((gap, y), lab, fill=(30, 30, 30), font=font(18))
        for c in range(cols):
            x = gap + c * (S + gap)
            im = heat_img(mat[:, c], vmax, S)
            canvas.paste(im, (x, y + label_h - 6))
            d.text((x + 4, y + label_h + S - 4), f"N{c}", fill=(110, 110, 110), font=font(13))

    base = H - 18
    d.text((gap, base - 4), "loss", fill=(80, 80, 80), font=font(14))
    lx = gap + 44
    lo, hi = min(losses), max(losses); span = max(hi - lo, 1e-6)
    pts = [(lx + i * 18, base - int((hi - v) / span * 18)) for i, v in enumerate(losses)]
    d.line(pts, fill=(200, 60, 60), width=2)
    d.text((lx + len(losses) * 18 + 10, base - 16), f"{losses[0]:.3f} → {losses[-1]:.3f}",
           fill=(150, 60, 60), font=font(14))

    p = OUT / "training_weights.png"
    canvas.save(p)
    print("saved:", p.resolve())
    print("loss:", [round(x, 4) for x in losses])
    print("W1 delta L2:", round(float(np.linalg.norm(delta)), 4))
    print("grad L2:", round(float(np.linalg.norm(last_grad)), 6))
    (OUT / "training_stats.json").write_text(json.dumps({
        "epochs": EPOCHS, "lr": LR, "pairs": len(pairs), "hidden": 36,
        "losses": [round(x, 4) for x in losses],
        "w1_delta_l2": float(np.linalg.norm(delta)),
        "grad_l2": float(np.linalg.norm(last_grad)),
        "w1_shape": list(W_before.shape),
        "explanation": "W1(6912×36): 36 个隐藏神经元，每个 6912 权重 = 96×72 权重图。行①随机初始化，行②反向传播训练后，行③改写量，行④梯度。亮度=|权重|。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
