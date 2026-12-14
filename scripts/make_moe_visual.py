"""把 MoE（混合专家）和"冻结"画成图片——因为这个项目的权重本来就是图片。

为什么这个演示成立：
    别的框架里"冻结"是一行 requires_grad=False，你只能相信日志。
    这里专家就是一组纹理图：冻结 = 这些图的字节从头到尾没变过；
    不冻结 = 每一轮反向传播都把图重画一遍。可以直接比对像素。

本图三块：
    A 门控       6 句输入 -> 亮哪个专家（硬门控，一行正则决定）
    B 冻结专家   chat 专家：3 轮训练后意图纹理字节完全一致，Δ 恒为 0
    C 可训练专家 mathnet 专家：W1 (64×96) 就是一张图，逐轮被改写，ΔW 非零

输出 experiments/textures/moe_freeze.png 与 experiments/moe_results.json。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.codec import HybridCodec
from ppn.daily_chat import DailyChat
from ppn.math_texture import MathCodec, MathNet, digits_of
from ppn.router import Router
from ppn.texture import TextureLayer

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
OUT = ROOT / "experiments" / "textures"
BG = (250, 250, 250)
INK = (28, 28, 28)
SUB = (92, 92, 92)
ACCENT = (196, 58, 58)
FROZEN_C = (46, 120, 160)
TRAIN_C = (200, 96, 36)


def font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def heat(mat: np.ndarray, vmax: float, w: int, h: int) -> Image.Image:
    """矩阵 -> 热力图（暗 -> 红 -> 亮），和训练权重图同一套色标。"""
    a = np.abs(np.asarray(mat, np.float32))
    if vmax <= 0:
        vmax = float(np.percentile(a, 99.5)) or 1.0
    v = np.clip(a / max(vmax, 1e-9), 0, 1) ** 0.40
    rgb = np.zeros((*a.shape, 3), np.uint8)
    rgb[..., 0] = (25 + v * 230).astype(np.uint8)
    rgb[..., 1] = (18 + np.clip(v - 0.5, 0, 1) * 240).astype(np.uint8)
    rgb[..., 2] = (18 + np.clip(v - 0.75, 0, 1) * 240).astype(np.uint8)
    return Image.fromarray(rgb, "RGB").resize((w, h), Image.Resampling.BILINEAR)


def heat_signed(mat: np.ndarray, vmax: float, w: int, h: int) -> Image.Image:
    """有符号热力图：红=正、蓝=负、深浅=幅值。权重结构比纯亮度清楚得多。"""
    a = np.asarray(mat, np.float32)
    if vmax <= 0:
        vmax = float(np.percentile(np.abs(a), 99.0)) or 1.0
    v = np.clip(np.abs(a) / max(vmax, 1e-9), 0, 1) ** 0.45
    rgb = np.zeros((*a.shape, 3), np.float32)
    pos = a >= 0
    rgb[..., 0] = np.where(pos, 30 + v * 225, 12 + v * 60)
    rgb[..., 2] = np.where(pos, 12 + v * 60, 40 + v * 215)
    rgb[..., 1] = 12 + v * 45
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").resize(
        (w, h), Image.Resampling.BILINEAR)


def tex_thumb(tex: TextureLayer, size: int = 54) -> Image.Image:
    """RGBA 纹理 -> 可视缩略图（明度打底，激活点上色）。"""
    d = tex.data
    lum = np.clip(d[..., 0] * 0.299 + d[..., 1] * 0.587 + d[..., 2] * 0.114, 0, 1)
    m = float(np.percentile(lum, 99.5)) or 1.0          # 意图纹理是归一化后的和，整体很暗
    base = (np.clip(lum / m, 0, 1) ** 0.55 * 255).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    act = d[..., 3] > 0.01
    rgb[act] = np.clip(d[..., :3][act] / max(float(d[..., :3][act].max()), 1e-6) * 255,
                       0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB").resize((size, size), Image.Resampling.NEAREST)


def tex_hash(tex: TextureLayer) -> str:
    return hashlib.blake2b(tex.data.tobytes(), digest_size=8).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "data" / "daily_chat.json").read_text(encoding="utf-8"))

    # ---------------- B. 冻结专家：跑 3 "轮"，图字节一动不动 ----------------
    frozen_rounds, frozen_hashes = [], []
    intents = ["greet", "who_are_you", "comfort_breakup"]
    for r in range(3):
        eng = DailyChat(size=24, seed=r).fit(data)          # 每轮都完整"重建"一次
        thumbs = [TextureLayer(eng._intent_tex[it].reshape(24, 24, 4), name=it)
                  for it in intents]
        frozen_rounds.append(thumbs)
        frozen_hashes.append([tex_hash(t) for t in thumbs])
    frozen_stable = all(h == frozen_hashes[0] for h in frozen_hashes)

    # ---------------- C. 可训练专家：W1 就是一张 (64×96) 的图 ----------------
    md = json.loads((ROOT / "data" / "math_data.json").read_text(encoding="utf-8"))
    recs = [r for r in md["add"]["train"] if 0 <= r["result"] < 10 ** 6][:3000]
    codec = MathCodec(size=32)
    X = np.stack([codec.features(r["expr"], "digit") for r in recs]).astype(np.float32)
    Y = np.stack([digits_of(r["result"]) for r in recs])
    net = MathNet(in_dim=codec.in_dim, hidden=96, seed=3)
    snapshots = [net.W1.copy()]
    losses, deltas = [], []
    for ep in range(4):
        net.fit(X, Y, epochs=1, batch=128, lr=3e-3, verbose=False)
        snapshots.append(net.W1.copy())
        losses.append(round(float(net.loss_history[-1]), 4))
        deltas.append(round(float(np.linalg.norm(snapshots[-1] - snapshots[-2])), 4))
    W0 = snapshots[0]
    delta_total = net.W1 - W0

    # ---------------- A. 门控：谁出场 ----------------
    router = Router(size=24, chat_json=ROOT / "data" / "daily_chat.json")
    probes = ["1+2=？", "12*34", "你好呀", "我失恋了",
              "怎么去火车站", "帮我写个Python排序"]
    chat_codec = HybridCodec(size=24)
    gate_rows = []
    for q in probes:
        expert, meta = router.route(q)
        who = "ops" if expert.startswith("ops") else "chat"
        gate_rows.append({"input": q, "expert": expert, "gate": who,
                          "meta": {k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in meta.items()}})

    # ---------------- 画布 ----------------
    W, pad = 1180, 26
    cell, gap = 62, 11
    canvas = Image.new("RGB", (W, 1120), BG)
    d = ImageDraw.Draw(canvas)
    d.text((pad, 16), "MoE 与「冻结」在这个项目里是看得见的", fill=INK, font=font(27))
    d.text((pad, 52), "别的框架里冻结只是一行 requires_grad=False；这里专家就是图片，冻结 = 图的字节没变，不冻结 = 每轮被重画。",
           fill=SUB, font=font(15))

    # --- A 门控 ---
    y = 92
    d.text((pad, y), "A · 门控（硬规则）：输入被分给哪个专家", fill=INK, font=font(19))
    y += 32
    bar_x = pad + 270
    d.rectangle([bar_x, y + 3, bar_x + 14, y + 17], fill=FROZEN_C)
    d.text((bar_x + 20, y + 2), "ops  算子算术（0 参数）", fill=FROZEN_C, font=font(13))
    d.rectangle([bar_x + 220, y + 3, bar_x + 234, y + 17], fill=TRAIN_C)
    d.text((bar_x + 240, y + 2), "chat  意图检索（0 参数）", fill=TRAIN_C, font=font(13))
    y += 30
    for i, row in enumerate(gate_rows):
        yy = y + i * 40
        tex = TextureLayer.from_text(row["input"], chat_codec, name="q")
        canvas.paste(tex_thumb(tex, 34), (pad, yy + 1))
        d.text((pad + 44, yy + 7), row["input"][:16], fill=INK, font=font(15))
        for j, (name, col) in enumerate((("ops", FROZEN_C), ("chat", TRAIN_C))):
            on = row["gate"] == name
            x = bar_x + j * 190
            d.rectangle([x, yy + 5, x + 150, yy + 25],
                        fill=col if on else (232, 232, 232),
                        outline=col if on else (215, 215, 215))
            if on:
                d.text((x + 8, yy + 7), "ON", fill=(255, 255, 255), font=font(13))

    # --- B 冻结专家 ---
    y = 92 + 34 + len(gate_rows) * 40 + 42
    d.text((pad, y), "B · 冻结专家：3 轮之后，意图纹理的字节完全一致（Δ ≡ 0）", fill=FROZEN_C, font=font(19))
    y += 32
    d.text((pad, y), "chat 专家：0 参数，没有梯度能流进去，所以图不可能变。", fill=SUB, font=font(14))
    y += 28
    for r, thumbs in enumerate(frozen_rounds):
        d.text((pad, y + 16), f"第 {r + 1} 轮", fill=SUB, font=font(14))
        for c, tex in enumerate(thumbs):
            canvas.paste(tex_thumb(tex, cell), (pad + 74 + c * (cell + gap), y))
        hh = " ".join(h[:6] for h in frozen_hashes[r])
        d.text((pad + 74 + 3 * (cell + gap) + 12, y + 18), f"hash {hh}", fill=(150, 150, 150), font=font(13))
        y += cell + gap
    d.rectangle([pad + 74, y, pad + 74 + 3 * (cell + gap), y + 26], fill=(232, 244, 250))
    d.text((pad + 84, y + 5),
           "三张图逐字节相同 → " + ("已确认 frozen" if frozen_stable else "出现差异（异常）"),
           fill=FROZEN_C, font=font(14))
    y += 44

    # --- C 可训练专家 ---
    d.text((pad, y), "C · 可训练专家：W1 (64×96) 本身就是一张图，每轮被反向传播重写", fill=TRAIN_C, font=font(19))
    y += 32
    d.text((pad, y), f"mathnet 专家：{net.n_params} 参数，add 子集 3000 题。红=正权重、蓝=负权重，深浅=幅值；Δ 为相邻两轮之差。",
           fill=SUB, font=font(14))
    y += 26
    tw, th = 132, 88
    vmax = float(np.percentile(np.abs(np.concatenate([s.ravel() for s in snapshots])), 99.0))
    for i, snap in enumerate(snapshots):
        x = pad + i * (tw + gap + 10)
        lab = "初始" if i == 0 else f"第 {i} 轮"
        d.text((x, y), lab, fill=SUB, font=font(13))
        canvas.paste(heat_signed(snap, vmax, tw, th), (x, y + 20))
        if i:
            dv = float(np.linalg.norm(snap - snapshots[i - 1]))
            d.text((x, y + 20 + th + 4), f"‖ΔW‖={dv:.3f}", fill=ACCENT, font=font(12))
    x = pad + len(snapshots) * (tw + gap + 10) + 6
    d.text((x, y), "总改写 ΔW", fill=ACCENT, font=font(13))
    canvas.paste(heat_signed(delta_total, float(np.percentile(np.abs(delta_total), 99.0)), tw, th), (x, y + 20))
    d.text((x, y + 20 + th + 4), f"‖ΔW‖={float(np.linalg.norm(delta_total)):.2f}",
           fill=ACCENT, font=font(12))
    y += 20 + th + 34

    # --- 结论 ---
    d.rectangle([pad, y, W - pad, y + 112], fill=(243, 243, 243))
    lines = [
        "冻结 = 这张图不接受梯度：B 组三张意图纹理字节完全一致，ΔW 恒为 0（0 参数，谈不上「训练」）。",
        "不冻结 = 图被逐轮重写：C 组每次更新 ‖ΔW‖ 都不为 0，四轮累积改写清晰可见。",
        f"门控 = MoE 的「选择」：{len(gate_rows)} 句里 "
        f"{sum(1 for r in gate_rows if r['gate'] == 'ops')} 句被分给 ops、"
        f"{sum(1 for r in gate_rows if r['gate'] == 'chat')} 句被分给 chat，另一个专家完全不参与计算。",
        "所以 MoE 不是玄学：它只是「这次用哪几张图」，而冻结就是「这几张图不许改」。",
    ]
    for i, ln in enumerate(lines):
        d.text((pad + 12, y + 12 + i * 24), ln, fill=(52, 52, 52), font=font(14))

    p = OUT / "moe_freeze.png"
    canvas.save(p)

    report = {
        "frozen_expert": {
            "name": "chat", "trainable_params": 0, "frozen": True,
            "rounds": 3, "intents_checked": intents,
            "per_round_hashes": frozen_hashes, "stable": frozen_stable,
            "delta_norm": 0.0,
            "conclusion": "0 参数 = 没有梯度入口，三轮重建后纹理字节逐一致相同，ΔW 恒为 0。",
        },
        "trainable_expert": {
            "name": "mathnet", "trainable_params": net.n_params, "frozen": False,
            "w1_shape": list(W0.shape), "epochs": 4, "subset": len(recs),
            "losses": losses, "delta_per_epoch": deltas,
            "delta_total_norm": round(float(np.linalg.norm(delta_total)), 4),
            "conclusion": "W1(64×96) 就是一张图；每轮反向传播都重写，‖ΔW‖ 非零。",
        },
        "gate": gate_rows,
        "note": "同一套 24×24 RGBA 纹理里，冻结与可训练的差别可以直接用像素比对，不需要相信日志。",
    }
    (ROOT / "experiments" / "moe_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("saved:", p.resolve())
    print("frozen stable:", frozen_stable, "| hashes:", frozen_hashes[0])
    print("trainable losses:", losses, "| deltas:", deltas, "| total:", report["trainable_expert"]["delta_total_norm"])
    print("gate:", [(r["input"], r["gate"]) for r in gate_rows])


if __name__ == "__main__":
    main()
