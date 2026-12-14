"""「跳过训练能否自主启发」可视化：leave-one-op-out 柱状 + few-shot 曲线。

读取 experiments/skip_results.json，输出 experiments/textures/skip_inspire.png。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "textures" / "skip_inspire.png"
RES = ROOT / "experiments" / "skip_results.json"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (196, 62, 62)
BLUE = (40, 94, 172)
GREY = (186, 190, 198)
GRID = (228, 228, 232)

OPS = ["add", "sub", "mul", "div"]
LABEL = {"add": "加法 +", "sub": "减法 −", "mul": "乘法 ×", "div": "除法 ÷"}


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def main() -> None:
    data = json.loads(RES.read_text(encoding="utf-8"))
    loo = data["leave_one_op_out"]
    fs = data["few_shot"]

    W, H, pad = 1180, 890, 28
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    d.text((pad, 16), "跳过一些训练：模型能「自主启发」没教过的吗？", fill=INK, font=font(27))
    d.text((pad, 52),
           "网络只学到被画出来的关系。没画过的运算符 / 比例太小的样本，启发不出来——这一页把边界钉死。",
           fill=DIM, font=font(15))

    # ---------------- A. leave-one-op-out ----------------
    y = 96
    d.text((pad, y), "A · 跳过一种运算：训练另外三种，测被跳过的那种 heldout", fill=INK, font=font(19))
    d.text((pad, y + 28),
           "成对关系特征（pairwise，235 维）下：全量训练 vs 跳过后。柱顶为整题正确率。",
           fill=DIM, font=font(14))
    y += 58

    chart_x, chart_w = pad + 8, 640
    chart_y, chart_h = y, 190
    d.rectangle([chart_x, chart_y, chart_x + chart_w, chart_y + chart_h], outline=GRID)
    for gy in range(0, 5):
        yy = chart_y + chart_h - int(chart_h * gy / 4)
        d.line([chart_x, yy, chart_x + chart_w, yy], fill=GRID)
        d.text((chart_x - 34, yy - 8), f"{gy * 25}%", fill=DIM, font=font(12))

    group_w = chart_w // 4
    bw = 42
    for i, op in enumerate(OPS):
        r = loo[op]["pairwise"]
        full = r.get("full_train_target_heldout") or 0.0
        skip = r["target_heldout"]
        gx = chart_x + i * group_w
        for j, (val, col, label) in enumerate((
                (full, BLUE, f"{full * 100:.1f}%"),
                (skip, RED, f"{skip * 100:.1f}%"))):
            bx = gx + 28 + j * (bw + 8)
            bh = max(2, int(chart_h * val))
            d.rectangle([bx, chart_y + chart_h - bh, bx + bw, chart_y + chart_h], fill=col)
            d.text((bx + 2, chart_y + chart_h - bh - 16), label, fill=col, font=font(12))
        d.text((gx + 34, chart_y + chart_h + 8), LABEL[op], fill=INK, font=font(15))
        d.text((gx + 22, chart_y + chart_h + 30),
               f"见过: {r['seen_ops_heldout_mean'] * 100:.0f}%", fill=DIM, font=font(12))

    # 图例
    lx = chart_x + chart_w + 36
    ly = chart_y + 6
    d.rectangle([lx, ly + 4, lx + 14, ly + 18], fill=BLUE)
    d.text((lx + 22, ly + 2), "全量四则都训练（对照）", fill=INK, font=font(14))
    d.rectangle([lx, ly + 32, lx + 14, ly + 46], fill=RED)
    d.text((lx + 22, ly + 30), "跳过该运算后 heldout", fill=INK, font=font(14))
    d.text((lx, ly + 76), "核心读数", fill=INK, font=font(15))
    lines = [
        "被跳过的运算：heldout 0.4%–1.6%",
        "≈ 随机，等于没学会。",
        "",
        "同一模型在见过的三种运算上",
        "heldout 平均 52%–87%：",
        "训练本身没有坏。",
        "",
        "→ 乘除不会从加减「自动长出来」，",
        "   没画出来的规则就学不到。",
    ]
    for i, ln in enumerate(lines):
        d.text((lx, ly + 102 + i * 22), ln, fill=DIM if ln.startswith(("同一", "heldout", "训练", "≈")) else INK,
               font=font(14))
    y = chart_y + chart_h + 66

    # ---------------- B. few-shot curve ----------------
    d.text((pad, y), "B · 跳过大半样本：只给一小部分训练题，heldout 还剩多少", fill=INK, font=font(19))
    d.text((pad, y + 28), "成对特征，epochs=40；横轴为训练样本量（对数刻度），纵轴为 heldout 整题正确率。",
           fill=DIM, font=font(14))
    y += 60

    px, pw, ph = pad + 70, 480, 210
    d.rectangle([px, y, px + pw, y + ph], outline=GRID)
    for gy in range(0, 5):
        yy = y + ph - int(ph * gy / 4)
        d.line([px, yy, px + pw, yy], fill=GRID)
        d.text((px - 46, yy - 8), f"{gy * 25}%", fill=DIM, font=font(12))

    ns = [r["n"] for r in fs["add"]]
    import math
    lo_n, hi_n = math.log10(60), math.log10(9000)

    def xpos(n: int) -> int:
        return px + int((math.log10(n) - lo_n) / (hi_n - lo_n) * pw)

    for n in [80, 400, 800, 2000, 4000, 8000]:
        xx = xpos(n)
        d.line([xx, y + ph, xx, y + ph + 5], fill=DIM)
        d.text((xx - 14, y + ph + 8), f"{n}", fill=DIM, font=font(12))
    d.text((px + pw // 2 - 42, y + ph + 28), "训练样本量 n", fill=DIM, font=font(13))

    for op, col, name in (("add", GREEN, "加法 +"), ("mul", BLUE, "乘法 ×")):
        pts = [(xpos(r["n"]), y + ph - int(ph * r["test_exact"])) for r in fs[op]]
        d.line(pts, fill=col, width=3)
        for (xx, yy), r in zip(pts, fs[op]):
            d.ellipse([xx - 4, yy - 4, xx + 4, yy + 4], fill=col)
            if r["frac"] in (0.01, 0.05, 0.10, 0.25, 1.00):
                d.text((xx - 14, yy - 20), f"{r['test_exact'] * 100:.0f}", fill=col, font=font(12))

    lx = px + pw + 36
    ly = y + 4
    d.rectangle([lx, ly + 4, lx + 14, ly + 18], fill=GREEN)
    d.text((lx + 22, ly + 2), "加法 +（学得会）", fill=INK, font=font(14))
    d.rectangle([lx, ly + 32, lx + 14, ly + 46], fill=BLUE)
    d.text((lx + 22, ly + 30), "乘法 ×（只能背）", fill=INK, font=font(14))

    add_rows = {r["n"]: r["test_exact"] for r in fs["add"]}
    mul_rows = {r["n"]: r["test_exact"] for r in fs["mul"]}
    lines = [
        "加法的启发曲线有阈值：",
        f"  80 题 → {add_rows.get(80, 0) * 100:.0f}%   400 题 → {add_rows.get(400, 0) * 100:.0f}%",
        f"  800 题 → {add_rows.get(800, 0) * 100:.0f}%   2000 题 → {add_rows.get(2000, 0) * 100:.0f}%（到顶）",
        "",
        "乘法给满 8000 题也只有：",
        f"  {mul_rows.get(8000, 0) * 100:.1f}%",
        "",
        "→ 样本量帮得了能表示的关系；",
        "   表示不出来的，加样本也白搭。",
    ]
    for i, ln in enumerate(lines):
        col = INK if not ln.startswith(("→", "   出", "   ")) else DIM
        d.text((lx, ly + 76 + i * 22), ln, fill=col, font=font(14))
    y = y + ph + 82

    # ---------------- 底部结论 ----------------
    d.rectangle([pad, y, W - pad, y + 74], fill=(243, 243, 243))
    d.text((pad + 14, y + 10),
           "结论：自主启发 = 编码已经覆盖的关系 + 足够样本。跳过运算符 → 0%；样本太少 → 0%–67%；",
           fill=INK, font=font(15))
    d.text((pad + 14, y + 38),
           "编码不支持的运算（乘法），给满 8000 题也停在 33.7%。想让它会算，得把关系本身画出来（math_ops）。",
           fill=DIM, font=font(14))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print("written:", OUT)


if __name__ == "__main__":
    main()
