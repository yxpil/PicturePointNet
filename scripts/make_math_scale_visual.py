"""生成乘法题量实验图：heldout 随题量（2千/1万/10万）的曲线 + 外积关系特征解剖 + 结论。

读 experiments/math_scale_results.json，写 experiments/textures/math_scale.png。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "math_scale_results.json"
OUT = ROOT / "experiments" / "textures" / "math_scale.png"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREY = (225, 225, 230)
RED = (196, 62, 62)
BLUE = (40, 94, 172)
GREEN = (36, 132, 82)
GOLD = (176, 110, 24)
SLATE = (104, 112, 128)


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def wrap(d: ImageDraw.ImageDraw, txt: str, f, max_w: int) -> list[str]:
    out, line = [], ""
    for ch in txt:
        if d.textlength(line + ch, font=f) > max_w:
            out.append(line)
            line = ch
        else:
            line += ch
    out.append(line)
    return out


def main() -> None:
    res = json.loads(RES.read_text(encoding="utf-8"))
    rows = {r["name"]: r for r in res["runs"]}

    def ho(name: str) -> float:
        return rows[name]["heldout_exact"]

    W, H = 1180, 872
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_title, f_sub, f_h, f_body, f_small, f_tiny = (
        font(26), font(13), font(17), font(13), font(12), font(11))

    # ================= 标题 =================
    d.text((28, 14), "乘法：题量从 8 千堆到 10 万，模型学会建立关系了吗？", fill=INK, font=f_title)
    d.text((28, 50), "三位数乘法 0–999（100 万种组合）· heldout = 4000 道与训练集严格不相交的新题 · "
                     "MathNet 96 隐藏 / batch 128 / lr 3e-3 / 40 epochs（长训练 150）",
           fill=DIM, font=f_sub)

    # ================= 左：题量曲线 =================
    x0, x1 = 76, 630
    y0, y1 = 162, 520
    n_lo, n_hi = 2000, 100000

    def xpos(n: float) -> float:
        t = (math.log10(n) - math.log10(n_lo)) / (math.log10(n_hi) - math.log10(n_lo))
        return x0 + t * (x1 - x0)

    def ypos(v: float) -> float:
        return y1 - v * (y1 - y0)

    d.text((x0, 84), "heldout 整题全对率（训练里没出现过的题）", fill=INK, font=f_h)

    # 图例（两行，占左栏）
    legend = [
        (x0, 112, SLATE, "sum 特征（数位对的和）", "line"),
        (x0 + 250, 112, BLUE, "outer 特征（+外积取值）", "line"),
        (x0, 134, GREEN, "outer 长训练 150ep", "dash"),
        (x0 + 250, 134, RED, "两位 8000 题锚点", "ring"),
    ]
    for lx, ly, col, lab, style in legend:
        if style == "ring":
            d.ellipse([lx, ly + 3, lx + 10, ly + 13], fill=BG, outline=col, width=3)
        elif style == "dash":
            d.line([(lx, ly + 8), (lx + 6, ly + 8)], fill=col, width=2)
            d.line([(lx + 10, ly + 8), (lx + 16, ly + 8)], fill=col, width=2)
        else:
            d.line([(lx, ly + 8), (lx + 18, ly + 8)], fill=col, width=3)
        d.text((lx + 24, ly), lab, fill=DIM, font=f_small)

    # 网格
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = ypos(tick)
        d.line([(x0, yy), (x1, yy)], fill=GREY, width=1)
        d.text((x0 - 44, yy - 8), f"{int(tick * 100)}%", fill=DIM, font=f_small)
    for n, lab in ((2000, "2 千"), (10000, "1 万"), (100000, "10 万")):
        xx = xpos(n)
        d.line([(xx, y0), (xx, y1)], fill=(238, 238, 242), width=1)
        d.text((xx - 14, y1 + 8), lab, fill=INK, font=f_body)
    d.text((x1 - 74, y1 + 30), "训练题量（对数轴）", fill=DIM, font=f_small)

    def series(names, color, dashed=False, label_at: dict | None = None):
        pts = [(xpos(rows[n]["n_train"]), ypos(rows[n]["heldout_exact"]),
                rows[n]["heldout_exact"], n) for n in names if n in rows]
        for i in range(len(pts) - 1):
            (xa, ya, _, _), (xb, yb, _, _) = pts[i], pts[i + 1]
            if dashed:
                steps = 16
                for k in range(0, steps, 2):
                    f0, f1 = k / steps, (k + 1) / steps
                    d.line([(xa + (xb - xa) * f0, ya + (yb - ya) * f0),
                            (xa + (xb - xa) * f1, ya + (yb - ya) * f1)], fill=color, width=2)
            else:
                d.line([(xa, ya), (xb, yb)], fill=color, width=3)
        for xa, ya, v, n in pts:
            d.ellipse([xa - 5, ya - 5, xa + 5, ya + 5], fill=BG, outline=color, width=3)
            if label_at and n in label_at:
                dx, dy = label_at[n]
                d.text((xa + dx, ya + dy), f"{v * 100:.1f}%", fill=color, font=f_small)

    # 2 千 / 1 万 的四个点都贴着 0 线，只标 10 万端点，避免互相压字
    series(["mul-3d-2k-sum", "mul-3d-10k-sum", "mul-3d-100k-sum"], SLATE, dashed=True,
           label_at={"mul-3d-100k-sum": (-52, -8)})
    series(["mul-3d-2k-outer", "mul-3d-10k-outer", "mul-3d-100k-outer"], BLUE,
           label_at={"mul-3d-100k-outer": (-52, -8)})
    series(["mul-3d-10k-outer-long", "mul-3d-100k-outer-long"], GREEN, dashed=True,
           label_at={"mul-3d-100k-outer-long": (-78, -22)})

    # h192 @100k 40ep
    xh, yh = xpos(100000), ypos(ho("mul-3d-100k-outer-h192"))
    d.ellipse([xh - 5, yh - 5, xh + 5, yh + 5], fill=BG, outline=GOLD, width=3)
    d.text((xh - 174, yh - 8), f"h192 40ep {ho('mul-3d-100k-outer-h192') * 100:.1f}%", fill=GOLD, font=f_small)
    d.line([(xh - 14, yh), (xh - 7, yh)], fill=GOLD, width=1)

    # 锚点：两位 8000 题
    xa, ya = xpos(8000), ypos(ho("mul-2d-8000-sum"))
    d.ellipse([xa - 5, ya - 5, xa + 5, ya + 5], fill=BG, outline=RED, width=3)
    d.text((xa - 122, ya + 10), f"两位 8000 题：{ho('mul-2d-8000-sum') * 100:.1f}%", fill=RED, font=f_small)

    d.text((x0 + 8, y0 + 6), "注：2 千 / 1 万的 sum、outer 四点都 < 0.5%，挤在 0 线上", fill=DIM, font=f_tiny)

    # ================= 右：外积关系特征解剖 =================
    rx = 672
    d.text((rx, 84), "outer 特征 = 把外积图摊平给模型看", fill=INK, font=f_h)
    d.text((rx, 112), "123 × 456 的 3×3 部分积图（数位低位在前）", fill=DIM, font=f_small)

    a_dig = [3, 2, 1]
    b_dig = [6, 5, 4]
    cell, gap = 44, 6
    cx, cy = rx + 46, 206
    for j, bd in enumerate(b_dig):
        d.text((cx + j * (cell + gap) + cell // 2 - 4, 164), str(bd), fill=BLUE, font=f_body)
    d.text((cx + 3 * (cell + gap) + 2, 166), "← b 的数位", fill=DIM, font=f_small)
    d.text((rx, 164), "a", fill=GREEN, font=f_body)
    d.text((rx + 2, 184), "数位", fill=GREEN, font=f_small)
    for i, ad in enumerate(a_dig):
        d.text((rx + 24, cy + i * (cell + gap) + cell // 2 - 10), str(ad), fill=GREEN, font=f_body)
        for j, bd in enumerate(b_dig):
            v = ad * bd
            tt = v / 81.0
            col = (int(250 - 30 * tt), int(236 - 124 * tt), int(205 - 150 * tt))
            xx = cx + j * (cell + gap)
            yy = cy + i * (cell + gap)
            d.rounded_rectangle([xx, yy, xx + cell, yy + cell], radius=6, fill=col, outline=(236, 228, 210))
            d.text((xx + cell // 2 - 11, yy + cell // 2 - 12), f"{v}", fill=INK, font=f_body)

    ty = cy + 3 * (cell + gap) + 12
    d.text((rx, ty), "对角折叠 → 进位（算法由 math_ops 零参数完成）", fill=INK, font=f_body)
    folds = [
        "斜线 0: 3×6 = 18",
        "斜线 1: 3×5 + 2×6 = 27",
        "斜线 2: 3×4 + 2×5 + 1×6 = 28",
        "斜线 3: 2×4 + 1×5 = 13",
        "斜线 4: 1×4 = 4",
    ]
    for k, t in enumerate(folds):
        d.text((rx + 4, ty + 24 + k * 19), t, fill=DIM, font=f_small)
    d.text((rx + 4, ty + 24 + 5 * 19 + 2), "18,27,28,13,4 → 满十进一 → 56088", fill=INK, font=f_small)
    d.text((rx + 4, ty + 24 + 5 * 19 + 24), "outer 特征：9 个数位对，各自把 a_i·b_j 的取值（0..81）", fill=INK, font=f_small)
    d.text((rx + 4, ty + 24 + 5 * 19 + 42), "one-hot 成 82 维 → 9×82 = 738 维。模型不必自己背 9×9 乘法表。", fill=DIM, font=f_small)

    # ================= 下：结论 =================
    by = 606
    d.line([(28, by - 16), (W - 28, by - 16)], fill=GREY, width=1)
    d.text((28, by), "读数与结论", fill=INK, font=f_h)

    got = lambda n: ho(n) * 100  # noqa: E731
    t10 = rows["mul-3d-10k-outer-long"]["train_exact"] * 100
    bullets = [
        ("1", f"题量过阈值：三位随机题 sum 特征 2 千 {got('mul-3d-2k-sum'):.1f}% / 1 万 {got('mul-3d-10k-sum'):.1f}% / "
              f"10 万 {got('mul-3d-100k-sum'):.1f}%（训练 {rows['mul-3d-100k-sum']['train_exact'] * 100:.1f}%）。"
              f"1 万题 40ep 训练集都只对 {rows['mul-3d-10k-sum']['train_exact'] * 100:.1f}%；outer + 150ep 训练 65.0% 但 heldout 仍 0.4% —— 见过才会做。"),
        ("2", f"关系特征决定上限：同是 10 万题 40ep，outer 特征 {got('mul-3d-100k-outer'):.1f}% vs sum {got('mul-3d-100k-sum'):.1f}%；"
              f"outer 长训练 150ep → {got('mul-3d-100k-outer-long'):.1f}%（训练 {rows['mul-3d-100k-outer-long']['train_exact'] * 100:.1f}%）。"
              f"1 万题哪怕 150ep 也只有 {got('mul-3d-10k-outer-long'):.1f}% —— 题量和关系表示缺一不可。"),
        ("3", f"容量是第二个瓶颈：10 万题 outer 只把 hidden 从 96 加到 192（40ep），heldout 从 "
              f"{got('mul-3d-100k-outer'):.1f}% 跳到 {got('mul-3d-100k-outer-h192'):.1f}%"
              f"（{rows['mul-3d-100k-outer-h192']['trainable_params']:,} 参数），逼近 96 宽长训练的 88.6%。"),
        ("4", "半区（a,b<500）：10 万题 outer heldout 87.2%（与全域 88.6% 一致）；换到从未见过的 500–999 整题 0%，"
              "但个位 99.9%、十位 97.6% 仍对 —— 低端数位关系迁移了，没见过的百位乘法表学不到。"),
    ]
    yy = by + 30
    for idx, txt in bullets:
        lines_out = wrap(d, txt, f_body, W - 110)
        d.ellipse([34, yy + 2, 52, yy + 20], fill=INK)
        d.text((38, yy + 2), idx, fill=BG, font=f_small)
        for li, ln in enumerate(lines_out):
            d.text((64, yy + li * 21), ln, fill=INK, font=f_body)
        yy += 21 * len(lines_out) + 10

    d.text((28, H - 26), "教训：初版 _digits 用 int8，100×百位 溢出把三位真值写坏，整轮结果作废；改 int64 后重跑。"
                          "向量化特征与 MathCodec.extract(pairwise) 逐条核对一致，两位 33.7% 锚点复现。",
           fill=DIM, font=f_tiny)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(f"written: {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {W}x{H})")


if __name__ == "__main__":
    main()
