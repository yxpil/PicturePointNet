"""RGB 惩罚纹理与算错惩罚训练的可视化。

读取 experiments/penalty_results.json，输出 experiments/textures/penalty_rgb.png。
四块：
    A 输入纹理的 RGB 通道语义（MathCodec：R=a、G=b、B=运算符）
    B 惩罚纹理（PenaltyTexture：R=预测、G=真值、B=误差幅度）
    C 算错惩罚训练曲线（mul/pairwise：baseline vs penalty）+ 四则对照 + 强度扫描
    D 结论
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.math_texture import MathCodec
from ppn.penalty import PenaltyTexture

OUT = ROOT / "experiments" / "textures" / "penalty_rgb.png"
RES = ROOT / "experiments" / "penalty_results.json"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (40, 140, 86)
RED = (198, 62, 62)
BLUE = (46, 92, 180)
GRID = (228, 228, 232)

OPS = ["add", "sub", "mul", "div"]
LABEL = {"add": "加法 +", "sub": "减法 −", "mul": "乘法 ×", "div": "除法 ÷"}


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def tex_image(tex: np.ndarray, w: int, h: int | None = None,
              dark: bool = False) -> Image.Image:
    """RGBA 纹理 -> 放大图（无激活处填浅灰；dark=True 时填黑底，惩罚罚单更醒目）。"""
    if h is None:
        h = w
    rgb = (np.clip(tex[..., :3], 0, 1) * 255).astype(np.uint8)
    a = np.clip(tex[..., 3], 0, 1)[..., None]
    back = np.array([14, 14, 18], np.float32) if dark else np.array([243, 243, 243], np.float32)
    canvas = (1.0 - a) * back + a * rgb.astype(np.float32)
    img = Image.fromarray(canvas.astype(np.uint8), "RGB")
    return img.resize((w, h), Image.Resampling.NEAREST)


def chan_image(tex: np.ndarray, ch: int, w: int, h: int, tint) -> Image.Image:
    """单通道 -> 灰度（tint 给该通道上色，便于一眼区分 R/G/B）。"""
    v = np.clip(tex[..., ch], 0, 1).astype(np.float32)
    t = np.array(tint, np.float32)
    rgb = ((1.0 - v[..., None]) * 245 + v[..., None] * t).astype(np.uint8)
    return Image.fromarray(rgb, "RGB").resize((w, h), Image.Resampling.NEAREST)


def main() -> None:
    data = json.loads(RES.read_text(encoding="utf-8"))
    codec = MathCodec()
    pt = PenaltyTexture()

    W, H, pad = 1180, 1240, 28
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    d.text((pad, 16), "把「算错」画进颜色：RGB 惩罚纹理与算错惩罚训练", fill=INK, font=font(27))
    d.text((pad, 52),
           "R 红 = 模型预测、G 绿 = 真值、B 蓝 = 误差幅度。红绿重合变黄 = 答对；红绿错开 = 错在哪一位，一眼看到。",
           fill=DIM, font=font(15))

    # ================= A. 输入纹理的 RGB 分解 =================
    y = 96
    d.text((pad, y), "A · 输入纹理：三个颜色通道各管一件事（MathCodec）", fill=INK, font=font(19))
    y += 34
    sample = "37*48"
    tex = codec.encode_text(sample)
    canvas.paste(tex_image(tex, 118), (pad, y))
    d.text((pad, y + 122), sample, fill=INK, font=font(14))
    ch_info = [(0, "R = a 的数位（37）", (196, 66, 66)),
               (1, "G = b 的数位（48）", (46, 138, 78)),
               (2, "B = 运算符 ×", (52, 88, 186))]
    for i, (ch, lab, tint) in enumerate(ch_info):
        x = pad + 140 + i * 190
        canvas.paste(chan_image(tex, ch, 150, 150, tint), (x, y))
        d.text((x, y + 156), lab, fill=DIM, font=font(13))
    d.text((pad + 140, y + 184),
           "三个通道不是装饰：R/G 各存一个操作数，B 存运算符——一次前向就是在读这张彩色图。",
           fill=DIM, font=font(13))

    # ================= B. 惩罚纹理 =================
    y = 372
    d.text((pad, y), "B · 惩罚纹理：每张「罚单」把错在哪一位画出来（PenaltyTexture）", fill=INK, font=font(19))
    y += 34
    cases = data["per_op"]["mul"]["pairwise"]["penalty"]["wrong_cases"]
    wrong_cases = [c for c in cases if c["pred"] != c["truth"]][:4]
    right_cases = [c for c in cases if c["pred"] == c["truth"]][:1]

    c0 = wrong_cases[0]
    tex0 = pt.encode(np.array(c0["pred_digits"]), np.array(c0["truth_digits"]))
    canvas.paste(tex_image(tex0, 100, 100, dark=True), (pad, y))
    for i, (ch, lab, tint) in enumerate((
            (0, "R = 预测位", (196, 66, 66)),
            (1, "G = 真值位", (46, 138, 78)),
            (2, "B = 误差幅度", (52, 88, 186)))):
        x = pad + 122 + i * 88
        canvas.paste(chan_image(tex0, ch, 78, 78, tint), (x, y + 4))
        d.text((x, y + 88), lab, fill=DIM, font=font(12))
    d.text((pad, y + 112),
           f"例 {c0['expr']}：真值 {c0['truth']} → 预测 {c0['pred']} ｜ 红绿错开 = 错位，蓝越亮 = 差越远",
           fill=RED, font=font(12))

    rx = pad + 520
    all_cases = wrong_cases + right_cases
    for i, c in enumerate(all_cases):
        x = rx + i * 112
        tt = pt.encode(np.array(c["pred_digits"]), np.array(c["truth_digits"]))
        canvas.paste(tex_image(tt, 64, 64, dark=True), (x, y))
        ok = c["pred"] == c["truth"]
        col = GREEN if ok else RED
        d.text((x, y + 70), c["expr"], fill=INK, font=font(13))
        cap = f"{c['pred']} = {c['truth']}" if ok else f"{c['pred']} ≠ {c['truth']}"
        d.text((x, y + 88), cap, fill=col, font=font(12))
        d.text((x, y + 105), "黄 = 答对" if ok else "红绿错开", fill=col, font=font(11))
    d.text((rx, y + 132),
           "每轮算错的题画成罚单 → 样本权重 ×2（上限 8），下轮反向传播更用力。",
           fill=DIM, font=font(13))

    # ================= C. 训练曲线与四则对照 =================
    y = 596
    d.text((pad, y), "C · 算错惩罚训练：错题权重 ×2，下轮反向传播更用力", fill=INK, font=font(19))
    y += 32
    d.text((pad, y), "乘法 / 成对特征：训练集整题错误率随 epoch 变化（越低越好）", fill=DIM, font=font(14))
    y += 28

    pair = data["per_op"]["mul"]["pairwise"]
    px, py, pw, ph = pad + 52, y, 420, 160
    d.rectangle([px, py, px + pw, py + ph], outline=GRID)
    for gy in range(0, 5):
        yy = py + ph - int(ph * gy / 4)
        d.line([px, yy, px + pw, yy], fill=GRID)
        d.text((px - 44, yy - 8), f"{gy * 25}%", fill=DIM, font=font(12))
    d.text((px + pw - 58, py + ph + 20), "epoch →", fill=DIM, font=font(12))

    def plot_curve(curve, col):
        n = len(curve)
        pts = []
        for i, v in enumerate(curve):
            xx = px + int(pw * i / max(n - 1, 1))
            yy = py + ph - int(ph * min(max(v, 0.0), 1.0))
            pts.append((xx, yy))
        d.line(pts, fill=col, width=3)
        for xx, yy in pts:
            d.ellipse([xx - 3, yy - 3, xx + 3, yy + 3], fill=col)

    plot_curve(pair["baseline"]["err_curve"], BLUE)
    plot_curve(pair["penalty"]["err_curve"], RED)

    lx = px + pw + 36
    ly = y
    d.rectangle([lx, ly + 4, lx + 14, ly + 18], fill=BLUE)
    d.text((lx + 22, ly + 2),
           f"baseline：heldout {pair['baseline']['heldout'] * 100:.1f}%", fill=INK, font=font(14))
    d.rectangle([lx, ly + 30, lx + 14, ly + 44], fill=RED)
    d.text((lx + 22, ly + 28),
           f"惩罚：heldout {pair['penalty']['heldout'] * 100:.1f}%", fill=INK, font=font(14))

    ty = ly + 74
    d.text((lx, ty), "四则对照（pairwise，heldout 整题正确率）", fill=INK, font=font(14))
    ty += 24
    d.text((lx, ty), "运算        baseline      惩罚       Δ", fill=DIM, font=font(13))
    ty += 22
    for op in OPS:
        b = data["per_op"][op]["pairwise"]["baseline"]["heldout"]
        p = data["per_op"][op]["pairwise"]["penalty"]["heldout"]
        dlt = p - b
        dcol = GREEN if dlt > 0.005 else (RED if dlt < -0.005 else DIM)
        d.text((lx, ty), f"{LABEL[op]:<6}   {b * 100:>8.1f}%  {p * 100:>8.1f}%   ", fill=INK, font=font(13))
        d.text((lx + 246, ty), f"{dlt * 100:>+6.1f}pt", fill=dcol, font=font(13))
        ty += 22

    sw = data.get("penalty_sweep", {})
    if sw:
        ty += 12
        d.text((lx, ty), "惩罚强度扫描（乘法 / pairwise / 40 epochs）", fill=INK, font=font(14))
        ty += 24
        for row in sw.get("epochs_40", []):
            bar = int(150 * row["heldout"])
            d.text((lx, ty), f"×{1 + row['penalty']:.2f}", fill=DIM, font=font(12))
            d.rectangle([lx + 46, ty + 2, lx + 46 + bar, ty + 14], fill=RED)
            d.text((lx + 46 + bar + 8, ty), f"{row['heldout'] * 100:.1f}%",
                   fill=INK, font=font(12))
            ty += 20
        e80 = sw.get("epochs_80", {})
        if e80:
            ty += 4
            d.text((lx, ty),
                   f"80 epochs：baseline {e80['baseline']['heldout'] * 100:.1f}% → "
                   f"惩罚 {e80['penalty']['heldout'] * 100:.1f}%",
                   fill=DIM, font=font(13))
            ty += 20
            d.text((lx, ty),
                   f"（训练集正确率 {e80['baseline']['train'] * 100:.1f}% vs "
                   f"{e80['penalty']['train'] * 100:.1f}%）",
                   fill=DIM, font=font(13))

    # ================= D. 结论 =================
    y = 1040
    d.rectangle([pad, y, W - pad, y + 160], fill=(243, 243, 243))
    d.text((pad + 14, y + 12), "结论（数据说话）：", fill=INK, font=font(16))
    lines = [
        "1. 惩罚训练是力度再分配，不是能力加成：加减不变，除法几乎不变，乘法 heldout 反而降 "
        f"{abs(data['delta_penalty_minus_baseline']['mul/pairwise']['heldout']) * 100:.1f}pt，强度越大越差。",
        "2. 原因很直白：难例主导后模型去背错题，把本来能用的表示也拉偏了——瓶颈是关系表示，不是训练力度。",
        "3. RGB 惩罚纹理的价值在「诊断」：红绿错位 + 蓝色误差，哪一位错、错多少，肉眼可见；它让惩罚可解释，",
        "   但要救乘法，还是得回到 math_ops——把算法本身画成图像运算链（0 参数，外推 100%）。",
    ]
    for i, ln in enumerate(lines):
        d.text((pad + 14, y + 42 + i * 25), ln, fill=INK if i != 1 else DIM, font=font(14))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print("written:", OUT)


if __name__ == "__main__":
    main()
