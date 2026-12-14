"""生成数学部分的直观图：位对齐纹理（含通道分解）+ 三档准确率 + 真实推理示例。

输出 experiments/textures/math_how_it_works.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.math_texture import MathCodec, MathNet, digits_of, value_of

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (196, 62, 62)
BLUE = (40, 94, 172)
GREY = (216, 216, 222)
CH_R = (196, 66, 66)
CH_G = (46, 138, 78)
CH_B = (52, 88, 186)


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def tex_image(tex: np.ndarray, scale: int = 6) -> Image.Image:
    """纹理 -> 放大图。Alpha 为 0 处填浅灰，便于看清结构。"""
    rgb = (np.clip(tex[..., :3], 0, 1) * 255).astype(np.uint8)
    a = np.clip(tex[..., 3], 0, 1)[..., None]
    canvas = (1.0 - a) * np.array([243, 243, 243], np.float32) + a * rgb.astype(np.float32)
    img = Image.fromarray(canvas.astype(np.uint8), "RGB")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def channel_image(tex: np.ndarray, ch: int, scale: int = 2) -> Image.Image:
    """单通道 -> 灰度图（白=无，黑=满）。这就是「一层网络的一张图」。"""
    v = np.clip(tex[..., ch], 0, 1)
    g = (255 - v * 235).astype(np.uint8)
    img = Image.fromarray(g, "L").convert("RGB")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def build_split(recs, codec):
    keep = [r for r in recs if 0 <= r["result"] < 10 ** 6]
    X = np.stack([codec.features(r["expr"]) for r in keep]).astype(np.float32)
    Y = np.stack([digits_of(r["result"]) for r in keep])
    return X, Y, keep


def main() -> None:
    data = json.loads((ROOT / "data" / "math_data.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "experiments" / "math_results.json").read_text(encoding="utf-8"))
    codec = MathCodec()

    Xtr, Ytr, _ = build_split(data["add"]["train"], codec)
    Xho, Yho, _ = build_split(data["add"]["heldout"], codec)
    net = MathNet(in_dim=codec.in_dim, hidden=128, seed=0)
    net.fit(Xtr, Ytr, epochs=40, batch=128, lr=3e-3, val=(Xho, Yho), verbose=False)

    W, H = 1180, 1064
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_title, f_sub = font(27), font(15)

    # ---------------- 标题 ----------------
    d.text((28, 18), "四则运算：把算式画成一张图，再让模型学", fill=INK, font=f_title)
    d.text((28, 56), "位对齐 RGBA 纹理 + 图像算子读特征 + 少量可学习读出层（纯 numpy，零 CUDA）",
           fill=DIM, font=f_sub)

    # ---------------- 纹理示例 + 通道分解 ----------------
    samples = [("12+34", 12, "+", 34), ("7*8", 7, "*", 8), ("48/6", 48, "/", 6)]
    x0, y0, sc = 44, 96, 6          # 32*6 = 192
    csc = 2                          # 通道小图 32*2 = 64
    for i, (expr, a, op, b) in enumerate(samples):
        tex = codec.encode(a, op, b)
        im = tex_image(tex, sc)
        x = x0 + i * 340
        d.rectangle([x - 5, y0 - 5, x + im.width + 5, y0 + im.height + 5], outline=GREY)
        img.paste(im, (x, y0))
        d.text((x, y0 + im.height + 10), expr, fill=INK, font=font(19))

        # 三个通道分解：R=a, G=b, B=运算符
        cy = y0 + im.height + 38
        for k, (ch, label, col) in enumerate([(0, "R", CH_R), (1, "G", CH_G), (2, "B", CH_B)]):
            ci = channel_image(tex, ch, csc)
            cx = x + k * (ci.width + 8)
            img.paste(ci, (cx, cy))
            d.rectangle([cx - 1, cy - 1, cx + ci.width, cy + ci.height], outline=GREY)
            d.text((cx + 2, cy + ci.height + 3), label, fill=col, font=font(11))

    # ---------------- 图例（单行紧凑，不再重叠） ----------------
    ly = y0 + 192 + 38 + 64 + 26
    items = [("a 的各数位（R，行号=数值）", CH_R), ("运算符（B）", (150, 92, 40)),
             ("b 的各数位（G）", CH_G), ("Alpha=有效掩码", (120, 120, 128))]
    lx = 44
    for label, col in items:
        d.rectangle([lx, ly + 3, lx + 13, ly + 16], fill=col)
        d.text((lx + 18, ly), label, fill=DIM, font=font(12))
        lx += 18 + int(d.textlength(label, font=font(12))) + 26

    d.text((44, ly + 26),
           "同一个数位落在同一列带：加法要的「对齐」，在图上就是相邻列带的邻域关系——"
           "卷积核横跨 12 列就能同时看到 a 和 b 的同一位。",
           fill=DIM, font=font(13))

    # ---------------- 柱状图 ----------------
    chart_y = ly + 66
    d.text((44, chart_y), "学会，还是背下来？", fill=INK, font=font(19))
    d.text((230, chart_y + 4), "图中数值为 heldout 集（训练中从未出现的新组合）的整题正确率",
           fill=DIM, font=font(12))

    ops = ["add", "sub", "mul", "div"]
    labels = {"add": "加法 +", "sub": "减法 −", "mul": "乘法 ×", "div": "除法 ÷"}
    base_y = chart_y + 236
    max_h = 150
    group_w = 255
    bar_w = 38

    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        y = base_y - tick * max_h
        d.line([44, y, 1120, y], fill=(236, 236, 240), width=1)
        d.text((6, y - 7), f"{int(tick*100)}%", fill=DIM, font=font(11))
    d.line([44, base_y, 1120, base_y], fill=(178, 178, 186), width=1)

    for gi, op in enumerate(ops):
        r = res["per_op"][op]
        lk = r["lookup"]["heldout"]
        best = max(("digit", "pairwise"), key=lambda m: r[m]["heldout"])
        learned = r[best]["heldout"]
        gx = 72 + gi * group_w
        for bi, (val, col, tag) in enumerate([(lk, GREY, "查表 0 参数"),
                                              (learned, BLUE, "学习 ~4 万参数")]):
            h = max(int(val * max_h), 2)
            x = gx + bi * (bar_w + 10)
            d.rectangle([x, base_y - h, x + bar_w, base_y], fill=col)
            d.text((x - 3, base_y - h - 17), f"{val*100:.0f}%",
                   fill=INK if bi else DIM, font=font(12))
        d.text((gx, base_y + 9), labels[op], fill=INK, font=font(14))

    # 图例（右侧）
    lgx, lgy = 930, chart_y + 6
    d.rectangle([lgx, lgy + 3, lgx + 13, lgy + 16], fill=GREY)
    d.text((lgx + 18, lgy), "查表基线（0 参数）", fill=DIM, font=font(12))
    d.rectangle([lgx, lgy + 25, lgx + 13, lgy + 38], fill=BLUE)
    d.text((lgx + 18, lgy + 22), "学习模型（约 4 万参数）", fill=DIM, font=font(12))

    # ---------------- 推理示例 ----------------
    ex_y = base_y + 52
    d.text((44, ex_y), "加法模型的真实推理", fill=INK, font=font(19))
    d.text((252, ex_y + 5), "黑色 = 训练中见过，蓝色 = 从未出现", fill=DIM, font=font(12))

    cases = ["23+45", "67+28", "41+58", "36+27", "89+7", "52+39"]
    seen = {r["expr"] for r in data["add"]["train"]}
    cy = ex_y + 36
    for i, expr in enumerate(cases):
        a_str, b_str = expr.split("+")
        a, b = int(a_str), int(b_str)
        op = "+"
        col_x = 44 + (i % 3) * 372
        row_y = cy + (i // 3) * 84
        feat = codec.features(expr)[None, :]
        pred = int(value_of(net.predict_digits(feat)[0]))
        truth = a + b
        ok = pred == truth
        color = INK if expr in seen else BLUE

        thumb = tex_image(codec.encode(a, op, b), 2)
        d.rectangle([col_x - 3, row_y - 3, col_x + thumb.width + 3, row_y + thumb.height + 3],
                    outline=GREY)
        img.paste(thumb, (col_x, row_y))
        d.text((col_x + 76, row_y + 2), expr, fill=color, font=font(17))
        d.text((col_x + 76, row_y + 26), f"模型答 {pred}", fill=GREEN if ok else RED, font=font(14))
        d.text((col_x + 76, row_y + 46), f"正确 {truth}  [{'对' if ok else '错'}]",
               fill=GREEN if ok else RED, font=font(13))

    # ---------------- 底部结论 ----------------
    fy = H - 62
    d.line([44, fy - 14, W - 44, fy - 14], fill=GREY, width=1)
    d.text((44, fy), "结论：加减法被真正学会（新组合近 100%）；乘法只到 34%——它需要跨位耦合，"
                     "加参数解决不了。", fill=INK, font=font(13))
    d.text((44, fy + 20), "所有运算一旦把操作数推到训练范围之外，准确率都接近 0：这条边界是真实的，不做粉饰。",
           fill=DIM, font=font(13))

    out = ROOT / "experiments" / "textures" / "math_how_it_works.png"
    img.save(out)
    print("saved:", out)

    for i, t in enumerate(net.as_textures()):
        t.save(str(ROOT / "experiments" / "textures" / f"math_weights_{i}.bmp"))
    print("weights textures saved")


if __name__ == "__main__":
    main()
