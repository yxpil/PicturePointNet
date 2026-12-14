"""图片层抽象可视化：experiments/textures/picture_layers.png

A 层的种类：前馈 / 共享前馈 / 颜色关系 / 平均·最大池化 / 读出——每层都是「RGBA 图 → RGBA 图」
B 架构对照：9 个图片栈 + 4 个 80ep 长训练（参数量 / 训练 / 测试）
C 摊开一条链：同一条查询经过最好的图片栈，每过一层多一张图（16×16 → 8×8 → 4×4）
D 池化解剖：同一张图做平均池化 / 最大池化；2×2 块 → 1 像素怎么算；参数砍到 1/4、1/16
E 结论
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.picture_layers import PictureStack

OUT = ROOT / "experiments" / "textures" / "picture_layers.png"
RES = ROOT / "experiments" / "picture_layers_results.json"
MODEL = ROOT / "experiments" / "picture_stack_model.npz"
SAMPLE = ROOT / "experiments" / "textures" / "picture_layers_sample.npz"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (200, 68, 60)
BLUE = (44, 98, 176)
TEAL = (22, 126, 138)
GOLD = (190, 136, 36)
GREY = (150, 154, 162)
GRID = (224, 224, 228)
CARD = (243, 243, 241)

DOM_NAME = {"elder": "养老", "ecommerce": "电商客服", "psychology": "心理", "medical": "医疗",
            "travel": "旅游", "encyclopedia": "百科", "daily_chat": "自建日常"}
SHORT = {"PixelFeedForward": "FF", "SharedFeedForward": "Shared", "ColorRelationLayer": "Rel",
         "AvgPool2d": "AvgPool", "MaxPool2d": "MaxPool", "Readout": "读出"}

_RAMP = [(0.0, (10, 14, 32)), (0.22, (46, 30, 94)), (0.45, (132, 42, 110)),
         (0.68, (222, 98, 60)), (0.86, (250, 190, 86)), (1.0, (255, 248, 216))]


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def ramp(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v, np.float32), 0, 1)
    out = np.zeros((*v.shape, 3), np.float32)
    xs = [s[0] for s in _RAMP]
    for c in range(3):
        ys = [s[1][c] for s in _RAMP]
        out[..., c] = np.interp(v, xs, ys)
    return out.astype(np.uint8)


def ramp_img(a: np.ndarray, px: int, vmax: float | None = None) -> Image.Image:
    a = np.asarray(a, np.float32)
    m = vmax if vmax is not None else (float(a.max()) or 1.0)
    return Image.fromarray(ramp(a / m), "RGB").resize((px, px), Image.Resampling.NEAREST)


def gray_img(a: np.ndarray, px: int) -> Image.Image:
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    g = (a * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g, g, g], -1), "RGB").resize((px, px), Image.Resampling.NEAREST)


def tex_img(tex: np.ndarray, px: int) -> Image.Image:
    rgb = np.asarray(tex[..., :3], np.float32)
    m = float(np.percentile(rgb, 99.5)) or float(rgb.max()) or 1.0
    rgb = np.clip(rgb / m, 0, 1) ** 0.6
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB").resize((px, px), Image.Resampling.NEAREST)


def swatch(rgb, px: int) -> Image.Image:
    c = tuple(int(np.clip(v, 0, 1) * 255) for v in rgb)
    return Image.new("RGB", (px, px), c)


def wrap_lines(text: str, fnt, max_w: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if fnt.getlength(cur + ch) > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def paste_box(canvas, d, im, x, y, outline=True):
    canvas.paste(im, (x, y))
    if outline:
        d.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=GRID)


def arrow(d, x0, x1, y, col=DIM):
    d.line([x0, y, x1 - 6, y], fill=col, width=2)
    d.polygon([(x1, y), (x1 - 8, y - 5), (x1 - 8, y + 5)], fill=col)


def layer_tag(d, cx, cy, tag: str, sub: str, col) -> None:
    """画在两张图之间的层标签（小胶囊）。"""
    f1, f2 = font(11), font(9)
    w = max(f1.getlength(tag), f2.getlength(sub)) + 12
    d.rounded_rectangle([cx - w / 2, cy - 16, cx + w / 2, cy + 14], radius=5,
                        fill=(255, 255, 255), outline=col, width=1)
    d.text((cx - f1.getlength(tag) / 2, cy - 15), tag, fill=col, font=f1)
    d.text((cx - f2.getlength(sub) / 2, cy + 1), sub, fill=DIM, font=f2)


def short_chain(arch) -> str:
    return "→".join(SHORT.get(r["name"], r["name"]) for r in arch)


def main() -> None:
    res = json.loads(RES.read_text(encoding="utf-8"))
    methods = res["methods"]
    sample = res["sample"]
    net = PictureStack.load(MODEL)
    sp = np.load(SAMPLE)
    x = sp["x"].astype(np.float32)
    L = len(net.layers)
    stages = [sp[f"stage{k}"] for k in range(L + 1)]

    W, H, pad = 1240, 2100, 30
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # ---------------- 标题 ----------------
    d.text((pad, 14), "图片层抽象：前馈、池化、颜色关系都只是「一张 RGBA 图 → 一张 RGBA 图」——搭网络就是加几张图片",
           fill=INK, font=font(24))
    d.text((pad, 50),
           f"7 领域对话路由（3500 训练 / 840 测试，16×16 纹理）· 每层输出仍是 0..1 的 RGBA 图（RGB=特征，A=门控）"
           f"· 手写 backward + Adam · 最快配置 {res['best_model']['method']} = 测试 {res['best_model']['acc'] * 100:.1f}%"
           f"（{res['best_model']['n_params']:,} 参）",
           fill=DIM, font=font(12))

    # ---------------- A 层的种类 ----------------
    y = 84
    d.text((pad, y), "A · 层的种类：5 种图片层，接口统一（吃一张 (h,w,4) 图 → 吐一张 (h',w',4) 图），所以换层就是换张图",
           fill=INK, font=font(17))
    cards = [
        ("前馈层 PixelFeedForward", BLUE,
         ["z = x[p]·W[p] + b[p]   (每像素独立 4→4)",
          "a = tanh(z)",
          "g = a + γ/4·Σ s_d shift_d(a)",
          "y = 0.5·(tanh(g)+1)"],
         "图 h×w → h×w · h·w·20 参"),
        ("共享前馈 SharedFeedForward", TEAL,
         ["所有像素共用一套 W(4×4) + b(4)",
          "z = x[p]·W + b   （1×1 卷积）",
          "邻域颜色关系传播同左",
          "y = 0.5·(tanh(g)+1)"],
         "图 h×w → h×w · 20 参"),
        ("颜色关系层 ColorRelationLayer", GOLD,
         ["s_d = cos_rgb(x[p], x[nb_d])",
          "y = (1-γ)x + γ/4·Σ s_d shift_d(x)",
          "凸组合，输出仍在 0..1",
          "纯关系传播，无参数"],
         "图 h×w → h×w · 0 参"),
        ("池化层 AvgPool2d / MaxPool2d", GREEN,
         ["每 2×2 块逐通道求 均值 / 最大值",
          "y = mean / max over 2×2",
          "A 门控通道一起池化",
          "反向：均分 / 只回传胜者"],
         "图 h×w → (h/2)×(w/2) · 0 参"),
        ("读出层 Readout", RED,
         ["feat = Σ_{h,w} x_L[h,w]   (4 维)",
          "logits = feat·W_out + b_out",
          "softmax → 7 个领域概率",
          "全图求和池化（不丢位置，只求和）"],
         "最后一张图 → C 类 · 4C+C 参"),
    ]
    cw, chh, gap = (W - 2 * pad - 4 * 10) // 5, 122, 10
    cy0 = y + 28
    for i, (title, col, lines, foot) in enumerate(cards):
        cx = pad + i * (cw + gap)
        d.rounded_rectangle([cx, cy0, cx + cw, cy0 + chh], radius=6, fill=CARD, outline=GRID)
        d.rectangle([cx, cy0, cx + cw, cy0 + 24], fill=col)
        d.text((cx + 8, cy0 + 4), title, fill=(255, 255, 255), font=font(11))
        yy = cy0 + 30
        for ln in lines:
            d.text((cx + 8, yy), ln, fill=INK, font=font(10))
            yy += 17
        d.text((cx + 8, cy0 + chh - 18), foot, fill=col, font=font(10))
    yA_end = cy0 + chh + 10

    # ---------------- B 架构对照 ----------------
    yB = yA_end
    d.text((pad, yB), "B · 架构对照：同一套数据，换/加不同的图片层，看参数量与准确率怎么变（30 epochs / batch 64 / lr 8e-3）",
           fill=INK, font=font(17))
    d.text((pad, yB + 26),
           "测试列 = 840 条留出测试；每行左边是「按顺序叠起来的层」，也就是几张图片。绿色 = 延长训练到 80 epochs、lr 1.5e-2。",
           fill=DIM, font=font(11))
    rows = []
    for key, m in methods.items():
        long = key.endswith("_long")
        base = key[:-5] if long else key
        rows.append((base + (" · 80ep + lr 1.5e-2" if long else ""),
                     short_chain(m["arch"]), m["n_params"], m["train_acc"], m["acc"],
                     GREEN if long else (GOLD if base.startswith(("shared", "rel")) else BLUE),
                     m["n_layers"], m["out_size"]))
    tb_y = yB + 54
    # 表头
    col_name, col_chain, col_par, col_tr, col_bar = pad, pad + 292, pad + 556, pad + 626, pad + 706
    for xh, htxt in ((col_name, "配置（层栈）"), (col_chain, "层顺序"), (col_par, "参数量"),
                     (col_tr, "训练"), (col_bar, f"测试准确率（840 条）")):
        d.text((xh, tb_y), htxt, fill=DIM, font=font(11))
    bar_max = 240
    rh = 27
    for i, (name, chain, npar, tr_acc, acc, col, nl, osz) in enumerate(rows):
        yy = tb_y + 20 + i * rh
        if i % 2 == 0:
            d.rectangle([pad - 6, yy - 3, W - pad, yy + rh - 6], fill=(244, 244, 242))
        d.text((col_name, yy), name, fill=INK, font=font(11))
        d.text((col_chain, yy), chain, fill=DIM, font=font(10))
        d.text((col_par, yy), f"{npar:,}", fill=INK, font=font(11))
        d.text((col_tr, yy), f"{tr_acc * 100:.1f}%", fill=DIM, font=font(11))
        d.rectangle([col_bar, yy + 2, col_bar + bar_max, yy + 16], fill=(233, 233, 236))
        bl = max(2, int(bar_max * acc))
        d.rectangle([col_bar, yy + 2, col_bar + bl, yy + 16], fill=col)
        d.text((col_bar + bl + 6, yy), f"{acc * 100:.1f}%", fill=col, font=font(11))
    tb_end = tb_y + 20 + len(rows) * rh + 4

    # ---------------- C 摊开一条链 ----------------
    yC = tb_end + 12
    best = res["best_model"]
    d.text((pad, yC), f"C · 摊开最好的图片栈（{best['method']}）：一条查询每过一层就多一张图，图越来越小",
           fill=INK, font=font(17))
    d.text((pad, yC + 26),
           f"{net.describe()}   —   图上的尺寸就是真实像素数（16×16 画 144px，8×8 画 72px，4×4 画 36px）；"
           "上方小标签是这一层的名字和参数量。",
           fill=DIM, font=font(11))
    # 图像行与层的几何
    scale = 9                                        # 每像素 9px
    ys_img = yC + 86                                 # 图片顶部（16×16=144 为基准）
    band_h = 144
    dims = [s.shape[0] for s in stages]
    xs_img = []
    cx = pad
    for k in range(L + 1):
        px = dims[k] * scale
        xs_img.append((cx, px))
        cx += px
        if k < L:
            cx += 84
    # 层标签（位于两张图之间的空隙中心）
    for k in range(L):
        x0, p0 = xs_img[k]
        x1, p1 = xs_img[k + 1]
        mid = (x0 + p0 + x1) / 2
        arrow(d, x0 + p0 + 2, x1 - 1, ys_img + band_h // 2, col=(200, 200, 205))
        lay = net.layers[k]
        tag = SHORT.get(type(lay).__name__, type(lay).__name__)
        if lay.gamma > 0 and lay.kind in ("ff", "shared", "rel"):
            tag += f" γ{lay.gamma:g}"
        cy_mid = ys_img + band_h / 2
        layer_tag(d, mid, cy_mid, tag, "0 参" if lay.n_params == 0 else f"{lay.n_params:,} 参",
                  {"ff": BLUE, "shared": TEAL, "rel": GOLD, "avgpool": GREEN, "maxpool": GREEN}[lay.kind])
    # 图片本体（垂直居中）
    for k in range(L + 1):
        x0, px = xs_img[k]
        im = tex_img(stages[k], px)
        paste_box(canvas, d, im, x0, int(ys_img + (band_h - px) / 2))
    # 第二行：A 通道
    yA = ys_img + band_h + 26
    d.text((pad, yA - 16), "每张图的第 4 通道 A（门控）—— 它和 RGB 一起被上一层的小网络 / 池化生成",
           fill=DIM, font=font(10))
    for k in range(L + 1):
        x0, px = xs_img[k]
        im = gray_img(stages[k][..., 3], px)
        paste_box(canvas, d, im, x0, int(yA + (band_h - px) / 2))
    # 图下的阶段说明
    ycap = yA + band_h + 4
    for k in range(L + 1):
        x0, px = xs_img[k]
        cap = "输入纹理 x0" if k == 0 else f"图 {k}"
        d.text((x0, ycap), cap, fill=INK, font=font(10))
        d.text((x0, ycap + 14), f"{dims[k]}×{dims[k]}", fill=DIM, font=font(10))

    # 右侧：读出（最后一张图 → 7 类概率）
    rx = max(xs_img[-1][0] + xs_img[-1][1] + 30, W - pad - 236)
    rw = W - pad - rx
    d.text((rx, ys_img - 16), f"读出：{dims[-1]}×{dims[-1]} 图求和 → 7 类概率", fill=INK, font=font(11))
    qlines = wrap_lines(f"「{sample['query']}」", font(10), rw)
    yy = ys_img + 6
    for ln in qlines[:3]:
        d.text((rx, yy), ln, fill=DIM, font=font(10))
        yy += 15
    yy += 4
    probs = sample["probs"]
    truth = DOM_NAME.get(sample["true_domain"], sample["true_domain"])
    pred = DOM_NAME.get(sample["pred_domain"], sample["pred_domain"])
    d.text((rx, yy), f"真相 {truth} → 预测 {pred}", fill=GREEN if pred == truth else RED, font=font(11))
    yy += 22
    doms = list(DOM_NAME)
    bw = rw - 52
    for i, dn in enumerate(doms):
        p = probs[i] if i < len(probs) else 0.0
        d.text((rx, yy - 2), DOM_NAME[dn], fill=DIM, font=font(9))
        d.rectangle([rx + 42, yy, rx + 42 + bw, yy + 10], fill=(236, 236, 239))
        d.rectangle([rx + 42, yy, rx + 42 + max(1, int(bw * p)), yy + 10],
                    fill=GOLD if p == max(probs) else GREY)
        d.text((rx + 42 + bw - 2, yy - 3), f"{p:.2f}", fill=DIM, font=font(8))
        yy += 15
    yC_end = max(ycap + 34, yy) + 8

    # ---------------- D 池化解剖 ----------------
    yD = yC_end
    d.text((pad, yD), "D · 池化解剖：同一张 16×16 前馈图，平均池化 vs 最大池化 → 8×8；以及 2×2 块怎么变成 1 个像素",
           fill=INK, font=font(17))
    has_pool = "pool_src" in sp
    if has_pool:
        src = sp["pool_src"].astype(np.float32)
        avg8 = sp["pool_avg"].astype(np.float32)
        max8 = sp["pool_max"].astype(np.float32)

        # 第一行：整图
        iy = yD + 60
        paste_box(canvas, d, tex_img(src, 112), pad, iy)
        d.text((pad, iy + 116), "前馈层输出 16×16 RGB", fill=INK, font=font(10))
        arrow(d, pad + 122, pad + 160, iy + 56)
        paste_box(canvas, d, tex_img(avg8, 72), pad + 168, iy + 20)
        d.text((pad + 168, iy + 96), "AvgPool → 8×8", fill=GREEN, font=font(10))
        arrow(d, pad + 250, pad + 288, iy + 56)
        paste_box(canvas, d, tex_img(max8, 72), pad + 296, iy + 20)
        d.text((pad + 296, iy + 96), "MaxPool → 8×8", fill=GREEN, font=font(10))

        # 放大一个 2×2 块：选平均池化与最大池化差异最大的块
        H16 = src.shape[0]
        diff = ((avg8 - max8)[..., :3] ** 2).sum(-1)
        bh, bw_ = np.unravel_index(int(diff.argmax()), diff.shape)
        blk = src[2 * bh:2 * bh + 2, 2 * bw_:2 * bw_ + 2, :3]
        avg_c = avg8[bh, bw_, :3]
        max_c = max8[bh, bw_, :3]

        zx = pad + 430
        d.text((zx, iy - 16), f"放大第 ({bh},{bw_}) 个 2×2 块（差异最大的块）：逐通道平均 / 取最大，A 通道同理",
               fill=INK, font=font(11))
        cell = 50
        for a in range(2):
            for b in range(2):
                c = blk[a, b]
                px = zx + b * (cell + 6)
                py = iy + 10 + a * (cell + 26)
                canvas.paste(swatch(c, cell), (px, py))
                d.rectangle([px - 1, py - 1, px + cell, py + cell], outline=GRID)
                d.text((px, py + cell + 1), ",".join(f"{v:.2f}" for v in c), fill=DIM, font=font(8))
        arrow(d, zx + 2 * cell + 16, zx + 2 * cell + 58, iy + 48)
        sw_x = zx + 2 * cell + 64
        canvas.paste(swatch(avg_c, 46), (sw_x, iy + 6))
        d.rectangle([sw_x - 1, iy + 5, sw_x + 46, iy + 52], outline=GREEN)
        d.text((sw_x + 52, iy + 8), "AvgPool = 4 个像素", fill=GREEN, font=font(10))
        d.text((sw_x + 52, iy + 24), "逐通道求平均", fill=DIM, font=font(10))
        d.text((sw_x + 52, iy + 40), "(" + ",".join(f"{v:.2f}" for v in avg_c) + ")", fill=DIM, font=font(9))
        canvas.paste(swatch(max_c, 46), (sw_x, iy + 62))
        d.rectangle([sw_x - 1, iy + 61, sw_x + 46, iy + 108], outline=GOLD)
        d.text((sw_x + 52, iy + 64), "MaxPool = 4 个像素", fill=GOLD, font=font(10))
        d.text((sw_x + 52, iy + 80), "逐通道取最大", fill=DIM, font=font(10))
        d.text((sw_x + 52, iy + 96), "(" + ",".join(f"{v:.2f}" for v in max_c) + ")", fill=DIM, font=font(9))
        # 反向
        d.text((sw_x + 52, iy + 126), "反向：Avg 把梯度 1/4 均分给 4 个像素；", fill=DIM, font=font(10))
        d.text((sw_x + 52, iy + 141), "Max 只回传给胜出的那个像素；池化本身 0 参数。", fill=DIM, font=font(10))
        yD_end = iy + 164
    else:
        yD_end = yD + 80

    # ---------------- E 结论 ----------------
    yE = yD_end + 8
    concl = res.get("conclusion", [])
    fnt = font(12)
    wrapped = []
    for i, c in enumerate(concl):
        wrapped += wrap_lines(f"{i + 1}) {c}", fnt, W - 2 * pad - 24)
        wrapped.append("")
    box_h = 16 + len(wrapped) * 19
    d.rectangle([pad, yE, W - pad, yE + box_h], fill=CARD)
    yy = yE + 9
    for ln in wrapped[:-1]:
        d.text((pad + 12, yy), ln, fill=(48, 48, 52), font=fnt)
        yy += 19

    content_bottom = yE + box_h + 12
    print(f"[layout] content bottom = {content_bottom} (canvas H={H})")
    canvas = canvas.crop((0, 0, W, min(max(content_bottom, 600), H)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(f"[picture-layers-visual] wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1024:.0f} KB  "
          f"size={canvas.size}")


if __name__ == "__main__":
    main()
