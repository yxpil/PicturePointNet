"""多层图片网络 + 层间点对点关系解剖可视化：experiments/textures/layered_network.png

A 深度对照：1/2/3/4 层（同 30 epochs）+ 关颜色关系消融 + 延长训练 + PixelNet 参照
B 逐层解剖：一条查询的 第0层输入 → 第1/2/3层，每层一张 16×16 RGBA 图（RGB + A 门控）
C 层间点对点关系：R_l[p,q] = cos_rgb(层l点p, 层l+1点q) 的 256×256 矩阵 / 探针行 / 邻域亲和
D 点的内部：探针像素每层 4×4 小网络权重色块 / 逐层影响图 / 最相关点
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

from ppn.layered_net import LayerAnatomy, LayeredPixelNet

OUT = ROOT / "experiments" / "textures" / "layered_network.png"
RES = ROOT / "experiments" / "layered_net_results.json"
MODEL = ROOT / "experiments" / "layered_net_model.npz"
ANAT = ROOT / "experiments" / "textures" / "layered_anatomy.npz"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (200, 68, 60)
BLUE = (44, 98, 176)
GOLD = (196, 140, 40)
GREY = (176, 180, 188)
GRID = (226, 226, 230)

DOM_NAME = {"elder": "养老", "ecommerce": "电商客服", "psychology": "心理", "medical": "医疗",
            "travel": "旅游", "encyclopedia": "百科", "daily_chat": "自建日常"}

_RAMP = [(0.0, (10, 14, 32)), (0.22, (46, 30, 94)), (0.45, (132, 42, 110)),
         (0.68, (222, 98, 60)), (0.86, (250, 190, 86)), (1.0, (255, 248, 216))]


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def ramp(v: np.ndarray) -> np.ndarray:
    """0..1 -> RGB uint8（暗蓝→紫→橙→亮黄）。"""
    v = np.clip(np.asarray(v, np.float32), 0, 1)
    out = np.zeros((*v.shape, 3), np.float32)
    xs = [s[0] for s in _RAMP]
    for c in range(3):
        ys = [s[1][c] for s in _RAMP]
        out[..., c] = np.interp(v, xs, ys)
    return out.astype(np.uint8)


def ramp_img(a: np.ndarray, px: int, vmax: float | None = None,
             nearest: bool = True) -> Image.Image:
    a = np.asarray(a, np.float32)
    m = vmax if vmax is not None else (float(a.max()) or 1.0)
    im = Image.fromarray(ramp(a / m), "RGB")
    return im.resize((px, px), Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)


def gray_img(a: np.ndarray, px: int) -> Image.Image:
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    g = (a * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g, g, g], -1), "RGB").resize((px, px), Image.Resampling.NEAREST)


def tex_img(tex: np.ndarray, px: int, nearest: bool = True) -> Image.Image:
    rgb = np.asarray(tex[..., :3], np.float32)
    m = float(np.percentile(rgb, 99.5)) or float(rgb.max()) or 1.0
    rgb = np.clip(rgb / m, 0, 1) ** 0.6
    im = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    return im.resize((px, px), Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)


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


def weight_rgb(w: np.ndarray) -> np.ndarray:
    """4×4 小网络权重 -> 颜色块：红=正，蓝=负，亮度=幅值（按自身最大幅值归一化）。"""
    w = np.asarray(w, np.float32)
    a = np.clip(np.abs(w) / (np.abs(w).max() + 1e-8), 0, 1) ** 0.55
    rgb = np.zeros((*w.shape, 3), np.float32)
    pos = w >= 0
    rgb[..., 0] = np.where(pos, 42 + 213 * a, 16 + 44 * a)
    rgb[..., 2] = np.where(pos, 16 + 44 * a, 42 + 213 * a)
    rgb[..., 1] = 16 + 44 * a
    return np.clip(rgb, 0, 255).astype(np.uint8)


def bind_rgb(M: np.ndarray) -> np.ndarray:
    """4×4 通道绑定（-1..1）-> 色块：红正蓝负。"""
    rgb = np.zeros((*M.shape, 3), np.float32)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = float(M[i, j])
            t = min(abs(v), 1.0)
            if v >= 0:
                rgb[i, j] = (40 + 215 * t, 30 + 60 * t, 30 + 60 * t)
            else:
                rgb[i, j] = (30 + 60 * t, 40 + 70 * t, 40 + 215 * t)
    return rgb.astype(np.uint8)


def paste_box(canvas: Image.Image, d: ImageDraw.ImageDraw, im: Image.Image, x: int, y: int,
              outline: bool = True) -> None:
    canvas.paste(im, (x, y))
    if outline:
        d.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=GRID)


def main() -> None:
    res = json.loads(RES.read_text(encoding="utf-8"))
    anat = res["anatomy"]
    methods = res["methods"]
    ref = res.get("reference_pixelnet", {})

    net = LayeredPixelNet.load(MODEL)
    L = net.depth
    x = np.load(ANAT)["x"].astype(np.float32)
    an = LayerAnatomy(net)
    layers = an.layers(x)
    dxs, probs, cls = an.influence(x)
    R = [an.point_relation(layers[l], layers[l + 1]) for l in range(L)]
    aff = [an.neighbor_affinity(layers[l]) for l in range(L)]
    infl = [np.abs(dxs[l]).mean(-1) for l in range(L + 1)]
    ph, pw = anat["probe"]["pixel"]
    pidx = ph * net.size + pw

    W, H, pad = 1240, 1800, 30
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # ---------------- 标题 ----------------
    d.text((pad, 16), "多层图片神经网络：每层是一张 RGBA 图，层与层之间的点对点关系统统解剖出来",
           fill=INK, font=font(27))
    d.text((pad, 56),
           f"7 领域对话路由（3500 训练 / 840 测试，16×16 纹理）· 每层逐像素独立 4→4 小网络 + 邻域颜色关系 · "
           f"训练好的模型深度 {L}（{net.n_params} 参数）",
           fill=DIM, font=font(14))

    # ---------------- A 深度对照 ----------------
    y = 100
    d.text((pad, y), "A · 深度对照：同样 30 epochs 下加深几层？关掉颜色关系、延长训练又怎样？", fill=INK, font=font(19))
    d.text((pad, y + 28),
           "所有方法用同一套文本纹理与同一训练/测试划分；每层受 RGBA 四通道约束，每像素每层 4→4（20 参）。",
           fill=DIM, font=font(13))
    yb = y + 62
    ep_long = next((k.split("_ep")[1] for k in methods if "_ep" in k), "80")
    rows = []
    for key, label, short, col in [
        ("depth1", "深度 1 · 30ep", "深度 1 · 30ep", BLUE),
        ("depth2", "深度 2 · 30ep", "深度 2 · 30ep", BLUE),
        ("depth3", "深度 3 · 30ep", "深度 3 · 30ep", (90, 130, 190)),
        ("depth4", "深度 4 · 30ep", "深度 4 · 30ep", (130, 160, 205)),
        ("depth2_norel", "深度 2 · 关颜色关系", "深度 2 · 关关系", GREY),
        ("depth3_norel", "深度 3 · 关颜色关系", "深度 3 · 关关系", GREY),
        (f"depth2_ep{ep_long}", f"深度 2 · {ep_long}ep + lr 1.5e-2", f"深度 2 · {ep_long}ep", GREEN),
        (f"depth3_ep{ep_long}", f"深度 3 · {ep_long}ep + lr 1.5e-2", f"深度 3 · {ep_long}ep", GREEN),
    ]:
        if key in methods:
            m = methods[key]
            rows.append((label, short, m["acc"], m["n_params"], m["train_acc"], col))
    if ref:
        rows.append(("参照 PixelNet 4→8（30ep）", "PixelNet 4→8 参照", ref["pixelnet_per_pixel"],
                     ref["pixelnet_per_pixel_params"], None, GOLD))

    bar_x, bar_w = pad + 252, 300
    for i, (label, short, acc, npar, tr_acc, col) in enumerate(rows):
        yy = yb + i * 34
        d.text((pad, yy + 3), label, fill=INK, font=font(13))
        bl = max(2, int(bar_w * acc))
        d.rectangle([bar_x, yy, bar_x + bar_w, yy + 20], fill=(238, 238, 240))
        d.rectangle([bar_x, yy, bar_x + bl, yy + 20], fill=col)
        d.text((bar_x + bl + 8, yy + 2), f"{acc * 100:.1f}%", fill=col, font=font(14))

    # 右侧表
    tx = pad + 622
    d.text((tx, y + 30), "方法 / 参数量 / 训练集 / 测试集", fill=INK, font=font(13))
    hy = yb - 2
    for j, htxt in enumerate(("参数量", "训练", "测试")):
        d.text((tx + 196 + j * 68, hy), htxt, fill=DIM, font=font(12))
    for i, (label, short, acc, npar, tr_acc, col) in enumerate(rows):
        yy = yb + 20 + i * 26
        d.text((tx, yy), short, fill=INK, font=font(12))
        d.text((tx + 196, yy), f"{npar:,}", fill=DIM, font=font(12))
        d.text((tx + 264, yy), f"{tr_acc * 100:.1f}%" if tr_acc is not None else "—", fill=DIM, font=font(12))
        d.text((tx + 330, yy), f"{acc * 100:.1f}%", fill=col if col != GREY else DIM, font=font(12))
    yA_end = yb + len(rows) * 34 + 4

    # ---------------- B 逐层图 ----------------
    yB = yA_end + 14
    d.text((pad, yB), f"B · 逐层解剖：同一条查询从第 0 层到第 {L} 层，每层都是一张 16×16 RGBA 图片",
           fill=INK, font=font(19))
    d.text((pad, yB + 28),
           "RGB = 特征，A = 门控（每层第 4 通道，与该层特征一起由该像素小网络 + 邻域颜色关系生成）。",
           fill=DIM, font=font(13))
    iy = yB + 60
    px_sz, gap = 118, 14
    panels: list[tuple[Image.Image, str, bool]] = []
    for l in range(L + 1):
        name = "输入纹理 x0" if l == 0 else f"第 {l} 层 x{l} RGB"
        panels.append((tex_img(layers[l], px_sz), name, True))
    for l in range(1, L + 1):
        panels.append((gray_img(layers[l][..., 3], px_sz), f"第 {l} 层门控 A", False))
    pxx = pad
    for im, cap, strong in panels:
        paste_box(canvas, d, im, pxx, iy)
        d.text((pxx, iy + px_sz + 6), cap, fill=INK if strong else DIM, font=font(12))
        pxx += px_sz + gap

    # 右侧样本说明
    sx = pxx + 8
    sw = W - pad - sx
    d.text((sx, iy), "解剖样本", fill=INK, font=font(12))
    q_lines = wrap_lines(f"「{anat['query']}」", font(11), sw)
    for k, ln in enumerate(q_lines[:3]):
        d.text((sx, iy + 20 + k * 16), ln, fill=DIM, font=font(11))
    yy = iy + 20 + len(q_lines[:3]) * 16 + 4
    truth = DOM_NAME.get(anat["true_domain"], anat["true_domain"])
    pred = DOM_NAME.get(anat["pred_domain"], anat["pred_domain"])
    d.text((sx, yy), f"真相 {truth} → 预测 {pred} p={probs[cls]:.2f}",
           fill=GREEN if pred == truth else RED, font=font(12))
    yy += 22
    for ls in anat["layers"]:
        l = ls["layer"]
        d.text((sx, yy),
               f"L{l} 门控{ls['gate_mean']:.2f} 激活{ls['gate_active_frac'] * 100:.0f}% 亲和{ls['neighbor_affinity']:.2f}",
               fill=DIM, font=font(11))
        yy += 17

    # ---------------- C 点对点关系 ----------------
    yC = iy + px_sz + 44
    d.text((pad, yC), "C · 层间点对点关系：R_l[p,q] = cos_rgb(第 l 层点 p，第 l+1 层点 q)，一张 256×256 的关系图",
           fill=INK, font=font(19))
    d.text((pad, yC + 28),
           "每一行 = 上一层的某个点，每一列 = 下一层的某个点；对角线 = 同位置上下层的颜色关系。亮=更像，暗=更不像（每张各自归一化）。",
           fill=DIM, font=font(13))
    cy = yC + 58
    mx, msz = pad, 198
    for l in range(L):
        tr = anat["transitions"][l]
        im = ramp_img(R[l], msz, vmax=float(R[l].max()), nearest=False)
        paste_box(canvas, d, im, mx, cy)
        d.text((mx, cy + msz + 6), f"R{l}：L{l} 256 点 × L{l + 1} 256 点", fill=INK, font=font(12))
        d.text((mx, cy + msz + 24),
               f"同位置 {tr['same_point_mean_cos']:.2f} vs 任意点 {tr['any_point_mean_cos']:.2f}（×{tr['same_over_any']}）",
               fill=DIM, font=font(11))
        mx += msz + 22

    # 右侧：上下层通道绑定 + 扩散熵
    bx = mx + 8
    d.text((bx, cy - 2), "上下层 4×4 通道绑定 corr(L_l i, L_{l+1} j)", fill=INK, font=font(12))
    by = cy + 24
    for l in range(L):
        Cm = np.array(anat["transitions"][l]["channel_binding"], np.float32)
        im = Image.fromarray(bind_rgb(Cm), "RGB").resize((58, 58), Image.Resampling.NEAREST)
        paste_box(canvas, d, im, bx + l * 88, by)
        d.text((bx + l * 88, by + 62), f"L{l}→L{l + 1}", fill=INK, font=font(11))
        d.text((bx + l * 88, by + 77), f"|r|max {float(np.abs(Cm).max()):.2f}", fill=DIM, font=font(10))
    ty = by + 98
    d.text((bx, ty), "空间影响扩散（归一化熵：0=单点 / 1=全图）", fill=INK, font=font(12))
    for k, sp in enumerate(anat["influence_spread"]):
        d.text((bx, ty + 20 + k * 17),
               f"L{sp['layer']}: {sp['spread_entropy']:.3f}  峰值点 {tuple(sp['top_pixel'])}",
               fill=DIM, font=font(11))

    # 第二行：探针行 + 邻域亲和 + 说明
    y2 = cy + msz + 58
    im = ramp_img(R[0][pidx].reshape(net.size, net.size), 128, vmax=float(R[0][pidx].max()),
                  nearest=False)
    paste_box(canvas, d, im, pad, y2)
    cx, cyc = pad + 64, y2 + 64
    d.ellipse([cx - 7, cyc - 7, cx + 7, cyc + 7], outline=(255, 255, 255), width=2)
    d.text((pad, y2 + 134), f"探针点 p={tuple(anat['probe']['pixel'])} 在下一层的关系", fill=INK, font=font(12))
    d.text((pad, y2 + 151), "（R0 的一行还原成 16×16，白圈=自己）", fill=DIM, font=font(10))
    ax = pad + 128 + 26
    for l in range(L):
        im = ramp_img(aff[l], 98, vmax=float(aff[l].max()) or 1.0)
        paste_box(canvas, d, im, ax, y2)
        d.text((ax, y2 + 104), f"L{l} 邻域亲和", fill=INK, font=font(11))
        ax += 98 + 16
    # 右侧说明
    ex = ax + 14
    tr0 = anat["transitions"][0]
    y2_1 = anat["transitions"][1] if L > 1 else None
    expl = [
        "怎么读 R：",
        f"· R0 对角线均值 {tr0['same_point_mean_cos']:.2f}，非对角 {tr0['any_point_mean_cos']:.2f}"
        f"（×{tr0['same_over_any']}）——上下层同一点并不比别的点更像；",
        "  层间信息不是靠颜色自相似「照搬」，而是靠该像素自己的小网络 W_l[p] 改写颜色。",
    ]
    if y2_1:
        expl.append(f"· 越往深层 R 越均匀偏亮（L1→L2 任意点 {y2_1['any_point_mean_cos']:.2f}）："
                    "深层颜色趋同，关系矩阵变成「全连接」。")
    expl += [
        "· 探针行（左）：把第 0 层点 p 与第 1 层全部 256 点的关系还原成图，亮处=下一层里和它像的点；",
        "· 邻域亲和 s_d（中）：图内 4 邻域 RGB 余弦均值，是传播权重（颜色越像，邻居响应传得越多）。",
    ]
    ey = y2 + 2
    for ln in expl:
        for wl in wrap_lines(ln, font(11), W - pad - ex):
            d.text((ex, ey), wl, fill=INK if ln.endswith("：") else DIM, font=font(11))
            ey += 17

    # ---------------- D 点的内部 ----------------
    yD = y2 + 178
    d.text((pad, yD), "D · 一个点的内部：探针像素在每层的小网络 W_l[p]（4×4 色块）与逐层影响图",
           fill=INK, font=font(19))
    d.text((pad, yD + 28),
           "红=正权重，蓝=负权重，亮=幅值（各色块各自归一化）；同一个像素 p 在每一层都有自己的 4×4 小网络，上下层的点通过它竖直相连。",
           fill=DIM, font=font(13))
    dy = yD + 66

    gx = pad
    d.text((gx, dy - 18), f"探针 p={tuple(anat['probe']['pixel'])} 各层 W_l[p]", fill=INK, font=font(12))
    for l in range(L):
        im = Image.fromarray(weight_rgb(net.W[l][ph, pw]), "RGB").resize((58, 58), Image.Resampling.NEAREST)
        paste_box(canvas, d, im, gx + l * 70, dy)
        d.text((gx + l * 70, dy + 63), f"L{l} W", fill=DIM, font=font(11))

    ix = gx + L * 70 + 22
    d.text((ix, dy - 18), "逐层影响图 |∂logit/∂x_l|（各自归一化）", fill=INK, font=font(12))
    for l in range(L + 1):
        im = ramp_img(infl[l], 88, vmax=float(infl[l].max()) or 1.0)
        paste_box(canvas, d, im, ix + l * 100, dy)
        d.text((ix + l * 100, dy + 93), f"第 {l} 层", fill=DIM, font=font(11))

    tx2 = ix + (L + 1) * 100 + 8
    top_lines = [f"探针 p={tuple(anat['probe']['pixel'])} 在下一层最相关的点："]
    for nb in anat["probe"]["top_related_in_layer1"]:
        top_lines.append(f"  {tuple(nb['pixel'])}  cos {nb['cos']:.3f}")
    top_lines += ["", "探针输入颜色 RGB:", f"  {tuple(anat['probe']['input_color'])}",
                  "", "影响图越往后越散 = 深度把",
                  "单点影响摊到整张图（看熵值）。"]
    for k, ln in enumerate(top_lines):
        d.text((tx2, dy - 2 + k * 17), ln, fill=INK if k == 0 else DIM, font=font(11))

    # ---------------- E 结论 ----------------
    yE = dy + 128
    concl = res.get("conclusion", [])
    fnt = font(12)
    wrapped = []
    for i, c in enumerate(concl):
        wrapped += wrap_lines(f"{i + 1}) {c}", fnt, W - 2 * pad - 24)
        wrapped.append("")
    box_h = 16 + len(wrapped) * 19
    d.rectangle([pad, yE, W - pad, yE + box_h], fill=(243, 243, 241))
    yy = yE + 9
    for ln in wrapped[:-1]:
        d.text((pad + 12, yy), ln, fill=(48, 48, 52), font=fnt)
        yy += 19

    content_bottom = yE + box_h + 12
    print(f"[layout] content bottom = {content_bottom} (canvas H={H})")
    canvas = canvas.crop((0, 0, W, min(content_bottom, H)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(f"[layered-visual] wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1024:.0f} KB  "
          f"size={canvas.size}")


if __name__ == "__main__":
    main()
