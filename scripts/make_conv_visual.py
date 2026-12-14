"""卷积 / n-gram 图片层可视化：experiments/textures/conv_network.png

A 层的种类：共享卷积 / 位置偏置卷积 / 位置专属 n-gram / 多通道卷积（一叠 RGBA 图）/ 池化与读出
B 架构对照：共享卷积、n-gram（不同 k / stride / 层数）与多通道卷积栈的参数量 / 训练 / 测试
C 摊开最好的模型：一条查询每过一层多一张（或一叠）图，层与层尺寸可以不同
D 卷积核 / n-gram 解剖：某像素读到的 k×k 颜色块 + 它自己的 k×k×4→4 权重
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

from ppn.conv_net import LocalPatch2d, PatchConv2d
from ppn.conv_cnn import ConvPictureNet, MultiPatchConv2d
from ppn.picture_layers import MaxPool2d, AvgPool2d, PictureStack

OUT = ROOT / "experiments" / "textures" / "conv_network.png"
RES = ROOT / "experiments" / "conv_net_results.json"
MODEL = ROOT / "experiments" / "conv_stack_model.npz"
SAMPLE = ROOT / "experiments" / "textures" / "conv_net_sample.npz"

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

_RAMP = [(0.0, (10, 14, 32)), (0.22, (46, 30, 94)), (0.45, (132, 42, 110)),
         (0.68, (222, 98, 60)), (0.86, (250, 190, 86)), (1.0, (255, 248, 216))]


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def tex_img(tex: np.ndarray, px: int) -> Image.Image:
    rgb = np.asarray(tex[..., :3], np.float32)
    m = float(np.percentile(rgb, 99.5)) or float(rgb.max()) or 1.0
    rgb = np.clip(rgb / m, 0, 1) ** 0.6
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB").resize((px, px), Image.Resampling.NEAREST)


def gray_img(a: np.ndarray, px: int) -> Image.Image:
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    g = (a * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g, g, g], -1), "RGB").resize((px, px), Image.Resampling.NEAREST)


def swatch(rgb, px: int) -> Image.Image:
    c = tuple(int(np.clip(float(v), 0, 1) * 255) for v in rgb[:3])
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
    f1, f2 = font(10), font(8)
    w = max(f1.getlength(tag), f2.getlength(sub)) + 10
    d.rounded_rectangle([cx - w / 2, cy - 15, cx + w / 2, cy + 13], radius=5,
                        fill=(255, 255, 255), outline=col, width=1)
    d.text((cx - f1.getlength(tag) / 2, cy - 14), tag, fill=col, font=f1)
    d.text((cx - f2.getlength(sub) / 2, cy + 1), sub, fill=DIM, font=f2)


def short_desc(m: dict) -> str:
    d = m.get("describe", "")
    d = d.replace("Conv", "C").replace("MaxPool2", "MP").replace("AvgPool2", "AP")
    d = d.replace("Ngram", "N").replace(" k", "k").replace(" s", "s")
    return d


def layer_label(lay) -> tuple[str, str]:
    if isinstance(lay, MultiPatchConv2d):
        tag = f"Conv{lay.in_ch}→{lay.out_ch} k{lay.k}s{lay.stride}" + ("+pos" if lay.pos else "")
        col = BLUE if lay.pos else TEAL
    elif isinstance(lay, PatchConv2d):
        tag = f"Conv k{lay.k}s{lay.stride}" + ("+pos" if lay.pos else "")
        col = BLUE if lay.pos else TEAL
    elif isinstance(lay, LocalPatch2d):
        tag = f"Ngram k{lay.k}s{lay.stride}"
        col = GOLD
    elif isinstance(lay, MaxPool2d):
        tag, col = f"MaxPool{lay.k}", GREEN
    elif isinstance(lay, AvgPool2d):
        tag, col = f"AvgPool{lay.k}", GREEN
    else:
        tag, col = type(lay).__name__, GREY
    sub = "0 参" if lay.n_params == 0 else f"{lay.n_params:,} 参"
    if getattr(lay, "gamma", 0) > 0:
        tag += f" γ{lay.gamma:g}"
    return tag, sub, col


def pick_probe(net, stages, x):
    """找一个有 3×3 n-gram 或卷积的层，取内部像素里响应最强的当探针（受野不越界）。"""
    for k, lay in enumerate(net.layers):
        if isinstance(lay, (LocalPatch2d, PatchConv2d, MultiPatchConv2d)):
            out = stages[k + 1]
            inp = stages[k]
            if out.shape[0] >= 4 and inp.shape[0] >= 3:
                energy = np.abs(out[..., :min(4, out.shape[-1])] - 0.5).mean(-1)
                ksz = getattr(lay, "k", 3)
                st = getattr(lay, "stride", 1)
                pl = getattr(lay, "padding", ksz // 2)
                for yy in range(out.shape[0]):
                    for xx in range(out.shape[1]):
                        y0, x0 = yy * st - pl, xx * st - pl
                        if y0 < 0 or x0 < 0 or y0 + ksz > inp.shape[0] or x0 + ksz > inp.shape[1]:
                            energy[yy, xx] = -1.0
                if float(energy.max()) >= 0:
                    py, px = np.unravel_index(int(energy.argmax()), energy.shape)
                    return k, lay, int(py), int(px)
    return 0, net.layers[0], 0, 0


def main() -> None:
    res = json.loads(RES.read_text(encoding="utf-8"))
    methods = res["methods"]
    sample = res["sample"]
    sp = np.load(SAMPLE)
    x = sp["x"].astype(np.float32)

    best = res["best_model"]
    if best.get("family") == "ConvPictureNet":
        net = ConvPictureNet.load(MODEL)
    else:
        net = PictureStack.load(MODEL)
    L = len(net.layers)
    stages = [sp[f"stage{k}"] for k in range(L + 1)]
    dims = [s.shape[0] for s in stages]
    chans = [s.shape[-1] for s in stages]

    W, pad = 1240, 30
    H = 2600
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # ---------------- 标题 ----------------
    d.text((pad, 14),
           "卷积 / n-gram 图片层：不就是卷积嘛——每层吃一张（或一叠）RGBA 图、吐一样的东西，老显卡纯 CPU 就能跑",
           fill=INK, font=font(23))
    d.text((pad, 48),
           f"7 领域对话路由（3500 训练 / 840 测试，16×16 纹理）· 每 4 通道 = 一张 RGBA 图 · 手写 backward + Adam · "
           f"本次最好 {best['method']} = {best['acc'] * 100:.1f}%（{best['n_params']:,} 参）",
           fill=DIM, font=font(12))

    # ---------------- A 层的种类 ----------------
    y = 84
    d.text((pad, y), "A · 卷积 / n-gram 图片层：局部像素块加权求和 + 权重共享与否 + 尺寸可变（stride / 池化）",
           fill=INK, font=font(17))
    cards = [
        ("共享卷积 PatchConv2d", BLUE,
         ["z[p] = Σ_{i,j} x[p·s+ij]·W[i,j] + b",
          "a = tanh(z) → 可选邻居颜色传播",
          "y = 0.5·(tanh(g)+1) 仍是 RGBA",
          "W: k×k×4×4 全图像素共享"],
         "图 h×w → oh×ow · k²·16+4 参"),
        ("位置偏置卷积 Conv+pos", TEAL,
         ["同上，再加每个位置的 P[h,w]",
          "z += P[h,w]   (oh×ow×4)",
          "哈希纹理落点自带位置身份",
          "共享核丢位置 → 用 P 补回来"],
         "多 oh·ow·4 参 · 层间尺寸可变"),
        ("位置专属 n-gram LocalPatch2d", GOLD,
         ["每像素自己一套 k×k×4→4 核",
          "z[h,w] = Σ patch·W[h,w,i,j]+b",
          "k=1 前馈；k=3 = 9 元 n-gram",
          "stride 2 直接把图缩小一半"],
         "图 h×w → oh×ow · 每像素 k²·16+4 参"),
        ("多通道卷积 MultiPatchConv2d", RED,
         ["Cin→Cout，每 4 通道一张 RGBA 图",
          "W: k×k×Cin×Cout 共享 + 位置 P",
          "2×2 池化缩小图、通道不变",
          "读出：Σ(last-0.5)·W_out + b_out"],
         "一层 = 一叠图 · 4→12→16→16"),
        ("池化 / 读出", GREEN,
         ["MaxPool：2×2 块逐通道取最大",
          "AvgPool：2×2 块逐通道求均值",
          "反向：Max 只回传胜者",
          "读出前减 0.5 防 logits 饱和"],
         "池化 0 参 · 读出 Cout·C+C 参"),
    ]
    cw, chh, gap = (W - 2 * pad - 4 * 10) // 5, 126, 10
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
        d.text((cx + 8, cy0 + chh - 18), foot, fill=col, font=font(9))
    yA_end = cy0 + chh + 10

    # ---------------- B 架构对照 ----------------
    yB = yA_end
    d.text((pad, yB),
           "B · 架构对照：同一 7 领域划分，共享卷积（k=3/5 ±位置）/ 位置专属 n-gram（k=2/3, stride, 多层）/ 多通道卷积栈 / 长训练",
           fill=INK, font=font(17))
    d.text((pad, yB + 26),
           "测试 = 840 条留出集；30ep = batch 64 lr 8e-3；长训练 = 120ep lr 8e-3 余弦退火到 5e-4；"
           "参照 PixelNet 每像素 4→8 = 82.9%。",
           fill=DIM, font=font(11))
    order = [k for k in methods if not k.endswith("_long")]
    order = sorted(order, key=lambda k: -methods[k]["acc"])
    rows = []
    for key in order:
        m = methods[key]
        fam_col = RED if m.get("family") == "conv_picture_net" else (
            GOLD if (m.get("family") == "picture_stack" and "ngram" in key) else BLUE)
        rows.append((key, short_desc(m), m["n_params"], m["train_acc"], m["acc"], fam_col))
        lk = key + "_long"
        if lk in methods:
            ml = methods[lk]
            rows.append((key + " · 120ep 长训练", short_desc(ml), ml["n_params"],
                         ml["train_acc"], ml["acc"], GREEN))
    # 按名字把长训练行贴到对应基础行后面
    tb_y = yB + 54
    col_name, col_chain, col_par, col_tr, col_bar = pad, pad + 248, pad + 632, pad + 700, pad + 772
    for xh, htxt in ((col_name, "配置"), (col_chain, "层顺序（从输入到读出）"), (col_par, "参数量"),
                     (col_tr, "训练"), (col_bar, "测试准确率（840 条）")):
        d.text((xh, tb_y), htxt, fill=DIM, font=font(11))
    bar_max = 250
    rh = 25
    for i, (name, chain, npar, tr_acc, acc, col) in enumerate(rows):
        yy = tb_y + 20 + i * rh
        if i % 2 == 0:
            d.rectangle([pad - 6, yy - 3, W - pad, yy + rh - 6], fill=(244, 244, 242))
        d.text((col_name, yy), name[:34], fill=INK, font=font(10))
        d.text((col_chain, yy), chain[:64], fill=DIM, font=font(9))
        d.text((col_par, yy), f"{npar:,}", fill=INK, font=font(10))
        d.text((col_tr, yy), f"{tr_acc * 100:.1f}%", fill=DIM, font=font(10))
        d.rectangle([col_bar, yy + 2, col_bar + bar_max, yy + 15], fill=(233, 233, 236))
        bl = max(2, int(bar_max * acc))
        d.rectangle([col_bar, yy + 2, col_bar + bl, yy + 15], fill=col)
        d.text((col_bar + bl + 5, yy), f"{acc * 100:.1f}%", fill=col, font=font(10))
    # PixelNet 参考线
    ref_acc = res.get("reference", {}).get("pixelnet_per_pixel")
    if ref_acc:
        rx_line = col_bar + int(bar_max * ref_acc)
        d.line([rx_line, tb_y + 16, rx_line, tb_y + 20 + len(rows) * rh], fill=GOLD, width=1)
        d.text((rx_line - 56, tb_y + 20 + len(rows) * rh + 2), f"PixelNet 82.9%", fill=GOLD, font=font(9))
    tb_end = tb_y + 20 + len(rows) * rh + (16 if ref_acc else 4)

    # ---------------- C 摊开最好模型 ----------------
    yC = tb_end + 10
    d.text((pad, yC),
           f"C · 摊开本次最好模型（{best['method']}）：一条查询每过一层多一张（或一叠）图，层与层尺寸可以不一样",
           fill=INK, font=font(17))
    d.text((pad, yC + 26),
           f"{net.describe()}   —   图上尺寸 = 真实像素数；层间标签给出卷积核大小 / stride / 参数量。",
           fill=DIM, font=font(11))
    scale = 8
    ys_img = yC + 84
    band_h = 128
    xs_img = []
    cx = pad
    for k in range(L + 1):
        px = max(12, dims[k] * scale)
        xs_img.append((cx, px))
        cx += px
        if k < L:
            cx += max(68, int(font(9).getlength(layer_label(net.layers[k])[0])) + 22)
    for k in range(L):
        x0, p0 = xs_img[k]
        x1, p1 = xs_img[k + 1]
        mid = (x0 + p0 + x1) / 2
        arrow(d, x0 + p0 + 2, x1 - 1, ys_img + band_h // 2, col=(198, 198, 204))
        tag, sub, col = layer_label(net.layers[k])
        layer_tag(d, mid, ys_img + band_h / 2, tag, sub, col)
    for k in range(L + 1):
        x0, px = xs_img[k]
        im = tex_img(stages[k], px)
        paste_box(canvas, d, im, x0, int(ys_img + (band_h - px) / 2))
        g = chans[k] // 4
        cap = "输入纹理 x0" if k == 0 else f"图 {k}"
        d.text((x0, ys_img + band_h + 4), cap, fill=INK, font=font(9))
        d.text((x0, ys_img + band_h + 17), f"{dims[k]}×{dims[k]}×{chans[k]}"
               + (f" · {g}张" if g > 1 else " · RGBA"), fill=DIM, font=font(8))
        if g > 1:
            # 把这一层的其余通道组缩略画出来
            for gg in range(1, min(g, 6)):
                mini = tex_img(stages[k][..., gg * 4:(gg + 1) * 4], 26)
                paste_box(canvas, d, mini, x0 + 2 + (gg - 1) * 28, ys_img + band_h + 34)
    # 右侧读出
    rx = max(xs_img[-1][0] + xs_img[-1][1] + 40, W - pad - 236)
    rw = W - pad - rx
    d.text((rx, ys_img - 16), f"读出：{dims[-1]}×{dims[-1]}×{chans[-1]} 求和 → 7 类概率", fill=INK, font=font(10))
    qlines = wrap_lines(f"「{sample['query']}」", font(9), rw)
    yy = ys_img + 4
    for ln in qlines[:3]:
        d.text((rx, yy), ln, fill=DIM, font=font(9))
        yy += 14
    yy += 2
    probs = sample["probs"]
    truth = DOM_NAME.get(sample["true_domain"], sample["true_domain"])
    pred = DOM_NAME.get(sample["pred_domain"], sample["pred_domain"])
    d.text((rx, yy), f"真相 {truth} → 预测 {pred}", fill=GREEN if pred == truth else RED, font=font(10))
    yy += 21
    doms = list(DOM_NAME)
    bw = rw - 48
    for i, dn in enumerate(doms):
        p = probs[i] if i < len(probs) else 0.0
        d.text((rx, yy - 2), DOM_NAME[dn], fill=DIM, font=font(8))
        d.rectangle([rx + 40, yy, rx + 40 + bw, yy + 9], fill=(236, 236, 239))
        d.rectangle([rx + 40, yy, rx + 40 + max(1, int(bw * p)), yy + 9],
                    fill=GOLD if p == max(probs) else GREY)
        d.text((rx + 40 + bw - 2, yy - 3), f"{p:.2f}", fill=DIM, font=font(7))
        yy += 14
    yC_end = max(ys_img + band_h + 66, yy) + 6

    # ---------------- D 核解剖 ----------------
    yD = yC_end
    d.text((pad, yD),
           "D · 卷积核 / n-gram 解剖：某个像素读了哪一块颜色（受野），以及它自己的 k×k×4→4 权重长什么样",
           fill=INK, font=font(17))
    k_lay, lay, py, px = pick_probe(net, stages, x)
    inp = stages[k_lay]                 # 该层输入图（C 通道）
    out = stages[k_lay + 1]
    ksz = getattr(lay, "k", 3)
    pad_l = getattr(lay, "padding", ksz // 2)
    st = getattr(lay, "stride", 1)
    # 受野在原图上的起点
    H_in, W_in = inp.shape[0], inp.shape[1]
    y0 = py * st - pad_l
    x0 = px * st - pad_l
    cell = 46
    iy = yD + 66
    d.text((pad, iy - 20), f"第 {k_lay} 层（{type(lay).__name__}）· 输出像素 p=({py},{px}) · "
                           f"受野 = 输入图上 {ksz}×{ksz} 窗口（stride {st}, pad {pad_l}）", fill=INK, font=font(11))
    # 画受野：输入图缩略（若太大则直接画局部窗口）
    gx = pad
    for i in range(ksz):
        for j in range(ksz):
            yy_, xx_ = y0 + i, x0 + j
            if 0 <= yy_ < H_in and 0 <= xx_ < W_in:
                rgb = inp[yy_, xx_, :3]
                d.text((gx + j * (cell + 4), iy + i * (cell + 18) - 12), f"({yy_},{xx_})",
                       fill=DIM, font=font(7))
                canvas.paste(swatch(rgb, cell), (gx + j * (cell + 4), iy + i * (cell + 18)))
                d.rectangle([gx + j * (cell + 4) - 1, iy + i * (cell + 18) - 1,
                             gx + j * (cell + 4) + cell, iy + i * (cell + 18) + cell], outline=GRID)
            else:
                d.rectangle([gx + j * (cell + 4), iy + i * (cell + 18),
                             gx + j * (cell + 4) + cell, iy + i * (cell + 18) + cell],
                            fill=(232, 232, 236), outline=GRID)
    wx = gx + ksz * (cell + 4) + 10
    arrow(d, wx, wx + 46, iy + ksz * (cell + 18) // 2)
    ox = wx + 54
    out_rgb = out[py, px, :3]
    canvas.paste(swatch(out_rgb, 58), (ox, iy + ksz * (cell + 18) // 2 - 29))
    d.rectangle([ox - 1, iy + ksz * (cell + 18) // 2 - 30,
                 ox + 58, iy + ksz * (cell + 18) // 2 + 29], outline=BLUE)
    d.text((ox, iy + ksz * (cell + 18) // 2 + 34),
           f"输出像素颜色 ({','.join(f'{v:.2f}' for v in out_rgb)})", fill=DIM, font=font(9))

    # 右侧画这个像素的权重：k×k 个 4×4 块（红=正，蓝=负，亮=强）
    kx = ox + 230
    d.text((kx, iy - 20), "该像素的权重：每个偏移一个 4→4 块（红=正，蓝=负，亮度=相对幅值）",
           fill=INK, font=font(11))
    if isinstance(lay, LocalPatch2d):
        Wk = lay.W[py, px]                        # (k,k,4,4)
    elif isinstance(lay, PatchConv2d):
        Wk = lay.W                                # (k,k,4,4) 共享核
    elif isinstance(lay, MultiPatchConv2d):
        Wk = lay.W[:, :, :4, :4]                  # 取前 4 进前 4 出的子块示意
    else:
        Wk = np.zeros((ksz, ksz, 4, 4), np.float32)
    maxabs = float(np.abs(Wk).max()) or 1.0
    bsz = 30
    for i in range(ksz):
        for j in range(ksz):
            blk = Wk[i, j]
            bx = kx + j * (bsz * 4 + 26) + 16
            by = iy + i * (bsz * 4 + 28) + 16
            for a in range(4):
                for b in range(4):
                    v = float(blk[a, b]) / maxabs
                    t = min(abs(v), 1.0)
                    if v >= 0:
                        col = (int(235 - 45 * (1 - t)), int(235 - 190 * t), int(235 - 190 * t))
                    else:
                        col = (int(235 - 190 * t), int(235 - 190 * t), int(235 - 40 * (1 - t)))
                    d.rectangle([bx + b * bsz, by + a * bsz, bx + (b + 1) * bsz - 1,
                                 by + (a + 1) * bsz - 1], fill=col)
            d.rectangle([bx - 1, by - 1, bx + 4 * bsz, by + 4 * bsz], outline=GRID)
            d.text((bx, by - 11), f"({i},{j})", fill=DIM, font=font(7))
    note_x = kx
    note_y = iy + ksz * (bsz * 4 + 28) + 24
    if isinstance(lay, LocalPatch2d):
        note = (f"LocalPatch2d：位置 ({py},{px}) 专属 3×3×4→4 核，仅这一个像素的这份权重 {Wk.size} 个数；"
                f"整层 {lay.n_params:,} 参 = 每个像素各自一套（不共享）。k=1 时退化成逐像素 4→4 前馈。")
    elif isinstance(lay, PatchConv2d):
        note = (f"PatchConv2d：同一份 k×k×4→4 卷积核 W 在所有位置共享（{Wk.size} + b {lay.b.size} 个数"
                + (f" + 位置偏置 P {lay.P.size} 个数" if lay.P is not None else "")
                + "）。输入哈希纹理的落点带位置身份：共享核读局部颜色，pos 偏置负责记住'我在哪'。")
    else:
        note = (f"MultiPatchConv2d：一层多张 RGBA 图（{lay.in_ch}→{lay.out_ch} 通道 = "
                f"{lay.in_ch // 4}→{lay.out_ch // 4} 张图），共享 k×k×Cin×Cout 卷积核 + 位置偏置；"
                f"这里只画前 4 进前 4 出的子块。")
    for ln in wrap_lines(note, font(10), W - pad - note_x - 20)[:3]:
        d.text((note_x, note_y), ln, fill=DIM, font=font(10))
        note_y += 16
    yD_end = max(iy + ksz * (cell + 18) + 20, note_y) + 8

    # ---------------- E 结论 ----------------
    yE = yD_end + 6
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
    print(f"[conv-visual] wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1024:.0f} KB  "
          f"size={canvas.size}")


if __name__ == "__main__":
    main()
