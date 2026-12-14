"""大图 × 深层图片网络可视化：experiments/textures/big_picture_network.png

A 图变大：同一句话画到 16×16（256 像素）与 32×32（1024 像素），RGB + A 门控对照，信号更稀
B 层变多：30ep 对照表（16×16 小图 vs 32×32 大图，1~11 层 + 卷积栈）+ 80ep 长训练
C 摊开最佳模型：每过一层多一张图（32×32 → 16×16 → 8×8 → 4×4），每张图 RGB 与 A 通道并排
D 逐层统计：尺寸 / 参数量 / 通道均值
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

OUT = ROOT / "experiments" / "textures" / "big_picture_network.png"
RES = ROOT / "experiments" / "big_picture_results.json"
MODEL = ROOT / "experiments" / "big_picture_model.npz"
SAMPLE = ROOT / "experiments" / "textures" / "big_picture_sample.npz"
DEEP_MODEL = ROOT / "experiments" / "big_deep_model.npz"
DEEP_SAMPLE = ROOT / "experiments" / "textures" / "big_deep_sample.npz"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (200, 68, 60)
BLUE = (44, 98, 176)
TEAL = (22, 126, 138)
GOLD = (190, 136, 36)
GREY = (140, 144, 152)
GRID = (224, 224, 228)
CARD = (243, 243, 241)

DOM_NAME = {"elder": "养老", "ecommerce": "电商客服", "psychology": "心理", "medical": "医疗",
            "travel": "旅游", "encyclopedia": "百科", "daily_chat": "自建日常"}
SHORT = {"PixelFeedForward": "FF", "SharedFeedForward": "Shared", "ColorRelationLayer": "Rel",
         "AvgPool2d": "AvgPool", "MaxPool2d": "MaxPool", "PatchConv2d": "Conv",
         "LocalPatch2d": "Ngram", "Readout": "读出"}
KIND_COL = {"ff": BLUE, "shared": TEAL, "rel": GOLD, "avgpool": GREEN, "maxpool": GREEN,
            "conv": GOLD, "ngram": GOLD}


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def tex_img(tex: np.ndarray, px: int) -> Image.Image:
    rgb = np.asarray(tex[..., :3], np.float32)
    m = float(np.percentile(rgb, 99.5)) or float(rgb.max()) or 1.0
    rgb = np.clip(rgb / m, 0, 1) ** 0.65
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB").resize((px, px), Image.Resampling.NEAREST)


def gray_img(a: np.ndarray, px: int) -> Image.Image:
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    g = (a * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g, g, g], -1), "RGB").resize((px, px), Image.Resampling.NEAREST)


def wrap_lines(text: str, fnt, max_w: int) -> list[str]:
    lines, cur, word = [], "", ""
    for ch in text:
        if fnt.getlength(cur + ch) > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def paste_box(canvas, d, im, x, y):
    canvas.paste(im, (x, y))
    d.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=GRID)


def arrow(d, x0, x1, y, col=DIM):
    d.line([x0, y, x1 - 6, y], fill=col, width=2)
    d.polygon([(x1, y), (x1 - 8, y - 5), (x1 - 8, y + 5)], fill=col)


def layer_short(lay, row: dict) -> str:
    tag = SHORT.get(row["name"], row["name"])
    if row["kind"] in ("conv", "ngram"):
        tag += f" k{lay.k} s{lay.stride}"
    if lay.gamma > 0 and row["kind"] in ("ff", "shared", "rel", "conv", "ngram"):
        tag += f" γ{lay.gamma:g}"
    return tag


def chain_text(arch: list[dict]) -> str:
    out = []
    for r in arch:
        t = SHORT.get(r["name"], r["name"])
        if r["kind"] == "readout":
            out.append(f"读出{r['in_size']}²")
        elif r["in_size"] != r["out_size"]:
            out.append(f"{t}{r['in_size']}→{r['out_size']}")
        else:
            out.append(f"{t}{r['in_size']}")
    return "·".join(out)


def main() -> None:
    res = json.loads(RES.read_text(encoding="utf-8"))
    methods = res["methods"]
    meta = res["meta"]
    ref = res.get("reference", {})
    best = res["best_model"]
    sample = res["sample"]
    net = PictureStack.load(MODEL)
    sp = np.load(SAMPLE)
    L = len(net.layers)
    stages = [sp[f"stage{k}"].astype(np.float32) for k in range(L + 1)]
    dims = [s.shape[0] for s in stages]
    arch = net.arch_summary()
    layer_rows = arch[:L]
    # 深层栈（用于摊开每层图片）
    dmeta = res["best_deep_model"]
    dsample = res["deep_sample"]
    dnet = PictureStack.load(DEEP_MODEL)
    dsp = np.load(DEEP_SAMPLE)
    dL = len(dnet.layers)
    dstages = [dsp[f"stage{k}"].astype(np.float32) for k in range(dL + 1)]
    ddims = [s.shape[0] for s in dstages]
    darch = dnet.arch_summary()
    dlayer_rows = darch[:dL]
    best_m = methods[best["method"]]

    W, pad = 1640, 30
    # 先算总高度（用临时画布量文本）
    probe = Image.new("RGB", (W, 10), BG)
    pd = ImageDraw.Draw(probe)

    # 结论行预排
    concl_lines = []
    for c in res.get("conclusion", []):
        for ln in wrap_lines("• " + c, font(12), W - 2 * pad - 8):
            concl_lines.append(ln)
    concl_h = 34 + len(concl_lines) * 20 + 20

    y = 0
    yA = 88
    hA = 430
    yB = yA + hA
    hB = 84 + 24 * (len(methods) + 2) + 14
    yC = yB + hB
    rows_c = (dL + 1 + 3) // 4
    card_h, gap_c, gap_r = 300, 16, 14
    hC = 74 + rows_c * card_h + (rows_c - 1) * gap_r + 18
    yD = yC + hC
    hD = 34 + 20 * (dL + 2) + 14
    yE = yD + hD
    H = yE + concl_h + 20

    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # ---------------- 标题 ----------------
    d.text((pad, 14),
           "大图 × 深层图片网络：把每层 RGBA 图从 16×16 放大到 32×32，叠到 11 层，从头训练",
           fill=INK, font=font(25))
    ts = meta["texture_stats"]
    d.text((pad, 52),
           f"7 领域对话路由（3500 训练 / 840 测试）· 每层吃一张 32×32×4 RGBA 图、吐一张 RGBA 图 · "
           f"手写 backward + Adam（纯 CPU）· 32×32 大图有颜色的像素只占 {ts['32']['lit_frac'] * 100:.1f}%"
           f"（16×16 是 {ts['16']['lit_frac'] * 100:.1f}%）· 最强 {best['method']} = {best['acc'] * 100:.1f}%"
           f"（{best['n_layers']} 层 {best['n_params']:,} 参）",
           fill=DIM, font=font(12))

    # ---------------- A 图变大 ----------------
    d.text((pad, yA), "A · 图变大：同一句话的纹理 16×16（256 像素） vs 32×32（1024 像素）—— token 数不变，铺得更稀",
           fill=INK, font=font(17))
    x16 = sp["x16"].astype(np.float32)
    x32 = sp["x"].astype(np.float32)
    qtxt = f"查询：「{sample['query']}」"
    d.text((pad, yA + 28), qtxt, fill=DIM, font=font(12))

    # 16×16 面板（RGB 与 A 并排，各 160）
    bx1, by = pad, yA + 54
    d.rectangle([bx1, by, bx1 + 380, by + 340], fill=CARD, outline=GRID)
    d.text((bx1 + 12, by + 10),
           f"16×16 小图 · {ts['16']['pixels']} 像素 · 有颜色像素 {ts['16']['lit_frac'] * 100:.1f}% · 平均 A {ts['16']['mean_alpha']:.3f}",
           fill=INK, font=font(12))
    paste_box(canvas, d, tex_img(x16, 160), bx1 + 16, by + 48)
    paste_box(canvas, d, gray_img(x16[..., 3], 160), bx1 + 192, by + 48)
    d.text((bx1 + 60, by + 214), "RGB 通道", fill=DIM, font=font(10))
    d.text((bx1 + 236, by + 214), "A 门控", fill=DIM, font=font(10))
    d.text((bx1 + 16, by + 246), "同一段文本只命中约 30~60 个像素（哈希落点）；", fill=DIM, font=font(10))
    d.text((bx1 + 16, by + 264), "256 格里每格被选中的概率大，图显得「满」。", fill=DIM, font=font(10))
    d.text((bx1 + 16, by + 290), "像素块 = 1 格 → 画成 10×10 小块", fill=GREY, font=font(10))

    # 箭头
    arrow(d, bx1 + 390, bx1 + 446, by + 150, col=BLUE)
    d.text((bx1 + 392, by + 124), "size 16→32", fill=BLUE, font=font(10))
    d.text((bx1 + 398, by + 160), "4× 像素", fill=DIM, font=font(10))

    # 32×32 面板
    bx2 = bx1 + 458
    pw = 480
    d.rectangle([bx2, by, bx2 + pw, by + 340], fill=(255, 255, 255), outline=GRID)
    d.text((bx2 + 12, by + 10), f"32×32 大图 · {ts['32']['pixels']} 像素 · 有颜色像素 {ts['32']['lit_frac'] * 100:.1f}% · 平均 A {ts['32']['mean_alpha']:.3f}",
           fill=INK, font=font(12))
    paste_box(canvas, d, tex_img(x32, 200), bx2 + 22, by + 48)
    paste_box(canvas, d, gray_img(x32[..., 3], 200), bx2 + 240, by + 48)
    d.text((bx2 + 88, by + 252), "RGB 通道", fill=DIM, font=font(10))
    d.text((bx2 + 306, by + 252), "A 门控", fill=DIM, font=font(10))
    d.text((bx2 + 16, by + 278), "同样的 token 撒在 4 倍像素上 → 亮点更稀疏、更暗；", fill=DIM, font=font(10))
    d.text((bx2 + 16, by + 296), "要后面池化/深层把这些颜色重新收拢、改写。", fill=DIM, font=font(10))
    d.text((bx2 + 16, by + 318), "像素块 = 1 格 → 画成 6×6 小块", fill=GREY, font=font(10))

    # 右侧文字说明
    tx = bx2 + pw + 26
    tw = W - pad - tx
    notes = [
        ("大图怎么来的", BLUE, [
            "HybridCodec(size=32) 把文本拆成字节 2-gram + 字符共现，",
            "用 3 个哈希函数把每个 token 投到 32×32 的 RGB 三个落点，",
            "Alpha 记录命中次数（门控）。没有新增任何参数。",
            "图从 16×16 变 32×32：参数量×4（每像素一个小网络），",
            "但固定 token 数下像素被点亮比例从 46.6% 掉到 17.8%。",
        ]),
        ("网络怎么变深", GOLD, [
            "PictureStack 每一层仍是「RGBA 图 → RGBA 图」：",
            "FF 层逐像素 4→4 小网络 + 邻居颜色关系传播（每像素 20 参），",
            "MaxPool 2×2 逐通道取最大把图缩小一半（0 参），",
            "Ngram 层 k×k 位置专属卷积核 + 颜色关系（位置自带身份）。",
            "32→16→8→4：从 1 层到 11 层，从头随机初始化训练。",
        ]),
        ("读出的诚实提醒", RED, [
            "读出仍是最后一张图全图求和 → 4C+C 参。",
            "每像素每层被 RGBA 压成 4→4（20 参），",
            "所以「大图 + 深层」买到的容量受四通道硬约束，",
            "绝对值仍低于 PixelNet 每像素 4→8 的 82.9%，",
            "换来的是每层一张可以直接摊开看的 32×32 RGBA 图。",
        ]),
    ]
    yy = by + 4
    for title, col, lines in notes:
        d.text((tx, yy), title, fill=col, font=font(12))
        yy += 20
        for ln in lines:
            d.text((tx, yy), ln, fill=INK, font=font(10))
            yy += 17
        yy += 12

    # ---------------- B 对照表 ----------------
    d.text((pad, yB),
           "B · 层数 × 图尺寸对照（30 epochs / batch 64 / lr 8e-3；长训练 80 epochs + 余弦退火）",
           fill=INK, font=font(17))
    d.text((pad, yB + 26),
           "每一行是一串按顺序叠起来的图片层；层数 = 前馈/卷积/池化层总数（读出另算）。",
           fill=DIM, font=font(11))
    order = [k for k in methods if not k.endswith("_long")] + [k for k in methods if k.endswith("_long")]
    tb_y = yB + 54
    col_name, col_chain, col_lay, col_par, col_tr, col_bar = (
        pad, pad + 205, pad + 565, pad + 625, pad + 720, pad + 800)
    for xh, htxt in ((col_name, "配置"), (col_chain, "层顺序"), (col_lay, "层数"),
                     (col_par, "参数量"), (col_tr, "训练"), (col_bar, "测试准确率（840 条）")):
        d.text((xh, tb_y), htxt, fill=DIM, font=font(11))
    bar_max = 380
    rh = 24
    for i, key in enumerate(order):
        m = methods[key]
        yy = tb_y + 20 + i * rh
        long = key.endswith("_long")
        if i % 2 == 0:
            d.rectangle([pad - 6, yy - 3, W - pad, yy + rh - 6], fill=(244, 244, 242))
        if m["size"] == 16:
            col = GREY
        else:
            col = GREEN if long else (GOLD if "ngram" in key or "deep11" in key else BLUE)
        d.text((col_name, yy), key, fill=INK, font=font(11))
        d.text((col_chain, yy), chain_text(m["arch"]), fill=DIM, font=font(10))
        d.text((col_lay, yy), str(m["n_layers"]), fill=INK, font=font(11))
        d.text((col_par, yy), f"{m['n_params']:,}", fill=INK, font=font(11))
        d.text((col_tr, yy), f"{m['train_acc'] * 100:.1f}%", fill=DIM, font=font(11))
        bl = max(2, int(bar_max * m["acc"]))
        d.rectangle([col_bar, yy + 2, col_bar + bar_max, yy + 16], fill=(233, 233, 236))
        d.rectangle([col_bar, yy + 2, col_bar + bl, yy + 16], fill=col)
        d.text((col_bar + bl + 6, yy), f"{m['acc'] * 100:.1f}%", fill=col, font=font(11))
    ref_bits = []
    for k, lbl in (("pixelnet_per_pixel", "PixelNet 每像素 4→8"), ("picture_stack16_long", "16×16 图片栈 80ep"),
                   ("conv_long", "卷积/ngram 120ep"), ("attention_best", "稀疏注意力 80ep")):
        if k in ref:
            ref_bits.append(f"{lbl} {ref[k] * 100:.1f}%")
    if ref_bits:
        d.text((pad, tb_y + 20 + len(order) * rh + 2), "参照：" + "   ".join(ref_bits),
               fill=DIM, font=font(10))

    # ---------------- C 摊开深层栈 ----------------
    d.text((pad, yC),
           f"C · 层数多的那个摊开：{dmeta['method']}（{dmeta['n_layers']} 层，{dmeta['n_params']:,} 参，"
           f"30ep {dmeta['acc'] * 100:.1f}%）— {dmeta['describe']}",
           fill=INK, font=font(17))
    d.text((pad, yC + 26),
           f"一条查询「{dsample['query']}」每过一层多一张图（每张画成 176px 方块，最近邻放大）；"
           f"左 RGB=特征，右 A=门控。真相 {DOM_NAME.get(dsample['true_domain'], dsample['true_domain'])} → "
           f"预测 {DOM_NAME.get(dsample['pred_domain'], dsample['pred_domain'])}（p={max(dsample['probs']):.2f}）。"
           "32×32 图 →FF→ 32×32 →MaxPool→ 16×16 →FF→ 16×16 →MaxPool→ 8×8 →FF→ 8×8 →读出。",
           fill=DIM, font=font(11))
    cw = (W - 2 * pad - 3 * gap_c) // 4
    cy0 = yC + 62
    for k in range(dL + 1):
        r, c = divmod(k, 4)
        x0 = pad + c * (cw + gap_c)
        y0 = cy0 + r * (card_h + gap_r)
        if k == 0:
            col = GREY
            sub = f"HybridCodec(size={ddims[0]}) · 32×32×4 RGBA"
            foot = "没有参数"
            bar_txt = f"图 0 · {ddims[k]}×{ddims[k]} · 输入纹理"
        else:
            lay = dnet.layers[k - 1]
            row = dlayer_rows[k - 1]
            col = KIND_COL.get(row["kind"], GREY)
            tag = layer_short(lay, row)
            sub = f"{tag} · {row['in_size']}×{row['in_size']}→{row['out_size']}×{row['out_size']}"
            foot = "0 参" if row["n_params"] == 0 else f"{row['n_params']:,} 参"
            bar_txt = f"图 {k} · {ddims[k]}×{ddims[k]} · {tag}"
        d.rounded_rectangle([x0, y0, x0 + cw, y0 + card_h], radius=8, fill=CARD, outline=GRID)
        d.rectangle([x0, y0, x0 + cw, y0 + 25], fill=col)
        d.text((x0 + 8, y0 + 5), bar_txt, fill=(255, 255, 255), font=font(11))
        d.text((x0 + 8, y0 + 32), sub, fill=INK, font=font(10))
        d.text((x0 + cw - 8 - font(10).getlength(foot), y0 + 32), foot, fill=col, font=font(10))
        ix, iy = x0 + 12, y0 + 56
        paste_box(canvas, d, tex_img(dstages[k], 176), ix, iy)
        paste_box(canvas, d, gray_img(dstages[k][..., 3], 176), ix + 180, iy)
        d.text((ix + 60, iy + 180), "RGB 特征", fill=DIM, font=font(9))
        d.text((ix + 240, iy + 180), "A 门控", fill=DIM, font=font(9))
        d.text((x0 + 10, y0 + card_h - 22),
               f"均值 RGB {float(dstages[k][..., :3].mean()):.3f} · A {float(dstages[k][..., 3].mean()):.3f} · "
               f"最大 A {float(dstages[k][..., 3].max()):.2f}",
               fill=DIM, font=font(9))

    # 空位放最佳 1 层 ngram 对比卡（跨 2 列）
    used_slots = dL + 1
    rem = (4 - used_slots % 4) % 4
    if rem >= 2:
        r = used_slots // 4
        c = used_slots % 4
        x0 = pad + c * (cw + gap_c)
        y0 = cy0 + r * (card_h + gap_r)
        ww = cw * 2 + gap_c
        d.rounded_rectangle([x0, y0, x0 + ww, y0 + card_h], radius=8, fill=(255, 255, 255), outline=GRID)
        d.rectangle([x0, y0, x0 + ww, y0 + 25], fill=GOLD)
        d.text((x0 + 8, y0 + 5),
               f"对照 · 准确率最高的 {best['method']}（{best['n_layers']} 层，{best['n_params']:,} 参，"
               f"测试 {best['acc'] * 100:.1f}% / 训练 {best_m['train_acc'] * 100:.1f}%）",
               fill=(255, 255, 255), font=font(11))
        d.text((x0 + 12, y0 + 34),
               f"同一个任务：3×3 位置专属卷积核 stride 2 把 32×32 每 2 像素读一块 3×3 → 16×16 特征图。",
               fill=INK, font=font(10))
        d.text((x0 + 12, y0 + 52),
               f"「{sample['query']}」真相 {DOM_NAME.get(sample['true_domain'], sample['true_domain'])} → "
               f"预测 {DOM_NAME.get(sample['pred_domain'], sample['pred_domain'])}（p={max(sample['probs']):.2f}）",
               fill=DIM, font=font(10))
        iy = y0 + 78
        paste_box(canvas, d, tex_img(stages[0], 150), x0 + 30, iy)
        arrow(d, x0 + 190, x0 + 244, iy + 75, col=GOLD)
        d.text((x0 + 194, iy + 46), "Ngram k3", fill=GOLD, font=font(9))
        d.text((x0 + 194, iy + 58), "stride 2", fill=DIM, font=font(9))
        paste_box(canvas, d, tex_img(stages[-1], 150), x0 + 254, iy)
        d.text((x0 + 30, iy + 156), "输入 32×32 RGB", fill=DIM, font=font(9))
        d.text((x0 + 254, iy + 156), "特征 16×16 RGB", fill=DIM, font=font(9))
        d.text((x0 + 430, iy + 10), "· 参数 37,923，与 16×16 ngram3 同参数", fill=INK, font=font(10))
        d.text((x0 + 430, iy + 30), "· 大图更好：16×16 30ep 71.1% → 81.5%(80ep)", fill=INK, font=font(10))
        d.text((x0 + 430, iy + 50), "· 位置专属核自带位置身份，共享卷积", fill=DIM, font=font(10))
        d.text((x0 + 430, iy + 68), "  却只有 183 参（16×16 上 46.0%）", fill=DIM, font=font(10))
        d.text((x0 + 430, iy + 92), "· 1 层就能到 81.5%，但训练 99.1%", fill=DIM, font=font(10))
        d.text((x0 + 430, iy + 110), "  过拟合明显；深度栈 5 层 74.3%", fill=DIM, font=font(10))

    # ---------------- D 逐层统计 ----------------
    d.text((pad, yD), f"D · 逐层流水账（{dmeta['method']} 这张样本的真实前向）：形状 / 参数量 / 通道均值",
           fill=INK, font=font(15))
    hy = yD + 28
    cols = (pad, pad + 80, pad + 200, pad + 640, pad + 790, pad + 950, pad + 1120)
    heads = ("图", "尺寸", "这一层的类型", "参数量", "均值 RGB", "均值 A", "最大 A")
    for cx, htxt in zip(cols, heads):
        d.text((cx, hy), htxt, fill=DIM, font=font(10))
    for k in range(dL + 1):
        yy = hy + 20 + k * 20
        dim = f"{ddims[k]}×{ddims[k]}"
        if k == 0:
            tname, par = "输入纹理（HybridCodec size=32）", "0"
        else:
            row = dlayer_rows[k - 1]
            tname = f"{row['name']}  {row['in_size']}→{row['out_size']}"
            par = f"{row['n_params']:,}"
        vals = (f"图 {k}", dim, tname, par,
                f"{float(dstages[k][..., :3].mean()):.3f}", f"{float(dstages[k][..., 3].mean()):.3f}",
                f"{float(dstages[k][..., 3].max()):.2f}")
        for cx, v in zip(cols, vals):
            d.text((cx, yy), v, fill=INK if cx in (cols[0], cols[2]) else DIM, font=font(10))

    # ---------------- E 结论 ----------------
    d.text((pad, yE), "E · 结论", fill=INK, font=font(16))
    yy = yE + 28
    for ln in concl_lines:
        d.text((pad, yy), ln, fill=(48, 48, 52), font=font(12))
        yy += 20

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, optimize=True)
    print(f"written {OUT}  {W}x{H}  {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
