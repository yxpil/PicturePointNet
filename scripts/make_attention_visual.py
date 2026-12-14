"""稀疏注意力图片网络可视化：experiments/textures/attention_network.png

A  六种注意力 mask：N×N 邻接图（亮=有边/在工作，黑=不工作）+ 查询像素 (8,8) 关注哪块区域
B  架构对照：全注意力 / 滑窗 / 空洞 / 块稀疏 / 全局+窗口 / TopK 动态 / 多头（全 vs 异质稀疏）/ 长训练
C  训练后的真实注意力（最好模型）：每个头的 N×N 注意力矩阵 + 一个查询像素摊回 16×16 的关注区域
D  结论
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.sparse_attention import (
    AttentionPictureNet, attention_mask_matrix, layer_head_attention,
)

OUT = ROOT / "experiments" / "textures" / "attention_network.png"
RES = ROOT / "experiments" / "attention_net_results.json"
MODEL = ROOT / "experiments" / "attention_stack_model.npz"
SAMPLE = ROOT / "experiments" / "textures" / "attention_net_sample.npz"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (200, 68, 60)
BLUE = (44, 98, 176)
TEAL = (22, 126, 138)
GOLD = (190, 136, 36)
PURPLE = (118, 70, 160)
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


def colorize(a: np.ndarray) -> np.ndarray:
    """0..1 灰度 → 暖色热图 (h,w,3) uint8。"""
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    xs = np.array([p for p, _ in _RAMP], np.float32)
    cols = np.array([c for _, c in _RAMP], np.float32)
    out = np.zeros(a.shape + (3,), np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(a, xs, cols[:, ch])
    return out.astype(np.uint8)


def heat_img(mat: np.ndarray, px: int, vmax: float | None = None,
             gamma: float = 0.5) -> Image.Image:
    a = np.asarray(mat, np.float32)
    v = float(vmax) if vmax is not None else float(a.max())
    v = v if v > 0 else 1.0
    a = np.clip(a / v, 0, 1) ** gamma
    return Image.fromarray(colorize(a), "RGB").resize((px, px), Image.Resampling.NEAREST)


def tex_img(tex: np.ndarray, px: int) -> Image.Image:
    rgb = np.asarray(tex[..., :3], np.float32)
    m = float(np.percentile(rgb, 99.5)) or float(rgb.max()) or 1.0
    rgb = np.clip(rgb / m, 0, 1) ** 0.6
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB").resize((px, px), Image.Resampling.NEAREST)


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
    w = max(f1.getlength(tag), f2.getlength(sub)) + 12
    d.rounded_rectangle([cx - w / 2, cy - 15, cx + w / 2, cy + 13], radius=5,
                        fill=(255, 255, 255), outline=col, width=1)
    d.text((cx - f1.getlength(tag) / 2, cy - 14), tag, fill=col, font=f1)
    d.text((cx - f2.getlength(sub) / 2, cy + 1), sub, fill=DIM, font=f2)


def short_desc(m: dict) -> str:
    return m.get("describe", "").replace("Attn", "A").replace("Readout", "Rd")


KINDS = [
    ("full", "全注意力 full", "N×N 全亮 · 每条查询看 256 个像素", {"mask": "full"}, BLUE),
    ("win1", "滑动窗口 win1", "只看 3×3 邻域（9 条边）— 其它区域不工作", {"mask": "window", "radius": 1}, TEAL),
    ("win2", "滑动窗口 win2", "看 5×5 邻域（25 条边）", {"mask": "window", "radius": 2}, GREEN),
    ("dil", "空洞窗口 dil2", "隔 2 像素看：仍 9 条边，受野 5×5", {"mask": "dilated", "radius": 1, "dilation": 2}, GOLD),
    ("block", "块稀疏 block4", "只连 4×4 块内的 16 个像素，块间不通信", {"mask": "block", "block": 4}, PURPLE),
    ("global", "全局+窗口 glob1", "窗口 3×3 + 8 个全局像素（角落/边中点）", {"mask": "global", "radius": 1}, RED),
    ("topk", "TopK 动态 topk8", "每行现场选 8 个分数最高的点，其余全黑", {"mask": "topk", "keep": 8}, (196, 88, 120)),
]


def topk_demo_matrix(x: np.ndarray, size: int = 16, keep: int = 8) -> np.ndarray:
    """用样本纹理的 RGB 余弦相似度当打分，演示 TopK 每行选 8 个的动态稀疏图。"""
    N = size * size
    f = x[..., :3].reshape(N, 3).astype(np.float32)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    S = (f @ f.T) / 3.0
    idx = np.argpartition(S, N - keep, axis=-1)[..., N - keep:]
    M = np.zeros((N, N), np.float32)
    np.put_along_axis(M, idx, np.ones_like(idx, dtype=np.float32), axis=-1)
    return M


def main() -> None:
    global OUT
    res_p, model_p, sample_p = RES, MODEL, SAMPLE
    argv = sys.argv[1:]
    for flag, val in zip(argv[0::2], argv[1::2]):
        if flag == "--res":
            res_p = Path(val)
        elif flag == "--model":
            model_p = Path(val)
        elif flag == "--sample":
            sample_p = Path(val)
        elif flag == "--out":
            OUT = Path(val)
    res = json.loads(res_p.read_text(encoding="utf-8"))
    methods = res["methods"]
    sample = res["sample"]
    best = res["best_model"]
    sp = np.load(sample_p)
    x = sp["x"].astype(np.float32)
    net = AttentionPictureNet.load(model_p)
    L = len(net.layers)
    stages = [sp[f"stage{k}"] for k in range(L + 1)]

    size = int(res["size"])
    N = size * size

    W, pad = 1240, 30
    H = 3000
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # ---------------- 标题 ----------------
    d.text((pad, 14),
           "稀疏注意力：就是一张很黑的注意力图 —— 它关注某个区域时，其它区域不工作",
           fill=INK, font=font(23))
    d.text((pad, 48),
           f"7 领域对话路由（3500 训练 / 840 测试，16×16 纹理 = 256 个像素）· 每个像素一个 RGBA 颜色 · "
           f"手写 backward + Adam · 本次最好 {best['method']} = {best['acc'] * 100:.1f}%"
           f"（{best['n_params']} 参，平均密度 {best['density'] * 100:.1f}%）",
           fill=DIM, font=font(12))

    # ---------------- A mask 图谱 ----------------
    y = 86
    d.text((pad, y),
           "A · 注意力 = 像素之间的 N×N 邻接图（亮=这对像素有边、在工作；黑=被 mask 掉、权重恒 0）",
           fill=INK, font=font(17))
    d.text((pad, y + 25),
           "每格上：整张 256×256 邻接图（行=查询像素，列=被关注的像素）；下：查询像素 (8,8) 关注哪块区域（摊回 16×16 图）。"
           "稀疏模式不加参数，只是把图涂黑。",
           fill=DIM, font=font(10))

    gap = 10
    cw = (W - 2 * pad - (len(KINDS) - 1) * gap) // len(KINDS)
    py0 = y + 50
    qpx = 104
    card_h = 342
    for i, (key, name, desc, kw, col) in enumerate(KINDS):
        cx = pad + i * (cw + gap)
        d.rounded_rectangle([cx, py0, cx + cw, py0 + card_h], radius=6, fill=CARD, outline=GRID)
        d.rectangle([cx, py0, cx + cw, py0 + 22], fill=col)
        d.text((cx + 6, py0 + 4), name, fill=(255, 255, 255), font=font(10))
        if key == "topk":
            M = topk_demo_matrix(x, size, int(kw["keep"]))
            dens = float(kw["keep"]) / N
        else:
            M = attention_mask_matrix(size, **kw).astype(np.float32)
            dens = float(M.mean())
        edges = dens * N
        im = heat_img(M, cw - 16, vmax=1.0, gamma=0.6)
        paste_box(canvas, d, im, cx + 8, py0 + 28)
        # 查询像素 (8,8) 的关注区域
        qy, qx = 8, 8
        row = M[qy * size + qx]
        qim = heat_img(row.reshape(size, size), qpx, vmax=1.0, gamma=0.6)
        qx0 = cx + (cw - qpx) // 2
        paste_box(canvas, d, qim, qx0, py0 + 28 + (cw - 16) + 12)
        # 标记查询像素
        cell = qpx / size
        d.rectangle([qx0 + qx * cell - 1, py0 + 28 + (cw - 16) + 12 + qy * cell - 1,
                     qx0 + (qx + 1) * cell + 1, py0 + 28 + (cw - 16) + 12 + (qy + 1) * cell + 1],
                    outline=(255, 255, 255), width=1)
        d.text((cx + 6, py0 + 28 + (cw - 16) + 12 + qpx + 4),
               f"每像素 {edges:.0f}/256 条边 · 密度 {dens * 100:.1f}%", fill=col, font=font(9))
        for j, ln in enumerate(wrap_lines(desc, font(8), cw - 12)[:2]):
            d.text((cx + 6, py0 + 28 + (cw - 16) + 12 + qpx + 19 + j * 12), ln, fill=DIM, font=font(8))
    yA_end = py0 + card_h + 12

    # ---------------- B 架构对照 ----------------
    yB = yA_end
    d.text((pad, yB),
           "B · 架构对照：全注意力 / 稀疏（窗口·空洞·块·全局+窗口·TopK）/ 多头（全 4 头 vs 异质 4 头稀疏）/ 长训练",
           fill=INK, font=font(17))
    d.text((pad, yB + 25),
           f"测试 = 840 条留出集；30ep = batch {res['batch']} lr {res['lr']:g} 余弦退火到 5e-4；"
           f"长训练 = 80ep 同退火；密度 = 平均每条查询亮着的边占比（全注意力 256/256 = 100%）。",
           fill=DIM, font=font(11))
    order = sorted(methods, key=lambda k: -(methods[k]["acc"]))
    rows = []
    for key in order:
        m = methods[key]
        if key.endswith("_long"):
            col = GREEN
        elif "mha" in key:
            col = RED if "mixed" in key else BLUE
        elif "topk" in key:
            col = (196, 88, 120)
        else:
            col = TEAL
        rows.append((key, short_desc(m), m["n_params"], m["density"], m["train_acc"],
                     m["acc"], m["seconds"], col))
    tb_y = yB + 52
    col_name, col_chain, col_par, col_dens, col_tr, col_bar = (
        pad, pad + 190, pad + 566, pad + 622, pad + 688, pad + 744)
    for xh, htxt in ((col_name, "配置"), (col_chain, "层顺序（每层一张 16×16 RGBA 图）"),
                     (col_par, "参数"), (col_dens, "密度/边"), (col_tr, "训练"),
                     (col_bar, "测试准确率（840 条）")):
        d.text((xh, tb_y), htxt, fill=DIM, font=font(11))
    bar_max = 250
    rh = 24
    for i, (name, chain, npar, dens, tr_acc, acc, sec, col) in enumerate(rows):
        yy = tb_y + 20 + i * rh
        if i % 2 == 0:
            d.rectangle([pad - 6, yy - 3, W - pad, yy + rh - 6], fill=(244, 244, 242))
        d.text((col_name, yy), name[:30], fill=INK, font=font(10))
        d.text((col_chain, yy), chain[:52], fill=DIM, font=font(9))
        d.text((col_par, yy), f"{npar:,}", fill=INK, font=font(10))
        d.text((col_dens, yy), f"{dens * 100:.1f}%/{dens * N:.0f}", fill=DIM, font=font(9))
        d.text((col_tr, yy), f"{tr_acc * 100:.1f}%", fill=DIM, font=font(10))
        d.rectangle([col_bar, yy + 2, col_bar + bar_max, yy + 15], fill=(233, 233, 236))
        bl = max(2, int(bar_max * acc))
        d.rectangle([col_bar, yy + 2, col_bar + bl, yy + 15], fill=col)
        d.text((col_bar + bl + 5, yy), f"{acc * 100:.1f}%", fill=col, font=font(10))
    ref_acc = res.get("reference", {}).get("pixelnet_per_pixel")
    tb_end = tb_y + 20 + len(rows) * rh + 4
    if ref_acc:
        rx_line = col_bar + int(bar_max * ref_acc)
        d.line([rx_line, tb_y + 16, rx_line, tb_end], fill=GOLD, width=1)
        d.text((rx_line - 50, tb_end + 2), "PixelNet 82.9%", fill=GOLD, font=font(9))
        tb_end += 16

    # ---------------- C 训练后的真实注意力 ----------------
    yC = tb_end + 12
    d.text((pad, yC),
           f"C · 摊开最好模型（{best['method']}）：每层一张图，每个头一张 N×N 注意力图；查询像素 (8,8) 到底在关注哪块区域",
           fill=INK, font=font(17))
    d.text((pad, yC + 25),
           f"{net.describe()}  —  {L} 层 · 共 {sum(len(l.heads) for l in net.layers)} 个头"
           f"（每头一套共享的 4→4 q/k/v 投影；这里画最后一层的注意力）",
           fill=DIM, font=font(11))

    # 层间图片 + 样本信息
    iy = yC + 56
    cx = pad
    thumb = 78
    for k in range(L + 1):
        im = tex_img(stages[k], thumb)
        paste_box(canvas, d, im, cx, iy)
        cap = "输入纹理 x" if k == 0 else f"第 {k} 层输出"
        d.text((cx, iy + thumb + 3), cap, fill=INK, font=font(9))
        if k < L:
            lay = net.layers[k]
            arrow(d, cx + thumb + 4, cx + thumb + 62, iy + thumb // 2, col=(198, 198, 204))
            layer_tag(d, cx + thumb + 34, iy + thumb // 2 - 26,
                      f"Attn ×{len(lay.heads)}", f"密度 {lay.density() * 100:.1f}%", RED)
        cx += thumb + 66
    # 右侧：样本 / 预测
    rx = max(cx + 14, W - pad - 360)
    rw = W - pad - rx
    d.text((rx, iy - 4), f"「{sample['query']}」", fill=INK, font=font(10))
    truth = DOM_NAME.get(sample["true_domain"], sample["true_domain"])
    pred = DOM_NAME.get(sample["pred_domain"], sample["pred_domain"])
    d.text((rx, iy + 16), f"真相 {truth} → 预测 {pred}  "
                          f"{'✓' if pred == truth else '✗'}", fill=GREEN if pred == truth else RED,
           font=font(10))
    probs = sample["probs"]
    yy = iy + 38
    bw = rw - 48
    for i, dn in enumerate(DOM_NAME):
        p = probs[i] if i < len(probs) else 0.0
        d.text((rx, yy - 2), DOM_NAME[dn], fill=DIM, font=font(8))
        d.rectangle([rx + 40, yy, rx + 40 + bw, yy + 8], fill=(236, 236, 239))
        d.rectangle([rx + 40, yy, rx + 40 + max(1, int(bw * p)), yy + 8],
                    fill=GOLD if p == max(probs) else GREY)
        yy += 13

    # 真实注意力：取最后一层，最多 4 个头；每头：N×N 矩阵 + 查询行 16×16
    pics, caches = net.forward_layers(x[None], cache=True)
    lay_idx = L - 1
    lay = net.layers[lay_idx]
    n_show = min(len(lay.heads), 4)
    yH = iy + thumb + 40
    qy, qx = 8, 8
    mpx = 150
    cell_w = (W - 2 * pad) // n_show
    for h in range(n_show):
        hx = pad + h * cell_w
        hd = lay.heads[h]
        M = layer_head_attention(caches[lay_idx], h, 0)          # (N,N)
        row = M[qy * size + qx].reshape(size, size)
        d.text((hx, yH), f"层{lay_idx + 1} · 头{h} · {hd.tag()} · 密度 {hd.density() * 100:.1f}%",
               fill=INK, font=font(10))
        im = heat_img(np.clip(M, 0, 1), mpx, vmax=float(np.percentile(M, 99.7)) or 1.0, gamma=0.45)
        paste_box(canvas, d, im, hx, yH + 20)
        d.text((hx, yH + 20 + mpx + 3), "N×N 注意力矩阵（行=查询像素）", fill=DIM, font=font(8))
        qim = heat_img(row, mpx, vmax=float(row.max()) or 1.0, gamma=0.45)
        paste_box(canvas, d, qim, hx + mpx + 16, yH + 20)
        cc = mpx / size
        ox, oy = hx + mpx + 16, yH + 20
        d.rectangle([ox + qx * cc - 1, oy + qy * cc - 1, ox + (qx + 1) * cc + 1,
                     oy + (qy + 1) * cc + 1], outline=(255, 255, 255), width=1)
        d.text((hx + mpx + 16, yH + 20 + mpx + 3), "查询 (8,8) 的关注区域", fill=DIM, font=font(8))
        # 行内 top-5 落点坐标
        flat = M[qy * size + qx]
        top = np.argsort(-flat)[:5]
        coords = ", ".join(f"({int(t) // size},{int(t) % size})" for t in top)
        d.text((hx, yH + 20 + mpx + 20), f"权重最大 5 点: {coords}", fill=hd_col(hd.tag()), font=font(8))
    yC_end = yH + 20 + mpx + 40

    # ---------------- D 结论 ----------------
    yD = yC_end + 8
    concl = res.get("conclusion", [])
    fnt = font(12)
    wrapped = []
    for i, c in enumerate(concl):
        wrapped += wrap_lines(f"{i + 1}) {c}", fnt, W - 2 * pad - 24)
        wrapped.append("")
    box_h = 16 + len(wrapped) * 19
    d.rectangle([pad, yD, W - pad, yD + box_h], fill=CARD)
    yy = yD + 9
    for ln in wrapped[:-1]:
        d.text((pad + 12, yy), ln, fill=(48, 48, 52), font=fnt)
        yy += 19

    content_bottom = yD + box_h + 12
    print(f"[layout] content bottom = {content_bottom} (canvas H={H})")
    canvas = canvas.crop((0, 0, W, min(max(content_bottom, 600), H)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(f"[attention-visual] wrote {OUT}  {OUT.stat().st_size / 1024:.0f} KB  "
          f"size={canvas.size}")


def hd_col(tag: str):
    if tag.startswith("full"):
        return BLUE
    if tag.startswith("win"):
        return TEAL
    if tag.startswith("dil"):
        return GOLD
    if tag.startswith("blk"):
        return PURPLE
    if tag.startswith("glob"):
        return RED
    if tag.startswith("tk"):
        return (196, 88, 120)
    return DIM


if __name__ == "__main__":
    main()
