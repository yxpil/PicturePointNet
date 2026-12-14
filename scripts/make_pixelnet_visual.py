"""像素网络 + 颜色关系可视化：experiments/textures/pixel_network.png

A 多源对话领域路由准确率（5 方法）+ 逐领域对照
B 每个像素一个小网络：训练前/后该像素的 4x8 权重色块（红正蓝负）+ 全图主权重方向
C 颜色关系传播：查询纹理 -> 邻域颜色亲和 -> 网络响应图
D 查询与 7 个领域原型图的 4x4 通道相关矩阵（颜色即关系）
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

from ppn.codec import HybridCodec
from ppn.pixel_net import ColorRelation, PixelNet

OUT = ROOT / "experiments" / "textures" / "pixel_network.png"
RES = ROOT / "experiments" / "pixel_net_results.json"
MODEL = ROOT / "experiments" / "pixel_net_model.npz"
MULTI = ROOT / "data" / "multi_dialogue.json"

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
BG = (250, 250, 248)
INK = (26, 26, 30)
DIM = (108, 108, 116)
GREEN = (36, 132, 82)
RED = (200, 68, 60)
BLUE = (44, 98, 176)
GREY = (176, 180, 188)
GRID = (226, 226, 230)
PANEL = (255, 255, 255)

DOM_NAME = {"elder": "养老", "ecommerce": "电商客服", "psychology": "心理", "medical": "医疗",
            "travel": "旅游", "encyclopedia": "百科", "daily_chat": "自建日常"}

M_LABEL = {
    "zero_cosine": "零参数 · 整图余弦",
    "zero_fusion": "零参数 + 颜色关系指纹",
    "pixelnet_shared": "共享权重 1×1 卷积（103 参）",
    "pixelnet_per_pixel": "每像素独立小网络（10,303 参）",
    "pixelnet_norel": "同上，关掉颜色关系传播",
}


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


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


# ---------------- 绘图小工具 ----------------
def weight_color(w: np.ndarray, vmax: float) -> np.ndarray:
    """小网络权重矩阵 -> 颜色块：红=正权重，蓝=负权重，亮度=幅值。"""
    a = np.clip(np.abs(w) / max(vmax, 1e-8), 0.0, 1.0) ** 0.55
    rgb = np.zeros((*w.shape, 3), np.float32)
    pos = w >= 0
    rgb[..., 0] = np.where(pos, 42 + 213 * a, 16 + 44 * a)
    rgb[..., 2] = np.where(pos, 16 + 44 * a, 42 + 213 * a)
    rgb[..., 1] = 16 + 44 * a
    return np.clip(rgb, 0, 255).astype(np.uint8)


def draw_pixel_net_grid(draw: ImageDraw.ImageDraw, W: np.ndarray, vmax: float,
                        x0: int, y0: int, n: int = 6, cell: int = 6, gap: int = 4) -> tuple[int, int]:
    """把前 n×n 个像素的小网络权重画成网格：每块 = 4 行 × hidden 列权重色格。"""
    H, Wd, R, C = W.shape
    bw, bh = C * cell, R * cell
    for h in range(n):
        for w in range(n):
            bx = x0 + w * (bw + gap)
            by = y0 + h * (bh + gap)
            cols = weight_color(W[h, w], vmax)
            for i in range(R):
                for j in range(C):
                    c = tuple(int(v) for v in cols[i, j])
                    draw.rectangle([bx + j * cell, by + i * cell,
                                    bx + (j + 1) * cell - 1, by + (i + 1) * cell - 1], fill=c)
    return n * bw + (n - 1) * gap, n * bh + (n - 1) * gap


def tex_to_img(tex: np.ndarray, size_px: int, nearest: bool = True) -> Image.Image:
    rgb = np.asarray(tex[..., :3], np.float32)
    m = float(np.percentile(rgb, 99.5)) or 1.0
    rgb = np.clip(rgb / m, 0, 1) ** 0.55
    im = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    return im.resize((size_px, size_px), Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)


def heat_img(a: np.ndarray, size_px: int, vmax: float | None = None) -> Image.Image:
    a = np.asarray(a, np.float32)
    v = np.clip(a / (vmax or float(a.max()) or 1.0), 0, 1)
    rgb = np.stack([np.clip(3 * v, 0, 1), np.clip(3 * v - 1, 0, 1), np.clip(3 * v - 2, 0, 1)], -1)
    im = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    return im.resize((size_px, size_px), Image.Resampling.NEAREST)


def main() -> None:
    res = json.loads(RES.read_text(encoding="utf-8"))
    multi = json.loads(MULTI.read_text(encoding="utf-8"))
    mm = res["task_multi_domain"]
    methods = mm["methods"]
    per_dom = mm["per_domain_table"]
    dres = res["task_daily_intent"]

    net = PixelNet.load(MODEL)
    init = PixelNet(size=net.size, n_classes=net.n_classes, mode=net.mode,
                    hidden=net.hidden, gamma=net.gamma, seed=0)
    all_w = np.abs(np.concatenate([net.W.ravel(), init.W.ravel()]))
    vmax = float(np.percentile(all_w, 99.0))

    W, H, pad = 1240, 1436, 30
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    # ---------------- 标题 ----------------
    d.text((pad, 16), "每个像素都是一个小网络，网络之间用颜色联系", fill=INK, font=font(28))
    d.text((pad, 56),
           "7 个公开对话领域、3500 训练 / 840 测试；每像素独立的 4→8→7 小网络（10,303 参数）"
           " + 邻域颜色关系传播。复杂了，但强不强照实写。",
           fill=DIM, font=font(14))

    # ---------------- A 准确率 ----------------
    y = 98
    d.text((pad, y), "A · 多源对话领域路由：5 种方法对照（840 条测试）", fill=INK, font=font(19))
    d.text((pad, y + 28),
           "零参数原型 / 颜色关系指纹 / 共享权重卷积 / 每像素独立小网络 / 去掉关系传播消融。",
           fill=DIM, font=font(13))
    y += 56

    order = ["zero_cosine", "zero_fusion", "pixelnet_shared", "pixelnet_per_pixel", "pixelnet_norel"]
    bar_x, bar_w = pad + 205, 290
    for i, k in enumerate(order):
        acc = methods[k]["acc"]
        yy = y + i * 34
        col = GREEN if k == "pixelnet_per_pixel" else (BLUE if k.startswith("zero") else (
            GREY if k == "pixelnet_shared" else (120, 120, 128)))
        d.text((pad, yy + 3), M_LABEL[k], fill=INK, font=font(13))
        bl = max(2, int(bar_w * acc))
        d.rectangle([bar_x, yy, bar_x + bar_w, yy + 20], fill=(238, 238, 240))
        d.rectangle([bar_x, yy, bar_x + bl, yy + 20], fill=col)
        d.text((bar_x + bl + 8, yy + 2), f"{acc * 100:.1f}%", fill=col if acc > 0.5 else DIM, font=font(14))

    # 右侧：逐领域对照表
    tx = pad + 610
    d.text((tx, y - 6), "逐领域准确率：零参数余弦 → 每像素独立网络", fill=INK, font=font(14))
    hy = y + 24
    d.text((tx, hy), "领域", fill=DIM, font=font(12))
    d.text((tx + 128, hy), "零参数", fill=DIM, font=font(12))
    d.text((tx + 218, hy), "像素网络", fill=DIM, font=font(12))
    d.text((tx + 318, hy), "Δ", fill=DIM, font=font(12))
    for i, dom in enumerate(multi["domains"]):
        row = per_dom[dom]
        z, p = row["zero_cosine"], row["pixelnet_per_pixel"]
        yy = hy + 24 + i * 26
        d.text((tx, yy), DOM_NAME.get(dom, dom), fill=INK, font=font(13))
        d.text((tx + 128, yy), f"{z * 100:.0f}%", fill=DIM, font=font(13))
        d.text((tx + 218, yy), f"{p * 100:.0f}%", fill=GREEN, font=font(13))
        d.text((tx + 318, yy), f"+{(p - z) * 100:.0f}pt", fill=GREEN, font=font(13))
    d.text((tx, hy + 24 + 7 * 26 + 2),
           "注：共享权重 1×1 卷积仅 40.7%；35 意图细粒度任务 DailyChat 零参数 52.9% > PixelNet 37.4%。",
           fill=DIM, font=font(12))
    a_bottom = max(y + 5 * 34, hy + 24 + 7 * 26 + 44)
    yB = a_bottom + 12

    # ---------------- B 像素小网络权重 ----------------
    d.text((pad, yB), "B · 每个像素就是一个小网络：把左上 6×6 个像素的小网络权重画成色块", fill=INK, font=font(19))
    d.text((pad, yB + 28),
           "每块 = 该像素自己的 4×8 权重矩阵（红=正，蓝=负，亮度=幅值）；训练前是随机噪声，训练后与 ΔW 都被重画成色块。",
           fill=DIM, font=font(13))
    gy = yB + 60
    delta = net.W - init.W
    vmax_d = float(np.percentile(np.abs(delta), 99.0))
    gw, gh = draw_pixel_net_grid(d, init.W, vmax, pad, gy, n=6, cell=5, gap=3)
    gx2 = pad + gw + 30
    draw_pixel_net_grid(d, net.W, vmax, gx2, gy, n=6, cell=5, gap=3)
    gx3 = gx2 + gw + 30
    draw_pixel_net_grid(d, delta, vmax_d, gx3, gy, n=6, cell=5, gap=3)
    cap_y = gy + gh + 8
    d.text((pad, cap_y), "训练前：随机初始化", fill=DIM, font=font(13))
    d.text((gx2, cap_y), "训练后：每个像素的小网络都被改写", fill=INK, font=font(13))
    d.text((gx3, cap_y), "ΔW = W − W_init（学到的部分）", fill=INK, font=font(13))

    # 第二行：全图主权重方向 + 文字
    row2 = cap_y + 30
    sign_map = net.weight_sign_map()
    sm_img = Image.fromarray((sign_map * 255).astype(np.uint8), "RGB").resize((140, 140), Image.Resampling.NEAREST)
    canvas.paste(sm_img, (pad, row2))
    d.rectangle([pad - 1, row2 - 1, pad + 140, row2 + 140], outline=GRID)
    cap_lines = ["全图 16×16 像素：", "每个像素小网络的", "主权重方向", "（红正蓝负，亮=强）"]
    for k, wl in enumerate(cap_lines):
        d.text((pad + 152, row2 + 6 + k * 22), wl, fill=DIM, font=font(12))

    ex = pad + 330
    lines = [
        "每个像素 p 拥有一套自己的参数：W_p (4×8) + b_p (8)，不共享卷积核。",
        "256 个像素 = 256 个独立小网络，共 10,303 参数（含输出读出 8→7）。",
        "训练把每个像素的 4×8 权重都改了：ΔW 的 L2 范数 = 58.0，是初始权重的 1.07 倍。",
        "",
        "对照：权重全图共享（103 参）= 40.7%    每像素独立（10,303 参）= 82.9%",
        "→ 表达力来自「每像素各有自己的颜色映射」，不是堆一个更大的全局网络。",
    ]
    for i, ln in enumerate(lines):
        d.text((ex, row2 + 2 + i * 22), ln,
               fill=INK if i in (0, 1, 2) else DIM, font=font(13))

    # ---------------- C 颜色关系传播 ----------------
    yC = row2 + 176
    # ---------------- C 颜色关系传播 ----------------
    d.text((pad, yC), "C · 颜色关系：像素与邻居怎么联系（图内传播）", fill=INK, font=font(19))
    d.text((pad, yC + 28),
           "关系权重 s_d(p) = cos_rgb(x[p], x[nb_d]) 由输入颜色决定：颜色越像，邻居小网络的响应越能传过来。",
           fill=DIM, font=font(13))
    iy = yC + 62
    codec = HybridCodec(size=16)
    q = "最近总是头晕，血压有点高，需要去医院检查吗"
    q_tex = codec.encode(q).astype(np.float32)
    aff = ColorRelation.pixel_affinity(q_tex).mean(-1)      # (16,16)
    resp = net.output_texture(q_tex)                        # (16,16,4)

    panels = [
        (tex_to_img(q_tex, 170), "查询纹理 16×16 RGBA"),
        (heat_img(aff, 170, vmax=1.0), "邻域颜色亲和 s（亮=颜色更像）"),
        (tex_to_img(resp, 170, nearest=False), "小网络响应图（前向输出）"),
    ]
    for i, (im, cap) in enumerate(panels):
        px = pad + i * 200
        canvas.paste(im, (px, iy))
        d.rectangle([px - 1, iy - 1, px + 170, iy + 170], outline=GRID)
        d.text((px, iy + 176), cap, fill=DIM, font=font(12))

    fx = pad + 625
    formula = [
        "前向（每个像素 p）：",
        "  a_p = tanh(W_p · x_p + b_p)",
        "  a_rel[p] = a_p + γ/4 · Σ_d s_d(p) · a[nb_d(p)]",
        "  logits = Σ_p W_out · a_rel[p] + b_out",
        "",
        "γ = 0.5，4 邻域；s_d 取输入 RGB 余弦。",
        "干净数据上关系传播与不传播持平（82.9% vs 83.3%），",
        "但丢 40% 像素时 59.6% vs 57.0%（+2.6pt）：",
        "它的作用是「邻居补位」，不是准确率加成。",
    ]
    for i, ln in enumerate(formula):
        d.text((fx, iy + 2 + i * 21), ln,
               fill=INK if i < 5 else DIM, font=font(13))

    # ---------------- D 跨图颜色关系矩阵 ----------------
    yD = iy + 170 + 44
    d.text((pad, yD), "D · 图与图的颜色关系：查询纹理 × 7 个领域原型图的 4×4 通道相关矩阵", fill=INK, font=font(19))
    d.text((pad, yD + 28),
           "每块 = 查询图与某领域原型图之间 R/G/B/A 通道的两两相关：16 个通道对各占一个色相，亮=相关强，负相关换互补色；下方是零参数余弦分。",
           fill=DIM, font=font(13))
    dy = yD + 58
    # 领域原型
    protos = {}
    for dom in multi["domains"]:
        rows = [r["q"] for r in multi["train"] if r["domain"] == dom]
        T = np.stack([codec.encode(t) for t in rows]).astype(np.float32).mean(0)
        protos[dom] = T
    qn = q_tex.reshape(-1) / (np.linalg.norm(q_tex) + 1e-8)
    for i, dom in enumerate(multi["domains"]):
        proto = protos[dom]
        M = ColorRelation.channel_matrix(q_tex, proto)
        blk = (ColorRelation.relation_rgb(M) * 255).astype(np.uint8)
        im = Image.fromarray(blk, "RGB").resize((56, 56), Image.Resampling.NEAREST)
        bx = pad + i * 168
        canvas.paste(im, (bx, dy))
        d.rectangle([bx - 1, dy - 1, bx + 56, dy + 56], outline=GRID)
        cos = float(qn @ (proto.reshape(-1) / (np.linalg.norm(proto) + 1e-8)))
        d.text((bx, dy + 62), DOM_NAME[dom], fill=INK, font=font(14))
        d.text((bx, dy + 82), f"cos {cos:.3f}", fill=DIM, font=font(12))

    # ---------------- E 结论 ----------------
    yE = dy + 118
    d.rectangle([pad, yE, W - pad, yE + 132], fill=(243, 243, 241))
    concl = [
        f"1) 领域路由：零参数整图余弦 {methods['zero_cosine']['acc'] * 100:.1f}% / 颜色关系指纹 "
        f"{methods['zero_fusion']['acc'] * 100:.1f}% → 每像素独立小网络 {methods['pixelnet_per_pixel']['acc'] * 100:.1f}%"
        f"（10,303 参数，+{(methods['pixelnet_per_pixel']['acc'] - methods['zero_cosine']['acc']) * 100:.1f}pt）；"
        f"共享权重 1×1 卷积只有 {methods['pixelnet_shared']['acc'] * 100:.1f}%。",
        f"2) 颜色关系传播：干净 {methods['pixelnet_per_pixel']['acc'] * 100:.1f}% vs 不传播 "
        f"{methods['pixelnet_norel']['acc'] * 100:.1f}%（持平）；丢 40% 像素 "
        f"{mm['robustness']['pixel_dropout']['0.4']['rel'] * 100:.1f}% vs "
        f"{mm['robustness']['pixel_dropout']['0.4']['norel'] * 100:.1f}%"
        f"（+{(mm['robustness']['pixel_dropout']['0.4']['rel'] - mm['robustness']['pixel_dropout']['0.4']['norel']) * 100:.1f}pt）——邻居补位。",
        f"3) 细粒度 35 意图（1044 训练）：DailyChat 零参数 {dres['methods']['daily_chat_zero_param']['acc'] * 100:.1f}%"
        f" > PixelNet {dres['methods']['pixelnet_per_pixel']['acc'] * 100:.1f}%（train 100% 过拟合）。",
        "4) 结论：每像素各自成网、颜色既是权重也是连接，复杂度确实上去了；但增益来自「每像素独立参数」，"
        "颜色关系传播只买到鲁棒性，换不来干净准确率——照实写，不吹。",
    ]
    yy = yE + 12
    for ln in concl:
        for wl in wrap_lines(ln, font(13), W - 2 * pad - 24):
            d.text((pad + 12, yy), wl, fill=(48, 48, 52), font=font(13))
            yy += 22
        yy += 2

    print(f"[layout] content bottom = {yy}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(f"[pixelnet-visual] wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
