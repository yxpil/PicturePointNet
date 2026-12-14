"""前沿模型技术的「图片词典」：experiments/textures/frontier_map.png

把能图片化的前沿技术都画成 16×16（或 N×N）的小图：
  · 本仓库已训练/实测过的：注意力、稀疏注意力（窗口/空洞/块/全局/TopK）、多头、池化（token 合并）
  · 只用图片作类比的（诚实标注「图片类比」）：MoE、KV Cache、RoPE、残差、LayerNorm、扩散、LoRA、量化/剪枝

每张卡片：标题 + 标签（可训练 / 类比）+ 一张小图 + 2~3 句"在图片上长什么样"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiments" / "textures" / "frontier_map.png"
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

_RAMP = [(0.0, (10, 14, 32)), (0.22, (46, 30, 94)), (0.45, (132, 42, 110)),
         (0.68, (222, 98, 60)), (0.86, (250, 190, 86)), (1.0, (255, 248, 216))]


def font(sz: int):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def colorize(a: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    xs = np.array([p for p, _ in _RAMP], np.float32)
    cols = np.array([c for _, c in _RAMP], np.float32)
    out = np.zeros(a.shape + (3,), np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(a, xs, cols[:, ch])
    return out.astype(np.uint8)


def arr_img(a: np.ndarray, px: int) -> Image.Image:
    """(H,W,3) float 0..1 或 (H,W) float → RGB Image px×px。"""
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        v = float(a.max()) or 1.0
        a = colorize(np.clip(a / v, 0, 1))
    else:
        a = (np.clip(a[..., :3], 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a, "RGB").resize((px, px), Image.Resampling.NEAREST)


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


def grid_xy(size=16):
    ys, xs = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    return ys, xs


# ---------------- 小图生成 ----------------
def th_attention():
    """一行一行 softmax 的注意力矩阵：每行亮度集中在几个位置。"""
    rng = np.random.default_rng(3)
    S = rng.standard_normal((32, 32)) * 1.6
    S += np.diag(np.ones(32)) * 2.0
    A = np.exp(S - S.max(-1, keepdims=True))
    A /= A.sum(-1, keepdims=True)
    return A / A.max()


def th_sparse_window():
    s = 32
    ys, xs = np.arange(s), np.arange(s)
    m = (np.abs(ys[:, None] - ys[None]) <= 1) & (np.abs(xs[:, None] - xs[None]) <= 1)
    return m.astype(np.float32)


def th_sparse_dilated():
    s = 32
    ys, xs = np.arange(s), np.arange(s)
    d = np.abs(ys[:, None] - ys[None])
    e = np.abs(xs[:, None] - xs[None])
    m = (d <= 4) & (e <= 4) & (d % 2 == 0) & (e % 2 == 0)
    return m.astype(np.float32)


def th_sparse_block():
    s = 32
    ys, xs = np.arange(s), np.arange(s)
    m = ((ys[:, None] // 4 == ys[None] // 4) & (xs[:, None] // 4 == xs[None] // 4))
    return m.astype(np.float32)


def th_global():
    s = 32
    ys, xs = np.arange(s), np.arange(s)
    m = (np.abs(ys[:, None] - ys[None]) <= 1) & (np.abs(xs[:, None] - xs[None]) <= 1)
    g = np.array([0, 7, 15, 23, 31])
    m = m | np.isin(ys[None, :], g) | np.isin(xs[None, :], g)
    return m.astype(np.float32)


def th_topk():
    s = 32
    ys, xs = np.arange(s), np.arange(s)
    # 局部 + 少量远点：像内容相关的 TopK 选点
    dist = np.abs(ys[:, None] - ys[None]) + np.abs(xs[:, None] - xs[None])
    rng = np.random.default_rng(7)
    score = -dist / 3.0 + rng.standard_normal((s, s)) * 1.1
    idx = np.argpartition(score, s - 3, axis=-1)[:, s - 3:]
    m = np.zeros((s, s), np.float32)
    np.put_along_axis(m, idx, np.ones_like(idx, dtype=np.float32), axis=-1)
    np.fill_diagonal(m, 1.0)
    return m


def th_mha():
    """三个头叠成 RGB：红=局部窗口，绿=空洞，蓝=全局点。"""
    s = 32
    ys, xs = np.arange(s), np.arange(s)
    win = ((np.abs(ys[:, None] - ys[None]) <= 1) & (np.abs(xs[:, None] - xs[None]) <= 1)).astype(np.float32)
    d = np.abs(ys[:, None] - ys[None])
    e = np.abs(xs[:, None] - xs[None])
    dil = ((d <= 4) & (e <= 4) & (d % 2 == 0) & (e % 2 == 0)).astype(np.float32)
    rng = np.random.default_rng(5)
    pts = rng.random((s, s)) > 0.93
    out = np.stack([win * 0.95 + dil * 0.35 + pts * 0.0,
                    win * 0.3 + dil * 0.9 + pts * 0.0,
                    pts.astype(np.float32) * 0.9 + win * 0.2], -1)
    return np.clip(out, 0, 1)


def th_moe():
    """每个像素一个颜色（专家）；亮度 = 该像素的 A 门控（只有被路由到的专家亮）。"""
    s = 16
    ys, xs = grid_xy(s)
    palette = np.array([[0.86, 0.35, 0.25], [0.22, 0.55, 0.72], [0.90, 0.72, 0.25], [0.50, 0.38, 0.72]])
    exp = (ys + 2 * xs) % 4
    rng = np.random.default_rng(11)
    gate = (rng.random((s, s)) > 0.45).astype(np.float32)
    gate = np.maximum(gate, np.roll(gate, 3, axis=0))
    col = palette[exp]
    return col * (0.25 + 0.75 * gate[..., None])


def th_kvcache():
    """一张图：上面是已算好、冻结的 K/V（亮），下面是新来的查询（半亮）。"""
    s = 16
    ys, xs = grid_xy(s)
    base = np.zeros((s, s, 3), np.float32)
    rng = np.random.default_rng(2)
    pat = rng.random((s, s, 3)) * 0.6 + 0.35
    base[:10] = pat[:10]
    base[:10, :, 1] = np.clip(base[:10, :, 1] + 0.15, 0, 1)
    base[10:] = pat[10:] * 0.22
    base[10:, :, 2] += 0.22
    return np.clip(base, 0, 1)


def th_rope():
    """坐标相位：色相随 x 转、亮度随 y 变——每个位置有独一无二的「颜色身份证」。"""
    s = 16
    ys, xs = grid_xy(s)
    ang = xs / s * 2 * np.pi + ys / s * np.pi * 0.5
    r = 0.5 + 0.5 * np.cos(ang)
    g = 0.5 + 0.5 * np.cos(ang + 2 * np.pi / 3)
    b = 0.5 + 0.5 * np.cos(ang + 4 * np.pi / 3)
    return np.stack([r, g, b], -1)


def th_residual():
    """底图（上一层）+ 新特征（第二层）叠印：保留旧的，只加新的。"""
    s = 16
    ys, xs = grid_xy(s)
    base = np.stack([0.2 + 0.03 * xs, 0.18 + 0.02 * ys, 0.28 + 0.02 * xs], -1)
    rng = np.random.default_rng(9)
    delta = rng.random((s, s, 3)) * 0.25
    delta[4:12, 4:12] += np.array([0.55, 0.38, 0.1])
    return np.clip(base + delta, 0, 1)


def th_layernorm():
    """每个像素把 4 个通道拉回同一个均值/方差：颜色对比被压平。"""
    s = 16
    ys, xs = grid_xy(s)
    raw = np.stack([xs / 15.0, ys / 15.0, 0.5 + 0.5 * np.sin(xs * 0.9 + ys * 0.4)], -1)
    raw = raw + 0.4
    mean = raw.mean(-1, keepdims=True)
    std = raw.std(-1, keepdims=True) + 1e-6
    norm = np.clip(0.5 + (raw - mean) / std * 0.22, 0, 1)
    return norm


def th_diffusion():
    """三阶段：噪声遮住 → 半去噪 → 干净纹理（横向拼三块）。"""
    s = 16
    rng = np.random.default_rng(4)
    ys, xs = grid_xy(s)
    clean = np.stack([0.5 + 0.5 * np.sin(xs * 0.8), 0.5 + 0.5 * np.cos(ys * 0.7),
                      0.5 + 0.5 * np.sin((xs + ys) * 0.45)], -1)
    stages = []
    for keep, noise in ((0.15, 0.85), (0.55, 0.35), (1.0, 0.0)):
        mask = rng.random((s, s, 1)) < keep
        n = rng.random((s, s, 3))
        stages.append(np.clip(np.where(mask, clean, n * noise), 0, 1))
    return np.concatenate(stages, axis=1)


def th_lora():
    """冻结的大权重图（灰）+ 一张低秩小薄片（秩 1 外积条纹）。"""
    s = 16
    base = np.full((s, s, 3), 0.24, np.float32)
    xs = np.arange(s)[None, :]
    ys = np.arange(s)[:, None]
    u = np.sin(xs * 0.6) * 0.5
    v = np.cos(ys * 0.5) * 0.5
    patch = (u * v)[..., None] * np.array([0.9, 0.55, 0.3])
    out = base.copy()
    out[4:12, 4:12] = np.clip(0.24 + patch[4:12, 4:12] * 2.2, 0, 1)
    return out


def th_pool():
    """2×2 平均池化：图上每 2×2 像素合成一个（token 合并）。"""
    s = 16
    rng = np.random.default_rng(6)
    ys, xs = grid_xy(s)
    tex = np.stack([0.3 + 0.5 * (xs % 4) / 4, 0.25 + 0.5 * (ys % 4) / 4,
                    0.3 + 0.4 * rng.random((s, s))], -1)
    out = tex.copy()
    out[::2, ::2] = tex.reshape(s // 2, 2, s // 2, 2, 3).mean(axis=(1, 3))
    out[::2, 1::2] = out[::2, ::2]
    out[1::2, ::2] = out[::2, ::2]
    out[1::2, 1::2] = out[::2, ::2] * 0.82
    return out


def th_quant():
    """A 门控变成 0/1 硬门：亮=1 工作，暗=0 剪掉；部分权重被剪成灰。"""
    s = 16
    ys, xs = grid_xy(s)
    rng = np.random.default_rng(8)
    pat = (np.sin(xs * 0.7 + ys * 0.4) > -0.1).astype(np.float32)
    amp = 0.25 + 0.75 * pat
    base = np.stack([0.85 * amp, 0.62 * amp, 0.25 * amp], -1) * (0.7 + 0.3 * rng.random((s, s, 1)))
    dead = rng.random((s, s)) < 0.18
    base[dead] = 0.12
    return np.clip(base, 0, 1)


def th_pixels():
    """普通一张 RGBA 图（作为对照卡）：像素=特征，A 门控=亮度。"""
    s = 16
    rng = np.random.default_rng(1)
    ys, xs = grid_xy(s)
    r = 0.2 + 0.75 * (np.sin(xs * 0.55 + ys * 0.2) * 0.5 + 0.5)
    g = 0.2 + 0.75 * rng.random((s, s))
    b = 0.25 + 0.6 * (np.cos(ys * 0.6) * 0.5 + 0.5)
    return np.clip(np.stack([r, g, b], -1), 0, 1)


CARDS = [
    ("一张 RGBA 图 = 一层", "通用", BLUE,
     th_pixels, ["像素 = 神经元，RGB = 特征", "像素颜色像不像 = 关系（余弦）", "层输出仍是一张 0..1 的图"]),
    ("注意力 Attention", "可训练 v0.10", GREEN,
     th_attention, ["每像素给所有像素打分再 softmax", "N×N 权重图：亮 = 在关注", "查询像素的行 = 它关注谁"]),
    ("稀疏注意力 Sparse", "可训练 v0.10", GREEN,
     th_sparse_window, ["把 N×N 注意力图涂黑", "亮 = 工作，黑 = 权重恒 0、不工作", "只看邻域：其它区域不参与计算"]),
    ("空洞 / 膨胀稀疏", "可训练 v0.10", GREEN,
     th_sparse_dilated, ["每行还是 9 个亮点，但隔 2 像素", "受野 5×5，边数不变", "像扩张卷积：少算、看得远"]),
    ("块稀疏 Block-sparse", "可训练 v0.10", GREEN,
     th_sparse_block, ["图上只亮对角线上的块", "块内全连接，块间不通信", "GPU 上按块算最省显存"]),
    ("全局 + 窗口（Longformer）", "可训练 v0.10", GREEN,
     th_global, ["窗口照旧，另加几个全局像素", "全局像素永远工作、看全图", "少数列/行全亮，其余仍很黑"]),
    ("TopK 动态稀疏（路由）", "可训练 v0.10", GREEN,
     th_topk, ["每行现场选分最高的 k 个", "关注哪由内容决定，不是固定网格", "其余 N-k 个全黑；打分省不掉"]),
    ("多头注意力 MHA", "可训练 v0.10", GREEN,
     th_mha, ["一层里同时算多张 RGBA 注意力图", "红=看邻居，绿=隔点看，蓝=看全局", "叠回一张图：不同头分工看不同区域"]),
    ("MoE 混合专家", "图片类比（v0.5 冻结实验）", GOLD,
     th_moe, ["每个像素有一张 4 颜色（专家）的门控", "只激活 top-k 专家：其它专家该处 A=0", "亮=该像素正在被这个专家处理"]),
    ("KV Cache", "图片类比", GOLD,
     th_kvcache, ["前缀算过的 K/V 图冻结下来（上半亮）", "新查询只读旧图、不再重算它们", "省的是重复计算，图本身没变"]),
    ("RoPE 旋转位置编码", "图片类比", GOLD,
     th_rope, ["给每个像素位置一个旋转相位", "色相随坐标转：位置 = 颜色身份证", "注意力点积能感知相对距离"]),
    ("残差连接 Residual", "图片类比", GOLD,
     th_residual, ["下一层 = 上一层图 + 新特征图", "旧颜色保留，只把新响应叠印上去", "深层梯度能沿恒等通道直回"]),
    ("LayerNorm", "图片类比", GOLD,
     th_layernorm, ["逐像素：把 4 通道拉回均值 0、方差 1", "颜色对比被压平、幅度被统一", "每层做一次，训练更稳"]),
    ("扩散模型 Diffusion", "图片类比", GOLD,
     th_diffusion, ["左：噪声遮住大半；中：去噪一半", "右：干净的纹理", "每步都在改图，直到图变清楚"]),
    ("LoRA 低秩适配", "图片类比", GOLD,
     th_lora, ["大权重图冻结不动（灰底）", "只训练一张低秩小薄片（秩 1 条纹）", "加起来就是微调后的新图"]),
    ("Token 合并 / 池化", "可训练 v0.8", GREEN,
     th_pool, ["2×2 像素块取平均 = 4 个 token 合成 1 个", "图缩小一半：16→8→4", "零参数，后面每层都变便宜"]),
    ("量化 / 剪枝", "图片类比", GOLD,
     th_quant, ["A 门控从 0..1 变成 0/1 硬门", "暗像素被剪掉（灰），亮像素照常工作", "权重图变稀疏、变整数"]),
]


def main() -> None:
    W, pad = 1240, 30
    cols, gap = 4, 12
    cw = (W - 2 * pad - (cols - 1) * gap) // cols
    ch = 164
    n_rows = (len(CARDS) + cols - 1) // cols
    top = 96
    H = top + n_rows * (ch + gap) + 26

    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)

    d.text((pad, 14), "前沿模型技术的图片词典：能用图片解释的，就用图片解释", fill=INK, font=font(23))
    d.text((pad, 48),
           "统一视角：神经网络无非描述关系。每层 = 一张 RGBA 图（像素=神经元/词，RGB=特征，A=门控/亮度）；"
           "绿色标签 = 本仓库真的实现并训练过，金色 = 只用图片作类比。",
           fill=DIM, font=font(11))
    d.text((pad, 66),
           "稀疏注意力只是「把像素之间的 N×N 邻接图涂黑」：它关注某个区域时，其它区域的边权重恒为 0 —— 不参与加权、不参与回传。",
           fill=DIM, font=font(11))

    thumb = 82
    for i, (title, tag, col, fn, lines) in enumerate(CARDS):
        r, c = divmod(i, cols)
        x = pad + c * (cw + gap)
        y = top + r * (ch + gap)
        d.rounded_rectangle([x, y, x + cw, y + ch], radius=6, fill=CARD, outline=GRID)
        d.rectangle([x, y, x + 5, y + ch], fill=col)
        d.text((x + 14, y + 8), title, fill=INK, font=font(12))
        tw = font(12).getlength(title)
        d.text((x + 14 + tw + 8, y + 12), tag, fill=col, font=font(8))
        im = arr_img(fn(), thumb)
        canvas.paste(im, (x + 14, y + 38))
        d.rectangle([x + 13, y + 37, x + 14 + thumb, y + 38 + thumb], outline=GRID)
        tx = x + 14 + thumb + 10
        tw_max = cw - (thumb + 38)
        yy = y + 38
        for ln in lines:
            for wl in wrap_lines("· " + ln, font(8), tw_max)[:2]:
                d.text((tx, yy), wl, fill=(60, 60, 66), font=font(8))
                yy += 14
            yy += 1
        d.text((x + 14, y + ch - 20), fn.__name__.replace("th_", ""), fill=GREY, font=font(7))

    canvas.save(OUT)
    print(f"[frontier-visual] wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1024:.0f} KB  "
          f"size={canvas.size}")


if __name__ == "__main__":
    main()
