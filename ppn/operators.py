"""关系算子库：用经典图像处理接口描述像素点（=神经元）之间的关系。

这些算子都不是学出来的，而是手工定义的信号/统计规则：
    conv2d                -> 邻域加权和（卷积层）
    correlate             -> 模板匹配 / 互相关（注意力、相似度）
    gaussian_pyramid      -> 多尺度关系（感受野层级）
    morphology            -> 形态学关系（腐蚀/膨胀/梯度）
    histogram_backproject -> 直方图反向投影（统计式概率图）
    relation_graph        -> 从纹理构造像素关系邻接图

优先用 OpenCV（老接口、老显卡也能编译运行），缺失时 numpy 兜底。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False


def _as_gray(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3:
        if x.shape[-1] == 4:
            return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        return x.mean(axis=-1)
    return x


def _as_2d(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).squeeze()


def conv2d(image: np.ndarray, kernel: np.ndarray, mode: str = "same") -> np.ndarray:
    """邻域加权和。OpenCV filter2D 或 numpy 手动滑窗（零依赖兜底）。"""
    img = _as_gray(image).astype(np.float32)
    k = _as_2d(kernel).astype(np.float32)
    if _HAS_CV2:
        out = cv2.filter2D(img, ddepth=cv2.CV_32F, kernel=k, borderType=cv2.BORDER_REFLECT)
        if mode == "valid":
            kh, kw = k.shape
            out = out[kh // 2:out.shape[0] - kh // 2, kw // 2:out.shape[1] - kw // 2]
        return out

    kh, kw = k.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(padded[i:i + kh, j:j + kw] * k)
    if mode == "valid":
        return out[pad_h:out.shape[0] - pad_h, pad_w:out.shape[1] - pad_w]
    return out


def gaussian_kernel(size: int = 3, sigma: float = 1.0) -> np.ndarray:
    ax = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2 + 1e-8))
    return (k / k.sum()).astype(np.float32)


def correlate(a: np.ndarray, b: np.ndarray, method: str = "cct coeff") -> float:
    """互相关 / 归一化相关系数：描述两张纹理（两段文本）的关系强度。

    method:
      'cos'    - 展平向量余弦相似度（最快，适合检索）
      'hist'   - 直方图相交（统计式，忽略空间位置）
      'cct coeff' - OpenCV 归一化互相关 TM_CCOEFF_NORMED（保留空间结构）
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")

    if method == "cos":
        x, y = a.ravel(), b.ravel()
        denom = np.linalg.norm(x) * np.linalg.norm(y) + 1e-8
        return float(np.dot(x, y) / denom)

    if method == "hist":
        xa, xb = _as_gray(a), _as_gray(b)
        ha, _ = np.histogram(xa, bins=32, range=(0, 1), density=True)
        hb, _ = np.histogram(xb, bins=32, range=(0, 1), density=True)
        return float(np.minimum(ha, hb).sum())

    # 空间结构相关
    ga, gb = _as_gray(a), _as_gray(b)
    if _HAS_CV2:
        out = cv2.matchTemplate(ga, gb, cv2.TM_CCOEFF_NORMED)
        return float(out.reshape(-1)[0])
    x, y = ga.ravel() - ga.mean(), gb.ravel() - gb.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y) + 1e-8
    return float(np.dot(x, y) / denom)


def gaussian_pyramid(image: np.ndarray, levels: int = 3) -> list[np.ndarray]:
    """多尺度关系：高斯金字塔，每层捕获不同感受野的邻接关系。"""
    img = _as_gray(image)
    pyr = [img]
    for _ in range(levels - 1):
        if _HAS_CV2:
            img = cv2.pyrDown(img)
        else:
            img = img[::2, ::2]
        if min(img.shape) < 2:
            break
        pyr.append(img)
    return pyr


def morphology(image: np.ndarray, op: str = "gradient", ksize: int = 3) -> np.ndarray:
    """形态学关系：梯度/膨胀/腐蚀，提取连接的拓扑轮廓。"""
    img = _as_gray(image)
    if _HAS_CV2:
        kernel = np.ones((ksize, ksize), np.uint8)
        u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        if op == "gradient":
            out = cv2.morphologyEx(u8, cv2.MORPH_GRADIENT, kernel)
        elif op == "dilate":
            out = cv2.dilate(u8, kernel)
        elif op == "erode":
            out = cv2.erode(u8, kernel)
        elif op == "tophat":
            out = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT, kernel)
        else:
            raise ValueError(f"unknown morphology op: {op}")
        return out.astype(np.float32) / 255.0

    # numpy 兜底：最大/最小滤波
    pad = ksize // 2
    p = np.pad(img, pad, mode="reflect")
    maxv = np.lib.stride_tricks.sliding_window_view(p, (ksize, ksize)).max(axis=(-1, -2))
    minv = np.lib.stride_tricks.sliding_window_view(p, (ksize, ksize)).min(axis=(-1, -2))
    return {"gradient": maxv - minv, "dilate": maxv, "erode": minv,
            "tophat": img - minv}[op]


def histogram_backproject(image: np.ndarray, model: np.ndarray, bins: int = 32) -> np.ndarray:
    """统计式概率图：用 model 的明度直方图反投影 image，得到逐像素关系概率。"""
    img, mdl = _as_gray(image), _as_gray(model)
    hist, _ = np.histogram(mdl, bins=bins, range=(0, 1), density=True)
    hist = hist / (hist.max() + 1e-8)
    idx = np.clip((img * bins).astype(int), 0, bins - 1)
    return hist[idx].astype(np.float32)


def relation_graph(texture: np.ndarray, radius: int = 1, threshold: float = 0.1) -> np.ndarray:
    """把纹理转成像素邻接图，返回稀疏邻接矩阵（H*W, H*W）。

    仅当两个相邻像素的 alpha 都超过阈值时才连边——
    alpha 门控 = 连接是否存在，明度差 = 连接强度。
    返回 scipy.sparse 矩阵（若可用）否则返回稠密 np 数组（小图可用）。
    """
    alpha = np.asarray(texture, dtype=np.float32)[..., 3]
    lum = _as_gray(texture)
    h, w = alpha.shape
    n = h * w
    a_flat, l_flat = alpha.ravel(), lum.ravel()
    rows, cols, vals = [], [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys = slice(max(0, -dy), min(h, h - dy))
            xs = slice(max(0, -dx), min(w, w - dx))
            yd = slice(max(0, dy), min(h, h + dy))
            xd = slice(max(0, dx), min(w, w + dx))
            src = (np.arange(h)[ys, None] * w + np.arange(w)[None, xs])
            dst = (np.arange(h)[yd, None] * w + np.arange(w)[None, xd])
            mask = (a_flat[src] > threshold) & (a_flat[dst] > threshold)
            src, dst = src[mask], dst[mask]
            if src.size:
                rows.append(src.ravel())
                cols.append(dst.ravel())
                vals.append(np.exp(-np.abs(l_flat[src] - l_flat[dst])).ravel())
    if not rows:
        return np.zeros((n, n), dtype=np.float32)
    rr = np.concatenate(rows).astype(np.int64)
    cc = np.concatenate(cols).astype(np.int64)
    vv = np.concatenate(vals).astype(np.float32)
    try:
        from scipy.sparse import coo_matrix
        return coo_matrix((vv, (rr, cc)), shape=(n, n)).tocsr()
    except ImportError:
        dense = np.zeros((n, n), dtype=np.float32)
        dense[rr, cc] = vv
        return dense
