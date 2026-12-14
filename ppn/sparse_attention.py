"""稀疏注意力，就是一张（很黑的）图片（v0.10.0）。

统一视角不变：一层 = 一张 RGBA 图片 → 另一张 RGBA 图片（RGB=特征，A=门控）。
注意力只是在「像素之间加边」：查询像素 p 对所有像素 q 打一个分
s[p,q] = q_p·k_q/√d，softmax 成权重 A[p,q]，再把邻居的颜色 v_q 加权混进来。

把 N 个像素两两之间的权重画成一张 N×N 的图（N = 16×16 = 256）：

    亮 = 这对像素之间有边、在工作；黑 = 被 mask 掉、不工作（权重恒为 0）

    全注意力  full          N×N 全亮               每条查询看全部 256 像素
    滑动窗口  window(r)     每行亮 (2r+1)²          只看邻域——关注的区域工作，其它区域不工作
    空洞      dilated(r,d)  每行 9 个亮点、隔 d 像素  受野变大，边数不变
    块稀疏    block(b)      只亮对角线 b×b 块        块内全连接、块间不通信
    全局+窗口 global(r)     窗口 + 角落/边中点全局像素 全局像素一直工作，其余只工作邻域
    TopK      topk(k)       每行现场选分最高的 k 个   内容决定，其余全黑

稀疏模式不增加参数：只是把图涂黑。学的是每头一套共享的 4→4 投影 Wq/Wk/Wv。
窗口/空洞/块稀疏/全局 走真正的稀疏收集：只对被选中的邻居做乘法（边数 M 而不是 N），
前向反向都省算力。TopK 要先给所有 N 个点打分才能选 k 个，打分成本省不掉（会如实变慢）。

多头 = 一层里同时算几张 RGBA 注意力图（各头可以有不同的稀疏模式），再叠回一张图。
位置偏置 P（pos=True）：每像素自己的 4 通道位置身份，加在进入注意力之前（残差直通）。
纯内容注意力对像素置换等变、读出又是全图求和——分不清「哪个位置亮」；P 就是
RoPE / 位置编码在图片里的对应物（实测 win2 46.8% → 53.7%，异质 4 头 50.4% → 见结果）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .picture_layers import PictureLayer, _squash

# --------------------------------------------------------------------------
# 0. mask / 邻居表
# --------------------------------------------------------------------------
def _positions(size: int):
    ys, xs = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    return ys.ravel().astype(np.int32), xs.ravel().astype(np.int32)


def _normalise_cfg(cfg) -> dict:
    return {"mask": str(cfg)} if isinstance(cfg, str) else dict(cfg)


def attention_mask_matrix(size: int, mask: str = "full", radius: int = 1,
                          dilation: int = 2, block: int = 4, keep: int = 8,
                          **_) -> np.ndarray | None:
    """返回 (N,N) bool 的注意力邻接图：True = 有边（在工作）。topk 是动态的，返回 None。"""
    size = int(size)
    N = size * size
    ys, xs = _positions(size)
    dy = np.abs(ys[:, None] - ys[None, :])
    dx = np.abs(xs[:, None] - xs[None, :])
    mask = str(mask).lower()
    if mask == "full":
        return np.ones((N, N), bool)
    if mask == "window":
        r = int(radius)
        return (dy <= r) & (dx <= r)
    if mask == "dilated":
        r, d = int(radius), max(int(dilation), 1)
        return (dy <= r * d) & (dx <= r * d) & (dy % d == 0) & (dx % d == 0)
    if mask == "block":
        b = int(block)
        return (ys[:, None] // b == ys[None, :] // b) & (xs[:, None] // b == xs[None, :] // b)
    if mask == "global":
        r = int(radius)
        win = (dy <= r) & (dx <= r)
        isg = _global_parts(size)
        return win | isg[:, None] | isg[None, :]
    if mask == "topk":
        return None
    raise ValueError(f"unknown attention mask {mask!r}; choose full/window/dilated/block/global/topk")


def _table_from_matrix(m: np.ndarray):
    """(N,N) bool 邻接图 → (nb (N,M) int32, valid (N,M) bool, m)。"""
    N = m.shape[0]
    counts = m.sum(1)
    M = int(max(counts.max(), 1))
    nb = np.full((N, M), -1, np.int32)
    valid = np.zeros((N, M), bool)
    for p in range(N):
        idx = np.flatnonzero(m[p])
        nb[p, :len(idx)] = idx
        valid[p, :len(idx)] = True
    return nb, valid, m


def neighbour_table(size: int, mask: str = "window", **kw):
    """把邻接图压成 (N,M) 邻居索引表（-1 补齐）+ valid (N,M)。M = 最大邻居数（稀疏边数）。"""
    m = attention_mask_matrix(size, mask, **kw)
    if m is None:
        raise ValueError("topk 是动态的，没有静态邻居表")
    return _table_from_matrix(m)


def _global_parts(size: int):
    """全局像素（4 角 + 4 边中点）的行索引 G，以及两份表：
    - table：所有查询看「窗口(r) + 全局像素」（全局查询行打空，它们走稠密全图分支）
    - full_m：(N,N) 完整邻接图（只用于报密度/画图）"""
    size = int(size)
    ys, xs = _positions(size)
    pts = {(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1),
           (0, size // 2), (size - 1, size // 2),
           (size // 2, 0), (size // 2, size - 1)}
    isg = np.array([(int(y), int(x)) in pts for y, x in zip(ys, xs)])
    return isg


def mask_density(size: int, mask: str = "full", **kw) -> float:
    """有效边 / 全部 N² 点对 = 这张注意力图里「亮着」的比例。"""
    mask = str(mask).lower()
    N = size * size
    if mask == "topk":
        return min(int(kw.get("keep", 8)), N) / float(N)
    m = attention_mask_matrix(size, mask, **kw)
    return float(m.mean())


# --------------------------------------------------------------------------
# 1. 单个注意力头（4 通道 RGBA 图 → 4 通道 RGBA 图）
# --------------------------------------------------------------------------
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    np.exp(z, out=z)
    z /= (z.sum(-1, keepdims=True) + 1e-12)
    return z


def _gather_tokens(T: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """T (B,N,C), idx (N,M) → (B,N,M,C)（越界 -1 用 0 位补齐，之后由 valid mask 掉）。"""
    B, N, C = T.shape
    M = idx.shape[-1]
    tgt = (np.arange(B)[:, None, None] * N + np.maximum(idx, 0)[None]).reshape(-1)
    return T.reshape(B * N, C)[tgt].reshape(B, N, M, C)


def _scatter_tokens(dT: np.ndarray, idx: np.ndarray, contrib: np.ndarray,
                    valid: np.ndarray) -> np.ndarray:
    """把 (B,N,M,C) 的 contrib 按 idx (N,M) 加回 dT (B,N,C)（原地；valid 外的丢弃）。

    用 np.bincount 按目标像素求加权和（np.add.at 在这个规模下慢 20 倍）。"""
    B, N, C = dT.shape
    tgt = (np.arange(B)[:, None, None] * N + np.maximum(idx, 0)[None]).reshape(-1)
    val = contrib * valid[None, :, :, None]
    flat = dT.reshape(B * N, C)
    for c in range(C):
        flat[:, c] += np.bincount(tgt, weights=val[..., c].ravel(),
                                  minlength=B * N).astype(np.float32)
    return dT


class _AttnHead:
    """一个注意力头：q,k,v = x·Wq,Wk,Wv（4→d，全像素共享），
    按 mask 收集邻居 → softmax 权重 → 加权 v。d = 4。

    mask=full / topk 走稠密打分（topk 还要先给所有点打分再选 k 个）；
    其余静态稀疏走邻居表（只算被选中的边）；
    global = 普通查询看「窗口+全局像素」（稀疏表），全局像素自己看全图（稠密小分支）。"""

    def __init__(self, size: int, cfg, d: int = 4, seed: int = 0):
        self.size = int(size)
        self.d = int(d)
        self.cfg = _normalise_cfg(cfg)
        self.kind = str(self.cfg.get("mask", "full")).lower()
        self.kwargs = {k: v for k, v in self.cfg.items() if k != "mask"}
        rng = np.random.default_rng(seed)
        s = 0.45
        self.Wq = (rng.standard_normal((4, d)) * s).astype(np.float32)
        self.Wk = (rng.standard_normal((4, d)) * s).astype(np.float32)
        self.Wv = (rng.standard_normal((4, d)) * s).astype(np.float32)
        self.nb = self.valid = self.G = None
        if self.kind == "global":
            isg = _global_parts(self.size)
            self.G = np.flatnonzero(isg)
            r = int(self.kwargs.get("radius", 1))
            win = attention_mask_matrix(self.size, "window", radius=r)
            m_s = win | isg[None, :]                 # 所有查询看 窗口 + 全局列
            m_s[isg, :] = False                      # 全局查询行不在稀疏表里，走稠密分支
            self.nb, self.valid, _ = _table_from_matrix(m_s)
            self._global_mask = win | isg[:, None] | isg[None, :]
        elif self.kind not in ("full", "topk"):
            self.nb, self.valid, _ = neighbour_table(self.size, self.kind, **self.kwargs)

    def density(self) -> float:
        N = self.size * self.size
        if self.kind == "full":
            return 1.0
        if self.kind == "topk":
            return min(int(self.kwargs.get("keep", 8)), N) / float(N)
        if self.kind == "global":
            return float(self._global_mask.mean())
        return float(self.valid.sum()) / float(N * N)

    def tag(self) -> str:
        k = self.kind
        if k == "full":
            return "full"
        if k == "window":
            return f"win{int(self.kwargs.get('radius', 1))}"
        if k == "dilated":
            return f"dil{int(self.kwargs.get('radius', 1))}d{int(self.kwargs.get('dilation', 2))}"
        if k == "block":
            return f"blk{int(self.kwargs.get('block', 4))}"
        if k == "global":
            return f"glob{int(self.kwargs.get('radius', 1))}"
        if k == "topk":
            return f"tk{int(self.kwargs.get('keep', 8))}"
        return k

    def params(self) -> dict[str, np.ndarray]:
        return {"Wq": self.Wq, "Wk": self.Wk, "Wv": self.Wv}

    def forward(self, x: np.ndarray, cache: bool = False):
        """x (B,N,4) → out (B,N,d)。"""
        B, N, _ = x.shape
        d = self.d
        scale = 1.0 / np.sqrt(float(d))
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv
        if self.kind == "full":
            S = (Q @ K.transpose(0, 2, 1)) * scale
            A = _softmax(S)
            AV = A @ V
            if cache:
                return AV, ("dense", x, Q, K, V, A)
            return AV
        if self.kind == "topk":
            # 先给所有 N 个点打分（省不掉），再每行只留 k 个：其余权重恒 0
            S = (Q @ K.transpose(0, 2, 1)) * scale
            keep = min(int(self.kwargs.get("keep", 8)), N)
            idx = np.argpartition(S, N - keep, axis=-1)[..., N - keep:]
            S_top = np.take_along_axis(S, idx, axis=-1)
            A_top = _softmax(S_top)
            ii = np.broadcast_to(idx[..., None], (B, N, keep, d))
            V_top = np.take_along_axis(V[:, None, :, :], ii, axis=2)
            AV = np.einsum("bnk,bnkd->bnd", A_top, V_top)
            if cache:
                return AV, ("topk", x, Q, K, V, A_top, idx, V_top)
            return AV
        idx = self.nb
        K_nb = _gather_tokens(K, idx)
        V_nb = _gather_tokens(V, idx)
        S = np.einsum("bnd,bnmd->bnm", Q, K_nb) * scale
        S = np.where(self.valid[None], S, -1e9)
        A = _softmax(S)
        AV = np.einsum("bnm,bnmd->bnd", A, V_nb)
        if self.kind == "global":
            G = self.G
            Af = _softmax((Q[:, G] @ K.transpose(0, 2, 1)) * scale)   # 全局查询行看全图
            AV[:, G] = Af @ V
            if cache:
                return AV, ("global", x, Q, K, V, K_nb, V_nb, A, Af, idx, self.valid, G)
            return AV
        if cache:
            return AV, ("sparse", x, Q, K_nb, V_nb, A, idx, self.valid)
        return AV

    def backward(self, dAV: np.ndarray, cache: tuple):
        kind = cache[0]
        d = self.d
        scale = 1.0 / np.sqrt(float(d))
        grads: dict[str, np.ndarray] = {}
        if kind == "dense":
            _, x, Q, K, V, A = cache
            dA = dAV @ V.transpose(0, 2, 1)
            dV = A.transpose(0, 2, 1) @ dAV
            dA *= A                                 # P = A·dA
            row = dA.sum(-1, keepdims=True)         # row = Σ_q A·dA
            A *= row                                # A 不再需要原值：变成 A·row
            dA -= A                                 # dS = A·dA - A·row
            dA *= scale
            dQ = dA @ K
            dK = dA.transpose(0, 2, 1) @ Q
            dS = dA
        elif kind == "topk":
            _, x, Q, K, V, A_top, idx, V_top = cache
            B, N, _ = Q.shape
            dA_top = np.einsum("bnd,bnkd->bnk", dAV, V_top)
            row = (dA_top * A_top).sum(-1, keepdims=True)
            dS_top = A_top * (dA_top - row)
            dS = np.zeros((B, N, N), np.float32)
            np.put_along_axis(dS, idx, dS_top, axis=-1)
            A = np.zeros((B, N, N), np.float32)
            np.put_along_axis(A, idx, A_top, axis=-1)
            dQ = (dS @ K) * scale
            dK = (dS.transpose(0, 2, 1) @ Q) * scale
            dV = A.transpose(0, 2, 1) @ dAV
        elif kind == "global":
            _, x, Q, K, V, K_nb, V_nb, A, Af, nb, valid, G = cache
            B, N, _ = Q.shape
            dAV_s = dAV.copy()
            dAV_s[:, G] = 0.0
            dA = np.einsum("bnd,bnmd->bnm", dAV_s, V_nb)
            row = (dA * A).sum(-1, keepdims=True)
            dS = A * (dA - row)
            dQ = np.einsum("bnm,bnmd->bnd", dS, K_nb) * scale
            dK_nb = dS[..., None] * Q[:, :, None, :] * scale
            dV_nb = A[..., None] * dAV_s[:, :, None, :]
            dK = np.zeros((B, N, d), np.float32)
            dV = np.zeros((B, N, d), np.float32)
            _scatter_tokens(dK, nb, dK_nb, valid)
            _scatter_tokens(dV, nb, dV_nb, valid)
            dAV_f = dAV[:, G]
            dAf = dAV_f @ V.transpose(0, 2, 1)
            rowf = (dAf * Af).sum(-1, keepdims=True)
            dSf = Af * (dAf - rowf)
            dQ[:, G] += (dSf @ K) * scale
            dK += (dSf.transpose(0, 2, 1) @ Q[:, G]) * scale
            dV += Af.transpose(0, 2, 1) @ dAV_f
        else:
            _, x, Q, K_nb, V_nb, A, nb, valid = cache
            B, N, d = Q.shape
            dA = np.einsum("bnd,bnmd->bnm", dAV, V_nb)
            row = (dA * A).sum(-1, keepdims=True)
            dS = A * (dA - row)
            dQ = np.einsum("bnm,bnmd->bnd", dS, K_nb) * scale
            dK_nb = dS[..., None] * Q[:, :, None, :] * scale
            dV_nb = A[..., None] * dAV[:, :, None, :]
            dK = np.zeros((B, N, d), np.float32)
            dV = np.zeros((B, N, d), np.float32)
            _scatter_tokens(dK, nb, dK_nb, valid)
            _scatter_tokens(dV, nb, dV_nb, valid)
        grads["Wq"] = np.einsum("bni,bnd->id", x, dQ).astype(np.float32)
        grads["Wk"] = np.einsum("bni,bnd->id", x, dK).astype(np.float32)
        grads["Wv"] = np.einsum("bni,bnd->id", x, dV).astype(np.float32)
        dx = dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T
        return dx.astype(np.float32), grads


# --------------------------------------------------------------------------
# 2. 图片注意力层：多头（可异质稀疏）+ 叠回一张 RGBA 图 + 残差
# --------------------------------------------------------------------------
class SparseAttentionPicture(PictureLayer):
    """一层多头稀疏注意力，输入/输出都是 (B,h,w,4) 的 RGBA 图片（尺寸不变）。

        y = 0.5·(tanh( x + concat_h(attn_h(x)) @ Wo + bo ) + 1)

    每个头自己的 mask 决定「这张注意力图哪些区域亮、哪些区域不工作」。
    """

    kind = "attn"

    def __init__(self, size: int, heads=1, d: int = 4, seed: int = 0, pos: bool = False):
        super().__init__(size, 0.0)
        if isinstance(heads, (int, np.integer)):
            heads = [{"mask": "full"} for _ in range(int(heads))]
        self.head_cfgs = [_normalise_cfg(h) for h in heads]
        self.d = int(d)
        self.pos = bool(pos)
        self.heads = [_AttnHead(size, cfg, d=d, seed=seed * 31 + i)
                      for i, cfg in enumerate(self.head_cfgs)]
        H = len(self.heads)
        rng = np.random.default_rng(seed + 7)
        self.Wo = (rng.standard_normal((4 * H, 4)) * (0.5 / np.sqrt(4 * H))).astype(np.float32)
        self.bo = np.zeros(4, np.float32)
        if self.pos:
            # 每像素自己的 4 通道位置偏置 P[h,w]（绝对位置编码）：给注意力一张「位置身份证」
            self.P = np.zeros((self.size * self.size, 4), np.float32)

    def params(self) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {"Wo": self.Wo, "bo": self.bo}
        if self.pos:
            d["P"] = self.P
        for i, hd in enumerate(self.heads):
            for k, v in hd.params().items():
                d[f"h{i}_{k}"] = v
        return d

    def density(self) -> float:
        return float(np.mean([hd.density() for hd in self.heads]))

    def edges_avg(self) -> float:
        """平均每个查询像素「在工作」的邻居数。"""
        N = self.size * self.size
        return self.density() * N

    def summary(self) -> dict:
        d = super().summary()
        d.update({"heads": [hd.tag() for hd in self.heads],
                  "pos": bool(getattr(self, "pos", False)),
                  "density": round(self.density(), 4),
                  "head_edges": [round(hd.density() * self.size * self.size, 1)
                                 for hd in self.heads]})
        return d

    def forward(self, x: np.ndarray, cache: bool = False):
        B, Hh, Ww, _ = x.shape
        N = Hh * Ww
        xf = x.reshape(B, N, 4)
        xin = xf + self.P[None] if self.pos else xf     # 位置偏置加在进入注意力之前
        outs, hc = [], []
        for hd in self.heads:
            if cache:
                av, c = hd.forward(xin, cache=True)
                hc.append(c)
            else:
                av = hd.forward(xin, cache=False)
            outs.append(av)
        cat = np.concatenate(outs, axis=-1)                 # (B,N,4H)
        g = xin + cat @ self.Wo + self.bo[None, None]
        y, t = _squash(g)
        y = y.reshape(x.shape)
        if cache:
            return y, (xin, cat, t, hc)
        return y

    def backward(self, dy: np.ndarray, cache: tuple):
        xin, cat, t, hc = cache
        dy = dy.reshape(xin.shape)
        dg = dy * 0.5 * (1.0 - t * t)
        dxin = dg.copy()
        dWo = np.einsum("bnc,bnd->cd", cat, dg).astype(np.float32)
        dbo = dg.sum((0, 1)).astype(np.float32)
        dcat = dg @ self.Wo.T
        grads: dict[str, np.ndarray] = {"Wo": dWo, "bo": dbo}
        for i, hd in enumerate(self.heads):
            dAV = dcat[..., i * 4:(i + 1) * 4]
            dxh, gh = hd.backward(dAV, hc[i])
            dxin += dxh
            for k, v in gh.items():
                grads[f"h{i}_{k}"] = v
        if self.pos:
            grads["P"] = dxin.sum(0).astype(np.float32)
        return dxin.astype(np.float32), grads


# --------------------------------------------------------------------------
# 3. 注意力图片网络：若干注意力层 + 求和读出
# --------------------------------------------------------------------------
def _norm_block(blk) -> dict:
    """一个注意力层：head 列表，或 {"heads": [...], "pos": True}（加位置偏置 P）。"""
    if isinstance(blk, dict) and "heads" in blk:
        return {"heads": [_normalise_cfg(h) for h in blk["heads"]],
                "pos": bool(blk.get("pos", False))}
    if isinstance(blk, (dict, str)):
        blk = [blk]
    return {"heads": [_normalise_cfg(h) for h in blk], "pos": False}


def _norm_blocks(blocks) -> list[dict]:
    return [_norm_block(b) for b in blocks]


class AttentionPictureNet:
    """多层（多头稀疏）注意力图片网络。

    AttentionPictureNet([ [heads...], [heads...] ], size=16, n_classes=7)
    每一层吃一张 16×16 RGBA 图、吐一张 16×16 RGBA 图；头数可以不同、稀疏模式可以不同。
    读出 = 最后一张图全图求和 @ W_out + b_out（与 PictureStack 一致）。
    """

    def __init__(self, blocks, size: int = 16, n_classes: int = 7, seed: int = 0):
        self.blocks = _norm_blocks(blocks)
        self.size = int(size)
        self.n_classes = int(n_classes)
        self.layers = [SparseAttentionPicture(self.size, blk["heads"], pos=blk["pos"],
                                              seed=seed * 100 + i)
                       for i, blk in enumerate(self.blocks)]
        rng = np.random.default_rng(seed + 97)
        self.W_out = (rng.standard_normal((4, self.n_classes)) * 0.3).astype(np.float32)
        self.b_out = np.zeros(self.n_classes, np.float32)
        self._adam_state: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.loss_history: list[float] = []
        self.acc_history: list[float] = []
        self.val_history: list[float] = []
        self.best_val = -1.0
        self.best_epoch = 0

    # ---------------- 结构与参数 ----------------
    def arch_summary(self) -> list[dict]:
        rows = []
        for i, lay in enumerate(self.layers):
            d = lay.summary()
            d.update({"index": i, "in_size": self.size, "out_size": self.size})
            rows.append(d)
        rows.append({"index": len(self.layers), "kind": "readout", "name": "Readout",
                     "in_size": self.size, "out_size": 0, "gamma": 0.0,
                     "n_params": int(self.W_out.size + self.b_out.size)})
        return rows

    def describe(self) -> str:
        parts = [f"Attn[{','.join(hd.tag() for hd in lay.heads)}]"
                 + ("+pos" if getattr(lay, "pos", False) else "")
                 + f" {self.size}×{self.size}" for lay in self.layers]
        parts.append(f"Readout {self.size}×{self.size}")
        return " → ".join(parts)

    def params(self) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {"W_out": self.W_out, "b_out": self.b_out}
        for i, lay in enumerate(self.layers):
            for k, v in lay.params().items():
                d[f"l{i}.{k}"] = v
        return d

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.params().values()))

    def layer_params(self) -> int:
        return int(sum(lay.n_params for lay in self.layers))

    def _set_param(self, name: str, value: np.ndarray) -> None:
        if name == "W_out":
            self.W_out = value
            return
        if name == "b_out":
            self.b_out = value
            return
        head, key = name.split(".", 1)
        setattr(self.layers[int(head[1:])], key, value)

    # ---------------- 前向 / 反向 ----------------
    def forward_layers(self, x: np.ndarray, cache: bool = False):
        x = np.asarray(x, np.float32)
        pictures = [x]
        caches: list[tuple] = []
        cur = x
        for lay in self.layers:
            if cache:
                cur, c = lay.forward(cur, cache=True)
                caches.append(c)
            else:
                cur = lay.forward(cur, cache=False)
            pictures.append(cur)
        return pictures, caches

    def _readout(self, last: np.ndarray) -> np.ndarray:
        return last.sum(axis=(1, 2)) @ self.W_out + self.b_out[None]

    def _backward(self, pictures: list[np.ndarray], caches: list[tuple],
                  dlogits: np.ndarray):
        last = pictures[-1]
        feat = last.sum(axis=(1, 2))
        grads: dict[str, np.ndarray] = {
            "W_out": np.einsum("bi,bc->ic", feat, dlogits).astype(np.float32),
            "b_out": dlogits.sum(0).astype(np.float32),
        }
        dfeat = dlogits @ self.W_out.T
        dx = np.broadcast_to(dfeat[:, None, None, :], last.shape).astype(np.float32).copy()
        for i in range(len(self.layers) - 1, -1, -1):
            dx, g = self.layers[i].backward(dx, caches[i])
            for k, v in g.items():
                grads[f"l{i}.{k}"] = v
        return grads, dx

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(-1, keepdims=True) + 1e-12)

    # ---------------- 推理 ----------------
    def proba(self, X: np.ndarray, batch: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(X), batch):
            pics, _ = self.forward_layers(X[s:s + batch], cache=False)
            out.append(self._softmax(self._readout(pics[-1])))
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.n_classes), np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.proba(X).argmax(-1)

    def exact_match(self, X: np.ndarray, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float((self.predict(X) == y).mean())

    # ---------------- 训练 ----------------
    def _adam(self, grads: dict[str, np.ndarray], lr: float,
              beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        cur_params = self.params()
        for k, g in grads.items():
            m, v, t = self._adam_state.get(k, (np.zeros_like(g), np.zeros_like(g), 0))
            t += 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g * g)
            mhat = m / (1 - beta1 ** t)
            vhat = v / (1 - beta2 ** t)
            self._set_param(k, (cur_params[k] - lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32))
            self._adam_state[k] = (m, v, t)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30, batch: int = 32,
            lr: float = 8e-3, Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
            verbose: bool = False, lr_final: float | None = None,
            restore_best: bool = False) -> "AttentionPictureNet":
        rng = np.random.default_rng(1234)
        n = len(X)
        y = np.asarray(y, np.int64)
        best_val, best_epoch, best_snapshot = -1.0, 0, None
        for ep in range(epochs):
            if lr_final is None:
                lr_ep = lr
            else:
                lr_ep = lr_final + 0.5 * (lr - lr_final) * (
                    1.0 + np.cos(np.pi * ep / max(epochs, 1)))
            order = rng.permutation(n)
            tot_loss, correct, seen = 0.0, 0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], y[idx]
                pics, caches = self.forward_layers(xb, cache=True)
                probs = self._softmax(self._readout(pics[-1]))
                bsz = len(idx)
                onehot = np.zeros_like(probs)
                onehot[np.arange(bsz), yb] = 1.0
                tot_loss += float(-np.log(probs[np.arange(bsz), yb] + 1e-9).sum())
                correct += int((probs.argmax(-1) == yb).sum())
                seen += bsz
                dlogits = ((probs - onehot) / max(bsz, 1)).astype(np.float32)
                grads, _ = self._backward(pics, caches, dlogits)
                self._adam(grads, float(lr_ep))
            self.loss_history.append(tot_loss / max(seen, 1))
            self.acc_history.append(correct / max(seen, 1))
            if Xval is not None:
                v = self.exact_match(Xval, yval)
                self.val_history.append(v)
                if v > best_val:
                    best_val, best_epoch = v, ep + 1
                    if restore_best:
                        best_snapshot = {k: p.copy() for k, p in self.params().items()}
            if verbose and (ep == 0 or (ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
                msg = (f"  [attn] epoch {ep + 1:3d}/{epochs} loss={self.loss_history[-1]:.4f} "
                       f"train_acc={self.acc_history[-1]:.4f}")
                if self.val_history:
                    msg += f" val_acc={self.val_history[-1]:.4f} lr={lr_ep:.2g}"
                print(msg)
        self.best_val = float(best_val)
        self.best_epoch = int(best_epoch)
        if restore_best and best_snapshot is not None:
            for k, v in best_snapshot.items():
                self._set_param(k, v)
        return self

    # ---------------- 存取 ----------------
    def save(self, path: str | Path) -> None:
        d = {"family": np.array("attention_picture_net"),
             "blocks": np.array(json.dumps(self.blocks, ensure_ascii=True)),
             "size": np.array(self.size), "n_classes": np.array(self.n_classes),
             "W_out": self.W_out, "b_out": self.b_out}
        for i, lay in enumerate(self.layers):
            for k, v in lay.params().items():
                d[f"l{i}.{k}"] = v
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str | Path) -> "AttentionPictureNet":
        d = np.load(path)
        net = cls(json.loads(str(d["blocks"])), size=int(d["size"]),
                  n_classes=int(d["n_classes"]))
        net.W_out, net.b_out = d["W_out"], d["b_out"]
        for i, lay in enumerate(net.layers):
            for k in lay.params():
                setattr(lay, k, d[f"l{i}.{k}"])
        return net


# --------------------------------------------------------------------------
# 4. 把训练后的注意力摊回图片（可视化 / 解剖用）
# --------------------------------------------------------------------------
def layer_head_attention(layer_cache: tuple, head_idx: int, b: int = 0):
    """把某层某头的注意力摊成 (N,N) 权重矩阵（整张「谁在关注谁」的图）。"""
    hc = layer_cache[3][head_idx]
    kind = hc[0]
    if kind == "dense":
        return hc[5][b].astype(np.float32)
    N = hc[2].shape[1]
    if kind == "topk":
        A_top, idx = hc[5][b], hc[6][b]
        M = np.zeros((N, N), np.float32)
        np.put_along_axis(M, idx, A_top, axis=-1)
        return M
    if kind == "global":
        A, nb, valid, G, Af = hc[7][b], hc[9], hc[10], hc[11], hc[8][b]
        M = np.zeros((N, N), np.float32)
        for q in range(N):
            if q in set(G.tolist()):
                M[q] = Af[list(G).index(q)]
            else:
                v = valid[q]
                np.add.at(M[q], nb[q][v], A[q][v])
        return M
    A, nb, valid = hc[5][b], hc[6], hc[7]
    M = np.zeros((N, N), np.float32)
    for q in range(N):
        v = valid[q]
        np.add.at(M[q], nb[q][v], A[q][v])
    return M


def attention_row_to_pixels(row: np.ndarray, size: int) -> np.ndarray:
    """把一条长度 N 的注意力权重摊回 size×size 的图（这个查询像素在关注哪块区域）。"""
    return np.asarray(row, np.float32).reshape(size, size)


# --------------------------------------------------------------------------
# 5. 自检：梯度（全/窗口/空洞/块/全局/TopK 都真的走一遍）+ 小样本过拟合
# --------------------------------------------------------------------------
def _grad_check_one(blocks, size: int, seed: int, eps: float, sharpen: bool = False) -> float:
    net = AttentionPictureNet(blocks, size=size, n_classes=3, seed=seed)
    # 读出是全图求和，logits 太大会让 softmax 饱和、数值梯度失真（与 conv_cnn 自检同样的处理）
    net.W_out = net.W_out * 0.05
    if sharpen:   # TopK 的选择是分段常数：把 q/k 放大让分数拉开，选择在 ±eps 内不翻转
        for lay in net.layers:
            for hd in lay.heads:
                if hd.kind == "topk":
                    hd.Wq = hd.Wq * sharpen
                    hd.Wk = hd.Wk * sharpen
    rng = np.random.default_rng(0)
    x = rng.random((2, size, size, 4)).astype(np.float32)
    y = np.array([0, 2], np.int64)
    pics, caches = net.forward_layers(x, cache=True)
    assert pics[-1].shape == (2, size, size, 4), pics[-1].shape
    probs = net._softmax(net._readout(pics[-1]))
    dlogits = ((probs - np.eye(3, dtype=np.float32)[y]) / 2).astype(np.float32)
    grads, _ = net._backward(pics, caches, dlogits)

    def loss_now():
        ps, _ = net.forward_layers(x, cache=False)
        p = net._softmax(net._readout(ps[-1]))
        return float(-np.log(p[np.arange(2), y] + 1e-9).mean())

    worst = 0.0
    for name, P in net.params().items():
        flat = P.reshape(-1)
        gflat = grads[name].reshape(-1)
        for idx in rng.choice(flat.size, size=min(3, flat.size), replace=False):
            old = flat[idx].copy()
            flat[idx] = old + eps
            lp = loss_now()
            flat[idx] = old - eps
            lm = loss_now()
            flat[idx] = old
            worst = max(worst, abs((lp - lm) / (2 * eps) - float(gflat[idx])))
    return worst


def _grad_check() -> None:
    """静态稀疏（窗口/空洞/块/全局/全）与动态 TopK 各检一遍；TopK 的选择不连续故单独放大分数。"""
    static_worst = _grad_check_one(
        [[{"mask": "window", "radius": 1}, {"mask": "dilated", "radius": 1, "dilation": 2},
          {"mask": "global", "radius": 1}, {"mask": "block", "block": 4}],
         [{"mask": "full"}, {"mask": "window", "radius": 2}]],
        size=8, seed=3, eps=1e-3)
    pos_worst = _grad_check_one(
        [{"heads": [{"mask": "window", "radius": 1}, {"mask": "global", "radius": 1}], "pos": True},
         {"heads": [{"mask": "topk", "keep": 8}], "pos": True}],
        size=8, seed=9, eps=1e-3, sharpen=3.0)
    topk_worst = _grad_check_one([[{"mask": "topk", "keep": 16}],
                                  [{"mask": "topk", "keep": 8}]],
                                 size=8, seed=5, eps=1e-3, sharpen=3.0)
    print(f"[gradcheck] full/window/dilated/block/global max_abs_err={static_worst:.2e}  "
          f"topk max_abs_err={topk_worst:.2e}  +pos max_abs_err={pos_worst:.2e}")
    assert static_worst < 3e-2, f"gradient mismatch (static): {static_worst}"
    assert topk_worst < 3e-2, f"gradient mismatch (topk): {topk_worst}"
    assert pos_worst < 3e-2, f"gradient mismatch (pos): {pos_worst}"


if __name__ == "__main__":
    _grad_check()
    # 小样本过拟合：2 层异质多头稀疏注意力
    from .codec import HybridCodec
    rng = np.random.default_rng(0)
    codec = HybridCodec(size=16)
    texts = rng.choice(["你好", "怎么去火车站", "我失恋了", "来一份牛肉面"], size=64)
    lm = {"你好": 0, "怎么去火车站": 1, "我失恋了": 2, "来一份牛肉面": 3}
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    y = np.array([lm[t] for t in texts], np.int64)
    blocks = [
        [{"mask": "window", "radius": 1}, {"mask": "dilated", "radius": 1, "dilation": 2},
         {"mask": "global", "radius": 1}, {"mask": "topk", "keep": 16}],
        [{"mask": "window", "radius": 2}, {"mask": "block", "block": 4},
         {"mask": "global", "radius": 1}, {"mask": "topk", "keep": 8}],
    ]
    net = AttentionPictureNet(blocks, size=16, n_classes=4, seed=0)
    print(f"[selftest] {net.describe()}  params={net.n_params}  density={net.layers[0].density():.4f}")
    net.fit(X, y, epochs=80, batch=16, lr=1e-2, verbose=False)
    acc = net.exact_match(X, y)
    assert acc > 0.9, f"attention net should overfit 64 tiny samples, got {acc}"
    print(f"[selftest] train_acc={acc:.4f} loss={net.loss_history[0]:.3f}->{net.loss_history[-1]:.3f}")
    for r in net.arch_summary():
        print("[selftest] ", r.get("name"), r.get("heads", ""), f"{r['n_params']}p")
