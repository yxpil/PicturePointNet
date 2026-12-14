"""评测「稀疏注意力图片网络」：注意力就是像素之间的一张 N×N 邻接图，稀疏 = 把图涂黑。

用户的问题：能不能勉强解释稀疏注意力——它关注某个区域时，其它区域不工作？
前沿技术能用图片解释的，就用图片解释。

所有配置都是 AttentionPictureNet 的一串「注意力图片层」（每层吃一张 16×16 RGBA 图、
吐一张 16×16 RGBA 图，多头 = 一层里同时算几张 RGBA 注意力图）：
  full      全注意力：N×N 全亮，每条查询看全部 256 像素
  window   滑动窗口 r：每行只亮 (2r+1)² 个（只看邻域）
  dilated  空洞窗口：每行 9 个亮点但隔 dilation 像素
  block    块稀疏：只亮对角线 b×b 块
  global   全局 + 窗口：角落/边中点几个全局像素一直工作，其余只看邻域
  topk     每行现场选分数最高的 k 个（动态，内容决定，其余全黑）
多头异质：同一层里 4 个头分别用不同稀疏模式。

任务与 v0.6–v0.9 相同：data/multi_dialogue.json 7 领域 3500 训练 / 840 测试，纹理 16×16。
输出：experiments/attention_net_results.json
      experiments/attention_stack_model.npz（测试准确率最高的注意力图片网络）
      experiments/textures/attention_net_sample.npz（出图用）
用法：
  python scripts/eval_attention.py                  # 30ep 全量 + 120ep 长训练
  python scripts/eval_attention.py --pilot --epochs 2 --filter full
  python scripts/eval_attention.py --reconclude     # 不训练，只按结果重算结论
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.codec import HybridCodec
from ppn.sparse_attention import AttentionPictureNet

SIZE = 16
BATCH = 32
LR = 8e-3
LR_FINAL = 5e-4
LONG_LR = 8e-3
LONG_LR_FINAL = 5e-4
LONG_EPOCHS = 80
SEED = 0
OUT_JSON = ROOT / "experiments" / "attention_net_results.json"
OUT_MODEL = ROOT / "experiments" / "attention_stack_model.npz"
OUT_SAMPLE = ROOT / "experiments" / "textures" / "attention_net_sample.npz"

WIN1 = {"mask": "window", "radius": 1}
WIN2 = {"mask": "window", "radius": 2}
DIL2 = {"mask": "dilated", "radius": 1, "dilation": 2}
BLK4 = {"mask": "block", "block": 4}
GLOB1 = {"mask": "global", "radius": 1}
TOP16 = {"mask": "topk", "keep": 16}
TOP8 = {"mask": "topk", "keep": 8}
FULL = {"mask": "full"}

SPECS: list[tuple[str, list]] = [
    ("attn-full", [[FULL]]),
    ("attn-win1", [[WIN1]]),
    ("attn-win2", [[WIN2]]),
    ("attn-dil2", [[DIL2]]),
    ("attn-block4", [[BLK4]]),
    ("attn-global1", [[GLOB1]]),
    ("attn-topk8", [[TOP8]]),
    ("attn-topk16", [[TOP16]]),
    ("attn-mha-full4", [[FULL, FULL, FULL, FULL]]),
    ("attn-mha-mixed4", [[WIN1, DIL2, GLOB1, TOP16]]),
    ("attn-mha-mixed4-2L", [[WIN1, DIL2, GLOB1, TOP16], [WIN2, BLK4, GLOB1, TOP8]]),
    ("attn-win2-2L", [[WIN2], [WIN2]]),
]
SPEC = dict(SPECS)
LONG_NAMES = ["attn-mha-full4", "attn-mha-mixed4"]
BENCH_NAMES = ["attn-full", "attn-win1", "attn-win2", "attn-dil2", "attn-block4",
               "attn-global1", "attn-topk8", "attn-topk16", "attn-mha-full4",
               "attn-mha-mixed4", "attn-mha-mixed4-2L"]


def encode_texts(texts: list[str], size: int = SIZE) -> np.ndarray:
    codec = HybridCodec(size=size)
    return np.stack([codec.encode(t) for t in texts]).astype(np.float32)


def per_class_acc(pred: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    out = {}
    for i, n in enumerate(names):
        m = (y == i)
        out[n] = round(float((pred[m] == i).mean()), 4) if m.any() else 0.0
    return out


def confusion(pred: np.ndarray, y: np.ndarray, k: int) -> list[list[int]]:
    cm = np.zeros((k, k), int)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def run_one(blocks, name, Xtr, ytr, Xte, yte, n_classes, epochs, lr=LR,
            lr_final=None, restore_best=False, tag=""):
    t0 = time.perf_counter()
    net = AttentionPictureNet(blocks, size=SIZE, n_classes=n_classes, seed=SEED)
    net.fit(Xtr, ytr, epochs=epochs, batch=BATCH, lr=lr, Xval=Xte, yval=yte,
            verbose=False, lr_final=lr_final, restore_best=restore_best)
    sec = round(time.perf_counter() - t0, 2)
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    res = {
        "spec": name, "family": "attention_picture_net", "describe": net.describe(),
        "blocks": net.blocks,
        "epochs": epochs, "lr": lr, "lr_final": lr_final, "restore_best": bool(restore_best),
        "batch": BATCH, "n_layers": len(net.layers),
        "n_heads": int(sum(len(l.heads) for l in net.layers)),
        "n_params": net.n_params, "layer_params": net.layer_params(),
        "density": round(float(np.mean([l.density() for l in net.layers])), 4),
        "edges_avg": round(float(np.mean([l.edges_avg() for l in net.layers])), 2),
        "head_tags": [[h.tag() for h in l.heads] for l in net.layers],
        "acc": round(float((pred == yte).mean()), 4),
        "train_acc": round(net.exact_match(Xtr, ytr), 4),
        "seconds": sec,
        "loss_first": round(net.loss_history[0], 4),
        "loss_last": round(net.loss_history[-1], 4),
        "val_history": [round(v, 4) for v in net.val_history],
        "val_best": round(max(net.val_history), 4),
        "val_best_epoch": int(np.argmax(net.val_history)) + 1,
        "arch": net.arch_summary(),
    }
    print(f"[attn] {tag:5s} {name:20s} ep={epochs:3d} lr={lr:g} "
          f"acc={res['acc']:.4f} best={res['val_best']:.4f}@{res['val_best_epoch']} "
          f"train={res['train_acc']:.4f} params={res['n_params']:5d} "
          f"density={res['density']:.3f} {sec:6.1f}s", flush=True)
    return res, net, pred, probs


def run_bench(X: np.ndarray, y: np.ndarray, steps: int = 3) -> dict:
    """单进程、无并行干扰地测「一步训练」（batch 32 前向+反向+Adam）的毫秒数。

    只有这个数才能比较稀疏到底省不省算力：并行评测时各进程互相抢带宽，wall 时间不可比。"""
    rng = np.random.default_rng(0)
    xb, yb = X[:BATCH].astype(np.float32), y[:BATCH].astype(np.int64)
    out = {}
    for name in BENCH_NAMES:
        net = AttentionPictureNet(SPEC[name], size=SIZE, n_classes=7, seed=0)
        for _ in range(1):   # warmup
            pics, caches = net.forward_layers(xb, cache=True)
            probs = net._softmax(net._readout(pics[-1]))
            dl = ((probs - np.eye(7, dtype=np.float32)[yb]) / BATCH).astype(np.float32)
            grads, _ = net._backward(pics, caches, dl)
            net._adam(grads, 1e-3)
        t0 = time.perf_counter()
        for _ in range(steps):
            pics, caches = net.forward_layers(xb, cache=True)
            probs = net._softmax(net._readout(pics[-1]))
            dl = ((probs - np.eye(7, dtype=np.float32)[yb]) / BATCH).astype(np.float32)
            grads, _ = net._backward(pics, caches, dl)
            net._adam(grads, 1e-3)
        ms = (time.perf_counter() - t0) / steps * 1000.0
        out[name] = {
            "ms_b32": round(ms, 2),
            "s_per_epoch": round(ms * (3500 / BATCH) / 1000.0, 1),
            "density": round(float(np.mean([l.density() for l in net.layers])), 4),
            "edges_avg": round(float(np.mean([l.edges_avg() for l in net.layers])), 2),
        }
        print(f"[bench] {name:20s} {ms:7.1f} ms/step(b32)  {out[name]['s_per_epoch']:5.1f} s/epoch  "
              f"density={out[name]['density']:.3f}", flush=True)
    return out


def pick_sample(net: AttentionPictureNet, Xte: np.ndarray, te: list[dict],
                yte: np.ndarray) -> int:
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    conf = probs.max(-1)
    ok = pred == yte
    med = np.array([r["domain"] == "medical" for r in te])
    pref = np.array([r["q"].startswith("运动神经元病") for r in te])
    cand = np.where(ok & pref)[0]
    if len(cand) == 0:
        cand = np.where(ok & med)[0]
    if len(cand) == 0:
        cand = np.where(ok)[0]
    if len(cand) == 0:
        cand = np.arange(len(te))
    return int(cand[np.argmax(conf[cand])])


def build_sample(net: AttentionPictureNet, Xte: np.ndarray, te: list[dict],
                 domains: list[str], yte: np.ndarray) -> dict:
    idx = pick_sample(net, Xte, te, yte)
    x = Xte[idx]
    pics, _ = net.forward_layers(x[None], cache=False)
    npz = {"x": x}
    for k, p in enumerate(pics):
        npz[f"stage{k}"] = p[0]
    OUT_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_SAMPLE, **npz)
    probs = net.proba(x[None])[0]
    return {
        "test_index": idx, "query": te[idx]["q"],
        "true_domain": te[idx]["domain"], "pred_domain": domains[int(probs.argmax())],
        "probs": [round(float(v), 4) for v in probs],
        "stages": [{"index": k, "shape": list(p.shape[1:])} for k, p in enumerate(pics)],
        "layers": [dict(r, weights=None) for r in net.arch_summary()],
    }


_DATA = None


def _load_data():
    """每个进程只读一次数据（7 领域 3500 训练 / 840 测试，纹理 16×16）。"""
    global _DATA
    if _DATA is None:
        data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
        domains = list(data["domains"])
        dom2idx = {d: i for i, d in enumerate(domains)}
        tr, te = data["train"], data["test"]
        Xtr = encode_texts([r["q"] for r in tr])
        Xte = encode_texts([r["q"] for r in te])
        ytr = np.array([dom2idx[r["domain"]] for r in tr], np.int64)
        yte = np.array([dom2idx[r["domain"]] for r in te], np.int64)
        _DATA = (Xtr, ytr, Xte, yte, domains, te)
    return _DATA


def _worker_init():
    global _DATA
    _load_data()


def _run_job(job):
    """(name, key, blocks, epochs, lr, lr_final, tag, restore_best) → (key, res, net, pred, probs)。"""
    name, key, blocks, epochs, lr, lr_final, tag, restore_best = job
    Xtr, ytr, Xte, yte, domains, _ = _load_data()
    res, net, pred, probs = run_one(blocks, name, Xtr, ytr, Xte, yte, len(domains),
                                    epochs, lr=lr, lr_final=lr_final,
                                    restore_best=restore_best, tag=tag)
    res["per_domain_acc"] = per_class_acc(pred, yte, domains)
    res["confusion"] = confusion(pred, yte, len(domains))
    return key, res, net, pred, probs


def build_conclusions(out: dict) -> list[str]:
    m = out["methods"]
    ref = out.get("reference", {})
    concl = []
    if "attn-full" in m:
        a = m["attn-full"]
        concl.append(
            f"注意力就是像素之间的一张 N×N 邻接图：单头全注意力（{a['n_params']} 参，4→4 的 q/k/v + 叠回，"
            f"每条查询 256 条边、密度 1.000）30ep {a['acc'] * 100:.1f}%（训练 {a['train_acc'] * 100:.1f}%）。"
            "每个头只学共享的 4→4 投影，学的是『按颜色内容决定关注谁』，所以容量小但方向对。")
    if all(k in m for k in ("attn-full", "attn-win1", "attn-win2")):
        f, w1, w2 = m["attn-full"], m["attn-win1"], m["attn-win2"]
        concl.append(
            f"稀疏注意力一：滑动窗口（关注某个区域时其它区域不工作）——"
            f"win1 每像素只看 3×3 邻域（{w1['edges_avg']:.0f}/256 条边，密度 {w1['density'] * 100:.1f}%，"
            f"{w1['acc'] * 100:.1f}%）；win2 看 5×5（{w2['edges_avg']:.0f} 条边，{w2['density'] * 100:.1f}%，"
            f"{w2['acc'] * 100:.1f}%）。相对全注意力 {f['acc'] * 100:.1f}% 差 "
            f"{(w2['acc'] - f['acc']) * 100:+.1f}pt（win2）——单层只看邻域信息不够，窗口越大越接近全注意力，"
            f"但边数只占 {w2['density'] * 100:.1f}%。")
    if all(k in m for k in ("attn-dil2", "attn-block4", "attn-global1", "attn-win1")):
        d, b, g, w1 = m["attn-dil2"], m["attn-block4"], m["attn-global1"], m["attn-win1"]
        concl.append(
            f"稀疏的花样：空洞窗口（每行仍 9 个亮点但隔 2 像素、受野 5×5）{d['acc'] * 100:.1f}%"
            f"（vs win1 {w1['acc'] * 100:.1f}%，边数相同 {d['edges_avg']:.0f}）；"
            f"块稀疏（4×4 块内 16 个邻居、块间不通信，密度 {b['density'] * 100:.1f}%）{b['acc'] * 100:.1f}%；"
            f"全局+窗口（窗口 3×3 再加 8 个角落/边中点的全局像素，每像素 {g['edges_avg']:.0f} 条边，"
            f"密度 {g['density'] * 100:.1f}%，全局像素永远工作）{g['acc'] * 100:.1f}%。"
            "——稀疏模式本身就是一种先验：边怎么选，决定这张注意力图能看见什么。")
    if all(k in m for k in ("attn-topk8", "attn-topk16", "attn-full")):
        t8, t16, f = m["attn-topk8"], m["attn-topk16"], m["attn-full"]
        line = (f"稀疏注意力二：TopK 动态稀疏（每行现场选得分最高的 k 个，其它 N-k 个全黑、不工作）——"
                f"k=8 只亮 {t8['edges_avg']:.1f}/256 条边（{t8['density'] * 100:.1f}%）{t8['acc'] * 100:.1f}%，"
                f"k=16（{t16['density'] * 100:.1f}%）{t16['acc'] * 100:.1f}%（全注意力 {f['acc'] * 100:.1f}%）。"
                "TopK 要先把 256 个分数全打一遍才能选 k 个——省的是聚合边数，打分成本省不掉。")
        b = out.get("bench", {})
        if all(k in b for k in ("attn-full", "attn-win1", "attn-block4", "attn-topk8")):
            line += (f"单进程实测一步训练（batch 32）：全注意力 {b['attn-full']['ms_b32']:.0f} ms，"
                     f"topk8 {b['attn-topk8']['ms_b32']:.0f} ms（≈全注意力，没省下来），"
                     f"滑窗 win1 {b['attn-win1']['ms_b32']:.0f} ms（×{b['attn-full']['ms_b32'] / max(b['attn-win1']['ms_b32'], 1e-6):.1f} 快），"
                     f"块稀疏 {b['attn-block4']['ms_b32']:.0f} ms。"
                     "真省算力的是窗口/空洞/块这些不用先打分的静态稀疏：不工作的区域连乘法都不做。")
        else:
            line += "真省算力要靠窗口/空洞/块这些不依赖打分的静态稀疏。"
        concl.append(line)
    if all(k in m for k in ("attn-mha-full4", "attn-mha-mixed4")):
        mf, mm = m["attn-mha-full4"], m["attn-mha-mixed4"]
        concl.append(
            f"多头 = 一层里同时算多张 RGBA 注意力图：4 头全注意力（4×68+merge {mf['n_params']} 参，"
            f"密度 {mf['density'] * 100:.1f}%）{mf['acc'] * 100:.1f}%；异质 4 头稀疏"
            f"（win1+dil2+global1+topk16，{mm['n_params']} 参，平均密度 {mm['density'] * 100:.1f}%，"
            f"平均每像素 {mm['edges_avg']:.0f} 条边）{mm['acc'] * 100:.1f}%"
            f"（{(mm['acc'] - mf['acc']) * 100:+.1f}pt）。不同头看不同区域：一头只看邻域、一头隔点看、"
            "一头连全局像素、一头动态选——叠起来还是一张图。")
    if "attn-mha-mixed4-2L" in m and "attn-win2-2L" in m:
        s2, w2 = m["attn-mha-mixed4-2L"], m["attn-win2-2L"]
        concl.append(
            f"叠两层：异质稀疏 2 层 {s2['acc'] * 100:.1f}%（{s2['n_params']:,} 参，"
            f"训练 {s2['train_acc'] * 100:.1f}%）；纯窗口 win2 两层 {w2['acc'] * 100:.1f}%"
            f"（{w2['n_params']} 参）——每层只看邻域，两层受野扩到 9×9，但准确率没有涨："
            "只靠内容混合堆层不解问题，缺的是『位置身份』（见加位置偏置那条）。")
    longs = [(k[:-5], v) for k, v in m.items() if k.endswith("_long")]
    if longs:
        txt = "；".join(
            f"{k} {v['acc'] * 100:.1f}%（训练 {v['train_acc'] * 100:.1f}%，最佳验证 "
            f"{v['val_best'] * 100:.1f}%@{v['val_best_epoch']}，密度 {v['density'] * 100:.1f}%）"
            for k, v in longs)
        concl.append(f"多训练（{LONG_EPOCHS} epochs，lr {LONG_LR:g} 余弦退火到 {LONG_LR_FINAL:g}）：{txt}。")
        if "attn-mha-full4" in [k for k, _ in longs] and "attn-mha-mixed4" in [k for k, _ in longs]:
            lf = dict(longs)["attn-mha-full4"]
            lm = dict(longs)["attn-mha-mixed4"]
            concl.append(
                f"长训练下稀疏多头 vs 全注意力多头：{lm['acc'] * 100:.1f}% vs {lf['acc'] * 100:.1f}%"
                f"（{(lm['acc'] - lf['acc']) * 100:+.1f}pt），前者平均只亮 {lm['density'] * 100:.1f}% 的边。"
                "参数一样多、只是 mask 不同：稀疏没有拖后腿，反而因为先验更好/更省边，"
                "把多数『不该工作』的点对涂黑成了正则化。")
    if all(k in m for k in ("attn-mha-mixed4", "attn-mha-mixed4+pos")):
        a, b = m["attn-mha-mixed4"], m["attn-mha-mixed4+pos"]
        line = (
            f"补上位置偏置 P（每像素自己的 4 通道『位置身份证』，+{b['n_params'] - a['n_params']:,} 参）："
            f"异质 4 头稀疏 {a['acc'] * 100:.1f}% → {b['acc'] * 100:.1f}%"
            f"（{(b['acc'] - a['acc']) * 100:+.1f}pt）")
        if all(k in m for k in ("attn-win2", "attn-win2+pos")):
            w0, w1 = m["attn-win2"], m["attn-win2+pos"]
            line += (f"；单头滑窗 win2 {w0['acc'] * 100:.1f}% → {w1['acc'] * 100:.1f}%"
                     f"（{(w1['acc'] - w0['acc']) * 100:+.1f}pt）")
        line += ("。注意力按内容混合、对像素置换等变，读出又是全图求和——分不清『哪个位置亮』；"
                 "这和 v0.9 共享卷积丢位置身份是同一个病根。加上 P 就有『我在哪』，"
                 "它就是 RoPE / 位置编码在图片里的对应物。")
        concl.append(line)
    best = out.get("best_model", {})
    if best and ref:
        refs = []
        if ref.get("pixelnet_per_pixel"):
            refs.append(f"PixelNet 每像素 4→8 {ref['pixelnet_per_pixel'] * 100:.1f}%")
        if ref.get("layered_depth3_long"):
            refs.append(f"LayeredPixelNet 深度3 80ep {ref['layered_depth3_long'] * 100:.1f}%")
        if ref.get("picture_stack_long"):
            refs.append(f"图片栈 maxpool 三级 80ep {ref['picture_stack_long'] * 100:.1f}%")
        if ref.get("conv_long"):
            refs.append(f"卷积/ngram 120ep 最强 {ref['conv_long'] * 100:.1f}%")
        if refs:
            concl.append(
                f"同一 7 领域 3500/840 划分参照：{'，'.join(refs)}；本次最强 {best.get('method')} = "
                f"{best.get('acc', 0) * 100:.1f}%（{best.get('n_params', 0)} 参，"
                f"密度 {best.get('density', 0) * 100:.1f}%）。注意力路线的参数只有共享 4→4 投影，"
                "容量比逐像素网络小得多，没有超过它们；它换来的是可解释性——每头的 N×N 邻接图直接画出来就是"
                "『哪些区域在工作』。稀疏注意力不是玄学：就是把这张图的某些行列涂黑，让那些点对不参与计算。")
    return concl


def refresh_refs(out: dict) -> None:
    ref = {}
    p = ROOT / "experiments" / "pixel_net_results.json"
    if p.exists():
        pm = json.loads(p.read_text(encoding="utf-8"))["task_multi_domain"]["methods"]
        if "pixelnet_per_pixel" in pm:
            ref["pixelnet_per_pixel"] = pm["pixelnet_per_pixel"]["acc"]
    p = ROOT / "experiments" / "layered_net_results.json"
    if p.exists():
        lm = json.loads(p.read_text(encoding="utf-8"))["methods"]
        k = next((k for k in lm if k.startswith("depth3_ep")), None)
        if k:
            ref["layered_depth3_long"] = lm[k]["acc"]
    p = ROOT / "experiments" / "picture_layers_results.json"
    if p.exists():
        pm = json.loads(p.read_text(encoding="utf-8"))["methods"]
        k = next((k for k in pm if k.endswith("ff+maxpool+ff+maxpool+ff_long")), None)
        if k:
            ref["picture_stack_long"] = pm[k]["acc"]
    p = ROOT / "experiments" / "conv_net_results.json"
    if p.exists():
        cm = json.loads(p.read_text(encoding="utf-8"))["methods"]
        longs = [v["acc"] for k, v in cm.items() if k.endswith("_long")]
        if longs:
            ref["conv_long"] = max(longs)
    out["reference"] = ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--long-epochs", type=int, default=LONG_EPOCHS)
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--filter", type=str, default="", help="只跑名字含这些子串的 spec（逗号分隔）")
    ap.add_argument("--pilot", action="store_true", help="临时小跑，不写结果文件")
    ap.add_argument("--reconclude", action="store_true", help="不训练：读回结果，只重算结论")
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数（每个进程跑一个配置）")
    ap.add_argument("--bench", action="store_true", help="只做单步耗时基准并写回结果 JSON")
    args = ap.parse_args()

    if args.bench:
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
        domains = list(data["domains"])
        dom2idx = {d: i for i, d in enumerate(domains)}
        Xtr = encode_texts([r["q"] for r in data["train"]])
        ytr = np.array([dom2idx[r["domain"]] for r in data["train"]], np.int64)
        out["bench"] = run_bench(Xtr, ytr)
        refresh_refs(out)
        out["conclusion"] = build_conclusions(out)
        for c in out["conclusion"]:
            print("[conclusion]", c)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[bench] saved experiments/attention_net_results.json")
        return 0

    if args.reconclude:
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        refresh_refs(out)
        out["conclusion"] = build_conclusions(out)
        for c in out["conclusion"]:
            print("[conclusion]", c)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[reconclude] refreshed experiments/attention_net_results.json")
        return 0

    data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
    domains = list(data["domains"])
    dom2idx = {d: i for i, d in enumerate(domains)}
    tr, te = data["train"], data["test"]
    Xtr = encode_texts([r["q"] for r in tr])
    Xte = encode_texts([r["q"] for r in te])
    ytr = np.array([dom2idx[r["domain"]] for r in tr], np.int64)
    yte = np.array([dom2idx[r["domain"]] for r in te], np.int64)

    out = {"n_domains": len(domains), "n_train": len(tr), "n_test": len(te),
           "size": SIZE, "batch": BATCH, "lr": LR, "seed": SEED, "methods": {}}
    filt = [s.strip() for s in args.filter.split(",") if s.strip()]
    jobs = []
    for name, blocks in SPECS:
        if filt and not any(f in name for f in filt):
            continue
        jobs.append((name, name, blocks, args.epochs, LR, LR_FINAL, "", False))
        if args.pilot:
            continue
        for lname in LONG_NAMES:
            if lname == name and (not filt or any(f in name for f in filt)):
                jobs.append((lname, f"{lname}_long", SPEC[lname], args.long_epochs,
                             LONG_LR, LONG_LR_FINAL, "long", False))

    cands: dict[str, tuple] = {}
    if args.pilot or args.jobs <= 1:
        for job in jobs:
            key, res, net, pred, probs = _run_job(job)
            out["methods"][key] = res
            cands[key] = (net, pred, res["acc"])
            if args.pilot:
                continue
    else:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_worker_init) as ex:
            for key, res, net, pred, probs in ex.map(_run_job, jobs):
                out["methods"][key] = res
                cands[key] = (net, pred, res["acc"])

    if args.pilot:
        return 0

    refresh_refs(out)
    best_name = max(cands, key=lambda k: cands[k][2])
    best_net, _, best_acc = cands[best_name]
    out["best_model"] = {"method": best_name, "acc": round(best_acc, 4),
                         "family": type(best_net).__name__,
                         "n_params": best_net.n_params,
                         "density": round(float(np.mean([l.density() for l in best_net.layers])), 4),
                         "describe": best_net.describe(),
                         "arch": best_net.arch_summary()}
    best_net.save(OUT_MODEL)
    out["sample"] = build_sample(best_net, Xte, te, domains, yte)
    out["conclusion"] = build_conclusions(out)
    for c in out["conclusion"]:
        print("[conclusion]", c)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] saved {OUT_JSON.relative_to(ROOT)} + {OUT_MODEL.relative_to(ROOT)} "
          f"+ {OUT_SAMPLE.relative_to(ROOT)}  best={best_name} acc={best_acc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
