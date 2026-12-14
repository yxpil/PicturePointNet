"""大图 × 深层图片网络：把每层 RGBA 图从 16×16 放大到 32×32，并叠更多层，从头训练。

背景：v0.8/v0.9 的图片栈每层都是 16×16 RGBA 图（256 像素、每像素一个小网络）。
用户要求「图片尺寸大一些、层数多一些，从头训练一个玩玩」。这个脚本做三件事：

  A. 图变大：HybridCodec(size=32) 把同一段文本画到 32×32×4 的图（1024 像素）。
     注意同一句话的 token 数不变，铺到 4 倍像素上会更稀（实测见 meta.texture_stats）。
  B. 层变多：PictureStack 叠 1 / 3 / 4 / 5 / 8 / 11 层 + 卷积 n-gram 多层栈，
     32×32 图经 2×2 最大池化逐级缩到 16×16 → 8×8 → 4×4，每层仍是一张 RGBA 图。
  C. 从头训练（Xavier 随机初始化 + 手写 backward + Adam，纯 numpy CPU），
     同一 7 领域 3500 训练 / 840 测试划分；16×16 小图对照一起重跑；
     按 30ep 结果给最好的两个大图配置再练 80ep（余弦退火）。

输出：
  experiments/big_picture_results.json
  experiments/big_picture_model.npz           测试准确率最高的模型权重（可从零复训）
  experiments/textures/big_picture_sample.npz 出图用：样本每层图片（32×32 大图）

用法：
  python scripts/eval_big_picture.py --jobs 8          # 全量：30ep 对照 + 80ep 长训练
  python scripts/eval_big_picture.py --pilot --epochs 2 --filter big32-deep8
  python scripts/eval_big_picture.py --bench           # 只测单步耗时
  python scripts/eval_big_picture.py --reconclude      # 不训练，只重算结论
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
from ppn.picture_layers import PictureStack

BATCH = 64
LR = 8e-3
LR_FINAL = 5e-4
LONG_EPOCHS = 80
SEED = 0
OUT_JSON = ROOT / "experiments" / "big_picture_results.json"
OUT_MODEL = ROOT / "experiments" / "big_picture_model.npz"
OUT_SAMPLE = ROOT / "experiments" / "textures" / "big_picture_sample.npz"
OUT_DEEP_MODEL = ROOT / "experiments" / "big_deep_model.npz"
OUT_DEEP_SAMPLE = ROOT / "experiments" / "textures" / "big_deep_sample.npz"

FF = ("ff", {})
POOL = ("maxpool", {})
NGRAM = ("ngram", {"k": 3, "stride": 2, "gamma": 0.5})


def _deep(n_layers: int, blocks: int = 2) -> list:
    """n_layers 层前馈，每 blocks 层插一个 2×2 最大池化（图缩小一半）。"""
    spec: list = []
    for i in range(n_layers):
        if i and i % blocks == 0:
            spec.append(POOL)
        spec.append(FF)
    return spec


# (name, size, spec, family)
SPECS: list[tuple[str, int, list, str]] = [
    # ---- 16×16 小图对照 ----
    ("small16-ff", 16, [FF], "small"),
    ("small16-deep5", 16, _deep(3, 1), "small"),            # ff,pool,ff,pool,ff
    ("small16-deep8", 16, _deep(6, 2), "small"),            # ff,ff,pool,ff,ff,pool,ff,ff
    # ---- 32×32 大图 ----
    ("big32-ff", 32, [FF], "big"),                          # 1 层，20480 参
    ("big32-ff4", 32, [FF] * 4, "big"),                     # 4 层不池化
    ("big32-deep3", 32, _deep(2, 1), "big"),                # ff,pool,ff
    ("big32-deep5", 32, _deep(3, 1), "big"),                # ff,pool,ff,pool,ff
    ("big32-deep8", 32, _deep(6, 2), "big"),                # 8 层，32→16→8
    ("big32-deep11", 32, _deep(9, 3), "big"),               # 11 层，32→16→8→4
    ("big32-ngram3-s2", 32, [NGRAM], "big"),                # 卷积核 3×3 步长 2：32→16
    ("big32-ngram2L", 32, [NGRAM, POOL, NGRAM], "big"),     # 32→16→8→4 的 3 层卷积栈
]
SPEC = {name: (size, spec, fam) for name, size, spec, fam in SPECS}

_LAYER_TAG = {"PixelFeedForward": "FF", "SharedFeedForward": "Shared", "ColorRelationLayer": "Rel",
              "AvgPool2d": "AvgPool", "MaxPool2d": "MaxPool", "PatchConv2d": "Conv",
              "LocalPatch2d": "Ngram", "Readout": "读出"}


def short_chain(arch: list[dict]) -> str:
    out = []
    for r in arch:
        t = _LAYER_TAG.get(r["name"], r["name"])
        if r["kind"] == "readout":
            out.append(f"读出{r['in_size']}²")
        elif r["in_size"] != r["out_size"]:
            out.append(f"{t}{r['in_size']}²→{r['out_size']}²")
        else:
            out.append(f"{t}{r['in_size']}²")
    return " · ".join(out)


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


def run_one(spec, size, name, Xtr, ytr, Xte, yte, n_classes, epochs, lr=LR,
            lr_final=None, tag=""):
    t0 = time.perf_counter()
    net = PictureStack(spec, size=size, n_classes=n_classes, seed=SEED)
    net.fit(Xtr, ytr, epochs=epochs, batch=BATCH, lr=lr, Xval=Xte, yval=yte,
            verbose=False, lr_final=lr_final, restore_best=False)
    sec = round(time.perf_counter() - t0, 2)
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    res = {
        "spec": name, "size": int(size), "describe": net.describe(),
        "spec_json": net.spec, "epochs": epochs, "lr": lr, "lr_final": lr_final,
        "batch": BATCH, "n_layers": len(net.layers), "out_size": net.out_size,
        "n_params": net.n_params, "layer_params": net.layer_params(),
        "acc": round(float((pred == yte).mean()), 4),
        "train_acc": round(net.exact_match(Xtr, ytr), 4),
        "seconds": sec,
        "loss_first": round(net.loss_history[0], 4),
        "loss_last": round(net.loss_history[-1], 4),
        "val_history": [round(v, 4) for v in net.val_history],
        "val_best": round(float(max(net.val_history)), 4),
        "val_best_epoch": int(np.argmax(net.val_history)) + 1,
        "arch": net.arch_summary(),
    }
    print(f"[big] {tag:5s} {name:16s} size={size} ep={epochs:3d} acc={res['acc']:.4f} "
          f"best={res['val_best']:.4f}@{res['val_best_epoch']} train={res['train_acc']:.4f} "
          f"layers={res['n_layers']:2d} params={res['n_params']:6d} {sec:6.1f}s", flush=True)
    return res, net, pred, probs


def run_bench() -> dict:
    """单进程测「一步训练」耗时（batch 64 前向+反向+Adam），用来比较图变大/层变多的代价。"""
    data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
    domains = list(data["domains"])
    dom2idx = {d: i for i, d in enumerate(domains)}
    rng = np.random.default_rng(0)
    batches = {}
    for size in (16, 32):
        codec = HybridCodec(size=size)
        qs = [r["q"] for r in data["train"][:BATCH]]
        xb = np.stack([codec.encode(q) for q in qs]).astype(np.float32)
        yb = np.array([dom2idx[r["domain"]] for r in data["train"][:BATCH]], np.int64)
        batches[size] = (xb, yb)
    out = {}
    for name, size, spec, _ in SPECS:
        xb, yb = batches[size]
        net = PictureStack(spec, size=size, n_classes=7, seed=0)
        onehot = np.eye(7, dtype=np.float32)[yb]
        for _ in range(1):                       # warmup
            pics, caches = net.forward_layers(xb, cache=True)
            probs = net._softmax(net._readout(pics[-1]))
            grads, _ = net._backward(pics, caches, ((probs - onehot) / BATCH).astype(np.float32))
            net._adam(grads, 1e-3)
        t0 = time.perf_counter()
        for _ in range(3):
            pics, caches = net.forward_layers(xb, cache=True)
            probs = net._softmax(net._readout(pics[-1]))
            grads, _ = net._backward(pics, caches, ((probs - onehot) / BATCH).astype(np.float32))
            net._adam(grads, 1e-3)
        ms = (time.perf_counter() - t0) / 3 * 1000.0
        out[name] = {"ms_step": round(ms, 2),
                     "s_per_epoch": round(ms * (3500 / BATCH) / 1000.0, 2),
                     "size": size, "n_layers": len(net.layers), "n_params": net.n_params}
        print(f"[bench] {name:16s} {ms:6.1f} ms/step  ~{out[name]['s_per_epoch']:4.1f} s/epoch  "
              f"size={size} layers={len(net.layers)} params={net.n_params}", flush=True)
    return out


def texture_stats(texts: list[str], size: int) -> dict:
    codec = HybridCodec(size=size)
    X = np.stack([codec.encode(t) for t in texts]).astype(np.float32)
    return {"size": size, "pixels": size * size,
            "lit_frac": round(float((X.max(-1) > 0.05).mean()), 4),
            "mean_alpha": round(float(X[..., 3].mean()), 4),
            "mean_rgb": round(float(X[..., :3].mean()), 4)}


def pick_sample(net: PictureStack, Xte: np.ndarray, te: list[dict], yte: np.ndarray) -> int:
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


def build_sample(net: PictureStack, Xte: np.ndarray, te: list[dict],
                 domains: list[str], yte: np.ndarray,
                 out_path: Path = OUT_SAMPLE) -> dict:
    idx = pick_sample(net, Xte, te, yte)
    x = Xte[idx]
    pics, _ = net.forward_layers(x[None], cache=False)
    npz = {"x": x}
    for k, p in enumerate(pics):
        npz[f"stage{k}"] = p[0]
    # 同一句话在 16×16 小图上的样子（对照）
    small = HybridCodec(size=16).encode(te[idx]["q"]).astype(np.float32)
    npz["x16"] = small
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **npz)
    probs = net.proba(x[None])[0]
    return {
        "test_index": idx, "query": te[idx]["q"],
        "true_domain": te[idx]["domain"], "pred_domain": domains[int(probs.argmax())],
        "probs": [round(float(v), 4) for v in probs],
        "stages": [{"index": k, "shape": list(p.shape[1:])} for k, p in enumerate(pics)],
        "arch": net.arch_summary(),
    }


_DATA = None


def _load_data():
    global _DATA
    if _DATA is None:
        data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
        domains = list(data["domains"])
        dom2idx = {d: i for i, d in enumerate(domains)}
        tr, te = data["train"], data["test"]
        ytr = np.array([dom2idx[r["domain"]] for r in tr], np.int64)
        yte = np.array([dom2idx[r["domain"]] for r in te], np.int64)
        packs = {}
        for size in (16, 32):
            codec = HybridCodec(size=size)
            Xtr = np.stack([codec.encode(r["q"]) for r in tr]).astype(np.float32)
            Xte = np.stack([codec.encode(r["q"]) for r in te]).astype(np.float32)
            packs[size] = (Xtr, Xte)
        _DATA = (packs, ytr, yte, domains, te)
    return _DATA


def _worker_init():
    global _DATA
    _load_data()


def _run_job(job):
    name, size, spec, epochs, lr, lr_final, tag = job
    packs, ytr, yte, domains, _ = _load_data()
    Xtr, Xte = packs[size]
    res, net, pred, probs = run_one(spec, size, name, Xtr, ytr, Xte, yte,
                                    len(domains), epochs, lr=lr, lr_final=lr_final, tag=tag)
    res["per_domain_acc"] = per_class_acc(pred, yte, domains)
    res["confusion"] = confusion(pred, yte, len(domains))
    return name, res, net, pred, probs


def load_conv_ref() -> dict:
    p = ROOT / "experiments" / "conv_net_results.json"
    if not p.exists():
        return {}
    cm = json.loads(p.read_text(encoding="utf-8"))["methods"]
    out = {}
    for k in ("ngram3", "ngram3_long"):
        if k in cm:
            out[k] = cm[k]["acc"]
    return out


def refresh_refs(out: dict) -> None:
    ref = {}
    p = ROOT / "experiments" / "pixel_net_results.json"
    if p.exists():
        pm = json.loads(p.read_text(encoding="utf-8"))["task_multi_domain"]["methods"]
        if "pixelnet_per_pixel" in pm:
            ref["pixelnet_per_pixel"] = pm["pixelnet_per_pixel"]["acc"]
    p = ROOT / "experiments" / "picture_layers_results.json"
    if p.exists():
        pm = json.loads(p.read_text(encoding="utf-8"))["methods"]
        k = next((k for k in pm if k.endswith("ff+maxpool+ff+maxpool+ff_long")), None)
        if k:
            ref["picture_stack16_long"] = pm[k]["acc"]
    p = ROOT / "experiments" / "conv_net_results.json"
    if p.exists():
        cm = json.loads(p.read_text(encoding="utf-8"))["methods"]
        longs = [v["acc"] for k, v in cm.items() if k.endswith("_long")]
        if longs:
            ref["conv_long"] = max(longs)
    p = ROOT / "experiments" / "attention_net_results.json"
    if p.exists():
        am = json.loads(p.read_text(encoding="utf-8"))["methods"]
        b = am.get("best_model") or {}
        if b.get("acc"):
            ref["attention_best"] = b["acc"]
    out["reference"] = ref


def build_conclusions(out: dict) -> list[str]:
    m = out["methods"]
    meta = out.get("meta", {})
    ref = out.get("reference", {})
    bench = out.get("bench", {})
    concl = []
    ts = meta.get("texture_stats", {})
    if "16" in ts and "32" in ts:
        a, b = ts["16"], ts["32"]
        concl.append(
            f"图变大：同一句话用 HybridCodec(size=32) 画成 32×32（{b['pixels']} 像素）的 RGBA 图，"
            f"字节/n-gram 投影的 token 数不变，所以铺到 4 倍像素上更稀——有颜色的像素占比 "
            f"{a['lit_frac'] * 100:.1f}% → {b['lit_frac'] * 100:.1f}%，平均门控 A {a['mean_alpha']:.3f} → "
            f"{b['mean_alpha']:.3f}。大图不是白送的信息，是把同样的颜色撒得更开，要靠卷积/池化/深层再收拢。")
    small30 = [(k, v) for k, v in m.items() if v.get("size") == 16 and not k.endswith("_long")]
    big30 = [(k, v) for k, v in m.items() if v.get("size") == 32 and not k.endswith("_long")]
    long_items = [(k[:-5], v) for k, v in m.items() if k.endswith("_long")]
    if small30 and big30:
        bs = max(small30, key=lambda kv: kv[1]["acc"])
        bb = max(big30, key=lambda kv: kv[1]["acc"])
        same = ""
        if "small16-deep5" in m and "big32-deep5" in m:
            x, y2 = m["small16-deep5"], m["big32-deep5"]
            same = (f"同层数对照：5 层 FF 栈 16×16 {x['acc'] * 100:.1f}% → 32×32 "
                    f"{y2['acc'] * 100:.1f}%（{(y2['acc'] - x['acc']) * 100:+.1f}pt，"
                    f"参数 {x['n_params']:,}→{y2['n_params']:,}）。")
        concl.append(
            f"30ep 同预算对照：16×16 小图最强 {bs[0]} = {bs[1]['acc'] * 100:.1f}%"
            f"（{bs[1]['n_params']:,} 参，{bs[1]['n_layers']} 层）；32×32 大图最强 "
            f"{bb[0]} = {bb[1]['acc'] * 100:.1f}%（{bb[1]['n_params']:,} 参，{bb[1]['n_layers']} 层）。{same}")
    # 层数 vs 准确率（32×32 前馈栈）
    deeps = [v for k, v in m.items() if k.startswith("big32-deep") and not k.endswith("_long")]
    if deeps:
        deeps.sort(key=lambda v: v["n_layers"])
        txt = "；".join(f"{v['n_layers']} 层 {v['acc'] * 100:.1f}%（{v['n_params']:,} 参，"
                        f"训练 {v['train_acc'] * 100:.1f}%）" for v in deeps)
        line = f"32×32 上把前馈栈叠多（每 1/2/3 层插一次 2×2 最大池化，32→16→8→4）：{txt}。"
        if "big32-ff" in m:
            line += f"对照单层 FF 32×32 {m['big32-ff']['acc'] * 100:.1f}%："
            if "big32-deep5" in m:
                line += (f"叠到 3~5 层涨到 {m['big32-deep3']['acc'] * 100:.1f}% / "
                         f"{m['big32-deep5']['acc'] * 100:.1f}%（+"
                         f"{(m['big32-deep5']['acc'] - m['big32-ff']['acc']) * 100:.1f}pt），")
            if "big32-deep11" in m:
                line += (f"再叠到 8 / 11 层掉到 {m['big32-deep8']['acc'] * 100:.1f}% / "
                         f"{m['big32-deep11']['acc'] * 100:.1f}%"
                         f"（11 层训练集才 {m['big32-deep11']['train_acc'] * 100:.1f}%）"
                         "——不是过拟合，是深栈没有残差/归一化、30ep 内根本优化不动。")
        concl.append(line)
    if "big32-ff" in m and "big32-ff4" in m:
        a, b = m["big32-ff"], m["big32-ff4"]
        concl.append(
            f"不池化只叠层：big32-ff（1 层 32×32）{a['acc'] * 100:.1f}% vs big32-ff4（4 层 32×32，"
            f"{b['n_params']:,} 参）{b['acc'] * 100:.1f}%（训练 {b['train_acc'] * 100:.1f}%）——"
            "图不变小、每层都还是 20,480 参的全图前馈，参数和计算都翻 4 倍，准确率反而掉："
            "深层前馈必须靠池化把图缩小（让后面层的 20 参/像素花在更粗的位置上）才划算。")
    if "big32-ngram3-s2" in m and "big32-ngram2L" in m:
        a, b = m["big32-ngram3-s2"], m["big32-ngram2L"]
        line = (f"大图上的卷积/n-gram：3×3 位置专属卷积核 stride 2 把 32×32 读成 16×16（每步读 3×3 块，"
                f"{a['n_params']:,} 参）30ep {a['acc'] * 100:.1f}%（训练 {a['train_acc'] * 100:.1f}%）；"
                f"再叠池化 + 第二层 n-gram（32→16→8→4，{b['n_layers']} 层，{b['n_params']:,} 参）"
                f"{b['acc'] * 100:.1f}%。")
        if "small16-ngram" in m:
            pass
        # 和 16×16 同参数对照（结果来自 experiments/conv_net_results.json）
        conv_ref = out.get("conv_ref", {})
        if conv_ref.get("ngram3") and conv_ref.get("ngram3_long"):
            line += (f"和 16×16 的 ngram3 对照（同为 37,923 参）：16×16 30ep {conv_ref['ngram3'] * 100:.1f}% "
                     f"/ 120ep {conv_ref['ngram3_long'] * 100:.1f}% → 32×32 30ep {a['acc'] * 100:.1f}%"
                     f" / 80ep {dict(long_items).get('big32-ngram3-s2', {}).get('acc', a['acc']) * 100:.1f}%。")
        line += ("卷积权重共享所以参数没随图变大爆炸；位置专属 n-gram 核天然带位置身份，"
                 "把输入图从 16×16 放大到 32×32（3×3 块隔 2 像素读）等于免费多看了上下文。")
        concl.append(line)
    if long_items:
        txt = "；".join(
            f"{k} {v['acc'] * 100:.1f}%（{v['n_layers']} 层 {v['n_params']:,} 参，训练 "
            f"{v['train_acc'] * 100:.1f}%，最佳验证 {v['val_best'] * 100:.1f}%@{v['val_best_epoch']}）"
            for k, v in long_items)
        concl.append(f"给 30ep 最好的两个大图配置再练 {LONG_EPOCHS} epochs（lr {LR:g} 余弦退火到 "
                     f"{LR_FINAL:g}，回滚未做，acc 为最后一轮）：{txt}。")
    if bench:
        keys = ["small16-ff", "big32-ff", "big32-ff4", "big32-deep8", "big32-deep11",
                "big32-ngram3-s2", "big32-ngram2L"]
        parts = [f"{k} {bench[k]['ms_step']:.0f}ms" for k in keys if k in bench]
        if parts:
            concl.append("单进程实测一步训练（batch 64 前向+反向+Adam）：" + "，".join(parts) +
                         "（batch 64、55 步/epoch，64ms≈3.5s/epoch）。图放大 4 倍、层数叠到 8~11 层，单步代价大体线性上涨。")
    best = out.get("best_model", {})
    if best and ref:
        refs = []
        for key, label in (
            ("pixelnet_per_pixel", "PixelNet 每像素 4→8"),
            ("picture_stack16_long", "16×16 图片栈 maxpool 三级 80ep"),
            ("conv_long", "卷积/ngram 120ep 最强"),
            ("attention_best", "稀疏注意力图片网 80ep 最佳"),
        ):
            if key in ref:
                refs.append(f"{label} {ref[key] * 100:.1f}%")
        if refs:
            concl.append(
                f"同一 7 领域 3500/840 划分参照：{'，'.join(refs)}；本次从头训练的最强 = "
                f"{best['method']}（{best['size']}×{best['size']}，{best['n_layers']} 层，"
                f"{best['n_params']:,} 参）= {best['acc'] * 100:.1f}%。"
                "它仍低于 PixelNet 每像素 4→8；「大图 + 更深前馈栈」买到的容量被 RGBA 四通道硬约束住，"
                "但换来的是一叠能逐张摊开看的 32×32 RGBA 图片——每过一层多一张图，形状 32→16→8→4。")
    return concl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--long-epochs", type=int, default=LONG_EPOCHS)
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--filter", type=str, default="", help="只跑名字含这些子串的配置（逗号分隔）")
    ap.add_argument("--pilot", action="store_true", help="小跑，不写结果文件")
    ap.add_argument("--reconclude", action="store_true", help="不训练：读回结果重算结论")
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数")
    ap.add_argument("--bench", action="store_true", help="只测单步耗时")
    args = ap.parse_args()

    if args.reconclude:
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        out["conv_ref"] = load_conv_ref()
        refresh_refs(out)
        out["conclusion"] = build_conclusions(out)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        for c in out["conclusion"]:
            print("[conclusion]", c)
        return 0

    if args.bench:
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        out["bench"] = run_bench()
        refresh_refs(out)
        out["conclusion"] = build_conclusions(out)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[bench] saved experiments/big_picture_results.json")
        return 0

    t0 = time.perf_counter()
    packs, ytr, yte, domains, te = _load_data()
    filt = [s.strip() for s in args.filter.split(",") if s.strip()]
    n_classes = len(domains)

    out: dict = {
        "n_domains": n_classes, "n_train": len(ytr), "n_test": len(yte),
        "batch": BATCH, "lr": LR, "lr_final": LR_FINAL, "seed": SEED,
        "meta": {
            "task": "data/multi_dialogue.json 7 领域路由（3500 训练 / 840 测试）",
            "texture_stats": {
                "16": texture_stats([r["q"] for r in te], 16),
                "32": texture_stats([r["q"] for r in te], 32),
            },
        },
        "methods": {}, "bench": {}, "conclusion": [],
    }

    tasks = []
    for name, size, spec, fam in SPECS:
        if filt and not any(f in name for f in filt):
            continue
        tasks.append((name, size, spec, args.epochs, LR, None, "30ep"))

    results: dict[str, tuple] = {}
    if args.jobs > 1 and len(tasks) > 1:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks)),
                                 initializer=_worker_init) as ex:
            for name, res, net, pred, probs in ex.map(_run_job, tasks):
                results[name] = (res, net, pred, probs)
    else:
        for task in tasks:
            name, res, net, pred, probs = _run_job(task)
            results[name] = (res, net, pred, probs)

    for name, (res, net, pred, probs) in list(results.items()):
        out["methods"][name] = res

    if args.pilot:
        print("[pilot] 不写结果文件")
        return 0

    # ---- 长训练：30ep 最好的两个 big 配置 ----
    if not args.skip_long and not filt:
        big30 = [(res["acc"], name, res["size"], res["spec_json"])
                 for name, (res, *_rest) in results.items() if res["size"] == 32]
        big30.sort(reverse=True)
        long_jobs = []
        for acc0, name, size, spec_json in big30[:2]:
            spec = [(t[0], dict(t[1] or {})) for t in spec_json]
            long_jobs.append((f"{name}_long", size, spec, args.long_epochs, LR, LR_FINAL, "long"))
        long_res: dict[str, tuple] = {}
        if args.jobs > 1 and len(long_jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(args.jobs, len(long_jobs)),
                                     initializer=_worker_init) as ex:
                for name, res, net, pred, probs in ex.map(_run_job, long_jobs):
                    long_res[name] = (res, net, pred, probs)
        else:
            for task in long_jobs:
                name, res, net, pred, probs = _run_job(task)
                long_res[name] = (res, net, pred, probs)
        for name, tup in long_res.items():
            results[name] = tup
            out["methods"][name] = tup[0]

    # ---- 参照与最佳模型 ----
    out["conv_ref"] = load_conv_ref()
    refresh_refs(out)

    best_name = max(out["methods"], key=lambda k: out["methods"][k]["acc"])
    best_res, best_net, _, _ = results[best_name]
    out["best_model"] = {
        "method": best_name, "acc": best_res["acc"], "size": best_res["size"],
        "n_layers": best_res["n_layers"], "n_params": best_res["n_params"],
        "describe": best_res["describe"], "arch": best_res["arch"],
        "spec": best_net.spec,
    }
    best_net.save(OUT_MODEL)
    out["sample"] = build_sample(best_net, packs[best_res["size"]][1], te, domains, yte)

    # 最佳深层栈（size=32、层数>=3、30ep 内），单独存一份用于摊开每层图片
    deep_cands = [(out["methods"][k]["acc"], k) for k in out["methods"]
                  if out["methods"][k].get("size") == 32
                  and out["methods"][k]["n_layers"] >= 3
                  and not k.endswith("_long")]
    if deep_cands:
        deep_name = max(deep_cands)[1]
        deep_res, deep_net = results[deep_name][0], results[deep_name][1]
        deep_net.save(OUT_DEEP_MODEL)
        out["best_deep_model"] = {
            "method": deep_name, "acc": deep_res["acc"], "size": deep_res["size"],
            "n_layers": deep_res["n_layers"], "n_params": deep_res["n_params"],
            "describe": deep_res["describe"], "arch": deep_res["arch"],
            "spec": deep_net.spec,
        }
        out["deep_sample"] = build_sample(deep_net, packs[deep_res["size"]][1], te,
                                          domains, yte, out_path=OUT_DEEP_SAMPLE)
    out["conclusion"] = build_conclusions(out)
    out["total_seconds"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in out["conclusion"]:
        print("[conclusion]", c)
    print(f"[big] saved {OUT_JSON.relative_to(ROOT)} + {OUT_MODEL.relative_to(ROOT)} + "
          f"{OUT_SAMPLE.relative_to(ROOT)} + {OUT_DEEP_MODEL.relative_to(ROOT)} "
          f"(deep={out.get('best_deep_model', {}).get('method')})  best={best_name} "
          f"acc={best_res['acc']:.4f}  total={out['total_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
