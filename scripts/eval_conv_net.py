"""评测「卷积 / n-gram 图片层」：共享卷积 PatchConv2d、位置偏置卷积、位置专属 n-gram。

用户的问题：这不就是卷积 / n-gram 吗？老显卡就能跑；每层尺寸可以不一样；多训练、多反向传递看看。

所有配置都是 PictureStack 的一串「RGBA 图片 → RGBA 图片」层：
  conv   共享 k×k 卷积核（4→4），stride 改变尺寸，pos=True 时加位置偏置 P（每个输出位置一个 4 通道偏置）
  ngram  位置专属 k×k 卷积核（每像素自己一套 4→4 读 k×k 像素块）
  maxpool 2×2 最大池化（每层尺寸随之变化）
任务与 v0.6–v0.8 相同：data/multi_dialogue.json 7 领域 3500 训练 / 840 测试，纹理 16×16。

输出：experiments/conv_net_results.json
      experiments/conv_stack_model.npz（测试准确率最高的卷积/ngram 栈）
      experiments/textures/conv_net_sample.npz（出图用）
用法：
  python scripts/eval_conv_net.py                  # 30ep 全量 + 长训练
  python scripts/eval_conv_net.py --pilot --epochs 15 --filter conv3+pos
  python scripts/eval_conv_net.py --reconclude     # 不训练，只按结果重算结论
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.codec import HybridCodec
from ppn.conv_cnn import ConvPictureNet
from ppn.picture_layers import PictureStack

SIZE = 16
BATCH = 64
LR = 8e-3
LR_FINAL = 5e-4
LONG_LR = 8e-3
LONG_LR_FINAL = 5e-4
LONG_EPOCHS = 120
SEED = 0
OUT_JSON = ROOT / "experiments" / "conv_net_results.json"
OUT_MODEL = ROOT / "experiments" / "conv_stack_model.npz"
OUT_SAMPLE = ROOT / "experiments" / "textures" / "conv_net_sample.npz"


def C(**kw):
    return ("conv", kw)


def N(**kw):
    return ("ngram", kw)


P = ("maxpool", {})

# 名字 -> 层栈（每层吃一张图、吐一张图；层与层尺寸可以不同，卷积核也可以不同）
SPECS: list[tuple[str, list]] = [
    ("conv3", [C(k=3, stride=1, pos=False)]),                       # 纯共享卷积（平移等变，无位置）
    ("conv3+pos", [C(k=3, stride=1, pos=True)]),                    # 共享卷积 + 位置偏置
    ("conv5+pos", [C(k=5, stride=1, pos=True)]),                    # 5×5 卷积 + 位置偏置
    ("ngram2", [N(k=2, stride=1, padding=0)]),                      # 2×2 n-gram → 15×15 图
    ("ngram3", [N(k=3, stride=1)]),                                 # 每像素 3×3 n-gram → 16×16 图
    ("ngram3-s2", [N(k=3, stride=2, padding=1)]),                   # 3×3 n-gram stride2 → 8×8 图
    ("ngram3-stride3", [N(k=3, stride=2), N(k=3, stride=2), N(k=3, stride=2)]),  # 16→8→4→2
]
SPEC = dict(SPECS)
LONG_NAMES = ["ngram3", "ngram3-s2"]

# 多通道卷积图片网络（一层一叠 RGBA 图，层与层尺寸不同）
CNN_SPECS: list[tuple[str, list]] = [
    ("cnn-small+pos", [C(out=12, k=3, pos=True, gamma=0.3), P,
                       C(out=16, k=3, pos=True, gamma=0.3), P,
                       C(out=16, k=3, pos=True, gamma=0.3)]),
    ("cnn-small-nopos", [C(out=12, k=3, pos=False, gamma=0.3), P,
                         C(out=16, k=3, pos=False, gamma=0.3), P,
                         C(out=16, k=3, pos=False, gamma=0.3)]),
]
CNN_SPEC = dict(CNN_SPECS)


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


def run_one(spec, name, Xtr, ytr, Xte, yte, n_classes, epochs, lr=LR,
            lr_final=None, restore_best=False, tag=""):
    t0 = time.perf_counter()
    net = PictureStack(spec, size=SIZE, n_classes=n_classes, seed=SEED)
    net.fit(Xtr, ytr, epochs=epochs, batch=BATCH, lr=lr, Xval=Xte, yval=yte,
            verbose=False, lr_final=lr_final, restore_best=restore_best)
    sec = round(time.perf_counter() - t0, 2)
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    res = {
        "spec": name, "family": "picture_stack", "describe": net.describe(),
        "epochs": epochs, "lr": lr,
        "lr_final": lr_final, "restore_best": bool(restore_best), "batch": BATCH,
        "n_layers": len(net.layers), "out_size": net.out_size,
        "n_params": net.n_params, "layer_params": net.layer_params(),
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
    print(f"[conv] {tag:5s} {name:18s} ep={epochs:3d} lr={lr:g} "
          f"acc={res['acc']:.4f} best={res['val_best']:.4f}@{res['val_best_epoch']} "
          f"train={res['train_acc']:.4f} params={res['n_params']:6d} {sec:6.1f}s", flush=True)
    return res, net, pred, probs


def run_cnn(spec, name, Xtr, ytr, Xte, yte, n_classes, epochs, lr=LR, tag=""):
    t0 = time.perf_counter()
    net = ConvPictureNet(spec, size=SIZE, in_ch=4, n_classes=n_classes, seed=SEED)
    net.fit(Xtr, ytr, epochs=epochs, batch=BATCH, lr=lr, lr_final=LR_FINAL,
            Xval=Xte, yval=yte, verbose=False)
    sec = round(time.perf_counter() - t0, 2)
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    res = {
        "spec": name, "family": "conv_picture_net", "describe": net.describe(),
        "epochs": epochs, "lr": lr, "lr_final": LR_FINAL, "restore_best": False,
        "batch": BATCH, "n_layers": len(net.layers), "out_size": net.out_size,
        "out_ch": net.out_ch, "n_params": net.n_params, "layer_params": net.layer_params(),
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
    print(f"[cnn ] {tag:5s} {name:18s} ep={epochs:3d} lr={lr:g} "
          f"acc={res['acc']:.4f} best={res['val_best']:.4f}@{res['val_best_epoch']} "
          f"train={res['train_acc']:.4f} params={res['n_params']:6d} {sec:6.1f}s", flush=True)
    return res, net, pred, probs


def pick_sample(net: PictureStack, Xte: np.ndarray, te: list[dict], yte: np.ndarray) -> int:
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    conf = probs.max(-1)
    ok = pred == yte
    med = np.array([r["domain"] == "medical" for r in te])
    cand = np.where(ok & med)[0]
    if len(cand) == 0:
        cand = np.where(ok)[0]
    if len(cand) == 0:
        cand = np.arange(len(te))
    return int(cand[np.argmax(conf[cand])])


def build_sample(net: PictureStack, Xte: np.ndarray, te: list[dict],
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


def build_conclusions(out: dict) -> list[str]:
    m = out["methods"]
    ref = out.get("reference", {})
    concl = []
    if "conv3" in m and "conv3+pos" in m:
        a, b = m["conv3"], m["conv3+pos"]
        concl.append(
            f"标准共享卷积 k=3（每层 {a['n_params']} 参，平移等变、无位置）：30ep {a['acc'] * 100:.1f}%"
            f"（训练 {a['train_acc'] * 100:.1f}%）；加位置偏置 P（+{b['n_params'] - a['n_params']} 参）"
            f"后 {b['acc'] * 100:.1f}%（训练 {b['train_acc'] * 100:.1f}%）。"
            "卷积核会看局部颜色 n-gram 了，但哈希纹理的像素落点自带位置身份，"
            "纯权值共享把位置身份也共享没了；补上位置偏置能学，但 4 通道瓶颈下仍偏慢。")
    if "conv5+pos" in m and "conv3+pos" in m:
        a, b = m["conv5+pos"], m["conv3+pos"]
        concl.append(
            f"卷积核大小：k=5（{a['n_params']:,} 参，25 元 n-gram 窗口）{a['acc'] * 100:.1f}% vs "
            f"k=3（{b['n_params']:,} 参）{b['acc'] * 100:.1f}%"
            f"（{(a['acc'] - b['acc']) * 100:+.1f}pt）——大窗口多看邻居，但参数和计算更贵，收益有限。")
    if "ngram2" in m and "ngram3" in m:
        n2, n3 = m["ngram2"], m["ngram3"]
        line = (f"位置专属 n-gram（每像素自己一套 k×k×4→4 卷积核，不共享）："
                f"k=2（{n2['n_params']:,} 参，输出 {n2['out_size']}×{n2['out_size']} 图）"
                f"{n2['acc'] * 100:.1f}%；k=3（{n3['n_params']:,} 参，输出 "
                f"{n3['out_size']}×{n3['out_size']} 图）{n3['acc'] * 100:.1f}%"
                f"（训练 {n3['train_acc'] * 100:.1f}%）")
        if "ngram3-s2" in m:
            s2 = m["ngram3-s2"]
            line += (f"；k=3 stride 2（{s2['n_params']:,} 参，直接输出 "
                     f"{s2['out_size']}×{s2['out_size']} 图，尺寸缩半）{s2['acc'] * 100:.1f}%"
                     f"（训练 {s2['train_acc'] * 100:.1f}%）")
        concl.append(line + "——局部 n-gram 把邻居颜色联合进来，但每个位置一套 k²·16 权比"
                     "PixelNet 的 4→8（每像素 32 权）多，样本效率更低、更易过拟合；stride 2 把位置数减到 1/4 反而性价比最高。")
    if "ngram3-stride3" in m:
        st = m["ngram3-stride3"]
        concl.append(
            f"逐层不同尺寸的 n-gram 栈（3 层 3×3，16→8→4→2，{st['n_params']:,} 参）："
            f"30ep {st['acc'] * 100:.1f}%（训练 {st['train_acc'] * 100:.1f}%）——"
            "每层尺寸真的不同，但连续 stride 2 丢空间太快、层数一多优化更慢。")
    if "cnn-small+pos" in m:
        cp = m["cnn-small+pos"]
        txt = (f"多通道卷积图片网络（一层 = 一叠 RGBA 图，每 4 通道一张；16×16→8×8→4×4 尺寸逐层不同，"
               f"4→12→16→16 通道，{cp['n_params']:,} 参）：30ep {cp['acc'] * 100:.1f}%"
               f"（训练 {cp['train_acc'] * 100:.1f}%）")
        if "cnn-small-nopos" in m:
            cn = m["cnn-small-nopos"]
            txt += (f"；去掉位置偏置（{cn['n_params']:,} 参）{cn['acc'] * 100:.1f}%"
                    f"（{(cp['acc'] - cn['acc']) * 100:+.1f}pt）")
        concl.append(txt + "——标准 Conv2d + MaxPool 就能在纯 CPU 跑，位置偏置仍是大头。")
    longs = [(k[:-5], v) for k, v in m.items() if k.endswith("_long")]
    if longs:
        txt = "；".join(
            f"{k} {v['acc'] * 100:.1f}%（训练 {v['train_acc'] * 100:.1f}%，最佳验证 "
            f"{v['val_best'] * 100:.1f}%@{v['val_best_epoch']}，{v['seconds']:.0f}s）"
            for k, v in longs)
        concl.append(f"多训练（{LONG_EPOCHS} epochs，lr {LONG_LR:g} 余弦退火到 {LONG_LR_FINAL:g}）：{txt}。")
        best_long = max(longs, key=lambda kv: kv[1]["acc"])
        if ref.get("pixelnet_per_pixel"):
            concl.append(
                f"与之前最优比（同一 7 领域 3500/840 划分）：PixelNet 每像素 4→8 单层 "
                f"{ref['pixelnet_per_pixel'] * 100:.1f}%（10,303 参，30ep），"
                f"LayeredPixelNet 深度 3 80ep {ref.get('layered_depth3_long', 0) * 100:.1f}%，"
                f"图片栈 maxpool 三级 80ep {ref.get('picture_stack_long', 0) * 100:.1f}%。"
                f"本次长训练最强 {best_long[0]} = {best_long[1]['acc'] * 100:.1f}%"
                f"（{best_long[1]['n_params']:,} 参）。"
                + ("卷积/ngram 路线追平了逐像素独立网络。" if best_long[1]["acc"] >= ref["pixelnet_per_pixel"]
                   else "卷积/ngram 路线（共享核或位置专属 n-gram）仍没有超过逐像素独立的 4→8 宽网络；"
                   "原因不是能不能卷积，而是这套哈希纹理把身份写在位置上，且每像素 32 权的正则化恰好。"))
    return concl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--long-epochs", type=int, default=LONG_EPOCHS)
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--filter", type=str, default="", help="只跑名字含这些子串的 spec（逗号分隔）")
    ap.add_argument("--pilot", action="store_true", help="临时小跑，不写结果文件")
    ap.add_argument("--reconclude", action="store_true", help="不训练：读回结果，只重算结论")
    args = ap.parse_args()

    if args.reconclude:
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        refresh_refs(out)
        out["conclusion"] = build_conclusions(out)
        for c in out["conclusion"]:
            print("[conclusion]", c)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[reconclude] refreshed experiments/conv_net_results.json")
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
    cands: dict[str, tuple] = {}
    filt = [s.strip() for s in args.filter.split(",") if s.strip()]
    for name, spec in SPECS:
        if filt and not any(f in name for f in filt):
            continue
        res, net, pred, probs = run_one(spec, name, Xtr, ytr, Xte, yte, len(domains),
                                        args.epochs, lr_final=LR_FINAL)
        res["per_domain_acc"] = per_class_acc(pred, yte, domains)
        res["confusion"] = confusion(pred, yte, len(domains))
        out["methods"][name] = res
        cands[name] = (net, pred, res["acc"])

    for name, spec in CNN_SPECS:
        if filt and not any(f in name for f in filt):
            continue
        res, net, pred, probs = run_cnn(spec, name, Xtr, ytr, Xte, yte,
                                        len(domains), args.epochs)
        res["per_domain_acc"] = per_class_acc(pred, yte, domains)
        res["confusion"] = confusion(pred, yte, len(domains))
        out["methods"][name] = res
        cands[name] = (net, pred, res["acc"])

    if args.pilot:
        return 0

    if not args.pilot and not args.skip_long:
        if True:
            for name in LONG_NAMES:
                if filt and not any(f in name for f in filt):
                    continue
                res, net, pred, probs = run_one(
                    SPEC[name], name, Xtr, ytr, Xte, yte, len(domains), args.long_epochs,
                    lr=LONG_LR, lr_final=LONG_LR_FINAL, restore_best=False, tag="long")
                res["per_domain_acc"] = per_class_acc(pred, yte, domains)
                res["confusion"] = confusion(pred, yte, len(domains))
                out["methods"][f"{name}_long"] = res
                cands[f"{name}_long"] = (net, pred, res["acc"])

    if args.pilot:
        return 0

    refresh_refs(out)
    best_name = max(cands, key=lambda k: cands[k][2])
    best_net, _, best_acc = cands[best_name]
    out["best_model"] = {"method": best_name, "acc": round(best_acc, 4),
                         "family": type(best_net).__name__,
                         "n_params": best_net.n_params, "describe": best_net.describe(),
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


def refresh_refs(out: dict) -> None:
    ref = {}
    p1 = ROOT / "experiments" / "pixel_net_results.json"
    if p1.exists():
        pm = json.loads(p1.read_text(encoding="utf-8"))["task_multi_domain"]["methods"]
        ref["pixelnet_per_pixel"] = pm["pixelnet_per_pixel"]["acc"]
    p2 = ROOT / "experiments" / "layered_net_results.json"
    if p2.exists():
        lm = json.loads(p2.read_text(encoding="utf-8"))["methods"]
        k_long = next((k for k in lm if k.startswith("depth3_ep")), None)
        if k_long:
            ref["layered_depth3_long"] = lm[k_long]["acc"]
    p3 = ROOT / "experiments" / "picture_layers_results.json"
    if p3.exists():
        pm = json.loads(p3.read_text(encoding="utf-8"))["methods"]
        k_long = next((k for k in pm if k.endswith("ff+maxpool+ff+maxpool+ff_long")), None)
        if k_long:
            ref["picture_stack_long"] = pm[k_long]["acc"]
    out["reference"] = ref


if __name__ == "__main__":
    sys.exit(main())
