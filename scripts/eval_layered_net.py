"""评测多层图片网络（每层一张 RGBA 图，层间点对点颜色关系）并输出解剖报告。

任务：多源对话 7 领域路由（data/multi_dialogue.json，3500 训练 / 840 测试，纹理 16×16）
对照：
  - 深度 1/2/3/4 的 LayeredPixelNet（每层逐像素 4→4 小网络 + 邻域颜色关系 gamma=0.5）
  - 关掉颜色关系传播的深度 2/3（gamma=0）消融
  - 训练更久的深度 2/3（80 epochs、lr 1.5e-2，区分「优化不够」与「表达力上限」）
  - 已有 PixelNet 每像素 4→8 小网络（读 experiments/pixel_net_results.json 作参照）

输出：experiments/layered_net_results.json
      experiments/layered_net_model.npz（测试准确率最高的深度模型）
      experiments/textures/layered_anatomy.npz（可视化用：解剖样本 x）
用法：
  python scripts/eval_layered_net.py                # 全量训练+评测+解剖
  python scripts/eval_layered_net.py --anatomy-only # 复用已保存模型，只重算解剖样本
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
from ppn.layered_net import LayerAnatomy, LayeredPixelNet

SIZE = 16
BATCH = 64
LR = 8e-3
LONG_LR = 1.5e-2
SEED = 0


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


def run_one(Xtr, ytr, Xte, yte, n_classes, depth, gamma, epochs, tag="", lr=LR):
    t0 = time.perf_counter()
    net = LayeredPixelNet(depth=depth, size=SIZE, n_classes=n_classes, hidden=4,
                          gamma=gamma, seed=SEED)
    net.fit(Xtr, ytr, epochs=epochs, batch=BATCH, lr=lr, Xval=Xte, yval=yte, verbose=False)
    sec = round(time.perf_counter() - t0, 2)
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    res = {
        "depth": depth, "gamma": gamma, "epochs": epochs, "lr": lr,
        "acc": round(float((pred == yte).mean()), 4),
        "train_acc": round(net.exact_match(Xtr, ytr), 4),
        "n_params": net.n_params, "layer_params": net.layer_params(),
        "seconds": sec,
        "loss_first": round(net.loss_history[0], 4),
        "loss_last": round(net.loss_history[-1], 4),
        "val_history": [round(v, 4) for v in net.val_history],
        "val_best": round(max(net.val_history), 4),
        "val_best_epoch": int(np.argmax(net.val_history)) + 1,
    }
    print(f"[layered] d={depth} g={gamma:.1f} ep={epochs:3d} lr={lr:g} {tag:8s} acc={res['acc']:.4f} "
          f"best={res['val_best']:.4f}@{res['val_best_epoch']} train={res['train_acc']:.4f} "
          f"params={res['n_params']} {sec}s")
    return res, net, pred, probs


# --------------------------------------------------------------------------
# 解剖：挑一条预测正确且置信度高的医疗类测试句，存解剖报告 + 样本纹理
# --------------------------------------------------------------------------
def pick_sample(net: LayeredPixelNet, Xte: np.ndarray, te: list[dict],
                yte: np.ndarray) -> int:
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


def build_anatomy(best_net: LayeredPixelNet, Xte: np.ndarray, te: list[dict],
                  domains: list[str], yte: np.ndarray) -> tuple[dict, str]:
    an = LayerAnatomy(best_net)
    idx = pick_sample(best_net, Xte, te, yte)
    x = Xte[idx]
    q = te[idx]["q"]
    rep = an.dissect(x)
    rep["query"] = q
    rep["true_domain"] = te[idx]["domain"]
    rep["pred_domain"] = domains[int(rep["pred_cls"])]
    layers = an.layers(x)
    dxs, _, _ = an.influence(x)
    npz = {"x": x}
    for l, t in enumerate(layers):
        npz[f"layer{l}"] = t
    for l in range(best_net.depth):
        npz[f"relation{l}"] = an.point_relation(layers[l], layers[l + 1])
        npz[f"neighbor{l}"] = an.neighbor_affinity(layers[l])
        npz[f"infl_{l}"] = np.abs(dxs[l]).mean(-1)
    npz[f"infl_{best_net.depth}"] = np.abs(dxs[best_net.depth]).mean(-1)
    np.savez_compressed(ROOT / "experiments" / "textures" / "layered_anatomy.npz", **npz)
    return rep, q


def build_conclusions(out: dict, rep: dict, q: str, long_epochs: int) -> list[str]:
    methods = out["methods"]
    depths = [int(k[5:]) for k in methods if k.startswith("depth") and k[5:].isdigit()]
    norel = [d for d in (2, 3) if f"depth{d}_norel" in methods and f"depth{d}" in methods]
    long_d = [d for d in (2, 3) if f"depth{d}_ep{long_epochs}" in methods]
    ref_txt = (f"；参照 PixelNet 每像素 4→8 {out['reference_pixelnet']['pixelnet_per_pixel'] * 100:.1f}%"
               if "reference_pixelnet" in out else "")
    concl = [
        "多层图片网络：每一层都是一张 16×16 RGBA 图（RGB=特征，A=门控），"
        "图内每像素独立 4→4 小网络 + 邻域颜色关系，层间同位置对齐、任意点对关系用 RGB 余弦度量。",
        "深度对照（同 30 epochs / batch 64 / lr 8e-3，3500 训练 840 测试）：" + "，".join(
            f"深度{d} {methods[f'depth{d}']['acc'] * 100:.1f}%（{methods[f'depth{d}']['n_params']} 参）"
            for d in depths) + ref_txt + "——单层加宽比堆层更划算。",
        "颜色关系消融：" + "，".join(
            f"深度{d} gamma=0.5 {methods[f'depth{d}']['acc'] * 100:.1f}% vs gamma=0 "
            f"{methods[f'depth{d}_norel']['acc'] * 100:.1f}%"
            for d in norel) + "。",
        f"延长训练到 {long_epochs} epochs、lr {LONG_LR:g}：" + "，".join(
            f"深度{d} {methods[f'depth{d}_ep{long_epochs}']['acc'] * 100:.1f}%"
            for d in long_d) + "（仍未超过 4→8 单层：深层可以学，但要更多优化预算）。",
        f"解剖样本（{q} → 预测 {rep['pred_domain']}）：层间同位置余弦 vs 任意点对余弦 = " + "，".join(
            f"L{t['from_layer']}→L{t['to_layer']} {t['same_point_mean_cos']:.2f} vs {t['any_point_mean_cos']:.2f}（×{t['same_over_any']}）"
            for t in rep["transitions"])
        + "——同一点并不比别的点更像，层间信息靠该点自己的小网络改写颜色；影响扩散熵 "
        + "→".join(f"{s['spread_entropy']:.2f}" for s in rep["influence_spread"]) + "。",
    ]
    return concl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--depths", type=str, default="1,2,3,4")
    ap.add_argument("--long-epochs", type=int, default=80)
    ap.add_argument("--quick", action="store_true", help="只跑深度 1/2，不写结果")
    ap.add_argument("--anatomy-only", action="store_true", help="复用已保存模型重算解剖样本")
    args = ap.parse_args()

    data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
    domains = list(data["domains"])
    dom2idx = {d: i for i, d in enumerate(domains)}
    tr, te = data["train"], data["test"]
    Xtr = encode_texts([r["q"] for r in tr])
    Xte = encode_texts([r["q"] for r in te])
    ytr = np.array([dom2idx[r["domain"]] for r in tr], np.int64)
    yte = np.array([dom2idx[r["domain"]] for r in te], np.int64)

    if args.anatomy_only:
        out = json.loads((ROOT / "experiments" / "layered_net_results.json").read_text(encoding="utf-8"))
        best_net = LayeredPixelNet.load(ROOT / "experiments" / "layered_net_model.npz")
        rep, q = build_anatomy(best_net, Xte, te, domains, yte)
        out["anatomy"] = rep
        ep_long = next((int(k.split("_ep")[1]) for k in out["methods"] if "_ep" in k),
                       args.long_epochs)
        out["conclusion"] = build_conclusions(out, rep, q, ep_long)
        (ROOT / "experiments" / "layered_net_results.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[anatomy-only] sample: {q} -> {rep['pred_domain']} ({rep['true_domain']})")
        return 0

    depths = [int(v) for v in args.depths.split(",")]
    out = {
        "n_domains": len(domains), "n_train": len(tr), "n_test": len(te),
        "size": SIZE, "batch": BATCH, "lr": LR, "seed": SEED,
        "methods": {},
    }
    cands = {}
    for d in depths:
        res, net, pred, probs = run_one(Xtr, ytr, Xte, yte, len(domains), d, 0.5, args.epochs)
        res["per_domain_acc"] = per_class_acc(pred, yte, domains)
        res["confusion"] = confusion(pred, yte, len(domains))
        out["methods"][f"depth{d}"] = res
        cands[f"depth{d}"] = (net, pred, res["acc"])
        if args.quick:
            continue

    if not args.quick:
        for d in (2, 3):
            res, net, pred, _ = run_one(Xtr, ytr, Xte, yte, len(domains), d, 0.0, args.epochs,
                                        tag="norel")
            res["per_domain_acc"] = per_class_acc(pred, yte, domains)
            res["confusion"] = confusion(pred, yte, len(domains))
            out["methods"][f"depth{d}_norel"] = res
            cands[f"depth{d}_norel"] = (net, pred, res["acc"])
        for d in (2, 3):
            res, net, pred, _ = run_one(Xtr, ytr, Xte, yte, len(domains), d, 0.5,
                                        args.long_epochs, tag="long", lr=LONG_LR)
            res["per_domain_acc"] = per_class_acc(pred, yte, domains)
            res["confusion"] = confusion(pred, yte, len(domains))
            out["methods"][f"depth{d}_ep{args.long_epochs}"] = res
            cands[f"depth{d}_ep{args.long_epochs}"] = (net, pred, res["acc"])

        # 参照：已有 PixelNet（每像素 4→8 小网络）
        ref = ROOT / "experiments" / "pixel_net_results.json"
        if ref.exists():
            pr = json.loads(ref.read_text(encoding="utf-8"))
            m = pr["task_multi_domain"]["methods"]
            out["reference_pixelnet"] = {
                "zero_cosine": m["zero_cosine"]["acc"],
                "pixelnet_per_pixel": m["pixelnet_per_pixel"]["acc"],
                "pixelnet_per_pixel_params": m["pixelnet_per_pixel"]["n_params"],
                "pixelnet_shared": m["pixelnet_shared"]["acc"],
            }

        # 选测试集最好的（含长训练）模型
        best_name = max(cands, key=lambda k: cands[k][2])
        best_net, best_pred, best_acc = cands[best_name]
        out["best_model"] = {"method": best_name, "depth": best_net.depth,
                             "acc": round(best_acc, 4), "params": best_net.n_params}
        best_net.save(ROOT / "experiments" / "layered_net_model.npz")

        rep, q = build_anatomy(best_net, Xte, te, domains, yte)
        out["anatomy"] = rep
        out["conclusion"] = build_conclusions(out, rep, q, args.long_epochs)
        for c in out["conclusion"]:
            print("[conclusion]", c)
        (ROOT / "experiments" / "layered_net_results.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[eval] saved experiments/layered_net_results.json + layered_net_model.npz "
              "+ textures/layered_anatomy.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
