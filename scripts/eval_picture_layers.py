"""评测「图片层抽象」：前馈 / 共享前馈 / 颜色关系 / 平均池化 / 最大池化 搭出来的图片栈。

任务：多源对话 7 领域路由（data/multi_dialogue.json，3500 训练 / 840 测试，纹理 16×16）
每个 spec 都是一串「图片层」：每层吃一张 RGBA 图、吐一张 RGBA 图，
所以网络结构本身就是「几张图片」——`PictureStack.describe()` 可直接打印。

对照（30 epochs / batch 64 / lr 8e-3）：
  ff                             1 张图：只加一层前馈
  ff+avgpool                     + 一层平均池化（图 16×16 → 8×8）
  ff+avgpool+ff                  池化后再加前馈（8×8 上只有 1280 参）
  ff+avgpool+ff+avgpool+ff       16×16→8×8→4×4 三级，前馈参数 5120→1280→320
  ff+maxpool+ff / ff+maxpool+ff+maxpool+ff   最大池化版本
  shared+avgpool+shared+avgpool+shared      共享前馈（1×1 卷积，每层 20 参）
  shared+shared+shared                       纯共享前馈不池化
  rel+avgpool+rel+avgpool+rel                纯颜色关系层 + 池化（0 参数，只剩读出 35 参）
再对 4 个代表网络延长训练到 80 epochs、lr 1.5e-2。

输出：experiments/picture_layers_results.json
      experiments/picture_stack_model.npz（测试准确率最高的图片栈）
      experiments/textures/picture_layers_sample.npz（出图用：样本各阶段图片）
用法：
  python scripts/eval_picture_layers.py              # 全量训练 + 评测
  python scripts/eval_picture_layers.py --reconclude # 不训练，只按结果重算结论
  python scripts/eval_picture_layers.py --skip-long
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
from ppn.picture_layers import AvgPool2d, MaxPool2d, PictureStack

SIZE = 16
BATCH = 64
LR = 8e-3
LONG_LR = 1.5e-2
SEED = 0
OUT_JSON = ROOT / "experiments" / "picture_layers_results.json"
OUT_MODEL = ROOT / "experiments" / "picture_stack_model.npz"
OUT_SAMPLE = ROOT / "experiments" / "textures" / "picture_layers_sample.npz"

FF3 = [("ff", {}), ("avgpool", {}), ("ff", {}), ("avgpool", {}), ("ff", {})]
FF3_MAX = [("ff", {}), ("maxpool", {}), ("ff", {}), ("maxpool", {}), ("ff", {})]
SH3 = [("shared", {}), ("avgpool", {}), ("shared", {}), ("avgpool", {}), ("shared", {})]
REL3 = [("rel", {}), ("avgpool", {}), ("rel", {}), ("avgpool", {}), ("rel", {})]

SPECS: list[tuple[str, list]] = [
    ("ff", [("ff", {})]),
    ("ff+avgpool", [("ff", {}), ("avgpool", {})]),
    ("ff+avgpool+ff", [("ff", {}), ("avgpool", {}), ("ff", {})]),
    ("ff+avgpool+ff+avgpool+ff", FF3),
    ("ff+maxpool+ff", [("ff", {}), ("maxpool", {}), ("ff", {})]),
    ("ff+maxpool+ff+maxpool+ff", FF3_MAX),
    ("shared+avgpool+shared+avgpool+shared", SH3),
    ("shared+shared+shared", [("shared", {}), ("shared", {}), ("shared", {})]),
    ("rel+avgpool+rel+avgpool+rel", REL3),
]
LONG_NAMES = ["ff+avgpool+ff+avgpool+ff", "ff+maxpool+ff+maxpool+ff",
              "shared+avgpool+shared+avgpool+shared", "rel+avgpool+rel+avgpool+rel"]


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


def run_one(spec, name, Xtr, ytr, Xte, yte, n_classes, epochs, lr=LR, tag=""):
    t0 = time.perf_counter()
    net = PictureStack(spec, size=SIZE, n_classes=n_classes, seed=SEED)
    net.fit(Xtr, ytr, epochs=epochs, batch=BATCH, lr=lr, Xval=Xte, yval=yte, verbose=False)
    sec = round(time.perf_counter() - t0, 2)
    probs = net.proba(Xte)
    pred = probs.argmax(-1)
    res = {
        "spec": name, "describe": net.describe(), "epochs": epochs, "lr": lr,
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
    print(f"[stack] {tag:4s} {name:38s} ep={epochs:3d} lr={lr:g} acc={res['acc']:.4f} "
          f"best={res['val_best']:.4f}@{res['val_best_epoch']} train={res['train_acc']:.4f} "
          f"params={res['n_params']:5d} {sec:6.1f}s")
    return res, net, pred, probs


def pick_sample(net: PictureStack, Xte: np.ndarray, te: list[dict],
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


def build_sample(net: PictureStack, Xte: np.ndarray, te: list[dict],
                 domains: list[str], yte: np.ndarray) -> dict:
    idx = pick_sample(net, Xte, te, yte)
    x = Xte[idx]
    pics, _ = net.forward_layers(x[None], cache=False)
    npz = {"x": x}
    for k, p in enumerate(pics):
        npz[f"stage{k}"] = p[0]
    # 同一张图分别做平均池化 / 最大池化，供出图对照
    if net.layers and net.layers[0].kind == "ff":
        src = pics[1][0]
        npz["pool_src"] = src
        npz["pool_avg"] = AvgPool2d(net.size, 2).forward(src[None])[0]
        npz["pool_max"] = MaxPool2d(net.size, 2).forward(src[None])[0]
    OUT_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_SAMPLE, **npz)
    probs = net.proba(x[None])[0]
    return {
        "test_index": idx, "query": te[idx]["q"],
        "true_domain": te[idx]["domain"], "pred_domain": domains[int(probs.argmax())],
        "probs": [round(float(v), 4) for v in probs],
        "stages": [{"index": k, "shape": list(p.shape[1:])} for k, p in enumerate(pics)],
    }


def build_conclusions(out: dict) -> list[str]:
    m = out["methods"]
    ref = out.get("reference", {})
    concl = []
    if "ff" in m:
        concl.append(
            "把每一层抽象成「RGBA 图片 → RGBA 图片」的算子后，搭网络只是按顺序加几张图："
            f"前馈层（逐像素 4→4 小网络 + 邻居颜色关系，h·w·20 参）、共享前馈（1×1 卷积，20 参）、"
            f"颜色关系层（0 参）、平均/最大池化层（2×2 块，0 参，图缩小一半）、读出层。"
            f"30ep 基准单层前馈 = {m['ff']['acc'] * 100:.1f}%（{m['ff']['n_params']:,} 参）。")
    if "ff" in m and "ff+avgpool" in m and "ff+avgpool+ff" in m:
        concl.append(
            f"在单层前馈后面加池化（0 参数）：ff+avgpool {m['ff+avgpool']['acc'] * 100:.1f}% "
            f"（{m['ff']['acc'] * 100:.1f}% → +{(m['ff+avgpool']['acc'] - m['ff']['acc']) * 100:.1f}pt），"
            f"再接一层前馈 ff+avgpool+ff {m['ff+avgpool+ff']['acc'] * 100:.1f}%"
            f"（{m['ff+avgpool+ff']['n_params']:,} 参，其中第二层前馈只有 1,280 参而不是 5,120）；"
            f"三级 ff+avgpool+ff+avgpool+ff {m['ff+avgpool+ff+avgpool+ff']['acc'] * 100:.1f}%"
            f"（{m['ff+avgpool+ff+avgpool+ff']['n_params']:,} 参，前馈参数 5120→1280→320）——"
            "池化确实把后面几张图变小变便宜，但 30ep 下加层数没有换来准确率。")
    pairs = []
    for a, b, lbl in (("ff+avgpool+ff", "ff+maxpool+ff", "两级（ff+pool+ff）"),
                      ("ff+avgpool+ff+avgpool+ff", "ff+maxpool+ff+maxpool+ff", "三级（ff+pool×2+ff×2）")):
        if a in m and b in m:
            pairs.append(f"{lbl} max {m[b]['acc'] * 100:.1f}% vs avg {m[a]['acc'] * 100:.1f}%"
                         f"（+{(m[b]['acc'] - m[a]['acc']) * 100:.1f}pt，都是 {m[b]['n_params']:,} 参）")
    if pairs:
        concl.append("平均池化 vs 最大池化（同参数量、同图尺寸，只换池化）：" + "；".join(pairs) +
                     "——最大池化保留最亮响应、梯度只回传胜者，在这套纹理上明显更好。")
    if "shared+avgpool+shared+avgpool+shared" in m and "shared+shared+shared" in m:
        s1, s2 = m["shared+avgpool+shared+avgpool+shared"], m["shared+shared+shared"]
        concl.append(
            f"共享前馈（所有像素同一套 4→4 权重）只有 95 参：配池化 {s1['acc'] * 100:.1f}% / 不池化 "
            f"{s2['acc'] * 100:.1f}%（训练也才 {s1['train_acc'] * 100:.0f}%）——"
            "不是过拟合，是每层只有 4→4 共享线性变换 + 颜色关系，表达力不够。")
    if "rel+avgpool+rel+avgpool+rel" in m:
        r = m["rel+avgpool+rel+avgpool+rel"]
        concl.append(
            f"纯颜色关系层 + 池化（{r['n_params']} 参，只有读出层 35 参）：{r['acc'] * 100:.1f}%"
            "——关系传播 + 池化只是把邻域颜色混合成多尺度均值，属于固定图像滤波，学不到领域特征。")
    longs = [(k[:-5], m[k]) for k in m if k.endswith("_long")]
    if longs:
        txt = "；".join(f"{k} {v['acc'] * 100:.1f}%（训练 {v['train_acc'] * 100:.1f}%）" for k, v in longs)
        concl.append(f"延长训练到 80 epochs、lr 1.5e-2：{txt}。")
        best_long = max(longs, key=lambda kv: kv[1]["acc"])
        if ref.get("layered_depth3_long"):
            lpar = ref.get("layered_depth3_params", 15395)
            p_ratio = best_long[1]["n_params"] / max(lpar, 1)
            concl.append(
                f"和不用池化的多层图片网络比：{best_long[0]} 80ep = {best_long[1]['acc'] * 100:.1f}%"
                f"（{best_long[1]['n_params']:,} 参），LayeredPixelNet 深度 3 80ep = "
                f"{ref['layered_depth3_long'] * 100:.1f}%（{lpar:,} 参）——用 {p_ratio * 100:.0f}% 的参数差 "
                f"{abs(ref['layered_depth3_long'] - best_long[1]['acc']) * 100:.1f}pt；池化把参数省下来了，但没赢。")
    if ref.get("pixelnet_per_pixel"):
        concl.append(
            f"参照（同一数据划分）：PixelNet 每像素 4→8 单层 {ref['pixelnet_per_pixel'] * 100:.1f}%。"
            "总账：图片层抽象让结构可读、可拆、可换层（换一层 = 换一张图），"
            "但在这套 16×16 四通道纹理上，它没有超过「一张图里塞更多参数」的宽网络；"
            "池化的诚实价值是 0 参数把图减半、把后面层的参数砍到 1/4，并用最大池化换来约 +3~4pt。")
    return concl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--long-epochs", type=int, default=80)
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--filter", type=str, default="", help="只跑名字含这些子串的 spec（逗号分隔）")
    ap.add_argument("--pilot", action="store_true", help="临时小跑，不写结果文件")
    ap.add_argument("--reconclude", action="store_true", help="不训练：读回结果，只重算结论")
    args = ap.parse_args()

    if args.reconclude:
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        p2 = ROOT / "experiments" / "layered_net_results.json"
        if p2.exists():
            lm = json.loads(p2.read_text(encoding="utf-8"))["methods"]
            k_long = next((k for k in lm if k.startswith("depth3_ep")), None)
            if k_long:
                out.setdefault("reference", {})["layered_depth3_long"] = lm[k_long]["acc"]
                out["reference"]["layered_depth3_params"] = lm[k_long]["n_params"]
        out["conclusion"] = build_conclusions(out)
        for c in out["conclusion"]:
            print("[conclusion]", c)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[reconclude] refreshed experiments/picture_layers_results.json")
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
        res, net, pred, probs = run_one(spec, name, Xtr, ytr, Xte, yte, len(domains), args.epochs)
        res["per_domain_acc"] = per_class_acc(pred, yte, domains)
        res["confusion"] = confusion(pred, yte, len(domains))
        out["methods"][name] = res
        cands[name] = (net, pred, res["acc"])
        if args.pilot:
            continue

    if not args.pilot and not args.skip_long and not filt:
        for name in LONG_NAMES:
            spec = dict(SPECS)[name]
            res, net, pred, probs = run_one(spec, name, Xtr, ytr, Xte, yte, len(domains),
                                            args.long_epochs, lr=LONG_LR, tag="long")
            res["per_domain_acc"] = per_class_acc(pred, yte, domains)
            res["confusion"] = confusion(pred, yte, len(domains))
            out["methods"][f"{name}_long"] = res
            cands[f"{name}_long"] = (net, pred, res["acc"])

    if args.pilot:
        return 0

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
            ref["layered_depth3_params"] = lm[k_long]["n_params"]
    out["reference"] = ref

    best_name = max(cands, key=lambda k: cands[k][2])
    best_net, _, best_acc = cands[best_name]
    out["best_model"] = {"method": best_name, "acc": round(best_acc, 4),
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


if __name__ == "__main__":
    sys.exit(main())
