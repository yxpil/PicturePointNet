"""补充实验：给注意力图片网络补上位置偏置 P（每像素的 4 通道位置身份证）。

动机：v0.10 的纯内容注意力（共享 4→4 的 q/k/v + 全图求和读出）对像素置换等变，
分不清「哪个位置亮」，单头 30ep 只有 46~47%；和 v0.9 共享卷积丢位置身份同一个病根。
这里给注意力层加一个可学的 P (N,4)（加在进入注意力之前，残差直通），其余完全相同。

两个配置（30ep，与主实验同数据同超参）：
  attn-win2+pos          单头滑窗 win2 + P
  attn-mha-mixed4+pos    异质 4 头稀疏（win1+dil2+glob1+tk16）+ P
结果合并进 experiments/attention_net_results.json（并重算结论 / 最佳模型 / 样本）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.sparse_attention import AttentionPictureNet  # noqa: F401  (供 worker 反序列化)
from scripts.eval_attention import (
    BATCH, LR, LR_FINAL, OUT_JSON, OUT_MODEL, OUT_SAMPLE, SEED, SIZE,
    _run_job, _worker_init, build_conclusions, build_sample, encode_texts,
    refresh_refs,
)

WIN1 = {"mask": "window", "radius": 1}
WIN2 = {"mask": "window", "radius": 2}
DIL2 = {"mask": "dilated", "radius": 1, "dilation": 2}
GLOB1 = {"mask": "global", "radius": 1}
TOP16 = {"mask": "topk", "keep": 16}

POS_SPECS = [
    ("attn-win2+pos", [{"heads": [WIN2], "pos": True}]),
    ("attn-mha-mixed4+pos", [{"heads": [WIN1, DIL2, GLOB1, TOP16], "pos": True}]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
    domains = list(data["domains"])
    dom2idx = {d: i for i, d in enumerate(domains)}
    tr, te = data["train"], data["test"]
    Xte = encode_texts([r["q"] for r in te])
    yte = np.array([dom2idx[r["domain"]] for r in te], np.int64)

    jobs = [(name, name, blocks, args.epochs, LR, LR_FINAL, "pos", False)
            for name, blocks in POS_SPECS]
    cands = {}
    if args.jobs > 1:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_worker_init) as ex:
            results = list(ex.map(_run_job, jobs))
    else:
        results = [_run_job(j) for j in jobs]
    for key, res, net, pred, probs in results:
        out["methods"][key] = res
        cands[key] = net

    refresh_refs(out)
    best_name = max(out["methods"], key=lambda k: out["methods"][k]["acc"])
    best_net = cands.get(best_name)
    bm = out["methods"][best_name]
    out["best_model"] = {
        "method": best_name, "acc": bm["acc"], "family": "AttentionPictureNet",
        "n_params": bm["n_params"], "density": bm["density"],
        "describe": bm["describe"], "arch": bm["arch"],
    }
    if best_net is not None:
        best_net.save(OUT_MODEL)
        out["sample"] = build_sample(best_net, Xte, te, domains, yte)
    out["conclusion"] = build_conclusions(out)
    for c in out["conclusion"]:
        print("[conclusion]", c)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pos] merged {list(cands)} into {OUT_JSON.relative_to(ROOT)}  best={best_name} "
          f"acc={out['methods'][best_name]['acc']:.4f}  saved_model={best_net is not None}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
