"""对比实验 + 后端基准。

对比：
  A. 纯统计问答（零训练） vs 混合纹理化小模型
  B. numpy / opencv / openvino(NPU,iGPU) / directml(老显卡) 后端速度
指标：
  - 检索命中率：top-k 内答案与标准答案的字符级 F1 >= 阈值
  - 话题命中率：top-k 内话题类别命中
  - 平均延迟、每条耗时
所有结果写入 experiments/results.json，供 README 引用。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppn.codec import HybridCodec
from ppn.qa_statistical import StatisticalQA
from ppn.qa_hybrid import HybridQA
from ppn.backends import list_backends, get_backend

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "qa_pairs.json"
OUT = ROOT / "experiments" / "results.json"


def char_f1(a: str, b: str) -> float:
    """字符级 F1（用字符多重集），简短答案的近似相似度。"""
    if not a or not b:
        return 0.0
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    common = sum((ca & cb).values())
    if common == 0:
        return 0.0
    p = common / len(a)
    r = common / len(b)
    return 2 * p * r / (p + r + 1e-8)


def evaluate_retriever(engine, test: list[dict], topk: int = 3) -> dict:
    """闲聊数据集里同一个问题有无数合理回答，'命中唯一标准答案'不公平。
    因此主指标用：话题命中率 + 问题-答案纹理相关度（回答是否'对题'）。"""
    from ppn.texture import TextureLayer
    codec = engine.codec
    hit, topic_hit, f1s, relevance, lat = 0, 0, [], [], []
    for p in test:
        t0 = time.perf_counter()
        res = engine.retrieve(p["q"], topk=topk)
        lat.append(time.perf_counter() - t0)
        answers = [r["answer"] for r in res]
        cats = [r["meta"].get("category", "") for r in res]
        best = max((char_f1(p["a"], a) for a in answers), default=0.0)
        f1s.append(best)
        if best >= 0.35:
            hit += 1
        if p.get("category") in cats:
            topic_hit += 1
        # 对题度：返回答案与问题的纹理余弦（越高说明回答越贴题）
        qv = TextureLayer.from_text(p["q"], codec).flatten()
        qn = np.linalg.norm(qv) + 1e-8
        rels = []
        for a in answers:
            av = TextureLayer.from_text(a, codec).flatten()
            rels.append(float(np.dot(qv, av) / (qn * np.linalg.norm(av) + 1e-8)))
        relevance.append(max(rels) if rels else 0.0)
    n = max(len(test), 1)
    return {
        f"hit@{topk}": round(hit / n, 4),
        f"topic_hit@{topk}": round(topic_hit / n, 4),
        f"answer_relevance@{topk}": round(float(np.mean(relevance)), 4),
        "mean_char_f1": round(float(np.mean(f1s)), 4),
        "mean_latency_ms": round(float(np.mean(lat)) * 1000, 3),
        "p95_latency_ms": round(float(np.percentile(lat, 95)) * 1000, 3),
    }


def backend_bench() -> list[dict]:
    """纯矩阵乘基准：1000x256 @ 256x64，测各后端可用性+耗时。"""
    rng = np.random.default_rng(0)
    a = rng.random((1000, 256)).astype(np.float32)
    b = rng.random((256, 64)).astype(np.float32)
    rows = []
    for entry in list_backends():
        row = dict(entry)
        if entry["available"]:
            try:
                be = get_backend(entry["backend"])
                t0 = time.perf_counter()
                for _ in range(5):
                    be.matmul(a, b)
                row["matmul_ms"] = round((time.perf_counter() - t0) / 5 * 1000, 3)
                row["device_used"] = be.device
            except Exception as e:
                row["available"] = False
                row["reason"] = f"{type(e).__name__}: {str(e)[:80]}"
        rows.append(row)
    return rows


def main():
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    train, test = payload["train"], payload["test"]
    # 控制规模，保证 CPU 上几十秒内跑完；可通过环境变量放大
    import os
    cap = int(os.environ.get("PPN_CAP", "600"))
    train, test = train[:cap], test[:max(60, cap // 5)]
    print(f"[benchmark] train={len(train)} test={len(test)} cap={cap}")

    results = {"data": payload["stats"], "backends": backend_bench(), "engines": {}}

    print("[benchmark] A. statistical engine ...")
    stat = StatisticalQA(size=24).fit(train)
    results["engines"]["statistical"] = {
        **stat.stats(), **evaluate_retriever(stat, test, topk=3)}

    print("[benchmark] B. hybrid engine ...")
    hybrid = HybridQA(size=24, hidden=64).fit(train, epochs=10, negatives=3)
    results["engines"]["hybrid"] = {
        **hybrid.stats(), **evaluate_retriever(hybrid, test, topk=3)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[benchmark] wrote {OUT}")
    print(json.dumps(results["engines"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
