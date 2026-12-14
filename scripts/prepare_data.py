"""把 HANA 对话数据整理成问答检索对与评测集。

HANA 格式：{dialogues:[{id,metadata,conversations:[{role,content},...]}]}
我们抽取 (user_query, assistant_reply) 相邻对，附带话题标签，
拆成 train / test（按对话 id 划分，防止同一对话泄漏）。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "sample_1000.json"
OUT = ROOT / "data" / "qa_pairs.json"


def extract(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    dialogues = raw["dialogues"]
    pairs = []
    for d in dialogues:
        convs = d.get("conversations", [])
        meta = d.get("metadata", {})
        for i in range(len(convs) - 1):
            if convs[i].get("role") == "user" and convs[i + 1].get("role") == "assistant":
                q, a = convs[i]["content"].strip(), convs[i + 1]["content"].strip()
                if not q or not a:
                    continue
                pairs.append({
                    "q": q, "a": a,
                    "topic": meta.get("topic", ""),
                    "category": meta.get("topic_category", ""),
                    "dialogue_id": d.get("id", ""),
                })
    return pairs


def split(pairs: list[dict], test_ratio: float = 0.2, seed: int = 42):
    rng = random.Random(seed)
    ids = sorted({p["dialogue_id"] for p in pairs})
    rng.shuffle(ids)
    n_test = max(1, int(len(ids) * test_ratio))
    test_ids = set(ids[:n_test])
    train = [p for p in pairs if p["dialogue_id"] not in test_ids]
    test = [p for p in pairs if p["dialogue_id"] in test_ids]
    return train, test


def main():
    pairs = extract(SRC)
    train, test = split(pairs)
    payload = {"train": train, "test": test,
               "stats": {"total": len(pairs), "train": len(train), "test": len(test),
                         "categories": sorted({p["category"] for p in pairs})}}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[prepare_data] wrote {OUT}")
    print(f"  total={len(pairs)} train={len(train)} test={len(test)}")
    print(f"  categories={payload['stats']['categories']}")


if __name__ == "__main__":
    main()
