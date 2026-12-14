"""把多个公开中文对话数据集 + 自建日常对话，整理成统一的 (q, a, domain) 语料。

数据来源（均由 ModelScope 公开数据集下载到 data/external/，许可证见下表）：

    领域          数据集                                       许可证
    elder         PandaLAW/ElderWell-Dataset                    MIT
    ecommerce     modelscope_mp_677764216/E_commerce_Customer_Service  Apache-2.0
    psychology    wangerzi/psychology-10k-zh                     other
    medical       Klaw222/medical_dialogue_20k                   Apache-2.0
    travel        yangzailu/chinese-travel-scene-dialogue-dataset Apache-2.0
    encyclopedia  qiaojiedongfeng/qiaojiedongfeng                Apache-2.0
    daily_chat    本项目 scripts/build_daily_chat.py 生成          Apache-2.0

只保留少量均衡样本（每领域 train 500 / test 120），方便入库与评测；
完整原始文件放在 data/external/（已 gitignore，可重新下载）。

输出 data/multi_dialogue.json:
    meta    来源、许可、原始规模
    train   [{q, a, domain, source}]
    test    [{q, a, domain, source}]
    stats   每领域样本数与长度统计
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "multi_dialogue.json"

SEED = 0
N_TRAIN = 500
N_TEST = 120

SOURCES = {
    "elder": {
        "name": "ElderWell 乐龄康养对话",
        "repo": "PandaLAW/ElderWell-Dataset",
        "license": "MIT",
        "raw": "mixed_partially_shuffled.json",
    },
    "ecommerce": {
        "name": "电商客服单轮对话",
        "repo": "modelscope_mp_677764216/E_commerce_Customer_Service",
        "license": "Apache-2.0",
        "raw": "dev_clean_v2.jsonl, test_clean_v2.jsonl",
    },
    "psychology": {
        "name": "心理学中文对话 Psychology-10K-ZH",
        "repo": "wangerzi/psychology-10k-zh",
        "license": "other (见数据集页)",
        "raw": "Psychology-10K-ZH.json",
    },
    "medical": {
        "name": "中文医疗问答 20k",
        "repo": "Klaw222/medical_dialogue_20k",
        "license": "Apache-2.0",
        "raw": "medical_dialogue_20k.json",
    },
    "travel": {
        "name": "中文旅游出行场景任务对话",
        "repo": "yangzailu/chinese-travel-scene-dialogue-dataset",
        "license": "Apache-2.0",
        "raw": "train.txt, dev.txt, test.txt",
    },
    "encyclopedia": {
        "name": "对话-百科（中文）",
        "repo": "qiaojiedongfeng/qiaojiedongfeng",
        "license": "Apache-2.0",
        "raw": "train.jsonl",
    },
    "daily_chat": {
        "name": "自建日常对话（35 意图）",
        "repo": "本项目 scripts/build_daily_chat.py",
        "license": "Apache-2.0",
        "raw": "data/daily_chat.json",
    },
}

_WS = re.compile(r"\s+")


def clean(text: str, limit: int) -> str:
    """去空白/控制字符并截断，保留正常中文标点。"""
    if not isinstance(text, str):
        return ""
    s = _WS.sub(" ", text).strip()
    s = "".join(ch for ch in s if ch == " " or ord(ch) >= 32)
    return s[:limit].strip()


def ok_pair(q: str, a: str, qmin: int = 2, qmax: int = 110, amin: int = 2, amax: int = 260) -> bool:
    return (qmin <= len(q) <= qmax) and (amin <= len(a) <= amax) and q != a


# 旅游数据里「不客气/你好/谢谢」这类通用应答不配给前一句当回答，避免检索出怪回复
_GENERIC_A = ("不客气", "你好", "您好", "谢谢", "没有了", "好的，谢谢", "再见", "嗯嗯")


# ---------- 各数据集的读取器：返回 (q, a) 迭代 ----------
def read_elder() -> list[tuple[str, str]]:
    p = EXT / "elderwell" / "mixed_partially_shuffled.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for r in data:
        q = clean(r.get("instruction", ""), 110)
        if r.get("input"):
            q = clean(q + " " + str(r["input"]), 110)
        out.append((q, clean(r.get("output", ""), 260)))
    return out


def read_ecommerce() -> list[tuple[str, str]]:
    out = []
    for name in ("dev_clean_v2.jsonl", "test_clean_v2.jsonl"):
        p = EXT / "ecommerce" / name
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    msgs = json.loads(line)["messages"]
                except Exception:
                    continue
                u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                a = next((m["content"] for m in reversed(msgs) if m.get("role") == "assistant"), "")
                out.append((clean(u, 110), clean(a, 260)))
    return out


def read_psychology() -> list[tuple[str, str]]:
    p = EXT / "psychology" / "Psychology-10K-ZH.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    return [(clean(r.get("input", ""), 110), clean(r.get("output", ""), 260)) for r in data]


def read_medical() -> list[tuple[str, str]]:
    p = EXT / "medical" / "medical_dialogue_20k.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for r in data:
        q = clean(r.get("instruction", ""), 110)
        out.append((q, clean(r.get("output", ""), 260)))
    return out


def read_travel() -> list[tuple[str, str]]:
    """旅游任务对话：Request* 行是用户提问，紧随其后的非 Request 行是系统回答。"""
    out = []
    for name in ("train.txt", "dev.txt", "test.txt"):
        p = EXT / "travel" / name
        if not p.exists():
            continue
        lines = []
        with p.open(encoding="utf-8") as f:
            for line in f:
                if "\t" not in line:
                    continue
                text, label = line.rstrip("\n").split("\t", 1)
                lines.append((text, label))
        for i, (text, label) in enumerate(lines):
            if not label.startswith("Request"):
                continue
            if i + 1 >= len(lines):
                continue
            nxt_text, nxt_label = lines[i + 1]
            if nxt_label.startswith("Request"):
                continue
            if clean(nxt_text, 4) in _GENERIC_A or len(clean(nxt_text, 260)) < 4:
                continue
            out.append((clean(text, 110), clean(nxt_text, 260)))
    return out


def read_encyclopedia() -> list[tuple[str, str]]:
    p = EXT / "encyclopedia" / "train.jsonl"
    if not p.exists():
        return []
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            out.append((clean(d.get("question", ""), 110), clean(d.get("answer", ""), 260)))
    return out


def read_daily() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    p = ROOT / "data" / "daily_chat.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    tr = [(clean(r["q"], 90), clean(r["a"], 260)) for r in data["train"]]
    te = [(clean(r["q"], 90), clean(r["a"], 260))
          for r in data["test"] + data.get("test_paraphrase", [])]
    return tr, te


def dedup(rows: list[tuple[str, str]], limit: int) -> list[tuple[str, str]]:
    seen, out = set(), []
    for q, a in rows:
        key = (q, a)
        if key in seen:
            continue
        seen.add(key)
        out.append((q, a))
        if len(out) >= limit:
            break
    return out


def build() -> dict:
    rng = random.Random(SEED)
    readers = {
        "elder": read_elder,
        "ecommerce": read_ecommerce,
        "psychology": read_psychology,
        "medical": read_medical,
        "travel": read_travel,
        "encyclopedia": read_encyclopedia,
    }
    train, test, meta, per = [], [], {}, {}
    for domain, fn in readers.items():
        raw = fn()
        valid = [(q, a) for q, a in raw if ok_pair(q, a)]
        # 打乱后再去重，避免按文件顺序导致来源偏斜
        rng.shuffle(valid)
        valid = dedup(valid, N_TRAIN + N_TEST)
        tr, te = valid[:N_TRAIN], valid[N_TRAIN:N_TRAIN + N_TEST]
        multi = domain == "encyclopedia"  # 百科单条长文本分布在很多主题，抽到明显重复时忽略
        meta[domain] = {
            **SOURCES[domain],
            "n_raw": len(raw),
            "n_valid": len(valid),
            "n_train": len(tr),
            "n_test": len(te),
        }
        per[domain] = {"n_train": len(tr), "n_test": len(te)}
        train += [{"q": q, "a": a, "domain": domain, "source": SOURCES[domain]["repo"]} for q, a in tr]
        test += [{"q": q, "a": a, "domain": domain, "source": SOURCES[domain]["repo"]} for q, a in te]
        print(f"[multi] {domain:12s} raw={len(raw):7d} valid={len(valid):5d} "
              f"train={len(tr):4d} test={len(te):4d}")
        del multi

    dtr, dte = read_daily()
    dtr = dedup(dtr, N_TRAIN)
    dte = dedup(dte, N_TEST)
    dte = dte[:N_TEST]
    meta["daily_chat"] = {**SOURCES["daily_chat"], "n_raw": len(dtr) + len(dte),
                          "n_valid": len(dtr) + len(dte), "n_train": len(dtr), "n_test": len(dte)}
    per["daily_chat"] = {"n_train": len(dtr), "n_test": len(dte)}
    train += [{"q": q, "a": a, "domain": "daily_chat", "source": "self-built"} for q, a in dtr]
    test += [{"q": q, "a": a, "domain": "daily_chat", "source": "self-built"} for q, a in dte]
    print(f"[multi] {'daily_chat':12s} raw={len(dtr)+len(dte):7d} valid={len(dtr)+len(dte):5d} "
          f"train={len(dtr):4d} test={len(dte):4d}")

    rng.shuffle(train)
    rng.shuffle(test)
    domains = list(meta.keys())
    payload = {
        "schema": "multi_dialogue v1 (q, a, domain, source)",
        "domains": domains,
        "meta": meta,
        "train": train,
        "test": test,
        "stats": {
            "n_domains": len(domains),
            "n_train": len(train),
            "n_test": len(test),
            "per_domain": per,
            "domain_counts_train": dict(Counter(r["domain"] for r in train)),
            "domain_counts_test": dict(Counter(r["domain"] for r in test)),
        },
    }
    return payload


def main() -> int:
    payload = build()
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size = OUT.stat().st_size / 1e6
    print(f"[multi] wrote {OUT.relative_to(ROOT)}  {size:.2f} MB  "
          f"domains={payload['stats']['n_domains']}  "
          f"train={payload['stats']['n_train']}  test={payload['stats']['n_test']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
