"""评测日常对话引擎：意图命中率 + 混淆分析 + 可视化。"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppn.daily_chat import DailyChat
from ppn.qa_statistical import StatisticalQA
from ppn.router import ChatAbstain, parse_arithmetic
from ppn.texture import TextureLayer
from ppn.codec import HybridCodec
from PIL import Image, ImageDraw, ImageFont

FONT = "C:/Windows/Fonts/msyh.ttc"


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def main():
    data = json.loads((ROOT / "data" / "daily_chat.json").read_text(encoding="utf-8"))
    tr, te = data["train"], data["test"]
    para = data.get("test_paraphrase", [])

    # 三种引擎对比
    results = {}
    eng = DailyChat(size=24).fit(data)
    ok = sum(1 for p in te if eng.predict_intent(p["q"])[0] == p["intent"])
    results["daily_chat(意图聚合)"] = ok / len(te)

    base = StatisticalQA(size=24).fit(tr)
    ok2 = sum(1 for p in te if (lambda r: r and r[0]["meta"].get("intent") == p["intent"])(
        base.retrieve(p["q"], topk=1)))
    results["statistical(逐条索引)"] = ok2 / len(te)

    # 同义改写档：用户换了说法但带关键词，是检索式系统最该被考核的场景
    para_acc = None
    if para:
        okp = sum(1 for p in para if eng.predict_intent(p["q"])[0] == p["intent"])
        para_acc = okp / len(para)
        results["daily_chat(同义改写)"] = para_acc

    # 弃答门控：答不出来时老实说没把握，比硬猜更有用
    gate = ChatAbstain().fit([p["q"] for p in tr])
    kept, dropped = [], []
    for p in te + para:
        pred, score = eng.predict_intent(p["q"])
        abstain, _ = gate.should_abstain(p["q"], score)
        (dropped if abstain else kept).append((pred == p["intent"], p["q"], pred))
    abstain_report = {
        "rule": "oov>=0.999 and score<0.35",
        "n_total": len(kept) + len(dropped),
        "n_answered": len(kept),
        "coverage": round(len(kept) / max(len(kept) + len(dropped), 1), 4),
        "acc_on_answered": round(sum(1 for ok, _, _ in kept if ok) / max(len(kept), 1), 4),
        "acc_if_no_gate": round(sum(1 for ok, _, _ in kept + dropped if ok) /
                                max(len(kept) + len(dropped), 1), 4),
        "n_abstained": len(dropped),
        "correct_but_abstained": sum(1 for ok, _, _ in dropped if ok),
    }

    # 算术分派：门控必须把算式和闲聊分开，否则 1+2=？ 会被答成安慰语
    arith_probes = [f"{a}{op}{b}" for a, op, b in
                    ((1, "+", 2), (12, "*", 34), (100, "/", 7), (999, "-", 3),
                     (7, "+", 8), (56, "*", 2), (81, "/", 9), (40, "-", 15))]
    chat_probes = [p["q"] for p in te[:12]]
    arith_ok = sum(1 for q in arith_probes if parse_arithmetic(q) is not None)
    chat_ok = sum(1 for q in chat_probes if parse_arithmetic(q) is None)
    router_report = {
        "arith_recall": round(arith_ok / len(arith_probes), 4),
        "chat_passthrough": round(chat_ok / len(chat_probes), 4),
        "note": "门控是确定性规则：认出算式就交给 ops 专家，否则交给闲聊专家。"
                "没有它，1+2=？ 会被闲聊引擎答成情绪安慰（可复现：--no-route）。",
    }

    # 混淆矩阵（意图聚合）
    intents = sorted({p["intent"] for p in te})
    conf = np.zeros((len(intents), len(intents)), int)
    idx = {it: i for i, it in enumerate(intents)}
    for p in te:
        pred, _ = eng.predict_intent(p["q"])
        if pred in idx and p["intent"] in idx:
            conf[idx[p["intent"]], idx[pred]] += 1
    hits = int(sum(conf[i, i] for i in range(len(intents))))

    # 混淆图：意图纹理 + 命中数字（31 意图，格子相应缩小）
    S, gap = 34, 4
    N = len(intents)
    left = 96
    W = left + N * (S + gap) + gap
    H = 96 + N * (S + gap) + 40
    im = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.text((gap, 8), f"日常对话意图混淆矩阵（{N} 个意图，对角线=命中）", fill=(20, 20, 20), font=font(20))
    sub = f"意图聚合 {hits}/{len(te)} = {hits/len(te):.1%}  |  逐条索引 {ok2/len(te):.1%}"
    if para_acc is not None:
        sub += f"  |  同义改写 {para_acc:.1%}"
    d.text((gap, 40), sub, fill=(90, 90, 90), font=font(14))
    d.text((gap, 62), "说明：格子越红=误判越多；字面零重叠的同义词（再见/拜拜）哈希纹理无法关联", fill=(140, 100, 40), font=font(12))
    for i, it in enumerate(intents):
        y = 88 + i * (S + gap)
        d.text((8, y + 8), it[:12], fill=(40, 40, 40), font=font(11))
        for j in range(N):
            v = conf[i, j]
            x = left + j * (S + gap)
            col = (60, 140, 60) if (i == j and v) else ((200, 80, 80) if v else (238, 238, 238))
            d.rectangle([x, y, x + S, y + S], fill=col)
            if v:
                d.text((x + 2, y + 1), str(v), fill=(255, 255, 255), font=font(11))

    out = ROOT / "experiments" / "textures" / "daily_chat_matrix.png"
    im.save(out)

    report = {
        "dataset": data["stats"],
        "intent_accuracy": {k: round(v, 4) for k, v in results.items()},
        "abstain": abstain_report,
        "router": router_report,
        "confusion_diagonal": hits, "confusion_total": len(te),
        "intents": intents,
        "note": ("zero-overlap 档：测试问法与训练问法字面不重叠（「再见」这类唯一说法被抽走），"
                 "哈希纹理无从关联，只能反映真实下限；同义改写档更接近实际使用（用户换说法但带关键词）。"
                 "意图聚合引擎零训练参数。"),
    }
    rp = ROOT / "experiments" / "daily_chat_results.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out, "and", rp)
    print("accuracy:", {k: round(v, 4) for k, v in results.items()})
    print("abstain :", abstain_report)
    print("router  :", router_report)


if __name__ == "__main__":
    main()
