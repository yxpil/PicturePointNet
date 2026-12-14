"""评测日常对话引擎：意图命中率 + 混淆分析 + 可视化。"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppn.daily_chat import DailyChat
from ppn.qa_statistical import StatisticalQA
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

    # 三种引擎对比
    results = {}
    eng = DailyChat(size=24).fit(data)
    ok = sum(1 for p in te if eng.predict_intent(p["q"])[0] == p["intent"])
    results["daily_chat(意图聚合)"] = ok / len(te)

    base = StatisticalQA(size=24).fit(tr)
    ok2 = sum(1 for p in te if (lambda r: r and r[0]["meta"].get("intent") == p["intent"])(
        base.retrieve(p["q"], topk=1)))
    results["statistical(逐条索引)"] = ok2 / len(te)

    # 混淆矩阵（意图聚合）
    intents = sorted({p["intent"] for p in te})
    conf = np.zeros((len(intents), len(intents)), int)
    idx = {it: i for i, it in enumerate(intents)}
    for p in te:
        pred, _ = eng.predict_intent(p["q"])
        if pred in idx and p["intent"] in idx:
            conf[idx[p["intent"]], idx[pred]] += 1
    hits = int(sum(conf[i, i] for i in range(len(intents))))

    # 混淆图：意图纹理 + 命中数字
    S, gap, lab = 56, 10, 30
    N = len(intents)
    W = gap + N * (S + gap)
    H = 70 + N * (S + gap) + 40
    im = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.text((gap, 8), "日常对话意图纹理与混淆矩阵（对角线=命中）", fill=(20, 20, 20), font=font(22))
    d.text((gap, 38), f"意图聚合命中率 {hits}/{len(te)} = {hits/len(te):.1%}  |  逐条索引 {ok2/len(te):.1%}",
           fill=(90, 90, 90), font=font(15))
    codec = HybridCodec(size=24)
    for j, it in enumerate(intents):
        # 列头：意图纹理缩略
        pats = eng._patterns.get(it, [])
        if pats:
            t = TextureLayer.from_text(pats[0], codec).to_uint8()
            thumb = Image.fromarray(t[..., :3], "RGB").resize((S, S))
            im.paste(thumb, (gap + (j + 1) * (S + gap), 70))
        d.text((gap + (j + 1) * (S + gap), 70 + S + 2), it[:6], fill=(70, 70, 70), font=font(11))
    for i, it in enumerate(intents):
        y = 70 + i * (S + gap)
        d.text((gap, y + 16), it[:8], fill=(40, 40, 40), font=font(13))
        for j in range(N):
            v = conf[i, j]
            x = gap + (j + 1) * (S + gap)
            col = (60, 140, 60) if (i == j and v) else ((200, 70, 70) if v else (235, 235, 235))
            d.rectangle([x, y, x + S, y + S], fill=col)
            if v:
                d.text((x + 4, y + 4), str(v), fill=(255, 255, 255), font=font(16))

    out = ROOT / "experiments" / "textures" / "daily_chat_matrix.png"
    im.save(out)

    report = {
        "dataset": data["stats"],
        "intent_accuracy": {k: round(v, 4) for k, v in results.items()},
        "confusion_diagonal": hits, "confusion_total": len(te),
        "intents": intents,
        "note": "测试问法按 1/5 抽样留出，与训练问法无重叠；意图聚合引擎零训练参数。",
    }
    rp = ROOT / "experiments" / "daily_chat_results.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out, "and", rp)
    print("accuracy:", {k: round(v, 4) for k, v in results.items()})


if __name__ == "__main__":
    main()
