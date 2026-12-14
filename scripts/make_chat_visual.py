"""直观图：几句日常对话 + 它们编码成的 RGBA 纹理 + 命中的意图。"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppn.daily_chat import DailyChat
from ppn.texture import TextureLayer
from ppn.codec import HybridCodec

FONT = "C:/Windows/Fonts/msyh.ttc"


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def main():
    data = json.loads((ROOT / "data" / "daily_chat.json").read_text(encoding="utf-8"))
    eng = DailyChat(size=24).fit(data)
    codec = HybridCodec(size=24)
    queries = ["你好呀", "你是谁", "我是小明", "谢谢", "我好难过", "再见"]
    S, gap = 150, 26
    lab_h = 92
    W = gap + len(queries) * (S + gap)
    H = 60 + S + lab_h + 30
    im = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.text((gap, 10), "日常对话：一句话 → 一张 RGBA 纹理 → 命中意图 → 回复", fill=(20, 20, 20), font=font(24))
    d.text((gap, 40), "每句话经确定性哈希投影变成一张纹理；纹理相似度决定命中哪个意图（零训练参数）",
           fill=(95, 95, 95), font=font(14))

    for i, q in enumerate(queries):
        x = gap + i * (S + gap)
        t = TextureLayer.from_text(q, codec).to_uint8()
        thumb = Image.fromarray(t[..., :3], "RGB").resize((S, S), Image.Resampling.NEAREST)
        im.paste(thumb, (x, 62))
        r = eng.reply(q)
        d.text((x, 62 + S + 6), q, fill=(25, 25, 25), font=font(17))
        d.text((x, 62 + S + 32), f"→ {r['intent']}  {r['score']:.2f}", fill=(60, 110, 170), font=font(14))
        ans = r["answer"][:12]
        d.text((x, 62 + S + 54), ans, fill=(90, 90, 90), font=font(12))

    out = ROOT / "experiments" / "textures" / "daily_chat_flow.png"
    im.save(out)
    print("saved:", out)


if __name__ == "__main__":
    main()
