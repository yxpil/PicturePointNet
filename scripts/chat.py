"""日常对话 demo —— 直接跟 PicturePointNet 聊中文。

    python scripts/chat.py                    # 交互模式
    python scripts/chat.py "你好呀"            # 单句模式
    python scripts/chat.py "你好" "你是谁" "我是小明"   # 多句连测
    python scripts/chat.py --save-textures    # 顺便导出意图纹理图
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_engine(size=24):
    from ppn.daily_chat import DailyChat
    data = json.loads((ROOT / "data" / "daily_chat.json").read_text(encoding="utf-8"))
    return DailyChat(size=size).fit(data), data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("utterances", nargs="*", help="要说的中文句子（不填则进入交互模式）")
    ap.add_argument("--size", type=int, default=24)
    ap.add_argument("--save-textures", action="store_true")
    args = ap.parse_args()

    engine, data = load_engine(args.size)
    st = engine.stats()
    banner = (f"PicturePointNet 日常对话 [{st['n_intents']} 个意图 / "
              f"{st['n_patterns']} 种问法 / 0 训练参数]")

    if args.save_textures:
        from ppn.texture import TextureLayer
        from ppn.codec import HybridCodec
        import numpy as np
        out = ROOT / "experiments" / "textures"
        out.mkdir(parents=True, exist_ok=True)
        codec = HybridCodec(size=args.size)
        # 三个典型意图的纹理
        for it in ("greet", "who_are_you", "mood_sad"):
            pats = engine._patterns.get(it, [])[:1]
            if pats:
                TextureLayer.from_text(pats[0], codec).save(str(out / f"intent_{it}.bmp"))
        print(f"[chat] 意图纹理已导出到 {out}\n")

    if args.utterances:
        print(banner)
        for q in args.utterances:
            r = engine.reply(q)
            print(f"你> {q}")
            print(f"PPN> {r['answer']}   [{r['intent']} · {r['score']:.3f}]\n")
        return

    print(banner)
    print("输入中文回车对话，输入 q 退出。\n")
    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"q", "quit", "exit", "退出"}:
            break
        if not q:
            continue
        r = engine.reply(q)
        print(f"PPN> {r['answer']}   [{r['intent']} · {r['score']:.3f}]\n")


if __name__ == "__main__":
    main()
