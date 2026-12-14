"""日常对话 demo —— 直接跟 PicturePointNet 聊中文，顺带算数。

    python scripts/chat.py                    # 交互模式（带门控）
    python scripts/chat.py "你好呀"            # 单句模式
    python scripts/chat.py "1+2=？" "你好"     # 多句连测，看门控怎么分派
    python scripts/chat.py --no-route          # 关掉门控，只用闲聊专家
    python scripts/chat.py --save-textures     # 顺便导出意图纹理图
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_engine(size=24, route=True):
    """route=True 时加载门控 + 多专家；否则只加载闲聊专家。"""
    if route:
        from ppn.router import Router
        return Router(size=size, chat_json=ROOT / "data" / "daily_chat.json")
    from ppn.daily_chat import DailyChat
    data = json.loads((ROOT / "data" / "daily_chat.json").read_text(encoding="utf-8"))
    return DailyChat(size=size).fit(data)


def banner_of(engine, routed: bool) -> str:
    if routed:
        st = engine.stats()
        ds = st.get("dataset") or {}
        return (f"PicturePointNet 对话（门控 + 2 专家）  "
                f"ops: 图像算子算术 0 参数·可外推  |  "
                f"chat: {ds.get('n_intents', 0)} 个意图 / {ds.get('n_patterns', 0)} 种问法 / "
                f"{ds.get('n_responses', 0)} 条回复 / 0 参数")
    st = engine.stats()
    return (f"PicturePointNet 日常对话 [{st['n_intents']} 个意图 / "
            f"{st['n_patterns']} 种问法 / 0 训练参数]")


def say(engine, routed: bool, q: str) -> None:
    print(f"你> {q}")
    if routed:
        res = engine.answer(q)
        print(f"PPN> {res['answer']}   [{res['expert']}]\n")
    else:
        r = engine.reply(q)
        print(f"PPN> {r['answer']}   [{r['intent']} · {r['score']:.3f}]\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("utterances", nargs="*", help="要说的中文句子（不填则进入交互模式）")
    ap.add_argument("--size", type=int, default=24)
    ap.add_argument("--no-route", action="store_true", help="关闭门控，只走闲聊专家")
    ap.add_argument("--save-textures", action="store_true")
    args = ap.parse_args()

    routed = not args.no_route
    engine = load_engine(args.size, route=routed)

    if args.save_textures:
        from ppn.codec import HybridCodec
        from ppn.texture import TextureLayer
        out = ROOT / "experiments" / "textures"
        out.mkdir(parents=True, exist_ok=True)
        codec = HybridCodec(size=args.size)
        chat = engine.chat if routed else engine
        for it in ("greet", "who_are_you", "mood_sad"):
            pats = chat._patterns.get(it, [])[:1]
            if pats:
                TextureLayer.from_text(pats[0], codec).save(str(out / f"intent_{it}.bmp"))
        print(f"[chat] 意图纹理已导出到 {out}\n")

    print(banner_of(engine, routed))
    if routed:
        print("输入中文或算式回车，输入 q 退出。算式走 ops 专家，闲聊走 chat 专家。\n")
    else:
        print("输入中文回车对话，输入 q 退出。\n")

    if args.utterances:
        for q in args.utterances:
            say(engine, routed, q)
        return

    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"q", "quit", "exit", "退出"}:
            break
        if not q:
            continue
        say(engine, routed, q)


if __name__ == "__main__":
    main()
