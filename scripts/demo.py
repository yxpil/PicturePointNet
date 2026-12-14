"""交互式问答 demo：命令行里直接跟 PicturePointNet 聊天。

用法：
    python scripts/demo.py                 # 纯统计引擎
    python scripts/demo.py --engine hybrid # 混合引擎
    python scripts/demo.py --save-textures # 顺便导出一层网络对应的图片
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["stat", "hybrid"], default="stat")
    ap.add_argument("--size", type=int, default=24)
    ap.add_argument("--save-textures", action="store_true")
    args = ap.parse_args()

    data = json.loads((ROOT / "data" / "qa_pairs.json").read_text(encoding="utf-8"))
    train = data["train"][:600]

    if args.engine == "stat":
        from ppn.qa_statistical import StatisticalQA
        engine = StatisticalQA(size=args.size).fit(train)
    else:
        from ppn.qa_hybrid import HybridQA
        engine = HybridQA(size=args.size).fit(train, epochs=8)

    print(f"\nPicturePointNet demo [{engine.stats()['engine']}]")
    print("输入问题回车，输入 q 退出。\n")

    if args.save_textures:
        from ppn.texture import TextureLayer
        from ppn.codec import HybridCodec
        out = ROOT / "experiments" / "textures"
        out.mkdir(parents=True, exist_ok=True)
        sample = train[0]["q"]
        tex = TextureLayer.from_text(sample, HybridCodec(size=args.size))
        tex.save(str(out / "layer_input.png"))
        print(f"[demo] saved texture -> {out/'layer_input.png'}\n")

    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"q", "quit", "exit"}:
            break
        if not q:
            continue
        res = engine.retrieve(q, topk=1)
        if res:
            print(f"PPN> {res[0]['answer']}  (score={res[0]['score']:.3f}, "
                  f"命中纹理#{res[0]['meta'].get('topic','?')})")
        else:
            print("PPN> (无匹配)")


if __name__ == "__main__":
    main()
