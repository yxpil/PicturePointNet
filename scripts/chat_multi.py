"""多领域对话 demo：先识别领域，再在该领域里检索相似问法的回答。

    python scripts/chat_multi.py                       # 交互模式（零参数：颜色关系指纹）
    python scripts/chat_multi.py "最近总是头晕" "我想退货"  # 批量试
    python scripts/chat_multi.py --net                 # 用训练好的每像素小网络路由
    python scripts/chat_multi.py --layered             # 用训练好的多层图片网络路由（每层一张 RGBA 图）
    python scripts/chat_multi.py --stack               # 用图片层抽象栈（前馈 + 池化 + 前馈）路由
    python scripts/chat_multi.py --conv                # 用卷积 / n-gram 图片网络路由（v0.9）
    python scripts/chat_multi.py --attn                # 用稀疏注意力图片网络路由（v0.10）
    python scripts/chat_multi.py --big                 # 用 32×32 大图最佳模型路由（1 层 n-gram，v0.12）
    python scripts/chat_multi.py --big-deep            # 用 32×32 5 层深层图片栈路由（v0.12）
    python scripts/chat_multi.py --top 3               # 打印 top-3 领域分数

数据：data/multi_dialogue.json（7 领域 × 500 训练 / 120 测试）
  elder 养老 / ecommerce 电商客服 / psychology 心理 / medical 医疗
  travel 旅游 / encyclopedia 百科 / daily_chat 自建日常
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppn.codec import HybridCodec
from ppn.conv_cnn import ConvPictureNet
from ppn.layered_net import LayeredPixelNet
from ppn.picture_layers import PictureStack
from ppn.pixel_net import PixelColorRetriever, PixelNet
from ppn.sparse_attention import AttentionPictureNet

DOM_NAME = {"elder": "养老", "ecommerce": "电商客服", "psychology": "心理", "medical": "医疗",
            "travel": "旅游", "encyclopedia": "百科", "daily_chat": "自建日常"}


def load(net_path: Path | None, cls=PixelNet):
    data = json.loads((ROOT / "data" / "multi_dialogue.json").read_text(encoding="utf-8"))
    ret = PixelColorRetriever(size=16).fit(data)
    net = None
    if net_path and net_path.exists():
        if cls == "auto":
            d = np.load(net_path)
            net = (ConvPictureNet.load(net_path) if "in_ch" in d.files
                   else PictureStack.load(net_path))
        else:
            net = cls.load(net_path)
    return ret, net


def answer_one(ret: PixelColorRetriever, net: PixelNet | None, q: str, topk: int = 3) -> None:
    ranked = ret.score_domains(q, mode="fusion")
    if net is not None:
        codec = HybridCodec(size=getattr(net, "size", ret.size))
        x = codec.encode(q).astype(np.float32)[None]
        probs = net.proba(x)[0]
        order = np.argsort(-probs)
        dom = ret.domains[int(order[0])]
        conf = float(probs[order[0]])
        res = ret.reply(q, domain=dom)
        tag = type(net).__name__
        route = f"{DOM_NAME.get(dom, dom)} {conf:.2f} [{tag}]"
    else:
        dom, score = ranked[0]
        res = ret.reply(q, mode="fusion", domain=dom)
        route = f"{DOM_NAME.get(dom, dom)} {score:.2f} [零参数]"
    tops = " | ".join(f"{DOM_NAME.get(d, d)} {s:.2f}" for d, s in ranked[:topk])
    print(f"你> {q}")
    print(f"PPN> {res['answer']}")
    print(f"     → 领域: {route}   top{topk}: {tops}")
    print(f"     → 匹配训练问法: {res['match_q'][:46]}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("utterances", nargs="*", help="中文句子（不填则交互）")
    ap.add_argument("--net", action="store_true", help="用训练好的像素小网络做领域路由")
    ap.add_argument("--layered", action="store_true", help="用训练好的多层图片网络做领域路由")
    ap.add_argument("--stack", action="store_true", help="用图片层抽象栈（前馈+池化）做领域路由")
    ap.add_argument("--conv", action="store_true", help="用卷积/ n-gram 图片网络做领域路由")
    ap.add_argument("--attn", action="store_true", help="用稀疏注意力图片网络做领域路由")
    ap.add_argument("--big", action="store_true", help="用 32×32 大图最佳模型（1 层 n-gram）做领域路由")
    ap.add_argument("--big-deep", action="store_true", help="用 32×32 5 层深层图片栈做领域路由")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    net_path, cls = None, PixelNet
    if args.big_deep:
        net_path, cls = ROOT / "experiments" / "big_deep_model.npz", PictureStack
    elif args.big:
        net_path, cls = ROOT / "experiments" / "big_picture_model.npz", PictureStack
    elif args.attn:
        net_path, cls = ROOT / "experiments" / "attention_stack_model.npz", AttentionPictureNet
    elif args.conv:
        net_path, cls = ROOT / "experiments" / "conv_stack_model.npz", "auto"
    elif args.stack:
        net_path, cls = ROOT / "experiments" / "picture_stack_model.npz", PictureStack
    elif args.layered:
        net_path, cls = ROOT / "experiments" / "layered_net_model.npz", LayeredPixelNet
    elif args.net:
        net_path = ROOT / "experiments" / "pixel_net_model.npz"
    ret, net = load(net_path, cls)
    ds = ret.stats()
    if isinstance(net, LayeredPixelNet):
        route_txt = f"{net.depth} 层图片网络 {net.n_params:,} 参数（每层一张 16×16 RGBA 图）"
    elif isinstance(net, PictureStack):
        if net.size != 16:
            route_txt = (f"大图多层图片栈 {len(net.layers)} 层 {net.n_params:,} 参数"
                         f"（每层一张 {net.size}×{net.size} RGBA 图：{net.describe()}）")
        elif any(l.kind in ("conv", "ngram") for l in net.layers):
            route_txt = (f"卷积/n-gram 图片栈 {len(net.layers)} 层 {net.n_params:,} 参数"
                         f"（{net.describe()}）")
        else:
            route_txt = f"图片层栈 {len(net.layers)} 层 {net.n_params:,} 参数（前馈 + 池化，每层一张图）"
    elif isinstance(net, ConvPictureNet):
        route_txt = f"多通道卷积图片网络 {len(net.layers)} 层 {net.n_params:,} 参数（{net.describe()}）"
    elif isinstance(net, AttentionPictureNet):
        nh = sum(len(l.heads) for l in net.layers)
        route_txt = (f"稀疏注意力图片网络 {len(net.layers)} 层 {nh} 个头 {net.n_params} 参数"
                     f"（{net.describe()}）")
    elif net is not None:
        route_txt = f"每像素小网络 {net.n_params:,} 参数"
    else:
        route_txt = "零参数 颜色关系检索"
    print(f"PicturePointNet 多领域对话（{ds['n_domains']} 领域 / {ds['n_train']} 条训练问答）  路由: {route_txt}")
    print("输入中文回车，输入 q 退出。\n")

    if args.utterances:
        for q in args.utterances:
            answer_one(ret, net, q, args.top)
        return
    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("q", "quit", "exit"):
            break
        if not q:
            continue
        answer_one(ret, net, q, args.top)


if __name__ == "__main__":
    main()
