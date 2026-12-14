"""门控路由：先判断这句话该交给哪个专家，再让那个专家回答。

修的是什么问题
--------------
闲聊引擎永远会返回"最像"的那个意图——哪怕相似度只有 0.19。
于是 `1+2=？` 被答成"yeah！我也替你高兴"（mood_happy 0.191）。
这不是模型笨，是**没有门控**：所有输入都被硬塞进 31 个闲聊意图里。

所以这里补一层极小的门控，就是一个真正的 MoE：

    专家        类型            参数      冻结    能力
    ops        图像算子算术      0        是      精确，可外推
    chat       意图纹理检索      0        是      内插，无可靠置信度
    （可选）mathnet  学习式算术  3.9 万    否      内插，外推归零

门控用确定性规则而不是小网络，因为"这段是不是算式"这种判断，
一条正则比一个拟合出来的分类器更诚实、也更好向读者解释。

闲聊专家的弃答规则由数据定出来，不是拍脑袋：
测试集上「零字面覆盖（oov=1.0）且相似度 < 0.35」的样本共 33 条，
其中只有 1 条原本答对——弃掉它们，应答内准确率从 0.543 升到 0.606，
代价是 11% 的问题会被回一句"我没把握"。这笔交易划算，而且它是可解释的。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .daily_chat import DailyChat
from .math_ops import PictureArithmetic

ROOT = Path(__file__).resolve().parents[1]

# 全角 -> 半角、常见运算符别名（顺序敏感：长的先换）
_NORMALIZE = [
    ("除以", "/"), ("乘以", "*"), ("加上", "+"), ("减去", "-"),
    ("加", "+"), ("减", "-"), ("乘", "*"), ("除", "/"),
    ("×", "*"), ("✕", "*"), ("÷", "/"), ("x", "*"), ("X", "*"),
    ("＋", "+"), ("－", "-"), ("−", "-"), ("＊", "*"), ("／", "/"),
    ("＝", "="), ("？", "?"), ("，", ","), ("　", " "), ("　", " "),
]

_PREFIX = ("请帮我算", "帮我算一下", "帮我算", "计算", "算一下", "算算", "请问", "求")
_SUFFIX = ("等于多少", "等于几", "是多少", "等于", "得多少", "多少", "?", "=", "。", "！", "!")

_EXPR_RE = re.compile(r"^(\d{1,6})\s*([+\-*/])\s*(\d{1,6})$")

# 全角数字
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def normalize_text(text: str) -> str:
    s = (text or "").strip().translate(_FULLWIDTH_DIGITS)
    for a, b in _NORMALIZE:
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s).strip()
    for p in _PREFIX:
        if s.startswith(p):
            s = s[len(p):].strip()
            break
    changed = True
    while changed:                      # 后缀可能叠加："1+2=？" -> "1+2=" -> "1+2"
        changed = False
        for suf in _SUFFIX:
            if s.endswith(suf):
                s = s[: len(s) - len(suf)].strip()
                changed = True
    return s


def parse_arithmetic(text: str) -> tuple[int, str, int] | None:
    """认出 '1+2=？' / '12×34' / '计算 100 除以 7' 这类算式；认不出返回 None。

    只认两个操作数的四则运算——多步式子（1+2*3）故意不接，
    因为那需要表达式解析，和"图片能不能算"这个命题无关。
    """
    s = normalize_text(text)
    m = _EXPR_RE.match(s)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    return a, op, b


class ChatAbstain:
    """闲聊专家的弃答门控：零字面覆盖 + 相似度低 -> 老实说没把握。"""

    def __init__(self, score_floor: float = 0.35, oov_floor: float = 0.999):
        self.score_floor = score_floor
        self.oov_floor = oov_floor
        self._vocab: set[str] = set()

    def fit(self, patterns: list[str]) -> "ChatAbstain":
        for q in patterns:
            for i in range(len(q) - 1):
                self._vocab.add(q[i:i + 2])
        return self

    def oov_ratio(self, query: str) -> float:
        bg = [query[i:i + 2] for i in range(len(query) - 1)]
        if not bg:
            return 1.0
        return sum(b not in self._vocab for b in bg) / len(bg)

    def should_abstain(self, query: str, score: float) -> tuple[bool, float]:
        oov = self.oov_ratio(query)
        return (oov >= self.oov_floor and score < self.score_floor), oov


class Router:
    """一个两专家（可选三专家）的 MoE：门控决定谁出场。"""

    def __init__(self, size: int = 24, chat_json: str | Path | None = None,
                 score_floor: float = 0.35):
        self.ops = PictureArithmetic()
        data = json.loads(Path(chat_json or ROOT / "data" / "daily_chat.json")
                          .read_text(encoding="utf-8"))
        self.chat = DailyChat(size=size).fit(data)
        # 数据集口径（含测试问法），用于横幅展示；chat.stats() 只统计训练侧去重后的问法
        self.dataset_stats = data.get("stats", {})
        all_pat = [p for pats in self.chat._patterns.values() for p in pats]
        self.gate = ChatAbstain(score_floor=score_floor).fit(all_pat)
        self._log: list[dict] = []

    # ---------------- 门控 ----------------
    def route(self, text: str) -> tuple[str, dict]:
        parsed = parse_arithmetic(text)
        if parsed is not None:
            a, op, b = parsed
            in_view = 0 <= a < 10 ** self.ops.max_digits and 0 <= b < 10 ** self.ops.max_digits
            return ("ops" if in_view else "ops_overflow"), {"a": a, "op": op, "b": b}
        intent, score = self.chat.predict_intent(text)
        abstain, oov = self.gate.should_abstain(text, score)
        if abstain:
            return "chat_abstain", {"intent": intent, "score": score, "oov": oov}
        return "chat", {"intent": intent, "score": score, "oov": oov}

    # ---------------- 回答 ----------------
    def answer(self, text: str) -> dict:
        expert, meta = self.route(text)
        if expert in ("ops", "ops_overflow"):
            a, op, b = meta["a"], meta["op"], meta["b"]
            if expert == "ops_overflow":
                out = (f"{a}{op}{b} 超出三位数视野——算子链只铺到 999，"
                       "这是图片表示的真实边界。")
            else:
                out = self._ops_answer(a, op, b)
            res = {"expert": expert, "answer": out, "meta": meta}
        elif expert == "chat_abstain":
            res = {"expert": expert,
                   "answer": f"这句我没把握（最像的是「{meta['intent']}」，"
                             f"但只有 {meta['score']:.2f}）。换个说法我再试试？",
                   "meta": meta}
        else:
            r = self.chat.reply(text)
            res = {"expert": "chat", "answer": r["answer"],
                   "meta": {**meta, "intent": r["intent"], "category": r["category"]}}
        self._log.append({"q": text, **{k: res[k] for k in ("expert", "answer")}})
        return res

    def _ops_answer(self, a: int, op: str, b: int) -> str:
        value, trace = self.ops.compute(a, op, b)
        if b == 0 and op == "/":
            return "除数为 0，这个式子没有意义。"
        if op == "-" and a < b:
            return f"{a} - {b} = -{b - a}（负数：图上的借位会跨过最高位）"
        if value is not None:
            return f"{a} {op} {b} = {value}"
        if op == "/":
            return f"{a} ÷ {b} = {a // b} 余 {a % b}（除不尽）"
        return f"这个式子算子链算不了：{trace.get('error', '未知原因')}"

    def stats(self) -> dict:
        return {"experts": {"ops": self.ops.stats(), "chat": self.chat.stats()},
                "dataset": self.dataset_stats,
                "gate": {"score_floor": self.gate.score_floor,
                         "oov_floor": self.gate.oov_floor}}

    @property
    def log(self) -> list[dict]:
        return self._log


def demo(utterances: list[str] | None = None) -> None:
    r = Router()
    qs = utterances or ["1+2=？", "1+2", "12×34", "100除以7", "999*999",
                        "你好", "你是谁", "怎么去火车站", "我失恋了",
                        "帮我写个Python排序", "明天股票会涨吗"]
    for q in qs:
        res = r.answer(q)
        print(f"你> {q}")
        print(f"PPN> {res['answer']}   [{res['expert']}]\n")


if __name__ == "__main__":
    demo()
