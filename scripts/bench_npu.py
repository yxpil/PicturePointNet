"""NPU / CPU / OpenCV 后端在真实检索负载上的基准。

负载：800 条纹理指纹（每条 24x24x4=2304 维）× 查询向量点积，
这正是 StatisticalQA.retrieve 的核心操作。
刻意不测 NVIDIA GPU——本项目不使用本机 N 卡优势。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppn.backends import get_backend, list_backends

DIM, N = 2304, 800
rng = np.random.default_rng(42)
bank = rng.random((N, DIM)).astype(np.float32)
query = rng.random(DIM).astype(np.float32)


def bench(fn, reps=20):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return round((time.perf_counter() - t0) / reps * 1000, 3)


def main():
    print("可用后端:", [(b["backend"], b["device"], b["available"]) for b in list_backends()])
    results = {}

    # numpy 基线
    results["numpy/cpu"] = bench(lambda: bank @ query)

    # opencv
    try:
        cvbe = get_backend("opencv")
        results["opencv/cpu"] = bench(lambda: cvbe.concentrate(bank, query))
    except Exception as e:
        results["opencv/cpu"] = f"skip: {type(e).__name__}"

    # openvino NPU（真实 dim）
    try:
        ovbe = get_backend("openvino", dim=DIM, batch=16)
        out = ovbe.concentrate(bank, query)
        ref = bank @ query
        err = float(np.abs(out - ref).max())
        ms = bench(lambda: ovbe.concentrate(bank, query))
        results[f"openvino/{ovbe.device}"] = {"ms": ms, "max_abs_err": round(err, 5)}
    except Exception as e:
        results["openvino/npu"] = f"skip: {type(e).__name__}: {str(e)[:60]}"

    print("\n检索点积基准 (800 x 2304):")
    for k, v in results.items():
        print(f"  {k:20s} {v}")
    print("\n注：NPU 有调度开销，单条检索未必快于 CPU；")
    print("    优势在批量并发与持续推理，且不占用独立显卡。")


if __name__ == "__main__":
    main()
