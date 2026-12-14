"""NPU 大批量基准：找到 NPU 真正划算的规模区间。

之前 bench_npu.py 测的是"单条查询 × 大库"的点积（[N,D]@[D,1]），
NPU 因调度开销吃亏。本脚本测 NPU 的主场：
  1) 不同 batch 的单次推理延迟与吞吐（找调度开销被摊薄的拐点）
  2) 大矩阵乘 [M,D] @ [D,Q]（并发检索：多条查询同时打分）
  3) 与 CPU(numpy BLAS) / OpenCV 的同负载对比

刻意不使用 NVIDIA GPU（用户要求避免 N 卡优势）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openvino as ov

DIM = 2304  # 24x24x4 纹理展平维度


def compile_matmul(core, device, m: int, k: int, n: int):
    """编译静态 shape 矩阵乘 [m,k] @ [k,n] -> [m,n]。"""
    a = ov.opset13.parameter([m, k], np.float32, "a")
    b = ov.opset13.parameter([k, n], np.float32, "b")
    mm = ov.opset13.matmul(a, b, False, False)
    model = ov.Model([mm], [a, b], f"ppn_mm_{m}_{k}_{n}")
    return core.compile_model(model, device).create_infer_request()


def bench_fn(fn, reps=10):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ms = (time.perf_counter() - t0) / reps * 1000
    return ms


def main():
    core = ov.Core()
    dev = "NPU" if "NPU" in core.available_devices else "CPU"
    print(f"device={dev}  OpenVINO={ov.__version__}")
    print(f"available={core.available_devices}\n")

    rng = np.random.default_rng(7)

    # ---- 测试 1：不同批量点积 [batch,DIM] @ [DIM,1]，库规模固定 800 ----
    print("=== 测试1: 批量点积 [batch,2304] @ [2304,1]（摊薄调度开销） ===")
    lib = rng.random((800, DIM)).astype(np.float32)
    q = rng.random((DIM, 1)).astype(np.float32)
    for batch in [1, 16, 64, 256, 800]:
        try:
            req = compile_matmul(core, dev, batch, DIM, 1)
            req.get_input_tensor(0).data[:] = lib[:batch]
            req.get_input_tensor(1).data[:] = q
            req.infer()
            out = np.asarray(req.get_output_tensor(0).data).copy()

            def run():
                req.get_input_tensor(0).data[:] = lib[:batch]
                req.infer()

            reps = max(5, int(2000 / max(batch, 1)))
            ms = bench_fn(run, reps=reps)
            gflops = (2 * batch * DIM) / (ms * 1e-3) / 1e9
            correct = np.allclose(out.ravel(), (lib[:batch] @ q).ravel(), atol=0.5)
            print(f"  batch={batch:4d}  {ms:8.3f} ms  {gflops:8.4f} GFLOPS  ok={correct}")
        except Exception as e:
            print(f"  batch={batch:4d}  FAIL {type(e).__name__}: {str(e)[:50]}")

    # ---- 测试 2：并发检索 大矩阵乘 [M,DIM] @ [DIM,Q] ----
    print("\n=== 测试2: 并发检索 [M,2304] @ [2304,Q]（NPU 主场） ===")
    for m, qn in [(512, 8), (1024, 16), (2048, 16), (4096, 8)]:
        A = rng.random((m, DIM)).astype(np.float32)
        B = rng.random((DIM, qn)).astype(np.float32)
        try:
            req = compile_matmul(core, dev, m, DIM, qn)
            req.get_input_tensor(0).data[:] = A
            req.get_input_tensor(1).data[:] = B
            req.infer()
            npu_out = np.asarray(req.get_output_tensor(0).data).copy()

            def npu_run():
                req.get_input_tensor(0).data[:] = A
                req.infer()

            npu_ms = bench_fn(npu_run, reps=8)
            cpu_ms = bench_fn(lambda: A @ B, reps=8)

            err = float(np.abs(npu_out - A @ B).max())
            npu_gf = (2 * m * DIM * qn) / (npu_ms * 1e-3) / 1e9
            cpu_gf = (2 * m * DIM * qn) / (cpu_ms * 1e-3) / 1e9
            print(f"  M={m:5d} Q={qn:3d} | NPU {npu_ms:8.3f}ms {npu_gf:7.3f}GF "
                  f"| CPU {cpu_ms:8.3f}ms {cpu_gf:7.3f}GF | err={err:.4f} "
                  f"| NPU/CPU={npu_ms/cpu_ms:.2f}x")
        except Exception as e:
            print(f"  M={m:5d} Q={qn:3d} FAIL {type(e).__name__}: {str(e)[:50]}")

    print("\n注：NPU 用 FP16，误差来自精度；小 batch 调度开销大，")
    print("    batch 越大越能摊薄。结论写回 results.json。")


if __name__ == "__main__":
    main()
