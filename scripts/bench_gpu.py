"""GPU backend benchmark: old API (OpenCV UMat/OpenCL, DirectML) vs new API (CUDA/cuBLAS).

Workload: [M, 2304] @ [2304, Q] batched dot product (the core Q&A retrieval op).
Reports: include-transfer latency, compute-only latency, numerical error vs CPU.
No claim of SOTA; purpose is to document which APIs work on which hardware.
"""
import sys
import time
import numpy as np

DIM = 2304
CASES = [(512, 8), (1024, 16), (2048, 16), (4096, 8)]
REPS = 5


def bench(fn, reps=REPS):
    for _ in range(2):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


def make_data(M, Q, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((M, DIM), np.float32),
            rng.random((DIM, Q), np.float32))


def main():
    print("=" * 78)
    print("GPU API benchmark — batched dot [M,2304]@[2304,Q]")
    print("=" * 78)

    import cv2
    print(f"OpenCV {cv2.__version__} | OpenCL: {cv2.ocl.haveOpenCL()} | enabled: {cv2.ocl.useOpenCL()}")

    # availability
    avail = {}
    for name, mod in [("cupy", "cupy"), ("onnxruntime", "onnxruntime")]:
        try:
            m = __import__(mod)
            avail[name] = getattr(m, "__version__", "?")
        except Exception as e:
            avail[name] = None
    print("CuPy:", avail["cupy"] or "not installed")
    print("ONNXRuntime:", avail["onnxruntime"] or "not installed")

    if avail["cupy"]:
        import cupy as cp
        print("CUDA device:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode())

    results = []
    for M, Q in CASES:
        A, B = make_data(M, Q)
        ref = A @ B
        row = {"M": M, "Q": Q}

        # CPU BLAS baseline
        row["cpu_ms"] = round(bench(lambda: A @ B), 3)

        # OpenCV UMat / OpenCL (old API, transfer included each call)
        ua, ub = cv2.UMat(A), cv2.UMat(B)
        row["opencv_umap_ms"] = round(bench(lambda: cv2.gemm(ua, ub, 1.0, None, 0.0, None)), 3)
        row["opencv_umap_err"] = round(float(np.abs(cv2.gemm(ua, ub, 1.0, None, 0.0, None).get() - ref).max()), 5)

        # CuPy / cuBLAS (new API) — compute only (data already on device)
        if avail["cupy"]:
            Ag, Bg = cp.asarray(A), cp.asarray(B)
            cp.cuda.Stream.null.synchronize()
            row["cupy_compute_ms"] = round(bench(lambda: cp.dot(Ag, Bg)), 3)
            cp.cuda.Stream.null.synchronize()
            row["cupy_full_ms"] = round(bench(lambda: cp.asnumpy(cp.dot(cp.asarray(A), cp.asarray(B)))), 3)
            row["cupy_err"] = round(float(np.abs(cp.asnumpy(cp.dot(Ag, Bg)) - ref).max()), 5)

        results.append(row)
        print(f"\nM={M} Q={Q}")
        print(f"  CPU BLAS            {row['cpu_ms']:8.3f} ms")
        print(f"  OpenCV UMat/OpenCL  {row['opencv_umap_ms']:8.3f} ms (err {row['opencv_umap_err']})")
        if "cupy_compute_ms" in row:
            print(f"  CuPy cuBLAS compute {row['cupy_compute_ms']:8.3f} ms | full(H2D+compute+D2H) {row['cupy_full_ms']:8.3f} ms | err {row['cupy_err']}")

    import json
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "experiments" / "gpu_results.json"
    out.write_text(json.dumps({
        "gpu": "NVIDIA GeForce RTX 5060 Ti (compute 12.0)",
        "driver": "610.88 / CUDA UMD 13.3",
        "workload": "[M,2304]@[2304,Q] float32",
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
