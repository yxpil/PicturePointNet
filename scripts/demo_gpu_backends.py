"""End-to-end validation: run the real StatisticalQA retrieval on CPU vs old/new GPU APIs.

Proves the RGBA-texture retrieval pipeline produces identical top-k answers whether
the final dot product runs on CPU BLAS, OpenCV UMat/OpenCL (old API), or CuPy cuBLAS
(new API). This is the actual workload of PicturePointNet, not a synthetic benchmark.
"""
import sys
import json
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppn.qa_statistical import StatisticalQA

DATA = Path(__file__).resolve().parents[1] / "data" / "qa_pairs.json"
QUERIES = ["消费决策", "今天天气怎么样", "我心情有点低落", "推荐几首歌", "怎么学编程"]


def bench(fn, reps=10):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


def main():
    pairs = json.loads(DATA.read_text(encoding="utf-8"))["train"]
    engine = StatisticalQA(size=24).fit(pairs[:600])
    bank = np.stack(engine._qa_tex).astype(np.float32)

    # Precompute query vectors (deterministic encoding, same for all backends)
    from ppn.texture import TextureLayer
    vecs = np.stack([
        engine._flatten(TextureLayer.from_text(q, engine.codec, name="query").data)
        for q in QUERIES
    ]).astype(np.float32)

    norms = np.linalg.norm(bank, axis=1)[:, None] * np.linalg.norm(vecs, axis=1)[None, :] + 1e-8
    ref_scores = (bank @ vecs.T) / norms
    ref_idx = np.argsort(-ref_scores, axis=1)[:, :3]

    print("=" * 72)
    print("End-to-end QA retrieval: CPU vs GPU APIs (identical pipeline)")
    print("=" * 72)
    print(f"Bank: {bank.shape} | Queries: {vecs.shape} | top-3 each\n")

    # CPU (already computed)
    cpu_ms = bench(lambda: bank @ vecs.T)
    print(f"CPU BLAS (bank@queries): {cpu_ms:.3f} ms")

    # OpenCV UMat / OpenCL (old API)
    import cv2
    ub, uq = cv2.UMat(bank), cv2.UMat(vecs.T.copy())
    umat_ms = bench(lambda: cv2.gemm(ub, uq, 1.0, None, 0.0, None))
    umat_scores = cv2.gemm(ub, uq, 1.0, None, 0.0, None).get() / norms
    umat_idx = np.argsort(-umat_scores, axis=1)[:, :3]
    umat_match = float((umat_idx == ref_idx).mean())
    print(f"OpenCV UMat/OpenCL      : {umat_ms:.3f} ms | top3 agreement {umat_match:.1%}")

    # CuPy cuBLAS (new API) — compute only
    import cupy as cp
    bg, qg = cp.asarray(bank), cp.asarray(vecs.T.copy())
    ng = cp.asarray(norms)
    cp.cuda.Stream.null.synchronize()
    cupy_ms = bench(lambda: cp.dot(bg, qg))
    cp.cuda.Stream.null.synchronize()
    cupy_scores = cp.asnumpy(cp.dot(bg, qg) / ng)
    cupy_idx = np.argsort(-cupy_scores, axis=1)[:, :3]
    cupy_match = float((cupy_idx == ref_idx).mean())
    print(f"CuPy cuBLAS (compute)   : {cupy_ms:.3f} ms | top3 agreement {cupy_match:.1%}")

    print("\nSample results (CPU reference):")
    for i, q in enumerate(QUERIES):
        answers = [engine._answers[j][:30] for j in ref_idx[i]]
        print(f"  Q: {q}")
        print(f"     -> {answers}")

    out = Path(__file__).resolve().parents[1] / "experiments" / "gpu_e2e_results.json"
    out.write_text(json.dumps({
        "note": "Same StatisticalQA pipeline; only the final bank@query dot product backend changes.",
        "bank_shape": list(bank.shape), "queries": QUERIES,
        "cpu_ms": round(cpu_ms, 3), "opencv_umat_ms": round(umat_ms, 3),
        "cupy_compute_ms": round(cupy_ms, 3),
        "top3_agreement_opencv": umat_match, "top3_agreement_cupy": cupy_match,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
