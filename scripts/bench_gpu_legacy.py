"""Legacy GPU APIs benchmark: PyOpenCL custom kernel + ONNX Runtime DirectML.

These APIs predate CUDA / are vendor-neutral (DirectML works on any D3D12 GPU),
which is the point of this project: relation operators should run on old hardware.
Workload: [M, 2304] @ [2304, Q], float32.
"""
import time
import numpy as np
import pyopencl as cl

DIM = 2304
CASES = [(512, 8), (1024, 16), (2048, 16), (4096, 8)]
REPS = 4

KERNEL = """
__kernel void matmul(
    __global const float* A, __global const float* B, __global float* C,
    const int M, const int N, const int K)
{
    int row = get_global_id(0);
    int col = get_global_id(1);
    if (row >= M || col >= K) return;
    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * K + col];
    C[row * K + col] = sum;
}
"""


def bench(fn, reps=REPS):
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
    print("Legacy GPU API benchmark — PyOpenCL kernel + DirectML")
    print("=" * 78)

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    dev = ctx.devices[0]
    print("OpenCL device:", dev.name, "| units:", dev.max_compute_units)
    prg = cl.Program(ctx, KERNEL).build()

    # DirectML session
    try:
        import onnx
        import onnxruntime as ort
        from onnx import helper, TensorProto
        print("ONNXRuntime providers:", ort.get_available_providers())
        has_dml = "DmlExecutionProvider" in ort.get_available_providers()
    except Exception as e:
        print("ORT init failed:", type(e).__name__, str(e)[:120])
        has_dml = False

    results = []
    for M, Q in CASES:
        A, B = make_data(M, Q)
        ref = A @ B
        row = {"M": M, "Q": Q}

        # CPU BLAS reference
        row["cpu_ms"] = round(bench(lambda: A @ B), 3)

        # --- PyOpenCL custom kernel (full: H2D + compute + D2H) ---
        mf = cl.mem_flags
        a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=A)
        b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=B)
        c_buf = cl.Buffer(ctx, mf.WRITE_ONLY, size=M * Q * 4)
        out = np.empty((M, Q), np.float32)

        def run_cl():
            prg.matmul(queue, (M, Q), None, a_buf, b_buf, c_buf,
                       np.int32(M), np.int32(DIM), np.int32(Q))
            cl.enqueue_copy(queue, out, c_buf).wait()

        row["pyopencl_full_ms"] = round(bench(run_cl), 3)
        row["pyopencl_err"] = round(float(np.abs(out - ref).max()), 5)
        # compute-only: launch kernel many times without copy
        row["pyopencl_compute_ms"] = round(bench(
            lambda: prg.matmul(queue, (M, Q), None, a_buf, b_buf, c_buf,
                               np.int32(M), np.int32(DIM), np.int32(Q))), 3)

        # --- DirectML via ONNX Runtime ---
        if has_dml:
            graph = helper.make_graph([
                helper.make_node("MatMul", ["A", "B"], ["C"])
            ], "mm",
                [helper.make_tensor_value_info("A", TensorProto.FLOAT, [M, DIM]),
                 helper.make_tensor_value_info("B", TensorProto.FLOAT, [DIM, Q])],
                [helper.make_tensor_value_info("C", TensorProto.FLOAT, [M, Q])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 13  # ORT 1.24 supports up to IR v13
            sess = ort.InferenceSession(model.SerializeToString(),
                                        providers=["DmlExecutionProvider"])
            fd = {"A": A, "B": B}
            sess.run(None, fd)  # warmup
            row["directml_full_ms"] = round(bench(lambda: sess.run(None, fd)), 3)
            dml_out = sess.run(None, fd)[0]
            row["directml_err"] = round(float(np.abs(dml_out - ref).max()), 5)
        results.append(row)

        print(f"\nM={M} Q={Q}")
        print(f"  CPU BLAS             {row['cpu_ms']:8.3f} ms")
        print(f"  PyOpenCL full        {row['pyopencl_full_ms']:8.3f} ms (err {row['pyopencl_err']})")
        print(f"  PyOpenCL compute     {row['pyopencl_compute_ms']:8.3f} ms")
        if "directml_full_ms" in row:
            print(f"  DirectML (ORT)       {row['directml_full_ms']:8.3f} ms (err {row['directml_err']})")

    import json
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "experiments" / "gpu_legacy_results.json"
    out.write_text(json.dumps({
        "device": dev.name,
        "opencl_platform": ctx.platforms[0].name if hasattr(ctx, "platforms") else "NVIDIA CUDA",
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
