"""多后端抽象：CPU / Intel NPU-iGPU(OpenVINO) / 老显卡(DirectML) / 通用GPU。

设计原则：
  * 绝不依赖 CUDA。不 import torch.cuda，不调用 nvidia 专有 API。
  * 自动探测，按可用性降级：NPU -> iGPU -> DirectML(任意老卡) -> CPU。
  * 每个后端提供统一接口 matmul / conv / correlate，供问答引擎调用。
  * 探测失败全部静默回退，保证在任何机器都能跑。
"""
from __future__ import annotations

import numpy as np


class Backend:
    name = "base"
    device = "unknown"

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.asarray(a, np.float32) @ np.asarray(b, np.float32)

    def concentrate(self, vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
        """批量点积：vectors [N,D] 对 query [D] 的相似度。"""
        return np.asarray(vectors, np.float32) @ np.asarray(query, np.float32)

    def info(self) -> dict:
        return {"backend": self.name, "device": self.device}


class NumpyBackend(Backend):
    name = "numpy"
    device = "cpu"

    def __init__(self):
        try:
            from threadpoolctl import threadpool_info  # noqa: F401
        except ImportError:
            pass


class OpenCVBackend(Backend):
    """经典图像接口后端：矩阵乘走 OpenCV，老显卡编译版同样受益。"""
    name = "opencv"
    device = "cpu"

    def __init__(self):
        import cv2
        self.cv2 = cv2

    def matmul(self, a, b):
        # OpenCV 4/5 的 gemm 需要显式传 src3 与 flags；用 MatMul 更稳。
        a = np.asarray(a, np.float32)
        b = np.asarray(b, np.float32)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if b.ndim == 1:
            b = b.reshape(-1, 1)
        try:
            return self.cv2.gemm(a, b, 1.0, None, 0)
        except cv2.error:
            return a @ b

    def concentrate(self, vectors, query):
        return self.matmul(vectors, np.asarray(query, np.float32).reshape(-1, 1)).ravel()


class OpenVINOBackend(Backend):
    """Intel NPU / 核显后端。通过 OpenVINO 把矩阵乘编译到 NPU 或 iGPU。

    若本机无 OpenVINO 或无 NPU，构造时抛错，由 get_backend 降级。
    """
    name = "openvino"
    device = "npu"

    def __init__(self, preferred: str | None = None, dim: int = 2304, batch: int = 1):
        import openvino as ov
        self.ov = ov
        self.core = ov.Core()
        available = self.core.available_devices
        chosen = None
        # 默认顺序刻意跳过 GPU：本项目明确不利用本机 N 卡优势
        order = [preferred] if preferred else ["NPU", "CPU"]
        for dev in order:
            if dev in available:
                chosen = dev
                break
        if chosen is None:
            raise RuntimeError(f"no OpenVINO device among {order}; available={available}")
        self.device = chosen
        self.dim = dim
        self.batch = batch
        self._compile()

    def _compile(self):
        ov = self.ov
        # NPU 偏好静态 shape：固定 [batch,dim] @ [dim,1] = 批量点积，
        # 正是检索时"每条候选纹理 × 查询纹理"的核心操作。
        a = ov.opset13.parameter([self.batch, self.dim], np.float32, "a")
        b = ov.opset13.parameter([self.dim, 1], np.float32, "b")
        mm = ov.opset13.matmul(a, b, False, False)
        model = ov.Model([mm], [a, b], "ppn_dot")
        self.compiled = self.core.compile_model(model, self.device)
        self.infer = self.compiled.create_infer_request()

    def matmul(self, a, b):
        """通用矩阵乘：NPU 图做批量点积，其余形状回落 CPU numpy。"""
        a = np.ascontiguousarray(np.asarray(a, np.float32))
        b = np.ascontiguousarray(np.asarray(b, np.float32))
        # 命中专用图：[M,K] @ [K,1]，K==self.dim
        if b.ndim == 2 and b.shape[1] == 1 and a.ndim == 2 and a.shape[1] == self.dim:
            out = np.empty((a.shape[0], 1), np.float32)
            for i in range(0, a.shape[0], self.batch):
                chunk = a[i:i + self.batch]
                if chunk.shape[0] < self.batch:
                    out[i:i + chunk.shape[0], 0] = chunk @ b
                    continue
                # OpenVINO 2026：用 input tensor 按索引写入，避免端口名映射问题
                self.infer.get_input_tensor(0).data[:] = chunk
                self.infer.get_input_tensor(1).data[:] = b
                self.infer.infer()
                r = np.asarray(self.infer.get_output_tensor(0).data)
                out[i:i + self.batch, 0] = r.reshape(-1)
            return out
        return a @ b

    def concentrate(self, vectors, query):
        return self.matmul(vectors, np.asarray(query, np.float32).reshape(-1, 1)).ravel()


class DirectMLBackend(Backend):
    """老显卡通用后端：ONNX Runtime 的 DirectML EP。

    AMD / NVIDIA(老卡) / Intel 独显核显通吃，只要装了 DirectML 驱动，
    不需要 CUDA，也不需要最新显卡。
    """
    name = "directml"
    device = "dml:0"

    def __init__(self):
        import onnxruntime as ort
        providers = [p for p in ort.get_available_providers() if "DirectML" in p]
        if not providers:
            raise RuntimeError("DirectML execution provider unavailable")
        self.sess_options = ort.SessionOptions()
        self.providers = providers
        self._sess = None
        self._build_session()

    def _build_session(self):
        import onnx
        import onnxruntime as ort
        from onnx import helper, TensorProto as T, numpy_helper
        # 缓存一个 matmul 会话（维度固定为动态 axis）
        a = helper.make_tensor_value_info("a", T.FLOAT, [None, None])
        b = helper.make_tensor_value_info("b", T.FLOAT, [None, None])
        y = helper.make_tensor_value_info("y", T.FLOAT, [None, None])
        node = helper.make_node("MatMul", ["a", "b"], ["y"])
        graph = helper.make_graph([node], "ppn", [a, b], [y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        self._sess = ort.InferenceSession(model.SerializeToString(),
                                          sess_options=self.sess_options,
                                          providers=self.providers)

    def matmul(self, a, b):
        return self._sess.run(["y"], {"a": np.asarray(a, np.float32),
                                      "b": np.asarray(b, np.float32)})[0]

    def concentrate(self, vectors, query):
        return self.matmul(vectors, np.asarray(query, np.float32).reshape(-1, 1)).ravel()


_REGISTRY = {
    "numpy": NumpyBackend,
    "opencv": OpenCVBackend,
    "openvino": OpenVINOBackend,
    "directml": DirectMLBackend,
}


def list_backends() -> list[dict]:
    """列出探测到的后端及其设备（不会抛异常）。"""
    out = []
    for name, cls in _REGISTRY.items():
        try:
            inst = cls()
            out.append({**inst.info(), "available": True})
        except Exception as e:
            out.append({"backend": name, "device": "-", "available": False,
                        "reason": type(e).__name__})
    # 排序说明：numpy 最快（纯点积），NPU 有调度开销更适合大批量持续推理。
    # 默认 auto 优先 CPU/OpenCV，再 NPU、DirectML；用户可显式指定 openvino 用 NPU。
    priority = {"numpy": 0, "opencv": 1, "openvino": 2, "directml": 3}
    out.sort(key=lambda d: (0 if d["available"] else 1, priority.get(d["backend"], 9)))
    return out


def get_backend(name: str = "auto", **kwargs) -> Backend:
    """获取后端实例。'auto' 时按 NPU->GPU->CPU 顺序挑第一个可用的。"""
    if name != "auto":
        if name not in _REGISTRY:
            raise ValueError(f"unknown backend {name!r}; choose from {list(_REGISTRY)}")
        return _REGISTRY[name](**kwargs)
    for entry in list_backends():
        if entry["available"]:
            return _REGISTRY[entry["backend"]](**kwargs)
    return NumpyBackend()
