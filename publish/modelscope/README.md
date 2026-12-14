---
library_name: picturepointnet
license: apache-2.0
tags:
  - question-answering
  - image-processing
  - npu
  - cpu
  - zero-cuda
  - statistics
datasets:
  - xuanxixue/HANA
---

# PicturePointNet

每一层神经网络都是一层图片：用 RGB、明度、透明度描述像素与像素之间的关系，用经典图像算子替代可微分层，在 CPU / NPU / 老显卡上运行。

## 一句话原理

文本 → 确定性 RGBA 纹理（Count-Min Sketch 哈希投影）→ 纹理化层（像素=神经元，明度=权重，alpha=门控）→ 图像相关匹配 → 答案。零 CUDA、零 NVIDIA 专有依赖。

## 使用

```python
from ppn.qa_statistical import StatisticalQA

qa = StatisticalQA(size=24)
qa.fit(qa_pairs)          # HANA 问答对
print(qa.answer("今天天气不错"))
```

## 硬件支持

- CPU：numpy 实现，任何机器可跑
- Intel NPU / 核显：OpenVINO 后端
- 老显卡（AMD / NVIDIA 老卡 / Intel）：ONNX Runtime DirectML 后端
- 自动降级：`get_backend("auto")` 依次探测，失败回退 CPU

## 实验结果

见 `experiments/results.json`。两套引擎（纯统计 / 混合纹理读出）在相同 HANA 数据上的对比。

## 引用

若使用本项目，请注明：PicturePointNet, Yxpilow, 2026. Apache-2.0.
