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
  - old-gpu
  - directml
datasets:
  - xuanxixue/HANA
---

# PicturePointNet

**每一层神经网络都是一层图片。** 用 RGB、明度、透明度描述像素与像素之间的关系，用几十年前的经典图像算子替代可微分层——在 CPU、Intel NPU、老显卡上都能跑，不依赖任何 NVIDIA 专有 API。

> 概念验证项目，非 SOTA。代码与全部实验数据 Apache-2.0 开源。

## 纹理可视化：文字与权重都是图片

文本经确定性哈希投影变成 RGBA 纹理——像素是神经元，RGB 是特征通道，明度是权重幅值，Alpha 是连接门控；权重矩阵则编码成致密的纹理层。

![文字与权重层的 RGBA 纹理对照](experiments/textures/atlas.png)

上图：四句话各自的纹理（稀疏彩色激活点）。下图：三个权重矩阵对应的纹理层。

### 神经网络训练出的图片 + 反向传播结果

最硬的证据：把真正被反向传播改写的权重矩阵 `W1 (6912×36)` 拆成 36 个神经元——每个神经元的 6912 个权重正好摊成一张 `96×72` 的图片。下面四行依次是**训练前随机初始化 → 训练后 → 改写量 ΔW → 反向传播梯度 dW**，亮度表示 $|权重|$：

![训练权重与反向传播梯度](experiments/textures/training_weights.png)

可以看到训练把分散的随机权重重排成有聚集结构的纹理；改写量 ΔW 与梯度 dW 的形态彼此呼应，loss 从 1.635 降到 0.645。这就是"每一层神经网络都是一张图片、反向传递结果也能画成图片"的直接可视化。复现脚本：`scripts/make_training_visual.py`，数据：`experiments/textures/training_stats.json`。

## 一句话原理

```
文本 → 确定性 RGBA 纹理(Count-Min Sketch) → 纹理化层
     → 图像相关匹配(卷积/模板匹配/金字塔) → 答案
```

零可学习参数、零反向传播、零 CUDA。核心命题：**神经网络无非描述关系，而很多关系用哈希投影 + 图像相关就够。**

## 使用

```python
from ppn.qa_statistical import StatisticalQA

qa = StatisticalQA(size=24).fit(qa_pairs)   # HANA 问答对
print(qa.answer("今天天气不错"))
```

### 日常对话模型（开箱即聊）

内置主流中文日常对话集：**18 个意图 / 193 种问法 / 68 条回复**——你好、你好呀、你是谁、我是小明、谢谢、再见、我好难过、今天天气怎么样……零训练参数，意图纹理聚合检索：

```bash
python scripts/chat.py "你好呀" "你是谁" "我是小明"
# PPN> 你好呀！很高兴见到你~
# PPN> 我是 PicturePointNet，一个把神经网络画成图片的轻量级对话模型。
# PPN> 小明你好，欢迎欢迎！有什么想聊的尽管说。
```

评测（测试问法与训练无重叠）：意图命中 **79.4%**（逐条索引仅 71.3%）。混淆矩阵与意图纹理图见 `experiments/textures/daily_chat_matrix.png`，数据见 `experiments/daily_chat_results.json`。

![日常对话意图混淆矩阵](experiments/textures/daily_chat_matrix.png)

一句话怎样变成图片再命中意图——六句日常对话的真实纹理链路：

![日常对话纹理链路](experiments/textures/daily_chat_flow.png)

## 硬件支持与实测

| 后端 | API 类型 | 实测结论 |
|---|---|---|
| CPU (numpy/BLAS) | 通用 | 默认，小规模检索最快 |
| Intel NPU (OpenVINO) | 新 | 可用，但小检索比 CPU 慢 4–8×，FP16 误差 0.26 |
| DirectML (ONNX Runtime) | 老/跨厂商 | AMD/Intel 老卡也能跑，top-3 与 CPU 100% 一致 |
| PyOpenCL 自定义 kernel | 老 | 0.58–1.26ms，接近 CPU |
| OpenCV UMat/OpenCL | 老 | 能跑但上传开销大 |
| CuPy / cuBLAS | 新(CUDA) | 纯计算快 CPU 5–75×，含传输反而慢 3–5× |

自动降级：`get_backend("auto")` 依次探测，失败回退 CPU。端到端验证见 `experiments/gpu_e2e_results.json`。

## 实验结果（HANA 1000 条对话样例，800 训练 / 160 测试）

### 零参数引擎 vs 44 万参数混合引擎

| 指标 | 纯统计（0 参数） | 混合（442,497 参数） |
|---|---|---|
| 话题命中@3 | **0.631** | 0.538 |
| 答案对题度@3 | **0.364** | 0.293 |
| 字符 F1 | **0.259** | 0.182 |
| 平均延迟 | **6.18ms** | 37.46ms |

零参数引擎全面胜出。原因：HANA 是模板化闲聊数据，同一问题有无数合理回答，可学习排序把唯一"标准答案"当黄金标签反而过拟合。这支持核心命题——**很多关系用统计和图像算子就能描述，无需反向传播**。（概念验证，非 SOTA；有唯一答案的分类任务上混合引擎仍有价值。）

### GPU 老 API vs 新 API（RTX 5060 Ti 对照测试）

批量点积 `[M,2304]@[2304,Q]`，与检索核心同负载：

| API | M=512 | M=2048 | M=4096 |
|---|---|---|---|
| CuPy cuBLAS（纯计算） | 0.023ms | 0.020ms | 0.048ms |
| CPU BLAS | 0.097ms | 0.427ms | 1.535ms |
| PyOpenCL kernel | 0.584ms | 1.246ms | 1.264ms |
| DirectML | 0.495ms | 2.325ms | 5.879ms |
| OpenCV UMat | 4.42ms | 22.78ms | 31.80ms |
| CuPy cuBLAS（含传输） | 0.639ms | 2.507ms | 5.221ms |

诚实结论：GPU 优势只在数据常驻显存时成立；单次检索 CPU BLAS 更快。老显卡 API 能完整跑通流水线且 top-3 与 CPU 100% 一致。

### NPU 大批量复测

即使扩到 M=4096，NPU（8.82ms）仍比 CPU（1.10ms）慢约 8×。NPU 价值在低功耗/释放 CPU/多模型并发，不在绝对吞吐。

完整数据：`experiments/results.json`、`experiments/gpu_results.json`、`experiments/gpu_legacy_results.json`、`experiments/gpu_e2e_results.json`。

## 项目结构

```
ppn/       编码器/纹理层/关系算子/四后端/两套问答引擎
scripts/   数据准备/对比实验/NPU与GPU基准/交互demo/上传脚本
experiments/  纹理图片 + 全部实验 JSON 数据
publish/   GitHub 与 ModelScope 发布材料
```

## 引用

若使用本项目，请注明：PicturePointNet, Yxpilow, 2026. Apache-2.0.
