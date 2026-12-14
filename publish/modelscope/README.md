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

内置主流中文日常对话集：**31 个意图 / 293 种问法 / 120 条回复**——问候、身份、自我介绍、寒暄、感谢、道歉、告别、情绪，以及**问路、点餐、购物、情感安慰**四大场景（怎么去火车站、我迷路了、来一份牛肉面、有什么好吃的、有折扣吗、我失恋了、我考试考砸了……）。零训练参数，意图纹理聚合检索：

```bash
python scripts/chat.py "你好呀" "你是谁" "我是小明" "怎么去火车站" "我失恋了"
# PPN> 你好呀！很高兴见到你~
# PPN> 我是 PicturePointNet，一个把神经网络画成图片的轻量级对话模型。
# PPN> 小明你好，欢迎欢迎！有什么想聊的尽管说。
```

评测报两档，因为短文本检索的能力边界必须分开讲：

| 测试档 | 准确率 | 含义 |
|---|---|---|
| 同义改写 | **75.8%** | 用户换说法但带关键词（"拜拜啦""能不能打折"），最接近实际使用 |
| 字面零重叠 | 48.8% | 测试句与训练句字面完全无交集（「再见」vs「拜拜」），哈希纹理无从关联，是真实下限 |

混淆矩阵见 `experiments/textures/daily_chat_matrix.png`，数据见 `experiments/daily_chat_results.json`。

![日常对话意图混淆矩阵](experiments/textures/daily_chat_matrix.png)

一句话怎样变成图片再命中意图——六句日常对话的真实纹理链路：

![日常对话纹理链路](experiments/textures/daily_chat_flow.png)

### 四则运算：能不能"学"会算术？

代码批量生成 2.3 万道题，三档划分（训练集内 / 同分布新组合 / 超出范围）。原来的哈希编码不保序，做算术只能查表，所以换成**位对齐纹理**：列带 0–11 画 a 的各数位（行号=数值）、12–15 画运算符、16–27 画 b 的各数位，R/G/B/A 分别是 a、b、运算符、掩码。这样"进位"在图上就是相邻列带的邻域关系。

heldout（训练中**从未出现的新组合**）上的整题正确率：

| 运算 | 查表基线（0 参数） | 学习模型（约 4 万参数） | 判定 |
|---|---|---|---|
| 加法 | 0.0% | **99.9%** | 真正学会规则 |
| 减法 | 0.1% | **100%** | 真正学会规则 |
| 除法 | 0.4% | **64.1%** | 部分学会 |
| 乘法 | 1.2% | 33.7% | 基本只是在背 |

三个结论：

1. **瓶颈是"关系怎么表示"，不是参数量。** 查表基线训练集内 99%+、heldout 归零（只是背）。同一个读出网络换成位对齐编码就能泛化——编码方式比模型大小更决定成败。
2. **乘法加参数救不回来。** 补"数位对关系特征"后 heldout 从 14.4% 到 33.7%；但隐藏层从 96 加到 384 只让训练集到 100%，heldout 仍 22.6%，纯过拟合。
3. **外推全线归零。** 操作数超出训练范围后准确率接近 0，这条边界是真实的。

![四则运算纹理与学习结果](experiments/textures/math_how_it_works.png)

复现：`python scripts/build_math.py && python scripts/eval_math.py`（约 26 秒，纯 CPU）。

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
ppn/       编码器/纹理层/关系算子/四后端/四套问答引擎（统计/混合/对话/算术）
scripts/   数据准备/对比实验/NPU与GPU基准/对话与算术/可视化/上传脚本
experiments/  纹理图片 + 全部实验 JSON 数据
publish/   GitHub 与 ModelScope 发布材料
```

## 更新日志

### v0.3.0 — 2026-12-15
- **四则运算**：位对齐纹理编码 + `MathNet`，2.3 万题训练；heldout 上加法 99.9%、减法 100%、除法 64.1%、乘法 33.7%，查表基线全 0。
- **日常对话**：31 意图 / 293 问法 / 120 回复，新增问路、点餐、购物、情感安慰；同义改写 75.8%，零重叠 48.8%。
- **可视化**：训练权重 `W1 (6912×36)` 展开成 `96×72` 图片，输出训练前 / 训练后 / ΔW / 梯度 dW 四联图。
- **基准**：补测新老 GPU API（cuBLAS / DirectML / PyOpenCL / OpenCV UMat）与 NPU 大批量。
- 同步仓库：<https://github.com/yxpil/PicturePointNet>

### v0.2.0 — 2026-12-15
- 零参数纹理引擎 vs 44 万参数混合引擎对比；多后端自动降级。

### v0.1.0 — 2026-12-15
- 初版：RGBA 纹理编码、纹理化层、经典图像关系算子。

## 引用

若使用本项目，请注明：PicturePointNet, Yxpilow, 2026. Apache-2.0.

## 链接

- GitHub：<https://github.com/yxpil/PicturePointNet>
- 魔搭社区：<https://modelscope.cn/models/Yxpilow/PicturePointNet>
