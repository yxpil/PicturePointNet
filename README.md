# PicturePointNet

> 每一层神经网络都是一层图片。神经网络无非描述关系——那就用 RGB、明度、透明度和经典图像算子来直接描述它，绕开 CUDA，在 CPU、NPU 和老显卡上跑。

一个**概念验证**项目：把文本编码成 RGBA 纹理，把"像素之间的关系"当成神经网络的连接，用统计学与几十年前的图像处理接口做问答。附带两套引擎的对比实验。

- **魔搭社区**：[Yxpilow/PicturePointNet](https://modelscope.cn/models/Yxpilow/PicturePointNet)
- **GitHub**：[yxpil/PicturePointNet](https://github.com/yxpil/PicturePointNet)

> 当前版本 **v0.3.0**：纹理问答 + 日常对话意图引擎 + 四则运算位对齐纹理 + NPU/老显卡基准，更新日志见文末。

## 核心映射

| 图片概念 | 网络概念 | 实现位置 |
|---|---|---|
| 像素 (x,y) | 神经元 | `TextureLayer` |
| R / G / B | 三个特征通道 / 三路哈希投影 | `codec.py` |
| 明度 L = luma(R,G,B)×α | 权重幅值 \|w\| | `TextureLayer.luminance` |
| Alpha 通道 | 连接门控 / 存在概率 | `TextureLayer.alpha` |
| 像素邻接 | 连接拓扑 | `operators.relation_graph` |
| 卷积 filter2D | 邻域加权和 | `operators.conv2d` |
| 模板匹配 matchTemplate | 互相关 / 注意力 | `operators.correlate` |
| 高斯金字塔 | 多尺度感受野 | `operators.gaussian_pyramid` |

## 为什么能在老硬件跑

- **零 CUDA**：全程 numpy + 可选 OpenCV / OpenVINO / ONNX Runtime(DirectML)，不 import torch。
- **编码无训练**：文本→纹理是 Count-Min Sketch 式哈希投影，确定性、零参数。
- **后端可降级**：`get_backend("auto")` 探测 CPU / OpenCV / OpenVINO(NPU) / DirectML(老卡)，失败自动回退，任何机器都能跑。默认优先 CPU——实测小规模检索 CPU 最快；大批量持续推理可显式指定 `get_backend("openvino")` 走 NPU。项目不依赖 N 卡；GPU 仅作对照测试（见下方 GPU 章节）。
- **可学习部分极小**：混合引擎只有一层薄读出网络（几千参数），纯 numpy 手写反向传播，CPU 上秒级训练。

## 快速开始

```bash
pip install numpy pillow                    # 最小依赖
python scripts/prepare_data.py              # HANA 数据 -> 问答对
python scripts/demo.py                      # 纯统计引擎问答
python scripts/demo.py --engine hybrid      # 混合引擎
python scripts/benchmark.py                 # 对比实验 -> experiments/results.json
```

可选加速（按硬件挑，都不需要 N 卡）：

```bash
pip install opencv-python-headless scipy    # 经典图像接口
pip install openvino                        # Intel NPU / 核显
pip install onnx onnxruntime                # DirectML -> 老 AMD/N卡/Intel 卡
```

## 数据集

使用 [魔搭 HANA 中文闲聊对话数据集](https://modelscope.cn/datasets/xuanxixue/HANA)（Apache-2.0），本地样例 1000 条对话 / 2000 个问答对。数据作者：玄曦雪。

## 实验结果

见 `experiments/results.json`（HANA 样例，train 800 / test 160，纯 CPU）：

| 指标 | 纯统计（0 参数） | 混合（442k 参数） |
|---|---|---|
| 话题命中 @3 | **0.631** | 0.538 |
| 答案对题度 @3 | **0.364** | 0.293 |
| 字符 F1 | **0.259** | 0.182 |
| 平均延迟 | **6.2 ms** | 35.3 ms |
| 可训练参数 | **0** | 442,497 |

**反直觉但诚实的结论**：零参数统计引擎全面优于 44 万参数的混合引擎。原因是 HANA 是模板化闲聊数据，同一问题对应无数合理回答——可学习的排序目标把唯一"标准答案"当黄金标签反而过拟合，纯纹理相关的统计匹配更鲁棒。

这恰好支持了核心命题：**神经网络无非描述关系，而很多关系用哈希投影 + 图像相关就够了，未必需要反向传播。** 混合引擎并非无用——在有明确唯一答案的任务（分类、精确匹配）上仍有价值；这里的对比只针对开放闲聊。

> 注意：这是概念验证，不是 SOTA。加大数据规模可用 `PPN_CAP=2000 python scripts/benchmark.py`。

## 日常对话模型（开箱即聊）

内置一套主流中文日常用语对话集（`data/daily_chat.json`，**31 个意图 / 293 种问法 / 120 条回复**）：问候、身份、自我介绍、寒暄、感谢、道歉、告别、情绪，以及**问路、点餐、购物、情感安慰**四大场景（怎么去火车站、我迷路了、来一份牛肉面、有什么好吃的、有折扣吗、我失恋了、我考试考砸了……）。用 `ppn/daily_chat.py` 做意图纹理聚合检索，零训练参数：

```bash
python scripts/chat.py                          # 交互聊天
python scripts/chat.py "你好呀" "你是谁" "我是小明"  # 批量试
python scripts/chat.py "怎么去火车站" "我失恋了" "有折扣吗"
```

评测（`scripts/eval_daily_chat.py`）报两档，因为短文本检索的能力边界必须分开讲：

| 测试档 | 准确率 | 含义 |
|---|---|---|
| 同义改写 | **75.8%** | 用户换了说法但带关键词（"拜拜啦""能不能打折"），最接近实际使用 |
| 字面零重叠 | 48.8% | 测试句与训练句字面完全无交集（「再见」vs「拜拜」），哈希纹理无从关联，是真实下限 |

意图聚合优于逐条索引（避免了同意图多条回复互相抢票）。混淆矩阵见 `experiments/textures/daily_chat_matrix.png`。回复从意图库随机选取并做轻量人名个性化（"我是小明"→"小明你好"）。

纹理可视化样例在 `experiments/textures/`（文字与权重矩阵各自对应的 RGBA 图片）。

**神经网络训练出的图片 + 反向传播梯度**（`experiments/textures/training_weights.png`）：读出层权重 `W1 (6912×36)` 拆成 36 个神经元，每个神经元的 6912 个权重摊成一张 `96×72` 图片。四行依次展示训练前随机初始化、训练后、改写量 ΔW、反向传播梯度 dW——训练把分散噪声重排成聚集结构，ΔW 与梯度形态呼应，loss 1.635→0.645。这是"每层网络是一张图、反向传递也能画成图"的直接证据。复现：`scripts/make_training_visual.py`。

## 四则运算：能不能"学"会算术？

用代码批量生成 2.3 万道题（`scripts/build_math.py`），四则运算各自三档划分：

| 档 | 含义 |
|---|---|
| train | 训练集内（占全部合法组合的 80%） |
| heldout | 同分布，但**该组合在训练里从未出现** |
| extrapolate | 操作数超出训练范围（三位数，训练只见过 0–99） |

### 为什么不能直接用原来的哈希编码

哈希投影**不保序**——"12" 和 "13" 会落在毫无关系的像素上。拿它做算术，模型只能查表。这个基线我也测了，见下表第一列。

改用位对齐编码 `ppn/math_texture.py`：

- 列带 0–11 画 a 的个/十/百位，**行号 = 该位的数值**
- 列带 12–15 画运算符
- 列带 16–27 画 b 的各数位
- 通道语义：R = a 的数位、G = b 的数位、B = 运算符、A = 有效掩码

于是"进位"在图上就是相邻列带的邻域关系，图像算子能直接看到。`MathNet`（64→96→96→6位×19类，纯 numpy 手写反向传播 + Adam）是唯一可学习的部分。

### 结果：heldout（从未见过的新组合）上的整题正确率

| 运算 | 查表基线（0 参数） | 学习模型（约 4 万参数） | 判定 |
|---|---|---|---|
| 加法 | 0.0% | **99.9%** | 真正学会规则 |
| 减法 | 0.1% | **100%** | 真正学会规则 |
| 除法 | 0.4% | **64.1%** | 部分学会 |
| 乘法 | 1.2% | 33.7% | 基本只是在背 |

三档完整数据在 `experiments/math_results.json`，可视化在 `experiments/textures/math_how_it_works.png`。

### 三个结论

1. **瓶颈是"关系怎么表示"，不是参数量。** 查表基线在训练集内准确率 99%+、heldout 直接归零——它只是背下了答案。同一个读出网络换成位对齐编码就能泛化到新组合。编码方式比模型大小更决定成败，这正是本项目命题的实证。
2. **乘法差了两倍多，加参数救不回来。** 给乘法补上"数位对关系特征"（把 a 第 i 位与 b 第 j 位的和统计成直方图）后，heldout 从 14.4% 升到 33.7%；但把隐藏层从 96 加到 384，只让训练集冲到 100%，heldout 仍停在 22.6%——纯过拟合。跨位耦合需要更深的算子链，不是堆参数能解决的。
3. **外推全线归零。** 所有运算只要把操作数推到训练范围外（三位数），准确率都接近 0。这条边界是真实的，不做粉饰。

复现：`python scripts/build_math.py && python scripts/eval_math.py`（约 26 秒，纯 CPU）。

### NPU 实测（Intel Core Ultra 5 225F / AI Boost）

OpenVINO 检测到 `CPU / GPU(NVIDIA 5060 Ti) / NPU(Intel AI Boost)`。本项目**只用 NPU 和 CPU，跳过 N 卡**。真实检索负载（800×2304 点积）基准：

| 后端 | 耗时 | 数值误差 |
|---|---|---|
| numpy / CPU | **0.11 ms** | 0（基线） |
| OpenCV / CPU | 4.34 ms | 0 |
| OpenVINO / NPU | 19.3 ms | 0.256（FP16） |

结论：NPU 可用且数值合理，但单次小检索因调度开销反而慢于 CPU、精度更低。

**大批量复测**（`scripts/bench_npu_bulk.py`，你要求把 NPU 放到主场）：

| 负载 | NPU | CPU(BLAS) | NPU/CPU |
|---|---|---|---|
| [512,2304]@[2304,8] | 1.13ms | 0.18ms | 6.1× |
| [1024,2304]@[2304,16] | 1.93ms | 0.28ms | 6.9× |
| [2048,2304]@[2304,16] | 4.50ms | 0.95ms | 4.7× |
| [4096,2304]@[2304,8] | 8.82ms | 1.10ms | 8.0× |

诚实结论：**即使扩到 M=4096，NPU 仍比 CPU 慢 4–8 倍**。这台 Core Ultra 5 225F 的 BLAS 太强，加上 NPU 走 FP16 有约 0.26 误差。所以 NPU 在这里的价值不是绝对吞吐，而是**低功耗、释放 CPU、多模型并发**——"能在 NPU 上跑"已验证，"NPU 更快"在这台机器不成立。

### GPU 对照测试：老 API vs 新 API（RTX 5060 Ti，应要求补测）

项目**不依赖** N 卡，但按用户要求，用本机 RTX 5060 Ti（compute 12.0 / 驱动 610.88）把老显卡 API 与新 CUDA API 都实测了一遍。负载同为检索核心 `[M,2304]@[2304,Q]`。

**新 API — CUDA/cuBLAS（CuPy 14.2）**，纯计算 vs 含 H2D/D2H 传输：

| 负载 | cuBLAS 纯计算 | 含传输 | CPU BLAS |
|---|---|---|---|
| M=512 Q=8 | **0.023ms** | 0.639ms | 0.097ms |
| M=2048 Q=16 | **0.020ms** | 2.507ms | 0.427ms |
| M=4096 Q=8 | **0.048ms** | 5.221ms | 1.535ms |

纯计算快 CPU 5–75 倍，但含传输反而慢 3–5 倍——**GPU 优势只在数据常驻显存时成立**，单次检索不占优。

**老显卡 API（无需 CUDA，跨厂商）**：

| API | M=512 | M=4096 | 误差 | 备注 |
|---|---|---|---|---|
| OpenCV UMat/OpenCL | 4.42ms | 31.80ms | ~0.001 | 老接口，每帧上传开销大 |
| PyOpenCL 自定义 kernel | 0.58ms | 1.26ms | ~0.0018 | 避开框架开销，接近 CPU |
| DirectML (ONNX Runtime) | 0.50ms | 5.88ms | ~0.0018 | **AMD/Intel 老卡也能跑** |

**端到端一致性**（`scripts/demo_gpu_backends.py`，同一套 RGBA 纹理检索，只换最后的点积后端）：OpenCV UMat 与 CuPy 的 top-3 结果与 CPU **100% 一致**（CPU 0.168ms / UMat 3.917ms / cuBLAS 纯计算 0.033ms）。

诚实结论：**老显卡 API 能完整跑通问答流水线且结果与 CPU 一致**——项目"绕开特定硬件"的命题成立，DirectML 是最实用的跨厂商老卡 API；新 API 绝对算力强但受数据传输限制。脚本见 `scripts/bench_gpu.py`、`bench_gpu_legacy.py`、`demo_gpu_backends.py`，数据见 `experiments/gpu_*.json`。

## 项目结构

```
ppn/
  codec.py          文本 -> RGBA 纹理（哈希 sketch / n-gram 共现统计）
  texture.py        纹理化层：像素=神经元，明度=权重，alpha=门控
  operators.py      关系算子：卷积/相关/金字塔/形态学/反向投影/邻接图
  backends.py       多后端：numpy/opencv/openvino(NPU,iGPU)/directml
  qa_statistical.py 纯统计问答（零训练）
  qa_hybrid.py      混合问答（纹理读出层，手写反向传播）
  daily_chat.py     日常对话意图聚合（零参数）
  math_texture.py   位对齐纹理编码 + MathNet（算术）
scripts/
  prepare_data.py     数据整理
  benchmark.py        对比实验 + 后端基准
  demo.py             交互式问答
  chat.py             日常对话命令行
  build_daily_chat.py 生成对话数据集
  build_math.py       批量生成算术题并训练
  eval_math.py        三档评测（训练内/heldout/外推）
  make_*_visual.py    纹理与训练权重可视化
  bench_npu*.py       NPU 基准（单发/批量）
  bench_gpu*.py       新老 GPU API 基准
publish/            ModelScope / GitHub 发布材料
```

## 复现

```bash
pip install -e ".[cv,all]"
python scripts/prepare_data.py        # HANA -> 问答对
python scripts/build_daily_chat.py    # 日常对话数据集
python scripts/chat.py "你好呀"        # 直接开聊
python scripts/build_math.py          # 算术训练（约 26s，纯 CPU）
python scripts/eval_math.py           # 三档算术评测
python scripts/make_training_visual.py # 生成权重/梯度图片
```

## 发布

已发布到 [GitHub](https://github.com/yxpil/PicturePointNet) 与 [魔搭社区](https://modelscope.cn/models/Yxpilow/PicturePointNet)，发布脚本见 `scripts/publish_modelscope.py`、`scripts/upload_now.py`。

## 更新日志

### v0.3.0 — 2026-12-15
- **四则运算**：新增位对齐纹理编码 `ppn/math_texture.py` 与 `MathNet`，代码批量生成 2.3 万题训练。heldout 上加法 99.9%、减法 100%、除法 64.1%、乘法 33.7%（查表基线全为 0）。
- **日常对话**：`ppn/daily_chat.py` 意图纹理聚合引擎，31 意图 / 293 问法 / 120 回复，新增问路、点餐、购物、情感安慰场景；同义改写命中 75.8%，零重叠 48.8%。
- **可视化**：训练权重 W1(6912×36) 拆成 `96×72` 图片，输出训练前/训练后/ΔW/梯度 dW 四联图；新增算术纹理示意图与对话混淆矩阵。
- **基准**：补测新老 GPU API（cuBLAS / DirectML / PyOpenCL / OpenCV UMat）与 NPU 大批量，数据全部落到 `experiments/`。

### v0.2.0 — 2026-12-15
- 纹理问答引擎与 44 万参数混合引擎对比：零参数引擎在话题命中、对题度、F1、延迟四项全胜。
- 多后端抽象（numpy / OpenCV / OpenVINO NPU / DirectML / OpenCL），`get_backend("auto")` 自动降级。

### v0.1.0 — 2026-12-15
- 初版：RGBA 纹理编码、纹理化层、经典图像关系算子、零依赖 BMP 导出。

## License

Apache-2.0
