# PicturePointNet

> 每一层神经网络都是一层图片。神经网络无非描述关系——那就用 RGB、明度、透明度和经典图像算子来直接描述它，绕开 CUDA，在 CPU、NPU 和老显卡上跑。

一个**概念验证**项目：把文本编码成 RGBA 纹理，把"像素之间的关系"当成神经网络的连接，用统计学与几十年前的图像处理接口做问答。附带两套引擎的对比实验。

- **魔搭社区**：[Yxpilow/PicturePointNet](https://modelscope.cn/models/Yxpilow/PicturePointNet)
- **GitHub**：[yxpil/PicturePointNet](https://github.com/yxpil/PicturePointNet)

> 当前版本 **v0.6.0**：纹理问答 + 日常对话（35 意图）+ 图像算子精确算术（外推 100%）+ 门控 MoE + 冻结可视化 + 跳过训练/算错惩罚 + **7 领域多源对话 + 每像素一个小网络/颜色关系**，更新日志见文末。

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

### 多源对话语料（v0.6.0）

`scripts/build_multi_dialogue.py` 从 ModelScope 公开数据集整理 7 个领域（每领域 500 训练 + 120 测试，共 **3500 / 840 条**，`data/multi_dialogue.json`）：

| 领域 | 来源数据集 | 许可 |
|---|---|---|
| 养老 elder | PandaLAW/ElderWell-Dataset | MIT |
| 电商客服 ecommerce | modelscope_mp_677764216/E_commerce_Customer_Service | Apache-2.0 |
| 心理 psychology | wangerzi/psychology-10k-zh | other（见数据集页） |
| 医疗 medical | Klaw222/medical_dialogue_20k | Apache-2.0 |
| 旅游 travel | yangzailu/chinese-travel-scene-dialogue-dataset | Apache-2.0 |
| 百科 encyclopedia | qiaojiedongfeng/qiaojiedongfeng | Apache-2.0 |
| 自建日常 daily_chat | 本项目 `scripts/build_daily_chat.py` | Apache-2.0 |

原始文件在 `data/external/`（约 95MB，不入库；用 `snapshot_download(repo_type='dataset')` 按上表仓库名重新获取）。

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

内置一套主流中文日常用语对话集（`data/daily_chat.json`，**35 个意图 / 332 种问法 / 136 条回复**）：问候、身份、自我介绍、寒暄、感谢、道歉、告别、情绪，以及**问路、点餐、购物、情感安慰、打车、问诊、投诉、租房**八大场景（怎么去火车站、我迷路了、来一份牛肉面、有折扣吗、我失恋了、半夜能打到车吗、我发烧了、我要投诉、押一付三是什么意思……）。用 `ppn/daily_chat.py` 做意图纹理聚合检索，零训练参数：

```bash
python scripts/chat.py                          # 交互聊天（带门控）
python scripts/chat.py "你好呀" "你是谁" "我是小明"  # 批量试
python scripts/chat.py "1+2=？" "我失恋了"        # 看看分派到哪里
python scripts/chat.py --no-route "1+2=？"       # 关掉门控，复现"被答成安慰语"
```

评测（`scripts/eval_daily_chat.py`）报两档，因为短文本检索的能力边界必须分开讲：

| 测试档 | 准确率 | 含义 |
|---|---|---|
| 同义改写 | **74.3%** | 用户换了说法但带关键词（"拜拜啦""能不能打折"），最接近实际使用 |
| 字面零重叠 | 47.4% | 测试句与训练句字面完全无交集（「再见」vs「拜拜」），哈希纹理无从关联，是真实下限 |
| 弃答后的应答内准确 | **57.3%** | 门控拒掉 8.2% 没把握的问题（弃答 28 条里只误伤 1 条正确答案），覆盖率 91.8% |

意图聚合优于逐条索引（避免了同意图多条回复互相抢票）。混淆矩阵见 `experiments/textures/daily_chat_matrix.png`。回复从意图库随机选取并做轻量人名个性化（"我是小明"→"小明你好"）。

纹理可视化样例在 `experiments/textures/`（文字与权重矩阵各自对应的 RGBA 图片）。

**神经网络训练出的图片 + 反向传播梯度**（`experiments/textures/training_weights.png`）：读出层权重 `W1 (6912×36)` 拆成 36 个神经元，每个神经元的 6912 个权重摊成一张 `96×72` 图片。四行依次展示训练前随机初始化、训练后、改写量 ΔW、反向传播梯度 dW——训练把分散噪声重排成聚集结构，ΔW 与梯度形态呼应，loss 1.635→0.645。这是"每层网络是一张图、反向传递也能画成图"的直接证据。复现：`scripts/make_training_visual.py`。

## 像素网络：每个像素点都是一个小网络，网络之间用颜色联系（v0.6.0）

把"一层一张图"再推进一档——**一张 16×16 的纹理图里住着 256 个各自有参数的小网络**（`ppn/pixel_net.py`）：

```
每个像素 p 的 4 个颜色输入 x_p (RGBA)
  → 自己的小网络   a_p = tanh(W_p · x_p + b_p)      W_p (4×8)+b_p (8)，不共享卷积核
  → 邻域颜色关系   a_rel[p] = a_p + γ/4 · Σ_d s_d(p) · a[nb_d(p)]
                   s_d(p) = cos_rgb(x[p], x[nb_d])   颜色越像，邻居的响应越能传过来
  → 全局读出       logits = Σ_p W_out · a_rel[p] + b_out
```

图与图之间也用颜色联系：`ColorRelation.channel_matrix(A, B)` 给出两图 R/G/B/A 四个通道的 4×4 相关矩阵（`relation_rgb` 把 16 个通道对各映射成一个色相）。零参数检索器 `PixelColorRetriever` 用「整图余弦 + 0.1 × 颜色关系指纹余弦」做领域路由，再在领域内取最近问法的回答。反向传播纯 numpy 手写 + Adam，梯度数值自检（`python -m ppn.pixel_net`）通过。

评测（`scripts/eval_pixel_net.py`，7 领域 840 条测试，纯 CPU）：

| 方法 | 参数 | 领域准确率 | 说明 |
|---|---|---|---|
| 零参数 · 整图余弦 | 0 | 68.6% | 纹理原型检索（DailyChat 同口径） |
| 零参数 + 颜色关系指纹 | 0 | 68.8% | 4×4 通道自相关矩阵做域原型（+0.2pt） |
| 共享权重 1×1 卷积 | 103 | 40.7% | 所有像素共用一套 4→8 权重 |
| **每像素独立小网络** | **10,303** | **82.9%** | 256 个独立 4→8 小网络 + 颜色关系传播 |
| 同上，关掉颜色关系传播 | 10,303 | 83.3% | 消融：干净准确率持平 |

颜色关系传播的真实价值在**鲁棒性**：随机抹掉 20/40/60% 像素后，每像素独立网络 74.5% / 59.6% / 33.9%，不传播 72.7% / 57.0% / 31.8%（丢 40% 像素 +2.6pt）——它是"邻居补位"，不是准确率加成。颜色噪声下无优势（0.398/0.406、0.241/0.255、0.226/0.231）。

**细粒度边界（35 意图，1044 训练）**：`DailyChat` 零参数 52.9% > `PixelNet` 37.4%（train 100% 过拟合）。样本少、类别多时，专用统计索引仍更强——复杂度不等于更强，照实写。

![像素网络与颜色关系](experiments/textures/pixel_network.png)

```bash
python scripts/build_multi_dialogue.py          # 整理 7 领域语料（需先下载 data/external）
python scripts/eval_pixel_net.py                # 5 方法对照 + 鲁棒性（约 70s）
python scripts/make_pixelnet_visual.py          # 生成像素网络/颜色关系图
python scripts/chat_multi.py "我想退货" "我失恋了"   # 多领域对话（零参数路由）
python scripts/chat_multi.py --net "最近总是头晕"    # 用训练好的每像素网络路由
```

诚实结论：复杂度增益来自「每像素各有自己的颜色映射」（82.9% vs 共享权重 40.7%）；颜色关系传播只买到缺像素时的鲁棒性（+2.6pt），换不来干净准确率；颜色关系指纹在零参数路由里只 +0.2pt。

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

### 三条路线的同一张表（heldout：训练里从未出现的新组合）

| 运算 | 查表基线（0 参数） | 学习模型（约 4 万参数） | 图像算子（0 参数） |
|---|---|---|---|
| 加法 | 0.0% | **100%** | **100%** |
| 减法 | 0.1% | **100%** | **100%** |
| 除法 | 0.4% | 64.1% | **100%** |
| 乘法 | 1.2% | 33.7% | **100%** |

### 外推：操作数推到三位数（训练只见过 0–99）

| 运算 | 查表基线 | 学习模型 | 图像算子 |
|---|---|---|---|
| 加法 | 0.0% | 0.0% | **100%** |
| 减法 | 0.5% | 10.2% | **100%** |
| 除法 | 12.9% | 14.9% | **100%** |
| 乘法 | 0.0% | 0.0% | **100%** |

图像算子这条线是新加的 `ppn/math_ops.py`：把小学算术的算法本身写成图像运算链，零参数、不训练——

1. **外积图**：a 的数位行 ⊗ b 的数位行 → 3×3 部分积图（秩 1 外积，等价于两个一维模板相关）
2. **对角折叠**：沿反对角线移位累加，把部分积压成一列（移位 + 相加的 bank，和 box filter 同族）
3. **进位卷积**：数位行上跑一次 `[1,10]` 因果卷积，满十进一

除法用长除：单位乘、比较、带借位相减，逐位落下商。自检 `python -m ppn.math_ops` 在 400 条随机题上与 Python 整数运算逐条比对，0 失败。

三档完整数据在 `experiments/math_results.json`，可视化在 `experiments/textures/math_how_it_works.png`。

### 三个结论

1. **瓶颈是"关系怎么表示"，不是参数量。** 查表基线在训练集内准确率 99%+、heldout 直接归零——它只是背下了答案。同一个读出网络换成位对齐编码就能泛化到新组合。编码方式比模型大小更决定成败，这正是本项目命题的实证。
2. **乘法差了两倍多，加参数救不回来。** 给乘法补上"数位对关系特征"（把 a 第 i 位与 b 第 j 位的和统计成直方图）后，heldout 从 14.4% 升到 33.7%；但把隐藏层从 96 加到 384，只让训练集冲到 100%，heldout 仍停在 22.6%——纯过拟合。**换成外积 + 对角折叠的算子链后直接 100%**：缺的不是参数，是"跨位耦合"这个关系本身没被画出来。
3. **外推是分水岭。** 学习模型外推全线接近 0；算子链因为是算法本身而非拟合，外推同样精确。**表达能力 ≠ 学习能力**——这两件事经常被混为一谈，这张表就是把它拆开看的证据。

复现：`python scripts/build_math.py && python scripts/eval_math.py`（约 26 秒，纯 CPU）。

### 跳过一些训练：能「自主启发」没教过的运算吗？

两个实验都写在 `scripts/eval_skip.py`（数据 `experiments/skip_results.json`）。

**A. leave-one-op-out（跳过一种运算）**：只用另外三种运算的训练集（每运算取 4000 条平衡），测试被跳过运算的 heldout（成对特征 pairwise 口径）。

| 跳过的运算 | 全量训练 heldout（对照） | 跳过该运算后 heldout | 见过的三种运算 heldout 均值 |
|---|---|---|---|
| 加法 + | 100% | 0.9% | 52.6% |
| 减法 − | 100% | 1.2% | 52.6% |
| 乘法 × | 33.7% | 0.5% | 87.4% |
| 除法 ÷ | 61.8% | 1.6% | 68.2% |

被跳过的运算 heldout 只有 **0.4%–1.6%**（≈随机），而同一模型在见过的三种运算上 heldout 仍有 52%–87%：**训练本身没坏，是没教过的规则学不出来**——加减不会自动长出乘除。

**B. few-shot 曲线（跳过大部分样本）**：只用 1%–100% 的训练题（成对特征，40 epochs）：

| 训练样本量 | 80 | 400 | 800 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|---|
| 加法 heldout | 8.6% | 46.2% | 73.7% | **100%** | 100% | 100% |
| 乘法 heldout | 0.4% | 2.8% | 2.9% | 6.0% | 11.7% | 33.7% |

加法有阈值：800 题 73.7%，2000 题已到顶；乘法给满 8000 题也停在 33.7%。**自主启发 = 编码已覆盖的关系 + 足够样本**：样本量能帮"本来就表示得出"的关系落地，表示不出来的关系加多少样本也白搭。

![跳过训练能否自主启发](experiments/textures/skip_inspire.png)

### 把「算错」画进 RGB：惩罚纹理与算错惩罚训练

**惩罚纹理 `ppn/penalty.py`** 把结果层也画成图：R=模型预测的数位（红）、G=真值数位（绿）、B=误差幅度 `|pred−truth|/9`（蓝）、A=有效位掩码。红绿重合变黄 = 答对；错位时红绿分离，一眼看到错在哪一位，蓝色多亮 = 错得多远。

**算错惩罚训练**（`MathNet.fit(penalty=1.0)`，`scripts/eval_penalty.py`）：每轮末整题算错的样本 loss 权重 ×2（上限 8；算对的 ×0.9 回落并归一），seed 与其余超参和 baseline 完全一致。

| 运算（pairwise） | baseline | 错题惩罚 | Δ |
|---|---|---|---|
| 加法 + | 100% | 100% | 0 |
| 减法 − | 100% | 100% | 0 |
| 除法 ÷ | 61.8% | 61.2% | −0.6pt |
| 乘法 × | 33.7% | 24.8% | **−8.9pt** |

诚实结论：**惩罚是力度再分配，不是能力加成**。加减不变、除法几乎不变，乘法反而降 8.9pt——难例主导后模型去背错题，把本来能用的表示拉偏了。强度扫描（×1.1 / ×1.25 / ×1.5 / ×2.0 → 27.4% / 27.5% / 24.3% / 24.8%）与 80 epochs 复测（baseline 41.4% vs 惩罚 36.5%）方向一致。RGB 惩罚纹理的价值在**诊断**（错在哪一位、错多少，肉眼可见、可解释）；要救乘法仍需回到 `math_ops` 把算法本身画成算子链。

![RGB 惩罚纹理与算错惩罚](experiments/textures/penalty_rgb.png)

## 门控与 MoE：为什么 `1+2=？` 会被答成安慰

真实复现（`python scripts/chat.py --no-route "1+2=？"`）：

```
你> 1+2=？
PPN> yeah！我也替你高兴。   [mood_happy · 0.191]
```

这不是模型笨，是**没有门控**：所有输入都被硬塞给 35 个闲聊意图里得分最高的那个，0.191 也是"最高"。补一层门控 `ppn/router.py`，就得到一个真正的 MoE：

| 专家 | 类型 | 参数 | 冻结 | 能力 |
|---|---|---|---|---|
| `ops` | 图像算子算术 | 0 | 是 | 精确，可外推 |
| `mathnet` | 学习式算术 | 3.9 万 | 否 | 内插，外推归零 |
| `chat` | 意图纹理检索 | 0 | 是 | 内插，有弃答门控 |

门控用确定性规则（一行正则认算式）而不是小网络——"这段是不是算式"这种判断，规则比拟合出来的分类器更诚实、更好解释。实测分派：算式召回 **1.0**，闲聊直通 **1.0**。

### 冻结在这是看得见的

别的框架里"冻结"是一行 `requires_grad=False`，你只能相信日志。这里专家就是一组纹理图：**冻结 = 这些图的字节没变，不冻结 = 每轮被反向传播重画**。

![MoE 与冻结：门控 / 冻结专家 / 可训练专家](experiments/textures/moe_freeze.png)

上图三块：A 门控把 6 句话分给两个专家；B 冻结专家跑 3 轮后意图纹理**逐字节相同**（blake2b 哈希一致），ΔW 恒为 0；C 可训练专家 `W1 (64×96)` 本身就是一张图，四轮更新 `‖ΔW‖ = 2.45 → 1.11 → 1.02 → 0.93`，累积改写 4.13，红=正权重、蓝=负权重。

所以 MoE 不是玄学：它只是「这次用哪几张图」，而冻结就是「这几张图不许改」。复现：`python scripts/make_moe_visual.py`，数据：`experiments/moe_results.json`。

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
  math_texture.py   位对齐纹理编码 + MathNet（学习式算术；支持算错惩罚）
  math_ops.py       图像算子精确算术（外积图 + 对角折叠 + 进位卷积 + 长除）
  penalty.py        RGB 惩罚纹理（R=预测 / G=真值 / B=误差幅度）
  router.py         门控路由 = 一个小 MoE（ops / mathnet / chat）
  pixel_net.py      像素网络组：每像素 4→8 小网络 + 邻域颜色传播 + 跨图 4×4 关系矩阵 + 零参数检索
scripts/
  prepare_data.py     数据整理
  benchmark.py        对比实验 + 后端基准
  demo.py             交互式问答
  chat.py             对话命令行（--no-route 可复现无门控的 bug）
  build_daily_chat.py 生成对话数据集（35 意图）
  build_math.py       批量生成算术题并训练
  eval_math.py        三档 × 三方法评测（查表/算子/学习）
  eval_skip.py        跳过训练：leave-one-op-out + few-shot 曲线
  eval_penalty.py     算错惩罚训练：四则对照 + 强度扫描
  build_multi_dialogue.py 整理 7 领域公开对话语料 -> data/multi_dialogue.json
  eval_pixel_net.py   多领域路由：零参数/共享/每像素独立 + 鲁棒性
  chat_multi.py       多领域对话命令行（零参数路由 / --net）
  make_*_visual.py    权重/梯度/算术/混淆矩阵/MoE/跳过/惩罚/像素网络可视化
  bench_npu*.py       NPU 基准（单发/批量）
  bench_gpu*.py       新老 GPU API 基准
  sync_modelscope.py  幂等同步到魔搭（只传改动文件）
start.bat              纯英文菜单启动器（21 项，双击即用）
publish/            ModelScope / GitHub 发布材料
```

## 复现

```bash
pip install -e ".[cv,all]"
python scripts/prepare_data.py        # HANA -> 问答对
python scripts/build_daily_chat.py    # 日常对话数据集（35 意图）
python scripts/chat.py "1+2=？" "我失恋了"  # 门控分派
python scripts/build_math.py          # 算术训练（约 26s，纯 CPU）
python scripts/eval_math.py           # 三档 × 三方法评测
python scripts/eval_skip.py           # 跳过训练能否自主启发（约 1 分钟）
python scripts/eval_penalty.py        # 算错惩罚训练 + 强度扫描（约 2 分钟）
python -m ppn.math_ops                # 算子式算术自检（0 失败）
python scripts/make_training_visual.py # 权重/梯度图片
python scripts/make_moe_visual.py     # 门控 + 冻结 + 可训练对比图
python scripts/build_multi_dialogue.py # 多源对话语料（需 data/external）
python scripts/eval_pixel_net.py      # 像素网络领域路由 + 鲁棒性（约 70s）
python scripts/make_pixelnet_visual.py # 像素网络/颜色关系图
python scripts/chat_multi.py "我想退货" # 多领域对话
```

Windows 用户直接双击 `start.bat`，菜单里所有实验都能一键跑。

## 发布

已发布到 [GitHub](https://github.com/yxpil/PicturePointNet) 与 [魔搭社区](https://modelscope.cn/models/Yxpilow/PicturePointNet)，发布脚本见 `scripts/publish_modelscope.py`、`scripts/upload_now.py`。

## 更新日志

### v0.6.0 — 2026-12-15
- **多源对话语料**：新增 `scripts/build_multi_dialogue.py`，整理 ModelScope 上 6 个公开中文对话数据集（养老 ElderWell / 电商客服 / 心理 / 医疗 / 旅游 / 百科）+ 自建日常 = 7 领域 × 500 训练 / 120 测试（3500 / 840 条，`data/multi_dialogue.json`，来源与许可见"多源对话语料"表）。
- **像素网络 `ppn/pixel_net.py`**：每个像素一个独立 4→8 小网络（256 个像素 × 独立参数，10,303 参数），手写反向传播 + Adam（梯度自检通过）；邻域颜色关系传播（输入 RGB 余弦定连接权重）；`ColorRelation` 给出跨图 4×4 通道相关矩阵（16 通道对各占一个色相）。
- **评测 `scripts/eval_pixel_net.py`**：7 领域路由 零参数整图余弦 68.6% / 颜色关系指纹 68.8% → 每像素独立网络 82.9%（共享权重 1×1 卷积仅 40.7%）；颜色关系传播干净 82.9% vs 不传播 83.3%（持平），丢 40% 像素 59.6% vs 57.0%（+2.6pt 邻居补位）。35 意图任务 DailyChat 52.9% > PixelNet 37.4%（诚实边界）。
- **多领域对话 `scripts/chat_multi.py`**：领域识别 + 域内最近问法检索；`--net` 用训练好的像素网络路由。`start.bat` 扩到 21 项。
- 新图 `experiments/textures/pixel_network.png`、数据 `experiments/pixel_net_results.json`、权重 `experiments/pixel_net_model.npz`。

### v0.5.0 — 2026-12-15
- **跳过训练实验 `scripts/eval_skip.py`**：leave-one-op-out 让被跳过运算 heldout 只有 0.4%–1.6%（见过的运算仍 52%–87%）；few-shot 曲线加法 80 题 8.6% → 800 题 73.7% → 2000 题 100%，乘法 8000 题仍 33.7%。结论：**自主启发 = 编码覆盖的关系 + 足够样本**。
- **RGB 惩罚纹理 `ppn/penalty.py`**：R=预测、G=真值、B=误差幅度，红绿错位/蓝色误差肉眼可见；`MathNet` 新增算错惩罚训练（错题权重 ×2），四则对照与强度扫描给出诚实负结果——惩罚只是力度再分配，乘法 heldout 反降 8.9pt。
- 新图 `experiments/textures/skip_inspire.png`、`penalty_rgb.png`；数据 `experiments/skip_results.json`、`penalty_results.json`；`start.bat` 扩到 18 项（新增跳过训练/惩罚训练）。

### v0.4.0 — 2026-12-15
- **门控路由 `ppn/router.py`**：修掉"`1+2=？` 被答成情绪安慰"——算式交给 ops 专家，闲聊交给 chat 专家，弃答规则由数据定（覆盖率 91.8%，应答内准确 52.9% → 57.3%）。分派召回/直通均为 1.0。
- **图像算子精确算术 `ppn/math_ops.py`**：外积图 + 对角折叠 + 进位卷积 + 长除，0 参数。四则运算 heldout 与外推**全部 100%**，把"乘法学不会"和"外推归零"两条边界一起钉死：缺的是关系表示，不是参数。
- **MoE 与冻结可视化 `scripts/make_moe_visual.py`**：同一张图里展示门控选择、冻结专家（3 轮字节完全一致、ΔW≡0）、可训练专家（W1 64×96 逐轮被重写，‖ΔW‖ 2.45→0.93）。
- **场景扩充到 35 意图 / 332 问法 / 136 回复**：新增打车、问诊、投诉、租房；同义改写 74.3%，零重叠 47.4%。
- `start.bat` 扩到 16 项菜单（含"关闭门控复现 bug""算子自检""MoE 出图""一键同步魔搭"）。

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
