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
  - PandaLAW/ElderWell-Dataset
  - modelscope_mp_677764216/E_commerce_Customer_Service
  - wangerzi/psychology-10k-zh
  - Klaw222/medical_dialogue_20k
  - yangzailu/chinese-travel-scene-dialogue-dataset
  - qiaojiedongfeng/qiaojiedongfeng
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

内置主流中文日常对话集：**35 个意图 / 332 种问法 / 136 条回复**——问候、身份、自我介绍、寒暄、感谢、道歉、告别、情绪，以及**问路、点餐、购物、情感安慰、打车、问诊、投诉、租房**八大场景（怎么去火车站、我迷路了、来一份牛肉面、有折扣吗、我失恋了、半夜能打到车吗、我发烧了、我要投诉、押一付三是什么意思……）。零训练参数，意图纹理聚合检索：

```bash
python scripts/chat.py "你好呀" "你是谁" "我是小明" "怎么去火车站" "我失恋了"
# PPN> 你好呀！很高兴见到你~
# PPN> 我是 PicturePointNet，一个把神经网络画成图片的轻量级对话模型。
# PPN> 小明你好，欢迎欢迎！有什么想聊的尽管说。
```

评测报两档，因为短文本检索的能力边界必须分开讲：

| 测试档 | 准确率 | 含义 |
|---|---|---|
| 同义改写 | **74.3%** | 用户换说法但带关键词（"拜拜啦""能不能打折"），最接近实际使用 |
| 字面零重叠 | 47.4% | 测试句与训练句字面完全无交集（「再见」vs「拜拜」），哈希纹理无从关联，是真实下限 |
| 弃答后应答内准确 | **57.3%** | 门控拒掉 8.2% 没把握的问题（28 条里只误伤 1 条正确），覆盖率 91.8% |

混淆矩阵见 `experiments/textures/daily_chat_matrix.png`，数据见 `experiments/daily_chat_results.json`。

![日常对话意图混淆矩阵](experiments/textures/daily_chat_matrix.png)

一句话怎样变成图片再命中意图——六句日常对话的真实纹理链路：

![日常对话纹理链路](experiments/textures/daily_chat_flow.png)

### 四则运算：能不能"学"会算术？

代码批量生成 2.3 万道题，三档划分（训练集内 / 同分布新组合 / 超出范围）。原来的哈希编码不保序，做算术只能查表，所以换成**位对齐纹理**：列带 0–11 画 a 的各数位（行号=数值）、12–15 画运算符、16–27 画 b 的各数位，R/G/B/A 分别是 a、b、运算符、掩码。这样"进位"在图上就是相邻列带的邻域关系。

heldout（训练中**从未出现的新组合**）上的整题正确率：

| 运算 | 查表基线（0 参数） | 学习模型（约 4 万参数） | 图像算子（0 参数） |
|---|---|---|---|
| 加法 | 0.0% | **100%** | **100%** |
| 减法 | 0.1% | **100%** | **100%** |
| 除法 | 0.4% | 64.1% | **100%** |
| 乘法 | 1.2% | 33.7% | **100%** |

外推档（操作数推到位数训练范围外）：

| 运算 | 查表基线 | 学习模型 | 图像算子 |
|---|---|---|---|
| 加法 | 0.0% | 0.0% | **100%** |
| 减法 | 0.5% | 10.2% | **100%** |
| 除法 | 12.9% | 14.9% | **100%** |
| 乘法 | 0.0% | 0.0% | **100%** |

图像算子这条线是 `ppn/math_ops.py`：把小学算术的算法本身写成图像运算链——**外积图**（数位行 ⊗ 数位行得到部分积图）、**对角折叠**（沿反对角线移位累加）、**进位卷积**（数位行上跑 `[1,10]` 因果卷积），除法用长除。零参数、不训练，却精确外推。

三个结论：

1. **瓶颈是"关系怎么表示"，不是参数量。** 查表基线训练集内 99%+、heldout 归零（只是背）。同一个读出网络换成位对齐编码就能泛化——编码方式比模型大小更决定成败。
2. **乘法加参数救不回来。** 补"数位对关系特征"后 heldout 从 14.4% 到 33.7%；但隐藏层从 96 加到 384 只让训练集到 100%，heldout 仍 22.6%，纯过拟合。
3. **外推是分水岭。** 学习模型外推全线接近 0；算子链因为是算法本身而非拟合，外推同样精确。**表达能力 ≠ 学习能力**，这张表把它们拆开看。

![四则运算纹理与学习结果](experiments/textures/math_how_it_works.png)

### 跳过一些训练：能否自主启发？

- **leave-one-op-out**：只用三种运算训练，被跳过运算的 heldout 只有 **0.4%–1.6%**（≈随机），而见过的三种运算 heldout 仍 52%–87%——训练没坏，是没教过的规则学不出来。
- **few-shot 曲线**：加法 80 题 8.6% → 400 题 46.2% → 800 题 73.7% → 2000 题 **100%**；乘法给满 8000 题仍只有 33.7%（两位空间上限；扩到三位 10 万题 + 外积特征可到 88.6%，见下）。自主启发 = 编码已覆盖的关系 + 足够样本。

![跳过训练能否自主启发](experiments/textures/skip_inspire.png)

### 把「算错」画进 RGB：惩罚纹理与算错惩罚

`ppn/penalty.py` 把结果层也画成图：**R=模型预测（红）、G=真值（绿）、B=误差幅度（蓝）、A=有效位**——红绿重合变黄即答对，错位一眼看到错在哪一位。`MathNet.fit(penalty=1.0)` 做算错惩罚：整题算错的样本下轮 loss 权重 ×2（上限 8）。

| 运算（pairwise） | baseline | 错题惩罚 | Δ |
|---|---|---|---|
| 加法 / 减法 | 100% | 100% | 0 |
| 除法 | 61.8% | 61.2% | −0.6pt |
| 乘法 | 33.7% | 24.8% | **−8.9pt** |

诚实结论：惩罚只是**力度再分配**，不是能力加成——难例主导反而拉偏表示；强度扫描与 80 epochs 复测方向一致。RGB 惩罚纹理的价值在诊断（错在哪位、错多少一眼看到），救乘法仍需图像算子链 `math_ops`。

![RGB 惩罚纹理与算错惩罚](experiments/textures/penalty_rgb.png)

### 把题量堆到 10 万：乘法学会建立关系了吗？（v0.11.0）

两位乘法只有 100×100=10000 对，8000 训练题已给满（heldout 33.7%）。扩到三位 0–999（100 万对）抽 2 千 / 1 万 / 10 万题，heldout 4000 道严格不相交；`sum` 特征 235 维（数位对和直方图），`outer` 特征 973 维（再加数位对外积取值直方图 9×82，即 `math_ops` 外积图摊平）。

| 训练题量 | sum heldout | outer heldout |
|---|---|---|
| 2,000 | 0.0% | 0.1% |
| 10,000 | 0.2% | 0.4% |
| 100,000（40ep） | 17.0% | 48.5% |
| 100,000 · outer · 150ep | — | **88.6%**（训练 94.2%） |
| 100,000 · outer · hidden 192 · 40ep | — | 81.0% |
| 10,000 · outer · 150ep | — | 0.4%（训练 65.0%） |

半区（a,b<500）10 万题 outer 87.2%；range 500–999 整题 0% 但个位/十位 99.9%/97.6%。结论：题量阈值在 1 万~10 万之间；关系特征与题量缺一不可；容量是第二门槛（hidden 96→192 即 48.5%→81.0%）。图 `experiments/textures/math_scale.png`，数据 `experiments/math_scale_results.json`。

## 像素网络：每个像素点都是一个小网络，网络之间用颜色联系（v0.6.0）

把"一层一张图"再推进一档——**一张 16×16 的纹理图里住着 256 个各自有参数的小网络**（`ppn/pixel_net.py`）：

```
每个像素 p 的 4 个颜色输入 x_p (RGBA)
  → 自己的小网络   a_p = tanh(W_p · x_p + b_p)      W_p (4×8)+b_p (8)，不共享卷积核
  → 邻域颜色关系   a_rel[p] = a_p + γ/4 · Σ_d s_d(p) · a[nb_d(p)]
                   s_d(p) = cos_rgb(x[p], x[nb_d])   颜色越像，邻居的响应越能传过来
  → 全局读出       logits = Σ_p W_out · a_rel[p] + b_out
```

图与图之间也用颜色联系：`ColorRelation.channel_matrix(A, B)` 给出两图 R/G/B/A 四个通道的 4×4 相关矩阵（`relation_rgb` 把 16 个通道对各映射成色相）。可训练版纯 numpy 手写反向传播 + Adam（梯度数值自检通过）；零参数版 `PixelColorRetriever` 用「整图余弦 + 0.1 × 颜色关系指纹余弦」做领域路由，再在领域内取最近问法的回答。

多源对话语料由 `scripts/build_multi_dialogue.py` 整理：**7 个领域 × 500 训练 / 120 测试 = 3500 / 840 条**（`data/multi_dialogue.json`）——养老 ElderWell(MIT)、电商客服(Apache-2.0)、心理(other)、医疗(Apache-2.0)、旅游(Apache-2.0)、百科(Apache-2.0)、自建日常(Apache-2.0)。

| 方法 | 参数 | 领域准确率 | 说明 |
|---|---|---|---|
| 零参数 · 整图余弦 | 0 | 68.6% | 纹理原型检索（DailyChat 同口径） |
| 零参数 + 颜色关系指纹 | 0 | 68.8% | 4×4 通道自相关矩阵做域原型（+0.2pt） |
| 共享权重 1×1 卷积 | 103 | 40.7% | 所有像素共用一套 4→8 权重 |
| **每像素独立小网络** | **10,303** | **82.9%** | 256 个独立 4→8 小网络 + 颜色关系传播 |
| 同上，关掉颜色关系传播 | 10,303 | 83.3% | 消融：干净准确率持平 |

颜色关系传播的真实价值在**鲁棒性**：随机抹掉 20/40/60% 像素后，每像素独立网络 74.5% / 59.6% / 33.9%，不传播 72.7% / 57.0% / 31.8%（丢 40% 像素 +2.6pt）——它是"邻居补位"，不是准确率加成。颜色噪声下无优势。

**细粒度边界（35 意图，1044 训练）**：`DailyChat` 零参数 52.9% > `PixelNet` 37.4%（train 100% 过拟合）。样本少、类别多时，专用统计索引仍更强——复杂度不等于更强，照实写。

![像素网络与颜色关系](experiments/textures/pixel_network.png)

```bash
python scripts/build_multi_dialogue.py          # 整理 7 领域语料（需先下载 data/external）
python scripts/eval_pixel_net.py                # 5 方法对照 + 鲁棒性（约 70s）
python scripts/chat_multi.py "我想退货" "我失恋了"   # 多领域对话（零参数路由）
python scripts/chat_multi.py --net "最近总是头晕"    # 用训练好的每像素网络路由
```

## 多层图片网络：每层一张 RGBA 图，点对点关系解剖（v0.7.0）

把"每像素一个小网络"再叠成真正的多层（`ppn/layered_net.py`）——**每一层本身就是一张 16×16 RGBA 图片**：

```
第 l 层是一张 (H,W,4) 图 x_l（RGB=特征，A=门控）
  图内：每像素独立 4→4 小网络  a = tanh(W_l[p]·x_l[p] + b_l[p])
        邻居按颜色相似度传响应  g = a + γ/4 · Σ_d s_d · shift_d(a)，s_d = cos_rgb(x_l[p], x_l[nb])
        下一张图                x_{l+1} = 0.5·(tanh(g)+1)   ∈ 0..1，仍是 RGBA
  层间：同位置竖直连接 = 该点的小网络 W_l[p]；任意点对关系 R_l[p,q] = cos_rgb(x_l[p], x_{l+1}[q])
  读出：logits = Σ_{h,w} x_L[h,w] · W_out + b_out
```

手写反向传播 + Adam，数值梯度自检通过。7 领域 3500/840 划分上的深度对照：

| 方法 | 层数 | 参数 | 训练 acc | 测试 acc |
|---|---|---|---|---|
| 深度 1 · 30ep | 1 | 5,155 | 74.1% | 68.1% |
| 深度 2 · 30ep | 2 | 10,275 | 69.2% | 64.9% |
| 深度 3 · 30ep | 3 | 15,395 | 67.3% | 61.8% |
| 深度 4 · 30ep | 4 | 20,515 | 72.5% | 66.9% |
| 深度 2/3 · 关颜色关系 | 2/3 | 10,275 / 15,395 | 67.5% / 67.4% | 62.0% / 61.4% |
| 深度 2 · 80ep + lr 1.5e-2 | 2 | 10,275 | 88.7% | 76.4% |
| **深度 3 · 80ep + lr 1.5e-2** | 3 | 15,395 | 87.9% | **77.4%** |
| 参照：PixelNet 每像素 4→8 · 30ep | 1 | 10,303 | — | **82.9%** |

**层间点对点解剖 `LayerAnatomy`**：`point_relation()` 给出相邻两层 256×256 点对点 RGB 余弦矩阵；`neighbor_affinity()` 图内邻域亲和；`influence()` 逐层影响图与扩散熵；`dissect()` 探针像素每层 4×4 小网络 + 下一层最相关点。样本（"运动神经元病，怎么治疗？" → 医疗 p=1.00）：同位置余弦 vs 任意点对余弦 = 0.21 vs 0.21（×0.99） / 0.82 vs 0.81（×1.01） / 0.79 vs 0.79（×0.99）——上下层同一点并不比别的点更像，信息靠该点自己的小网络改写颜色；深层颜色趋同（0.8+），关系矩阵退化成全连接；影响扩散熵 0.77 → 0.83 → 0.92（末层因求和池化恒为 1.0）。

诚实结论：固定 RGBA 四通道下，堆层（30ep 61.8–68.1%）不如把每像素小网络加宽（4→8 单层 82.9%）；深层能学但更吃优化预算（80ep 到 77.4%），颜色关系在深网里增益有限（+2.9pt / +0.4pt）。它目前更大的价值是解剖视图：每层纹理、门控、通道绑定、点对点关系、影响扩散都能直接看。

![多层图片网络与点对点关系解剖](experiments/textures/layered_network.png)

```bash
python -m ppn.layered_net                        # 多层梯度 + 过拟合自检
python scripts/eval_layered_net.py               # 深度对照 + 消融 + 解剖（约 6 分钟 CPU）
python scripts/make_layered_visual.py            # 多层网络 / 点对点解剖图
python scripts/chat_multi.py --layered "我想退货"  # 3 层图片网络路由
```

## 图片层抽象：前馈、池化……搭网络就是加几张图片（v0.8.0）

把"层"本身抽象出来（`ppn/picture_layers.py`）：每个层吃一张 (h, w, 4) RGBA 图片、吐一张 (h', w', 4) RGBA 图片，于是搭网络只是按顺序加几张图：

```
前馈层 PixelFeedForward     z = x[p]·W[p]+b[p] → a=tanh(z) → g = a + γ/4·Σ s_d shift_d(a) → y = 0.5(tanh(g)+1)   h×w，h·w·20 参
共享前馈 SharedFeedForward  同一套 4→4 权重给所有像素（1×1 卷积）                                               h×w，20 参
颜色关系层 ColorRelation     y = (1-γ)x + γ/4·Σ s_d shift_d(x)，s_d = cos_rgb(x[p], x[nb])                       h×w，0 参
平均/最大池化 Avg/MaxPool2d  每 2×2 块逐通道求均值 / 最大值（A 通道一起池化）                                    h×w → (h/2)×(w/2)，0 参
读出 Readout                logits = Σ_{h,w} x_L[h,w] · W_out + b_out                                          图 → C 类
```

```python
from ppn.picture_layers import PictureStack
net = PictureStack([("ff", {}), ("maxpool", {}), ("ff", {}), ("maxpool", {}), ("ff", {})],
                   size=16, n_classes=7)
# FF 16×16 → MaxPool 8×8 → FF 8×8 → MaxPool 4×4 → FF 4×4 → Readout
```

手写 forward/backward + Adam；六种层数值梯度自检最大误差 3.2e-4，小样本过拟合 100%（`python -m ppn.picture_layers`）。

7 领域 3500/840 划分，16×16，30 epochs：

| 配置（层栈） | 参数量 | 训练 acc | 测试 acc |
|---|---|---|---|
| `ff` | 5,155 | 73.9% | 69.3% |
| `ff+avgpool` | 5,155 | 73.1% | 70.2% |
| `ff+avgpool+ff` | 6,435 | 73.1% | 70.2% |
| `ff+avgpool+ff+avgpool+ff` | 6,755 | 72.1% | 67.1% |
| `ff+maxpool+ff` | 6,435 | 78.9% | **73.3%** |
| `ff+maxpool+ff+maxpool+ff` | 6,755 | 78.1% | 71.2% |
| `shared+avgpool+shared+avgpool+shared` | 95 | 47.6% | 47.3% |
| `shared+shared+shared` | 95 | 48.1% | 46.7% |
| `rel+avgpool+rel+avgpool+rel` | 35 | 47.1% | 45.2% |
| 80ep + lr 1.5e-2：avg 三级 / max 三级 | 6,755 | 86.3% / 93.9% | 74.3% / **76.2%** |
| 参照：PixelNet 每像素 4→8 单层 | 10,303 | — | 82.9% |
| 参照：LayeredPixelNet 深度 3 80ep | 15,395 | 87.9% | 77.4% |

诚实结论：池化 0 参数把图减半、把后面一层前馈的参数从 5120 砍到 1280 再到 320，但 30ep 下平均池化几乎不涨点（69.3→70.2%），三级栈反而 67.1%；**最大池化比平均池化高 3~4pt**（73.3 vs 70.2 / 71.2 vs 67.1，同参数同尺寸），因为它保留最亮响应、梯度只回传胜者；80ep 三级 max 栈 76.2% 用 44% 的参数逼近 LayeredPixelNet 深度 3 的 77.4%，仍不及单层 4→8 PixelNet 82.9%；共享前馈 95 参 47.3%、纯颜色关系 35 参 45.2%，训练也只有 47~50%，是表达力不够而不是过拟合。

![图片层抽象：层卡片 / 架构对照 / 摊开的图片链 / 池化解剖](experiments/textures/picture_layers.png)

```bash
python -m ppn.picture_layers                   # 6 种图片层梯度 + 过拟合自检
python scripts/eval_picture_layers.py          # 9 个图片栈 + 4 个长训练（约 6 分钟 CPU）
python scripts/make_picture_layers_visual.py   # 图片层图
python scripts/chat_multi.py --stack "我想退货"  # 图片层栈路由
```

## 卷积 / n-gram 图片层：每层尺寸可以不一样，多训练再反向传递（v0.9.0）

前馈、池化再往下拆就是卷积与 n-gram：局部像素块加权求和。`ppn/conv_net.py` 与 `ppn/conv_cnn.py` 把这件事做成「RGBA 图（或一叠 RGBA 图）→ RGBA 图」的层，每层尺寸和卷积核可不同：

| 层 | 做什么 | 图的变化 | 参数 |
|---|---|---|---|
| `PatchConv2d` 共享卷积 | k×k 4→4 卷积核 + stride 改尺寸；`pos=True` 加位置偏置 `P[h,w]` | h×w → oh×ow | k²·16+4（+ oh·ow·4） |
| `LocalPatch2d` 位置专属 n-gram | 每个像素自己一套 k×k×4→4 核读 k×k 颜色块 | h×w → oh×ow | oh·ow·(k²·16+4) |
| `MultiPatchConv2d` 多通道卷积 | Cin→Cout，每 4 通道一张 RGBA 图，共享核 + 位置偏置 | h×w×Cin → oh×ow×Cout | k²·Cin·Cout+Cout（+ oh·ow·Cout） |
| `MaxPool2d` / `AvgPool2d` | 2×2 块逐通道取最大 / 求均值 | 图缩小一半 | 0 |

```python
from ppn.picture_layers import PictureStack
from ppn.conv_cnn import ConvPictureNet
ng = PictureStack([("ngram", {"k": 3, "stride": 1, "gamma": 0.5})], size=16, n_classes=7)
cnn = ConvPictureNet([("conv", {"out": 12, "k": 3, "pos": True}), ("maxpool", {"k": 2}),
                      ("conv", {"out": 16, "k": 3, "pos": True}), ("maxpool", {"k": 2}),
                      ("conv", {"out": 16, "k": 3, "pos": True})], size=16, n_classes=7)
```

手写 forward/backward + Adam；数值梯度自检最大误差 6.3e-4（单图）/ 8.1e-5（多通道），小样本过拟合 100%。

7 领域 3500/840 划分，16×16，30ep（lr 8e-3 余弦退火到 5e-4）与 120ep 长训练：

| 配置 | 图变化 | 参数 | 训练 acc | 测试 acc |
|---|---|---|---|---|
| `conv3` 共享卷积（无位置） | 16×16 | 183 | 46.7% | 46.0% |
| `conv3+pos` | 16×16 | 1,207 | 57.9% | 56.0% |
| `conv5+pos` | 16×16 | 1,463 | 54.1% | 53.1% |
| `ngram2` | 16→15 | 15,335 | 78.4% | 70.1% |
| `ngram3` | 16×16 | 37,923 | 82.3% | 71.1% |
| `ngram3-s2` | 16→8 | 9,507 | 79.9% | 70.7% |
| `ngram3-stride3` 3 层 | 16→8→4→2 | 12,467 | 69.3% | 61.1% |
| `cnn-small+pos` 4→12→16→16 | 16→8→4 | 8,979 | 77.9% | 70.6% |
| `cnn-small-nopos` | 16→8→4 | 4,627 | 59.7% | 54.9% |
| 120ep：`ngram3` | 16×16 | 37,923 | 99.1% | **78.8%**（验证 80.2%@119，199s） |
| 120ep：`ngram3-s2` | 16→8 | 9,507 | 96.9% | **78.8%**（验证 80.1%@95，54s） |
| 参照：PixelNet 每像素 4→8 · 30ep | 16×16 | 10,303 | — | **82.9%** |

诚实结论：共享卷积平移等变、丢失哈希纹理的像素位置身份，`conv3` 46.0%（训练也只有 46.7%）；加位置偏置 P 到 56.0%（+10pt）；位置专属 n-gram 读到局部 3×3 邻居，30ep 70~71%，`stride 2` 只 9,507 参就 70.7%；逐层不同尺寸（16→8→4→2）与多通道卷积网（16→8→4，8,979 参）都能跑，但层数多、连续降采样更吃优化预算（多通道去位置偏置掉 15.7pt）。120ep 长训练把 `ngram3` / `ngram3-s2` 推到 78.8%（+7.7~8.1pt，训练已 96.9~99.1%，过拟合），超过此前 LayeredPixelNet 77.4% 和图片栈 76.2%，仍低于 PixelNet 4→8 的 82.9%（−4.1pt）。纯 CPU 即可运行，n-gram stride2 长训练 54s。

![卷积/n-gram 图片层：层卡片 / 架构对照 / 摊开的图片链 / 卷积核解剖](experiments/textures/conv_network.png)

```bash
python -m ppn.conv_net                        # 卷积/n-gram 梯度 + 过拟合自检
python -m ppn.conv_cnn                        # 多通道卷积网梯度 + 过拟合自检
python scripts/eval_conv_net.py               # 30ep 对照 + 120ep 长训练（约 12 分钟 CPU）
python scripts/make_conv_visual.py            # 卷积/n-gram 图
python scripts/chat_multi.py --conv "我想退货" # 卷积/n-gram 图片栈路由
```

## 稀疏注意力图片网络：把 N×N 邻接图涂黑，其它区域不工作（v0.10.0）

注意力 = 给像素两两之间加边。把 256 个像素两两权重 `A[p,q]` 画成一张 N×N 的图：**亮 = 有边、在工作；黑 = 被 mask 掉、权重恒 0、不参与加权也不参与回传**。稀疏注意力就是把图涂黑（`ppn/sparse_attention.py`）：

| 头类型 | 谁在工作 | 每像素边数 / 密度 | 30ep 测试 acc |
|---|---|---|---|
| `attn-full` 全注意力 full（1 头） | 全部 256 像素 | 256 / 100.0% | 46.7% |
| `attn-win1` 滑动窗口 win1（1 头） | 只看 3×3 邻域 | 8 / 3.2% | 46.3% |
| `attn-win2` 滑动窗口 win2（1 头） | 只看 5×5 邻域 | 21 / 8.4% | 46.8% |
| `attn-dil2` 空洞 dil2（1 头） | 9 个点隔 2 像素（受野 5×5） | 8 / 2.9% | 47.3% |
| `attn-block4` 块稀疏 block4（1 头） | 4×4 块内 16 个邻居，块间不通信 | 16 / 6.2% | 46.3% |
| `attn-global1` 全局+窗口 glob1（1 头） | 3×3 邻域 + 8 个角落/边中点全局像素 | 24 / 9.3% | 45.0% |
| `attn-topk8` TopK 动态 k=8（1 头） | 每行现场选 8 个，其余 N−8 个全黑 | 8 / 3.1% | 44.2% |
| `attn-topk16` TopK 动态 k=16（1 头） | 每行现场选 16 个，其余 N−16 个全黑 | 16 / 6.2% | 44.2% |
| `attn-mha-full4` 4 头全注意力 | 4 张全亮的注意力图 | 256 / 100.0% | 46.6% |
| `attn-mha-mixed4` 4 头异质稀疏 | win1 + dil2 + glob1 + topk16 | 14 / 5.4% | 50.4% |
| `attn-mha-mixed4-2L` 4 头异质稀疏 ×2 层 | 同上叠两层（555 参） | 16 / 6.1% | 46.3% |
| `attn-win2-2L` 单头 win2 ×2 层 | 两层 5×5 窗口（171 参） | 21 / 8.4% | 46.7% |
| `attn-mha-mixed4+pos` 4 头异质稀疏 + 位置偏置 P | 同上 + 每像素 4 通道 P（+1,024 参） | 14 / 5.4% | 56.8% |
| `attn-win2+pos` 单头 win2 + 位置偏置 P | 5×5 窗口 + P（+1,024 参） | 21 / 8.4% | 53.7% |

诚实结论：稀疏注意力 = 把 N×N 注意力图涂黑：滑窗 win1 只亮 3.2% 的边 46.3%，全注意力 46.7%；4 头异质稀疏（平均 5.4% 的边）50.4% 超过 4 头全注意力 46.6%，80ep 54.5% vs 47.0%；TopK 动态稀疏省边但不省时（先打分，49ms vs 全注意力 40ms），静态稀疏 win1 只用 15ms（×2.6）；补上位置偏置 P（每像素位置身份证）：滑窗 53.7%、异质 4 头 56.8%（最佳）——纯内容注意力对像素置换等变，缺的就是「我在哪」。

![稀疏注意力图片网络：mask 图谱 / 架构对照 / 训练后的真实注意力](experiments/textures/attention_network.png)

### 前沿技术的图片词典

能用图片解释的，就用图片解释（`experiments/textures/frontier_map.png`）：注意力 / 稀疏注意力（窗口·空洞·块·全局）/ TopK 动态稀疏 / 多头 = 几张 RGBA 注意力图 / 池化 = token 合并；MoE（只激活 top-k 专家图，其它专家该处 A=0）/ KV Cache（旧 K/V 图冻结）/ RoPE（位置 = 颜色身份证）/ 残差（叠印）/ LayerNorm / 扩散（噪声→干净）/ LoRA（冻大图 + 低秩薄片）/ 量化剪枝（A 门控变 0/1）用图片作类比。

![前沿模型技术图片词典](experiments/textures/frontier_map.png)

```bash
python -m ppn.sparse_attention                 # 梯度 + 过拟合自检
python scripts/eval_attention.py --jobs 8      # 12 配置 30ep + 2 个 80ep 长训练
python scripts/make_attention_visual.py        # 稀疏注意力图
python scripts/make_frontier_visual.py         # 前沿技术图片词典
python scripts/chat_multi.py --attn "我想退货" # 稀疏注意力图片网络路由
```

## 大图 × 深层图片网络：32×32 RGBA 图叠到 11 层，从头训练（v0.12.0）

每层图从 16×16 放大到 **32×32（1024 像素）**，层数试到 1~11 层，从随机初始化从头训练（训练代码 `scripts/eval_big_picture.py` + 权重 `experiments/big_picture_model.npz`、`experiments/big_deep_model.npz` 一并发布）。任务同 v0.6–v0.10：7 领域 3500 训练 / 840 测试；图变大后同一句话的 token 洒到 4 倍像素上更稀（有颜色像素 46.0%→17.3%，平均 A 0.138→0.045）。

| 配置（30ep，batch 64，lr 8e-3） | 层数 | 参数 | 测试 |
|---|---|---|---|
| small16-ff / small16-deep5 / small16-deep8 | 1 / 5 / 8 | 5,155 / 6,755 / 13,475 | 69.3% / 71.2% / 62.0% |
| big32-ff / big32-ff4（不池化叠 4 层） | 1 / 4 | 20,515 / 81,955 | 69.2% / 53.6% |
| big32-deep3 / deep5 / deep8 / deep11 | 3 / 5 / 8 / 11 | 25,635 / 26,915 / 53,795 / 80,675 | 74.1% / **74.3%** / 63.6% / 42.7% |
| big32-ngram3-s2（3×3 位置专属核 stride 2） | 1 | 37,923 | **80.0%** |
| big32-ngram2L（32→16→8→4） | 3 | 40,291 | 76.5% |
| 长训练 80ep：big32-ngram3-s2 / big32-ngram2L | 1 / 3 | 37,923 / 40,291 | **81.5%** / 78.6% |

结论：图变大有用但看层——同层数 5 层 FF 栈 16×16 71.2% → 32×32 74.3%；同参数 37,923 的 3×3 n-gram 16×16 30ep 71.1%/120ep 78.8% → 32×32 30ep 80.0%/80ep 81.5%（stride 2 多看了上下文）。层数不是越多越好：32×32 FF 栈 1→3/5 层 69.2→74.3%，8/11 层掉到 63.6%/42.7%（11 层训练集仅 44.1%，无残差/归一化优化不动）；不池化叠 4 层 53.6% 反降。81.5% 仍低于 PixelNet 4→8 82.9%。图 `experiments/textures/big_picture_network.png`；`chat_multi.py --big` / `--big-deep` 可直接试。

## 门控与 MoE：`1+2=？` 为什么会被答成安慰

关掉门控时的真实输出（`python scripts/chat.py --no-route "1+2=？"`）：

```
你> 1+2=？
PPN> yeah！我也替你高兴。   [mood_happy · 0.191]
```

不是模型笨，是**没有门控**——所有输入都被硬塞给 35 个闲聊意图里得分最高的那个（0.191 也是最高）。补一层门控 `ppn/router.py` 就成了真正的 MoE：

| 专家 | 类型 | 参数 | 冻结 | 能力 |
|---|---|---|---|---|
| `ops` | 图像算子算术 | 0 | 是 | 精确，可外推 |
| `mathnet` | 学习式算术 | 3.9 万 | 否 | 内插，外推归零 |
| `chat` | 意图纹理检索 | 0 | 是 | 内插，有弃答门控 |

门控是确定性规则（一行正则认算式），实测算式召回 1.0、闲聊直通 1.0。

### 冻结在这里是看得见的

别的框架里冻结只是一行 `requires_grad=False`，你只能相信日志。这里专家就是一组纹理图：冻结 = 图的字节没变，不冻结 = 每轮被反向传播重画。

![MoE 与冻结](experiments/textures/moe_freeze.png)

A 门控把 6 句话分给两个专家；B 冻结专家 3 轮后意图纹理**逐字节相同**（blake2b 哈希一致）、ΔW≡0；C 可训练专家 `W1 (64×96)` 逐轮被重写，`‖ΔW‖ = 2.45 → 1.11 → 1.02 → 0.93`，累积 4.13（红=正权重，蓝=负权重）。

MoE 不是玄学：它只是「这次用哪几张图」，冻结就是「这几张图不许改」。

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
ppn/       编码器/纹理层/关系算子/四后端/四套引擎（统计/混合/对话/算术）+ 算子算术 + 门控 MoE + 惩罚纹理 + 像素网络(pixel_net.py) + 多层图片网络(layered_net.py) + 图片层抽象(picture_layers.py) + 卷积/n-gram(conv_net.py) + 多通道卷积图片网(conv_cnn.py) + 稀疏注意力图片网络(sparse_attention.py)
scripts/   数据准备/多源语料/对比实验/NPU与GPU基准/对话与算术（eval_math_scale.py）/像素网络与大图深层栈（eval_big_picture.py 训练代码）/可视化/上传脚本
experiments/  纹理图片 + 全部实验 JSON 数据
publish/   GitHub 与 ModelScope 发布材料
```

## 更新日志

### v0.12.0 — 2026-12-15
- **大图 × 深层图片栈 `scripts/eval_big_picture.py`**（从头训练）：每层 RGBA 图 16×16 → 32×32，层数 1~11（FF/MaxPool/Ngram，32→16→8→4）。30ep：16×16 最强 71.2%；32×32 FF 栈 1/3/5/8/11 层 69.2/74.1/74.3/63.6/42.7%；不池化 4 层 53.6%；同参数 37,923 的 n-gram stride 2：30ep 80.0%、80ep **81.5%**（训练 99.1%），3 层 ngram 栈 76.5%/78.6%。单步（batch 64）7ms→149ms 随尺寸/层数上涨。结论：图变大有用（n-gram 位置核 + stride 2 多看上下文），层数 1→5 涨、8/11 崩（训练集也低，优化不动），池化 0 参是深栈活下来的关键；81.5% 仍低于 PixelNet 4→8 82.9%。权重 big_picture_model.npz / big_deep_model.npz 与训练代码一并发布；`chat_multi.py --big/--big-deep`；版本 0.12.0。
- 新图 `experiments/textures/big_picture_network.png`（1640×2204，A 16 vs 32 / B 对照表 / C 5 层逐层摊开 / D 流水账 / E 结论）。

### v0.11.0 — 2026-12-15
- **乘法题量实验 `scripts/eval_math_scale.py`**：三位 0–999 抽 2 千/1 万/10 万题、heldout 4000 道不相交；`sum` 235 维 / `outer` 973 维（数位对外积取值直方图 9×82）。40ep：10万 sum 17.0%、outer 48.5%；outer 150ep 10万 **88.6%**（train 94.2%）；hidden 192 40ep 81.0%；1 万题 outer 即使 150ep 仍 0.4%。半区 10 万 outer 87.2%，未见高位 5–9 整题 0% 但个/十位 99.9%/97.6%。教训：int8 百位乘法溢出写坏真值，改 int64 重跑；两位 33.7% 锚点复现。
- 新图 `experiments/textures/math_scale.png`，出图 `scripts/make_math_scale_visual.py`；版本 0.11.0。

### v0.10.0 — 2026-12-15
- **稀疏注意力图片网络 `ppn/sparse_attention.py`**：注意力 = 像素间 N×N 邻接图（亮=工作，黑=mask 权重 0）；`SparseAttentionPicture` 支持 full / window / dilated / block / global / topk 稀疏头、异质多头、可选位置偏置 P；窗口/空洞/块/全局走真稀疏收集，TopK 先全打分再选 k 个；`AttentionPictureNet` 手写 backward + Adam。梯度自检 3.0e-3 / 8.2e-3 / 7.5e-3，小样本过拟合 100%。
- 实测（7 领域 3500/840，16×16）：单头 full 46.7%、win1 46.3%、win2 46.8%、dil2 47.3%、block4 46.3%、global1 45.0%、topk8/16 44.2%；4 头 full 46.6% vs 异质稀疏 50.4%（密度 5.4%），80ep 47.0% vs 54.5%；+位置偏置 P：win2 53.7%、异质 4 头 56.8%（最佳，1,319 参）。单步（batch 32）full 40ms / win1 15ms / topk8 49ms。仍低于 PixelNet 82.9%，换来的是每头 N×N 注意力图直接可解释。
- 新图 `attention_network.png`（mask 图谱 / 架构对照 / 训练后真实注意力）、`frontier_map.png`（17 项前沿技术图片词典）；`chat_multi.py --attn`；`start.bat` 扩到 29 项；版本 0.10.0。

### v0.9.0 — 2026-12-15
- **卷积 / n-gram 单图片层 `ppn/conv_net.py`**：`PatchConv2d`（共享 k×k 4→4 卷积核 + stride 改尺寸 + 可选位置偏置 P / 邻居颜色关系）与 `LocalPatch2d`（位置专属 k×k×4→4 n-gram 卷积核，支持 hidden / stride）。数值梯度最大误差 6.3e-4，小样本过拟合 100%。
- **多通道卷积图片网络 `ppn/conv_cnn.py`**：`MultiPatchConv2d`（Cin→Cout，每 4 通道一张 RGBA 图，共享核 + 位置偏置）与 `ConvPictureNet`（逐层不同尺寸/通道数，MaxPool/AvgPool，中心化读出）。数值梯度最大误差 8.1e-5，小样本过拟合 100%。
- **评测 `scripts/eval_conv_net.py`**（7 领域 3500/840）：`conv3` 46.0% / `+pos` 56.0% / `conv5+pos` 53.1%；`ngram2` 70.1%、`ngram3` 71.1%、`ngram3-s2` 70.7%（9,507 参）；3 层不同尺寸 n-gram 栈 61.1%；多通道卷积网 16→8→4 70.6%（8,979 参）/ 去位置偏置 54.9%。120ep 长训练 `ngram3` 78.8%（验证 80.2%@119，199s）、`ngram3-s2` 78.8%（验证 80.1%@95，54s）。仍低于 PixelNet 4→8 的 82.9%。
- 新图 `conv_network.png`、数据 `conv_net_results.json`、模型 `conv_stack_model.npz`（37,923 参）；`chat_multi.py --conv`；`start.bat` 扩到 27 项；`ppn` 导出 `PatchConv2d` 等，版本 0.9.0。

### v0.8.0 — 2026-12-15
- **图片层抽象 `ppn/picture_layers.py`**：统一 `PictureLayer.forward/backward`，每层 (h,w,4) RGBA 图 → (h',w',4) RGBA 图。层：`PixelFeedForward`（逐像素 4→4 + 邻居颜色关系）、`SharedFeedForward`（1×1 卷积，20 参）、`ColorRelationLayer`（0 参凸组合）、`AvgPool2d` / `MaxPool2d`（2×2 块，0 参，图减半）、读出；`PictureStack(spec)` 顺序叠层 + 求和读出，`forward_layers` 返回每层一张图。六种层数值梯度自检最大误差 3.2e-4，小样本过拟合 100%。
- **评测 `scripts/eval_picture_layers.py`**（7 领域 3500/840）：30ep：ff 69.3%、+avgpool 70.2%、ff+avgpool+ff 70.2%、三级 avg 67.1%、ff+maxpool+ff 73.3%、三级 max 71.2%、shared 池化栈 47.3%（95 参）、rel 栈 45.2%（35 参）；80ep：三级 avg 74.3%、max 76.2%（6,755 参）。结论：池化省参数、max 比 avg 高 3~4pt，整体仍不及单层 4→8 PixelNet 82.9%。
- 新图 `picture_layers.png`、数据 `picture_layers_results.json`、模型 `picture_stack_model.npz`（6,755 参）；`chat_multi.py --stack`；`start.bat` 扩到 25 项。

### v0.7.0 — 2026-12-15
- **多层图片网络 `ppn/layered_net.py`**：每层一张 16×16 RGBA 图，图内每像素 4→4 小网络 + 邻域颜色关系，层间同位置对齐；手写反向传播 + Adam（梯度自检通过，小样本过拟合 100%）。
- **点对点关系解剖 `LayerAnatomy`**：256×256 点对点关系矩阵、邻域亲和、上下层 4×4 通道绑定、逐层影响图 + 扩散熵、探针像素报告。
- **评测 `scripts/eval_layered_net.py`**：30ep 深度 1/2/3/4 = 68.1% / 64.9% / 61.8% / 66.9%；关颜色关系 62.0% / 61.4%；80ep 深度 2/3 = 76.4% / 77.4%；参照 PixelNet 4→8 82.9%。结论：堆层不如加宽，深层更吃优化预算。
- 新图 `layered_network.png`、数据 `layered_net_results.json`、模型 `layered_net_model.npz`（深度 3，15,395 参数）；`chat_multi.py --layered`；`start.bat` 扩到 23 项。

### v0.6.0 — 2026-12-15
- **多源对话语料**：`scripts/build_multi_dialogue.py` 整理 ModelScope 上 6 个公开中文对话数据集（养老/电商/心理/医疗/旅游/百科）+ 自建日常 = 7 领域 × 500 训练 / 120 测试。
- **像素网络 `ppn/pixel_net.py`**：每个像素一个独立 4→8 小网络（10,303 参数）+ 邻域颜色关系传播 + 跨图 4×4 通道关系矩阵；手写反向传播通过数值梯度自检。
- **评测**：领域路由 零参数 68.6% / 68.8% → 每像素独立网络 82.9%（共享权重仅 40.7%）；关系传播干净持平（82.9% vs 83.3%），丢 40% 像素 +2.6pt；35 意图 DailyChat 52.9% > PixelNet 37.4%。
- **多领域对话 `scripts/chat_multi.py`**（`--net` 用像素网络路由）；`start.bat` 扩到 21 项；新图 `pixel_network.png`。

### v0.5.0 — 2026-12-15
- **跳过训练**：leave-one-op-out（被跳过运算 heldout 0.4%–1.6%，见过的运算 52%–87%）+ few-shot 曲线（加法 2000 题到 100%，乘法 8000 题仍 33.7%）。
- **RGB 惩罚纹理 + 算错惩罚训练**：R=预测 / G=真值 / B=误差幅度；错题权重 ×2 的四则对照与强度扫描（乘法反降 8.9pt，诚实负结果）。
- 新图 `skip_inspire.png`、`penalty_rgb.png`；`start.bat` 扩到 18 项。

### v0.4.0 — 2026-12-15
- 见上：门控 MoE、图像算子精确算术（外推 100%）、冻结可视化、场景扩到 35 意图。

### v0.3.0 — 2026-12-15
- **四则运算**：位对齐纹理 + `MathNet`（heldout 加法 99.9%、减法 100%、除法 64.1%、乘法 33.7%），再加 `ppn/math_ops.py` 图像算子路线——0 参数，四则 heldout 与外推**全部 100%**。
- **门控 MoE**：`ppn/router.py` 修掉 `1+2=？` 被答成安慰的问题；新增 MoE/冻结可视化（冻结专家 3 轮字节完全一致，可训练专家 ΔW 逐轮非零）。
- **日常对话**：35 意图 / 332 问法 / 136 回复，新增打车、问诊、投诉、租房；同义改写 74.3%，零重叠 47.4%，弃答后应答内准确 57.3%。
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
