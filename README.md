# PicturePointNet

> 每一层神经网络都是一层图片。神经网络无非描述关系——那就用 RGB、明度、透明度和经典图像算子来直接描述它，绕开 CUDA，在 CPU、NPU 和老显卡上跑。

一个**概念验证**项目：把文本编码成 RGBA 纹理，把"像素之间的关系"当成神经网络的连接，用统计学与几十年前的图像处理接口做问答。附带两套引擎的对比实验。

- **魔搭社区**：[Yxpilow/PicturePointNet](https://modelscope.cn/models/Yxpilow/PicturePointNet)
- **GitHub**：[yxpil/PicturePointNet](https://github.com/yxpil/PicturePointNet)

> 当前版本 **v0.12.0**：纹理问答 + 日常对话（35 意图）+ 图像算子精确算术（外推 100%）+ 门控 MoE + 冻结可视化 + 跳过训练/算错惩罚 + 7 领域多源对话 + 每像素一个小网络/颜色关系 + 多层 RGBA 图片网络 + 图片层抽象（前馈/池化/读出）+ 卷积 / n-gram 图片层（长训练到 78.8%）+ 稀疏注意力图片网络（注意力就是 N×N 图片，稀疏 = 涂黑其它区域）+ 前沿技术图片词典 + 乘法题量堆到 10 万题（外推关系 88.6%）+ **32×32 大图 × 最多 11 层图片栈（从头训练，同参数 n-gram 80ep 81.5%）**，更新日志见文末。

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

## 多层图片网络：用多层 RGBA 图片搭多层神经网络（v0.7.0）

v0.6.0 是"一张图里住着 256 个像素小网络"；这一版把它叠成真正的多层（`ppn/layered_net.py`）——**每一层本身就是一张 16×16 RGBA 图片**：

```
第 l 层是一张 (H,W,4) 图 x_l（RGB=特征，A=门控）
  图内：每个像素 p 拥有自己的 4→4 小网络   a = tanh(W_l[p]·x_l[p] + b_l[p])
        邻居按颜色相似度传递响应          g = a + γ/4 · Σ_d s_d · shift_d(a)，s_d = cos_rgb(x_l[p], x_l[nb])
        得到下一张图                      x_{l+1} = 0.5·(tanh(g)+1)   ∈ 0..1，仍是 RGBA 图
  层间：同位置竖直连接 = 该点的小网络 W_l[p]；任意点对关系 R_l[p,q] = cos_rgb(x_l[p], x_{l+1}[q])
  读出：logits = Σ_{h,w} x_L[h,w] · W_out + b_out
```

反向传播纯 numpy 手写 + Adam；深度 2 数值梯度自检最大绝对误差 7.6e-3，小样本过拟合自检 100%（`python -m ppn.layered_net`）。每层受 RGBA 四通道约束（每像素每层 4→4，20 参），深度 L 参数 = L×256×20 + 35。

评测（`scripts/eval_layered_net.py`，同一 7 领域 3500 训练 / 840 测试划分，纯 CPU）：

| 方法 | 层数 | 参数 | 训练 acc | 测试 acc |
|---|---|---|---|---|
| 深度 1 · 30ep | 1 | 5,155 | 74.1% | 68.1% |
| 深度 2 · 30ep | 2 | 10,275 | 69.2% | 64.9% |
| 深度 3 · 30ep | 3 | 15,395 | 67.3% | 61.8% |
| 深度 4 · 30ep | 4 | 20,515 | 72.5% | 66.9% |
| 深度 2 · 关颜色关系（γ=0） | 2 | 10,275 | 67.5% | 62.0% |
| 深度 3 · 关颜色关系（γ=0） | 3 | 15,395 | 67.4% | 61.4% |
| 深度 2 · 80ep + lr 1.5e-2 | 2 | 10,275 | 88.7% | 76.4% |
| **深度 3 · 80ep + lr 1.5e-2** | 3 | 15,395 | 87.9% | **77.4%** |
| 参照：PixelNet 每像素 4→8 · 30ep | 1 | 10,303 | — | **82.9%** |

诚实结论：
- **加深不等于更强**：同样 30 epochs，单层 68.1%、2–4 层只有 61.8–66.9%，都低于同参数量的 PixelNet 4→8（82.9%）。每层被 RGBA 压成 4 通道，堆层没买到新特征，反而把优化变难；把每像素小网络加宽（4→8，40 参）比加一层（4→4，20 参）更划算。
- **深层能学，只是慢**：80 epochs、lr 1.5e-2 后深度 2/3 到 76.4% / 77.4%（训练 88%），仍差 4→8 单层 5.5pt。
- **颜色关系传播在深网里增益有限**：深度 2 消融 64.9% vs 62.0%（+2.9pt），深度 3 61.8% vs 61.4%（+0.4pt）。

### 多层图片之间点与点关系的解剖（LayerAnatomy）

`LayerAnatomy(net)` 把训练好的多层图片网络拆开看：

- **每层纹理**：x0 输入 → 第 1/2/3 层 RGB 图 + 各层门控 A（第四通道，像素级开关）。
- **层间点对点关系** `point_relation(x_l, x_{l+1})`：第 l 层 256 个点 × 第 l+1 层 256 个点的 RGB 余弦矩阵（256×256 关系图，对角线 = 同位置上下层）。解剖样本（"运动神经元病，怎么治疗？" → 预测医疗 p=1.00）实测 **L0→L1 同位置 0.21 vs 任意点对 0.21（×0.99）；L1→L2 0.82 vs 0.81（×1.01）；L2→L3 0.79 vs 0.79（×0.99）**。含义：上下层同一个点并不比别的点更像——信息不是靠颜色自相似"复印"过去，而是靠该点自己的 4×4 小网络把颜色改写掉；到深层颜色趋同（余弦 0.8+），关系矩阵退化成"全连接"。
- **图内邻域亲和** `neighbor_affinity`：4 邻域 RGB 余弦均值，就是颜色关系传播的权重 s_d。
- **逐层影响图** `influence(x)`：反传给 |∂logit/∂x_l|，看输入每个像素对答案的影响如何逐层扩散。样本上空间扩散熵（0=单点 / 1=全图均匀）0.77（输入）→ 0.83 → 0.92（隐藏层逐层摊开；最后一层因求和池化梯度天然处处相等，恒为 1.00）。
- **探针像素**：取第 0 层影响最大的点 p，画出它在每层的 W_l[p]（4×4 红正蓝负色块）与它在下一层最相关的 3 个点。样本 p=(0,0)：下一层最相关的是 (15,1) 0.962、(6,2) 0.958、(10,15) 0.957——都不是自己的 4 邻域，点对点关系已被小网络重排。

![多层图片网络与点对点关系解剖](experiments/textures/layered_network.png)

```bash
python -m ppn.layered_net                        # 多层梯度自检 + 小样本过拟合自检
python scripts/eval_layered_net.py               # 深度对照 + 消融 + 解剖（约 6 分钟 CPU）
python scripts/eval_layered_net.py --anatomy-only # 复用模型只重算解剖样本
python scripts/make_layered_visual.py            # 多层图片网络 / 点对点解剖图
python scripts/chat_multi.py --layered "我想退货"  # 用 3 层图片网络路由
```

诚实结论：多层图片网络在"结构"上把每层真的做成了一张 RGBA 图，点对点关系可画、可量、可证伪；但在 16×16 固定四通道的分类任务上，它没有打败"每像素 4→8 的单层宽网络"。目前它更大的价值是解剖视图——同位置/任意点关系、上下层通道绑定、每层门控、影响扩散都能直接看。

## 图片层抽象：前馈、池化……搭网络就是加几张图片（v0.8.0）

v0.7.0 只有一种层（逐像素 4→4 前馈 + 颜色关系）叠几遍；这一版把"层"本身抽象出来（`ppn/picture_layers.py`）——统一接口 `forward(x) -> y` / `backward(dy, cache) -> (dx, grads)`，**每层吃一张 (h, w, 4) RGBA 图、吐一张 (h', w', 4) RGBA 图**，所以换层 = 换一张图：

| 图片层 | 做什么 | 图的变化 | 参数 |
|---|---|---|---|
| `PixelFeedForward` 前馈层 | 每像素独立 4→4 小网络 + 邻居颜色关系（`s_d = cos_rgb`，常数权重） | h×w → h×w | h·w·20 |
| `SharedFeedForward` 共享前馈 | 同一套 4→4 权重给所有像素（1×1 卷积） | h×w → h×w | 20 |
| `ColorRelationLayer` 颜色关系层 | `y = (1-γ)x + γ/4·Σ_d s_d shift_d(x)`（凸组合，仍在 0..1） | h×w → h×w | 0 |
| `AvgPool2d` / `MaxPool2d` 池化层 | 每 2×2 像素块逐通道求均值 / 最大值（A 通道一起池化） | h×w → (h/2)×(w/2) | 0 |
| 读出 Readout | 求和池化 `Σ_{h,w} x_L[h,w] @ W_out + b_out` + softmax | 图 → C 类 | 4C+C |

```python
from ppn.picture_layers import PictureStack
net = PictureStack([("ff", {}), ("maxpool", {}), ("ff", {}), ("maxpool", {}), ("ff", {})],
                   size=16, n_classes=7)
net.describe()
# FF(γ=0.5) 16×16 → MaxPool 16×16→8×8 → FF(γ=0.5) 8×8 → MaxPool 8×8→4×4 → FF(γ=0.5) 4×4 → Readout 4×4
pics, caches = net.forward_layers(x)   # 6 张图：输入 16×16 → 16×16 → 8×8 → 8×8 → 4×4 → 4×4
```

手写 forward / backward + Adam；六种层（ff γ>0、avgpool、ff γ=0、maxpool、rel、shared）数值梯度自检最大绝对误差 3.2e-4，小样本过拟合 100%（`python -m ppn.picture_layers`）。

评测（`scripts/eval_picture_layers.py`，同一 7 领域 3500 训练 / 840 测试划分，16×16，30 epochs / batch 64 / lr 8e-3，纯 CPU）：

| 配置（层栈 = 图片链） | 参数量 | 训练 acc | 测试 acc |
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
| 80ep + lr 1.5e-2：`ff+avgpool+ff+avgpool+ff` | 6,755 | 86.3% | 74.3% |
| 80ep + lr 1.5e-2：`ff+maxpool+ff+maxpool+ff` | 6,755 | 93.9% | **76.2%** |
| 参照：PixelNet 每像素 4→8 单层 | 10,303 | — | **82.9%** |
| 参照：LayeredPixelNet 深度 3 · 80ep | 15,395 | 87.9% | 77.4% |

诚实结论：
- **池化 0 参数把图减半，把后面层砍到 1/4**：16×16 前馈 5120 参 → 8×8 前馈 1280 参 → 4×4 前馈 320 参；但 30ep 下平均池化几乎不涨点（69.3% → 70.2%），三级平均池化栈反而 67.1%（更吃优化预算，训练 72.1%）。
- **池化方式有差**：同参数量、同图尺寸，最大池化比平均池化两级 +3.1pt（73.3% vs 70.2%）、三级 +4.0pt（71.2% vs 67.1%）——最大池化保留最亮响应，反向只回传胜出的那个像素。
- **80ep 的三级 max 栈 76.2%**（训练 93.9%，已开始过拟合）用 44% 的参数量逼近 LayeredPixelNet 深度 3 的 77.4%（15,395 参），仍差 1.2pt，也没超过"一张图里塞更多参数"的单层 4→8 PixelNet 82.9%。
- **共享前馈 95 参 47.3%、纯颜色关系 35 参 45.2%**，训练也只有 47~50%：不是过拟合，是这两类层只有共享线性变换 / 固定邻域颜色滤波，表达力不够。

![图片层抽象：层的种类 / 架构对照 / 摊开的图片链 / 池化解剖](experiments/textures/picture_layers.png)

```bash
python -m ppn.picture_layers                  # 6 种图片层数值梯度自检 + 小样本过拟合自检
python scripts/eval_picture_layers.py         # 9 个图片栈 + 4 个 80ep 长训练（约 6 分钟 CPU）
python scripts/eval_picture_layers.py --reconclude  # 不训练，只按结果重算结论
python scripts/make_picture_layers_visual.py  # 层的种类 / 图片链 / 池化解剖图
python scripts/chat_multi.py --stack "我想退货"  # 用图片层栈（前馈+池化）路由
```

## 卷积 / n-gram 图片层：每层尺寸可以不一样，多训练再反向传递（v0.9.0）

前馈、池化再往下拆一层，本质就是卷积与 n-gram：**局部像素块加权求和**。这一版把这件事做成正经的图片层，而且每层的尺寸、卷积核都可以不同（`ppn/conv_net.py`、`ppn/conv_cnn.py`）：

| 层 | 做什么 | 图的变化 | 参数 |
|---|---|---|---|
| `PatchConv2d` 共享卷积 | `k×k` 卷积核（4→4），stride 改变尺寸；`pos=True` 时每个输出位置加 4 通道位置偏置 `P[h,w]` | h×w → oh×ow | `k²·16+4`（+ `oh·ow·4`） |
| `LocalPatch2d` 位置专属 n-gram | 每个像素拥有自己的 `k×k×4→4` 卷积核读 `k×k` 颜色块；`stride 2` 直接缩图 | h×w → oh×ow | `oh·ow·(k²·16+4)` |
| `MultiPatchConv2d` 多通道卷积 | `Cin→Cout`（每 4 通道 = 一张 RGBA 图），共享核 + 位置偏置，层尺寸逐层不同 | h×w×Cin → oh×ow×Cout | `k²·Cin·Cout+Cout`（+ `oh·ow·Cout`） |
| `MaxPool2d` / `AvgPool2d` | 2×2 块逐通道取最大 / 求均值 | h×w → (h/2)×(w/2) | 0 |
| 读出 | `Σ_{h,w}(x_L[h,w]-0.5) @ W_out + b_out`（先减 0.5 中心化防 logits 饱和） | 图 → C 类 | `Cout·C+C` |

```python
from ppn.picture_layers import PictureStack
from ppn.conv_cnn import ConvPictureNet

# 单图卷积：strides 让每层尺寸不同（16→8→4）
net = PictureStack([("conv", {"k": 3, "stride": 2, "pos": True}),
                    ("conv", {"k": 3, "stride": 2, "pos": True}),
                    ("conv", {"k": 3, "stride": 1, "pos": True})], size=16, n_classes=7)
# 位置专属 3×3 n-gram（每像素一套核）
ng = PictureStack([("ngram", {"k": 3, "stride": 1, "gamma": 0.5})], size=16, n_classes=7)
# 多通道卷积图片网络：一层 = 一叠 RGBA 图，16→8→4
cnn = ConvPictureNet([("conv", {"out": 12, "k": 3, "pos": True}), ("maxpool", {"k": 2}),
                      ("conv", {"out": 16, "k": 3, "pos": True}), ("maxpool", {"k": 2}),
                      ("conv", {"out": 16, "k": 3, "pos": True})], size=16, n_classes=7)
cnn.describe()
# Conv4→12 k3s1+pos 16×16 → MaxPool2 16×16→8×8 → Conv12→16 k3s1+pos 8×8 → MaxPool2 8×8→4×4 → Conv16→16 k3s1+pos 4×4 → Readout 4×4×16
```

手写 forward/backward + Adam；`python -m ppn.conv_net` 五种卷积/n-gram 设置数值梯度最大绝对误差 **6.3e-4**，`python -m ppn.conv_cnn` 多通道卷积栈（含 maxpool/avgpool）**8.1e-5**；小样本过拟合均 100%。

评测（`scripts/eval_conv_net.py`，同一 7 领域 3500 训练 / 840 测试，16×16；30ep = batch 64、lr 8e-3 余弦退火到 5e-4；长训练 = 120ep 同退火；纯 CPU）：

| 配置 | 图/层变化 | 参数 | 训练 acc | 测试 acc |
|---|---|---|---|---|
| `conv3`（共享卷积，无位置） | 16×16 图，183 参 | 183 | 46.7% | 46.0% |
| `conv3+pos`（+位置偏置） | +P 16×16×4 | 1,207 | 57.9% | 56.0% |
| `conv5+pos`（5×5 核） | +P 16×16×4 | 1,463 | 54.1% | 53.1% |
| `ngram2`（位置专属 2×2 n-gram） | 16×16 → 15×15 | 15,335 | 78.4% | 70.1% |
| `ngram3`（位置专属 3×3 n-gram） | 16×16 → 16×16 | 37,923 | 82.3% | 71.1% |
| `ngram3-s2`（3×3 核 stride 2） | 16×16 → 8×8 | 9,507 | 79.9% | 70.7% |
| `ngram3-stride3`（3 层 n-gram） | 16→8→4→2 | 12,467 | 69.3% | 61.1% |
| `cnn-small+pos`（多通道卷积网，4→12→16→16） | 16→8→4，每层 1→3→4→4 张 RGBA 图 | 8,979 | 77.9% | 70.6% |
| `cnn-small-nopos`（去位置偏置） | 同上但无 P | 4,627 | 59.7% | 54.9% |
| 120ep：`ngram3` | 16×16 图 | 37,923 | 99.1% | **78.8%**（验证最佳 80.2%@119，199s） |
| 120ep：`ngram3-s2` | 16×16 → 8×8 | 9,507 | 96.9% | **78.8%**（验证最佳 80.1%@95，54s） |
| 参照：PixelNet 每像素 4→8 单层 · 30ep | 16×16 图 | 10,303 | — | **82.9%** |
| 参照：LayeredPixelNet 深度 3 · 80ep | 16→16→...→16 多层 | 15,395 | 87.9% | 77.4% |
| 参照：图片栈 maxpool 三级 · 80ep | 16→8→4 | 6,755 | 93.9% | 76.2% |

诚实结论：
- **能跑，而且真省**：纯 numpy 乘加；`ngram3-s2` 30ep 只要 13.4s，120ep 54s；本机纯 CPU 上共享卷积单层 30ep 43s。老显卡/老框架的 Conv2d 思路完全成立。
- **共享卷积输在少了个"我在哪"**：`conv3` 平移等变，46.0%（训练 46.7%，不是过拟合是欠表达）；加位置偏置 P 后 56.0%（+10.0pt）。哈希纹理把词身份写在像素落点上，共享核把位置身份也共享没了；`k=5` 大核 53.1%，并不比 `k=3` 好。
- **位置专属 n-gram 才是这条线的正解**：每像素自己的 `k×k×4→4` 核把邻居颜色联合进来，`k=3` 30ep 71.1%；但每位置 `k²·16=144` 权比 PixelNet 每像素 4→8 的 32 权多得多，更易过拟合；`stride 2` 把位置数减到 1/4（9,507 参）仍 70.7%，性价比最高。
- **逐层不同尺寸能做，但连续 stride 2 / 加层更吃优化预算**：3 层 n-gram（16→8→4→2，12,467 参）30ep 61.1%；多通道卷积网（16→8→4，8,979 参）70.6%，去掉位置偏置 54.9%（−15.7pt）。层尺寸可变、参数共享都可直接画出来，但固定 16×16 四通道纹理上深度本身不送准确率。
- **多训练非常有用，但天花板是泛化**：120ep 把 `ngram3` / `ngram3-s2` 从 71.1% / 70.7% 推到 **78.8% / 78.8%**（+7.7 / +8.1pt），训练已到 99.1% / 96.9%——后段明显过拟合，验证最佳出现在 95–119 ep。它超过此前 LayeredPixelNet 77.4% 和图片栈 76.2%，但仍低于 PixelNet 逐像素 4→8 的 82.9%（差 4.1pt，后者只用 30ep、10,303 参）。卷积 / n-gram 没有输在能不能算，输在“位置身份 + 每像素 32 权”的正则化恰好。

![卷积/n-gram 图片层：层卡片 / 架构对照 / 摊开的图片链 / 卷积核解剖](experiments/textures/conv_network.png)

```bash
python -m ppn.conv_net                        # 卷积/n-gram 层数值梯度 + 小样本过拟合自检
python -m ppn.conv_cnn                        # 多通道卷积图片网梯度 + 过拟合自检
python scripts/eval_conv_net.py               # 9 个 30ep 配置 + 2 个 120ep 长训练（约 12 分钟 CPU）
python scripts/eval_conv_net.py --reconclude  # 不训练，只按结果重算结论
python scripts/make_conv_visual.py            # 卷积/ngram 图（层卡片/架构表/摊开链/核解剖）
python scripts/chat_multi.py --conv "我想退货" # 用训练好的 n-gram 图片栈路由
```

## 稀疏注意力图片网络：把 N×N 邻接图涂黑，其它区域不工作（v0.10.0）

用户的问题：**能不能勉强解释稀疏注意力——它关注某个区域时，其它区域不工作？** 能，而且在这个项目里它一点都不玄：

    一层 = 一张 RGBA 图 → 另一张 RGBA 图；注意力 = 给像素两两之间加边。

把 N 个像素（16×16 = 256）两两之间的注意力权重 `A[p,q]` 画成一张 N×N 的图：**亮 = 这对像素有边、在工作；黑 = 被 mask 掉、权重恒为 0、不参与加权也不参与回传**。稀疏注意力就是把这张图涂黑：

| 头类型 | mask：谁在工作 | 每像素边数 / 密度 | 30ep 测试 acc |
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

实现（`ppn/sparse_attention.py`）：

- `SparseAttentionPicture`（一层多头稀疏注意力）：每头一套共享 4→4 的 `Wq/Wk/Wv`，`A = softmax(QKᵀ/√4)`（带 mask 的项为 −∞ → 权重 0），`AV` 加残差与 `Wo` 叠回**一张** RGBA 图：`y = 0.5(tanh(x + merge)+1)`，尺寸不变。
- 窗口 / 空洞 / 块 / 全局走**真正的稀疏收集**：邻居表只 gather 被选中的 M 条边（前向反向都省算力，反向用 bincount scatter）；`TopK` 必须先给所有 N 个点打分再选 k 个（打分成本省不掉，实测更慢）；`global` = 普通查询看「窗口 + 8 个角落/边中点全局像素」，全局像素自己看全图（Longformer 式）。
- 多头 = 一层里同时算几张 RGBA 注意力图（`heads=[{...}, {...}]` 可异质稀疏），再叠回一张图。
- `AttentionPictureNet(blocks, size=16, n_classes=7)`：若干注意力层 + 全图求和读出；手写 backward + Adam、余弦退火 `lr_final`、`restore_best`、`save/load`。
- `layer_head_attention` / `attention_row_to_pixels` 把训练后的注意力摊回 (N,N) / 16×16 图片（可视化/解剖用）。
- 数值梯度自检（全 / 窗口 / 空洞 / 块 / 全局 / TopK 都真的走一遍）：`python -m ppn.sparse_attention`，静态稀疏最大误差 **3.0e-3**、TopK **8.2e-3**；64 条小样本 2 层异质 4 头（540 参，平均密度 5.4%）过拟合 **100%**。

评测（`scripts/eval_attention.py`，7 领域 3500 训练 / 840 测试，16×16；30ep = batch 32、lr 8e-3 余弦退火到 5e-4；长训练 80ep 同退火；纯 CPU、`--jobs 8` 并行）：

| 配置 | 层顺序 / 头（每层一张 16×16 RGBA 图） | 参数 | 密度（边/查询） | 训练 acc | 测试 acc |
|---|---|---|---|---|---|
| `attn-mha-mixed4+pos` | Attn[win1,dil1d2,glob1,tk16]+pos 16×16 → Readout 16×16 | 1,319 | 5.4%（14） | 60.9% | **56.8%** |
| `attn-mha-mixed4_long` | Attn[win1,dil1d2,glob1,tk16] 16×16 → Readout 16×16 | 295 | 5.4%（14） | 56.3% | 54.5% |
| `attn-win2+pos` | Attn[win2]+pos 16×16 → Readout 16×16 | 1,127 | 8.4%（21） | 56.0% | 53.7% |
| `attn-mha-mixed4` | Attn[win1,dil1d2,glob1,tk16] 16×16 → Readout 16×16 | 295 | 5.4%（14） | 52.9% | 50.4% |
| `attn-dil2` | Attn[dil1d2] 16×16 → Readout 16×16 | 103 | 2.9%（8） | 47.2% | 47.3% |
| `attn-mha-full4_long` | Attn[full,full,full,full] 16×16 → Readout 16×16 | 295 | 100.0%（256） | 48.7% | 47.0% |
| `attn-win2` | Attn[win2] 16×16 → Readout 16×16 | 103 | 8.4%（21） | 46.9% | 46.8% |
| `attn-full` | Attn[full] 16×16 → Readout 16×16 | 103 | 100.0%（256） | 48.2% | 46.7% |
| `attn-win2-2L` | Attn[win2] 16×16 → Attn[win2] 16×16 → Readout 16×16 | 171 | 8.4%（21） | 47.7% | 46.7% |
| `attn-mha-full4` | Attn[full,full,full,full] 16×16 → Readout 16×16 | 295 | 100.0%（256） | 48.0% | 46.6% |
| `attn-win1` | Attn[win1] 16×16 → Readout 16×16 | 103 | 3.2%（8） | 47.4% | 46.3% |
| `attn-block4` | Attn[blk4] 16×16 → Readout 16×16 | 103 | 6.2%（16） | 48.3% | 46.3% |
| `attn-mha-mixed4-2L` | Attn[win1,dil1d2,glob1,tk16] 16×16 → Attn[win2,blk4,glob1,tk8] 16×16 → Readout 16×16 | 555 | 6.1%（16） | 50.5% | 46.3% |
| `attn-global1` | Attn[glob1] 16×16 → Readout 16×16 | 103 | 9.3%（24） | 46.8% | 45.0% |
| `attn-topk8` | Attn[tk8] 16×16 → Readout 16×16 | 103 | 3.1%（8） | 47.9% | 44.2% |
| `attn-topk16` | Attn[tk16] 16×16 → Readout 16×16 | 103 | 6.2%（16） | 48.3% | 44.2% |

诚实结论：

1. 注意力就是像素之间的一张 N×N 邻接图：单头全注意力（103 参，4→4 的 q/k/v + 叠回，每条查询 256 条边、密度 1.000）30ep 46.7%（训练 48.2%）。每个头只学共享的 4→4 投影，学的是『按颜色内容决定关注谁』，所以容量小但方向对。
2. 稀疏注意力一：滑动窗口（关注某个区域时其它区域不工作）——win1 每像素只看 3×3 邻域（8/256 条边，密度 3.2%，46.3%）；win2 看 5×5（21 条边，8.4%，46.8%）。相对全注意力 46.7% 差 +0.1pt（win2）——单层只看邻域信息不够，窗口越大越接近全注意力，但边数只占 8.4%。
3. 稀疏的花样：空洞窗口（每行仍 9 个亮点但隔 2 像素、受野 5×5）47.3%（vs win1 46.3%，边数相同 8）；块稀疏（4×4 块内 16 个邻居、块间不通信，密度 6.2%）46.3%；全局+窗口（窗口 3×3 再加 8 个角落/边中点的全局像素，每像素 24 条边，密度 9.3%，全局像素永远工作）45.0%。——稀疏模式本身就是一种先验：边怎么选，决定这张注意力图能看见什么。
4. 稀疏注意力二：TopK 动态稀疏（每行现场选得分最高的 k 个，其它 N-k 个全黑、不工作）——k=8 只亮 8.0/256 条边（3.1%）44.2%，k=16（6.2%）44.2%（全注意力 46.7%）。TopK 要先把 256 个分数全打一遍才能选 k 个——省的是聚合边数，打分成本省不掉。单进程实测一步训练（batch 32）：全注意力 40 ms，topk8 49 ms（≈全注意力，没省下来），滑窗 win1 15 ms（×2.6 快），块稀疏 31 ms。真省算力的是窗口/空洞/块这些不用先打分的静态稀疏：不工作的区域连乘法都不做。
5. 多头 = 一层里同时算多张 RGBA 注意力图：4 头全注意力（4×68+merge 295 参，密度 100.0%）46.6%；异质 4 头稀疏（win1+dil2+global1+topk16，295 参，平均密度 5.4%，平均每像素 14 条边）50.4%（+3.8pt）。不同头看不同区域：一头只看邻域、一头隔点看、一头连全局像素、一头动态选——叠起来还是一张图。
6. 叠两层：异质稀疏 2 层 46.3%（555 参，训练 50.5%）；纯窗口 win2 两层 46.7%（171 参）——每层只看邻域，两层受野扩到 9×9，但准确率没有涨：只靠内容混合堆层不解问题，缺的是『位置身份』（见加位置偏置那条）。
7. 多训练（80 epochs，lr 0.008 余弦退火到 0.0005）：attn-mha-full4 47.0%（训练 48.7%，最佳验证 49.4%@71，密度 100.0%）；attn-mha-mixed4 54.5%（训练 56.3%，最佳验证 55.2%@74，密度 5.4%）。
8. 长训练下稀疏多头 vs 全注意力多头：54.5% vs 47.0%（+7.5pt），前者平均只亮 5.4% 的边。参数一样多、只是 mask 不同：稀疏没有拖后腿，反而因为先验更好/更省边，把多数『不该工作』的点对涂黑成了正则化。
9. 补上位置偏置 P（每像素自己的 4 通道『位置身份证』，+1,024 参）：异质 4 头稀疏 50.4% → 56.8%（+6.4pt）；单头滑窗 win2 46.8% → 53.7%（+6.9pt）。注意力按内容混合、对像素置换等变，读出又是全图求和——分不清『哪个位置亮』；这和 v0.9 共享卷积丢位置身份是同一个病根。加上 P 就有『我在哪』，它就是 RoPE / 位置编码在图片里的对应物。
10. 同一 7 领域 3500/840 划分参照：PixelNet 每像素 4→8 82.9%，LayeredPixelNet 深度3 80ep 77.4%，图片栈 maxpool 三级 80ep 76.2%，卷积/ngram 120ep 最强 78.8%；本次最强 attn-mha-mixed4+pos = 56.8%（1319 参，密度 5.4%）。注意力路线的参数只有共享 4→4 投影，容量比逐像素网络小得多，没有超过它们；它换来的是可解释性——每头的 N×N 邻接图直接画出来就是『哪些区域在工作』。稀疏注意力不是玄学：就是把这张图的某些行列涂黑，让那些点对不参与计算。

![稀疏注意力图片网络：mask 图谱 / 架构对照 / 训练后的真实注意力](experiments/textures/attention_network.png)

### 前沿技术的图片词典

能用图片解释的，就用图片解释（`scripts/make_frontier_visual.py` → `experiments/textures/frontier_map.png`）。绿标 = 本仓库真的实现并训练过；金标 = 只用图片作类比：

| 技术 | 在图片上是什么样 | 状态 |
|---|---|---|
| 注意力 Attention | N×N 权重图：每行是一个查询像素关注谁，亮 = 权重大 | 可训练（v0.10） |
| 稀疏注意力（窗口/空洞/块/全局） | 把 N×N 图涂黑：不工作的边权重恒 0，只算亮着的边 | 可训练（v0.10） |
| TopK 动态稀疏（路由） | 每行现场选分最高的 k 个亮点，其余全黑；由内容决定 | 可训练（v0.10） |
| 多头注意力 MHA | 一层里几张 RGBA 注意力图（各看各的区域），叠回一张 | 可训练（v0.10） |
| Token 合并 / 池化（ToMe、AvgPool） | 2×2 块取平均 = 4 个 token 合成 1 个，图缩小一半 | 可训练（v0.8） |
| MoE 混合专家 | 每个像素一张 4 色门控，只激活 top-k 专家图；其它专家该处 A=0 | 图片类比（v0.5 有冻结实验） |
| KV Cache | 前缀的 K/V 图冻结不动，新查询只读不重算 | 图片类比 |
| RoPE 旋转位置编码 | 每个像素位置一个旋转相位：色相随坐标转成「位置身份证」 | 图片类比 |
| 残差连接 Residual | 下一层 = 上一层图 + 新特征图（叠印，旧颜色保留） | 图片类比 |
| LayerNorm | 逐像素把 4 通道拉回均值 0 方差 1（颜色对比被压平） | 图片类比 |
| 扩散模型 Diffusion | 左噪声遮住 → 中去噪一半 → 右干净纹理 | 图片类比 |
| LoRA 低秩适配 | 冻结的灰底大图 + 只训练一张低秩条纹薄片 | 图片类比 |
| 量化 / 剪枝 | A 门控从 0..1 变 0/1 硬门；暗像素被剪掉 | 图片类比 |

![前沿模型技术图片词典](experiments/textures/frontier_map.png)

```bash
python -m ppn.sparse_attention                  # 梯度自检 + 小样本过拟合
python scripts/eval_attention.py --jobs 8       # 12 配置 30ep + 2 个 80ep 长训练（并行）
python scripts/eval_attention.py --reconclude   # 只重算结论
python scripts/make_attention_visual.py         # 稀疏注意力图（mask 图谱/对照/真实注意力）
python scripts/make_frontier_visual.py          # 前沿技术图片词典
python scripts/chat_multi.py --attn "我想退货"  # 用训练好的注意力图片网络路由
```

## 大图 × 深层图片栈：32×32 RGBA 图叠到 11 层，从头训练（v0.12.0）

v0.8/v0.9 的图片栈每层都是 16×16 RGBA 图（256 像素）。这一版把图放大到 **32×32（1024 像素）**、层数从 1 层试到 11 层，全部从随机初始化从头训练（训练代码 `scripts/eval_big_picture.py`，与权重一起发布）。任务还是同一套 7 领域 3500 训练 / 840 测试：

- **图变大**：`HybridCodec(size=32)` 把同一句话画成 32×32×4 的 RGBA 图。token 数不变，铺到 4 倍像素上更稀：有颜色的像素占比 46.0% → 17.3%，平均门控 A 0.138 → 0.045。
- **层变多**：`PictureStack` 每层吃一张 RGBA 图吐一张 RGBA 图——FF（逐像素 4→4 小网络 + 邻居颜色关系，每像素 20 参）、MaxPool 2×2（0 参，图缩一半）、Ngram（k×k 位置专属卷积核 + 颜色关系）。32→16→8→4 逐级缩图。
- **读出**：最后一张图求和（4 维）→ W_out → 7 类概率。

| 配置（30ep / batch 64 / lr 8e-3） | 层数 | 参数 | 训练 | 测试 |
|---|---|---|---|---|
| small16-ff（16×16 单层） | 1 | 5,155 | 73.9% | 69.3% |
| small16-deep5（ff·pool·ff·pool·ff） | 5 | 6,755 | 78.1% | 71.2% |
| small16-deep8 | 8 | 13,475 | 68.3% | 62.0% |
| big32-ff（32×32 单层） | 1 | 20,515 | 72.7% | 69.2% |
| big32-ff4（32×32 不池化叠 4 层） | 4 | 81,955 | 58.3% | 53.6% |
| big32-deep3（ff·pool·ff） | 3 | 25,635 | 79.5% | 74.1% |
| big32-deep5（ff·pool·ff·pool·ff） | 5 | 26,915 | 80.9% | **74.3%** |
| big32-deep8 | 8 | 53,795 | 68.4% | 63.6% |
| big32-deep11 | 11 | 80,675 | 44.1% | 42.7% |
| big32-ngram3-s2（3×3 核 stride 2：32→16） | 1 | 37,923 | 94.5% | **80.0%** |
| big32-ngram2L（32→16→8→4） | 3 | 40,291 | 96.9% | 76.5% |
| 长训练 80ep：big32-ngram3-s2 | 1 | 37,923 | 99.1% | **81.5%**（最佳验证 82.4%@68） |
| 长训练 80ep：big32-ngram2L | 3 | 40,291 | 99.7% | 78.6% |

单进程单步耗时（batch 64 前向+反向+Adam）：small16-ff 7ms、big32-ff 44ms、big32-deep5 58ms、big32-deep8 102ms、big32-deep11 149ms、big32-ngram3-s2 29ms、big32-ngram2L 31ms。

结论：

1. **图变大确实有用，但要选对层**：同层数 5 层 FF 栈 16×16 71.2% → 32×32 74.3%（+3.1pt，6,755→26,915 参）；同参数 37,923 的 3×3 位置专属 n-gram：16×16 30ep 71.1% / 120ep 78.8% → 32×32 30ep 80.0% / 80ep **81.5%**（stride 2 让每个位置看 32×32 里隔 2 像素的 3×3 块，多看了上下文）。
2. **层数不是越多越好**：32×32 FF 栈 1 层 69.2% → 3/5 层 74.1%/74.3% → 8/11 层 63.6%/42.7%（11 层连训练集才 44.1%）：深栈没有残差/归一化，30ep 内根本优化不动；不池化硬叠 4 层（big32-ff4）53.6% 反而掉。
3. **池化是「让深栈活得下去」的关键**：每 2×2 取最大把图缩一半，后面层的每像素 20 参花在更粗的位置上；但池化本身 0 参数，深栈的准确率上限仍受 RGBA 四通道（每像素每层 20 参）硬约束。
4. **诚实定位**：81.5% 仍低于 PixelNet 每像素 4→8 的 82.9%（同一划分）；换来的是每层一张 32×32 RGBA 图能逐张摊开看：哪层把图缩小、哪层把颜色改写、门控 A 怎么变。最佳模型与 5 层深栈权重分别存 `experiments/big_picture_model.npz`、`experiments/big_deep_model.npz`，训练代码 `scripts/eval_big_picture.py` 可复现。

![大图 × 深层图片网络](experiments/textures/big_picture_network.png)

```bash
python scripts/eval_big_picture.py --jobs 8     # 从头训练：30ep 对照 + 80ep 长训练 + 存权重（约 9 分钟 CPU）
python scripts/eval_big_picture.py --reconclude # 只重算结论
python scripts/eval_big_picture.py --bench      # 单步耗时
python scripts/make_big_picture_visual.py       # 大图多层图片网络图
python scripts/chat_multi.py --big "我想退货"   # 32×32 最佳模型（1 层 n-gram）路由
python scripts/chat_multi.py --big-deep "我想退货" # 32×32 5 层深层栈路由
```

训练代码与权重：`scripts/eval_big_picture.py`（训练/评测）、`experiments/big_picture_model.npz`、`experiments/big_deep_model.npz`、`experiments/big_picture_results.json`，全部随 GitHub 与魔搭仓库发布。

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
2. **乘法差了两倍多，加参数救不回来。** 给乘法补上"数位对关系特征"（把 a 第 i 位与 b 第 j 位的和统计成直方图）后，heldout 从 14.4% 升到 33.7%；但把隐藏层从 96 加到 384，只让训练集冲到 100%，heldout 仍停在 22.6%——纯过拟合。**换成外积 + 对角折叠的算子链后直接 100%**：缺的不是参数，是"跨位耦合"这个关系本身没被画出来。（把题量从两位的 8000 题扩到三位 10 万题、并把外积图摊平进特征，学习模型 heldout 可到 88.6%——见下一节。）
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

加法有阈值：800 题 73.7%，2000 题已到顶；乘法给满 8000 题也停在 33.7%（这是两位空间的上限；扩到三位 10 万题 + 外积关系特征可到 88.6%，见下一节）。**自主启发 = 编码已覆盖的关系 + 足够样本**：样本量能帮"本来就表示得出"的关系落地，表示不出来的关系加多少样本也白搭。

![跳过训练能否自主启发](experiments/textures/skip_inspire.png)

### 把题量堆到 10 万：乘法学会「建立关系」了吗？（v0.11.0）

两位乘法的所有组合只有 100×100=10000 对，80% 训练集 = 8000 题已经「给满」，所以 heldout 停在 33.7%。要真把题量加到一万、十万，只能把操作数扩到三位（0–999，共 100 万种组合）。`scripts/eval_math_scale.py` 做这个实验：抽 2 千 / 1 万 / 10 万题训练，heldout 固定 4000 道**与训练集严格不相交**的新题。特征两种口径：

- **sum**（235 维）：现有 33.7% 那套 = 64 维数位 one-hot + 9 个数位对的和直方图（0..18，171 维）。
- **outer**（973 维）：在 sum 上再加 9 个数位对的**外积取值直方图**（a_i·b_j ∈ 0..81，各自 one-hot 82 维，共 738 维）——把 `math_ops` 里那张 3×3 外积图摊平给模型看，9×9 乘法表不必自己背。

三位全域（hidden 96 / batch 128 / lr 3e-3，默认 40 epochs）：

| 训练题量 | sum heldout（训练） | outer heldout（训练） |
|---|---|---|
| 2,000 | 0.0%（57.7%） | 0.1%（100%） |
| 10,000 | 0.2%（6.1%） | 0.4%（23.7%） |
| 100,000 | 17.0%（18.1%） | 48.5%（52.4%） |
| 100,000 · outer · 150ep | — | **88.6%**（94.2%，逐位 99.9/99.8/97.2/94.7/96.2/99.5%） |
| 100,000 · outer · hidden 192 · 40ep | — | 81.0%（90.8%，246,066 参） |
| 10,000 · outer · 150ep | — | 0.4%（65.0%） |

半区对照（训练与 heldout 都只用 a,b<500，从 25 万对里抽 10 万）：2 千 0.1% / 1 万 1.8% / 10 万 sum 22.5%、**outer 87.2%**；outer 1 万题练 150ep 仍只有 1.7%。换到从未见过的 500–999：整题 0%，但个位 99.9%、十位 97.6% 仍对（高位的乘法表没见过）。

结论：

1. **题量确实能换来「学会」，但存在阈值，落在 1 万到 10 万之间。** 1 万题只会做见过的（150ep 训练 65.0%，heldout 0.4%）；10 万题 heldout 追平训练集，是真的在泛化。
2. **关系表示决定上限，题量是必要非充分。** 同是 10 万题 40ep，outer 48.5% vs sum 17.0%；outer 150ep 88.6%。但 1 万题 + outer + 150ep 仍是 0.4% —— 题量与关系图缺一不可。
3. **容量是第二道门槛**：只把 hidden 96→192（40ep），heldout 48.5% → 81.0%。
4. **「学会关系」= 学到数位间的运算结构，不等于外推新数字**：半区内 87.2%，换没见过的高位 5–9 整题归零、个/十位照对。

![乘法题量实验](experiments/textures/math_scale.png)

诚实记录：初版脚本 `_digits` 用 int8，`100×百位` 溢出（200 变 −56）把三位真值写坏，坏样本又被 `Y<0` 当溢出跳过、整题全对率虚高，首轮结果全部作废；改 int64 后重跑。向量化特征与 `MathCodec.extract(pairwise)` 逐条核对一致，两位 33.7% 锚点复现。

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
  layered_net.py    多层图片网络：每层一张 RGBA 图（逐像素 4→4 + 邻居颜色关系）+ LayerAnatomy 点对点关系解剖
  picture_layers.py 图片层抽象：前馈 / 共享前馈 / 颜色关系 / 平均·最大池化 / 读出 + PictureStack（换层 = 换一张图）
  conv_net.py       卷积 / n-gram 单图片层：PatchConv2d（共享核 + 位置偏置）、LocalPatch2d（位置专属 n-gram）
  conv_cnn.py       多通道卷积图片网络：MultiPatchConv2d（Cin→Cout，每 4 通道一张 RGBA 图）+ ConvPictureNet
  sparse_attention.py 稀疏注意力图片层：SparseAttentionPicture（多头、窗口/空洞/块/全局/TopK mask）+ AttentionPictureNet
scripts/
  prepare_data.py     数据整理
  benchmark.py        对比实验 + 后端基准
  demo.py             交互式问答
  chat.py             对话命令行（--no-route 可复现无门控的 bug）
  build_daily_chat.py 生成对话数据集（35 意图）
  build_math.py       批量生成算术题并训练
  eval_math.py        三档 × 三方法评测（查表/算子/学习）
  eval_skip.py        跳过训练：leave-one-op-out + few-shot 曲线
  eval_math_scale.py  乘法题量实验：2千/1万/10万题 × sum/outer 特征 + 半区/范围外推/容量检验
  eval_big_picture.py 大图×深层图片栈：32×32 图、1~11 层、从零训练 + 存权重（v0.12.0）
  eval_penalty.py     算错惩罚训练：四则对照 + 强度扫描
  build_multi_dialogue.py 整理 7 领域公开对话语料 -> data/multi_dialogue.json
  eval_pixel_net.py   多领域路由：零参数/共享/每像素独立 + 鲁棒性
  eval_layered_net.py 多层图片网络：深度 1-4 对照 + 颜色关系消融 + 点对点解剖
  eval_picture_layers.py 图片层抽象：前馈/共享/颜色关系/平均·最大池化 对照 + 池化解剖
  eval_conv_net.py    卷积 / n-gram / 多通道卷积网：k、stride、位置偏置、尺寸变化、120ep 长训练
  eval_attention.py   稀疏注意力图片网络：全/窗口/空洞/块/全局/TopK/多头/两层 + 80ep 长训练（--jobs 并行）
  chat_multi.py       多领域对话命令行（零参数路由 / --net / --layered / --stack / --conv / --attn）
  make_attention_visual.py  稀疏注意力图（mask 图谱 / 架构对照 / 训练后的注意力矩阵与查询区域）
  make_frontier_visual.py   前沿模型技术图片词典（注意力/稀疏/MoE/KV Cache/RoPE/扩散/LoRA…）
  make_math_scale_visual.py 乘法题量曲线 + 外积关系特征解剖图
  make_big_picture_visual.py 大图多层图片网络（16 vs 32 纹理 / 对照表 / 逐层摊开 / 流水账）
  make_*_visual.py    权重/梯度/算术/混淆矩阵/MoE/跳过/惩罚/像素网络可视化
  bench_npu*.py       NPU 基准（单发/批量）
  bench_gpu*.py       新老 GPU API 基准
  sync_modelscope.py  幂等同步到魔搭（只传改动文件）
start.bat              纯英文菜单启动器（29 项，双击即用）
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
python scripts/eval_math_scale.py --long # 乘法题量 2千/1万/10万 + outer 特征 + 长训练（约 12 分钟）
python scripts/make_math_scale_visual.py # 乘法题量曲线与外积图出图
python scripts/eval_big_picture.py --jobs 8 # 32×32 大图 × 1~11 层从零训练 + 80ep 长训（约 9 分钟）
python scripts/make_big_picture_visual.py # 大图多层图片网络图
python -m ppn.math_ops                # 算子式算术自检（0 失败）
python scripts/make_training_visual.py # 权重/梯度图片
python scripts/make_moe_visual.py     # 门控 + 冻结 + 可训练对比图
python scripts/build_multi_dialogue.py # 多源对话语料（需 data/external）
python scripts/eval_pixel_net.py      # 像素网络领域路由 + 鲁棒性（约 70s）
python scripts/make_pixelnet_visual.py # 像素网络/颜色关系图
python scripts/chat_multi.py "我想退货" # 多领域对话
python -m ppn.layered_net             # 多层图片网络自检（梯度 + 过拟合）
python scripts/eval_layered_net.py    # 多层图片网络深度对照 + 点对点解剖（约 6 分钟）
python scripts/make_layered_visual.py # 多层网络/点对点解剖图
python -m ppn.picture_layers          # 图片层抽象自检（梯度 + 过拟合）
python scripts/eval_picture_layers.py # 前馈/池化图片栈对照 + 池化解剖（约 6 分钟）
python scripts/make_picture_layers_visual.py # 图片层图（层卡片/图片链/池化）
python scripts/chat_multi.py --stack "我想退货" # 图片层栈路由
python -m ppn.conv_net                # 卷积/n-gram 图片层梯度 + 过拟合自检
python -m ppn.conv_cnn                # 多通道卷积图片网梯度 + 过拟合自检
python scripts/eval_conv_net.py       # 卷积/n-gram/多通道卷积对照 + 120ep 长训练（约 12 分钟）
python scripts/make_conv_visual.py    # 卷积/n-gram 图（层卡片/架构表/摊开链/核解剖）
python scripts/chat_multi.py --conv "我想退货" # 用卷积/n-gram 图片栈路由
python -m ppn.sparse_attention        # 稀疏注意力层梯度 + 过拟合自检
python scripts/eval_attention.py --jobs 8 # 12 配置 30ep + 2 个 80ep 长训练（并行，约 25 分钟）
python scripts/make_attention_visual.py   # 稀疏注意力图（mask 图谱/对照/真实注意力）
python scripts/make_frontier_visual.py    # 前沿模型技术图片词典
python scripts/chat_multi.py --attn "我想退货" # 用稀疏注意力图片网络路由
python scripts/chat_multi.py --big-deep "我想退货" # 用 32×32 5 层深层图片栈路由
```

Windows 用户直接双击 `start.bat`，菜单里所有实验都能一键跑。

## 发布

已发布到 [GitHub](https://github.com/yxpil/PicturePointNet) 与 [魔搭社区](https://modelscope.cn/models/Yxpilow/PicturePointNet)，发布脚本见 `scripts/publish_modelscope.py`、`scripts/upload_now.py`。

## 更新日志

### v0.12.0 — 2026-12-15
- **大图 × 深层图片栈 `scripts/eval_big_picture.py`**（从头训练，纯 CPU 约 9 分钟 `--jobs 8`；数据 `experiments/big_picture_results.json`，权重 `experiments/big_picture_model.npz` 与 `experiments/big_deep_model.npz`）：把每层 RGBA 图从 16×16 放大到 32×32（HybridCodec size=32），层数试到 11 层（FF / MaxPool / Ngram，32→16→8→4）。图变大后同一句话 token 被撒稀：有颜色像素 46.0%→17.3%，平均 A 0.138→0.045。30ep 同预算：16×16 最强 small16-deep5 71.2%（5 层 6,755 参）；32×32 FF 栈 1 层 69.2%、3 层 74.1%、5 层 74.3%、8 层 63.6%、11 层 42.7%（训练 44.1%，无残差归一化优化不动）；不池化 4 层 53.6%；同参数 37,923 的 3×3 位置专属 n-gram stride 2（32→16）30ep 80.0%、80ep **81.5%**（训练 99.1%，最佳验证 82.4%@68），对应 16×16 ngram3 71.1%/120ep 78.8%；3 层 ngram 栈 30ep 76.5%/80ep 78.6%。单步（batch 64）：small16-ff 7ms、big32-ff 44ms、deep5 58ms、deep8 102ms、deep11 149ms、ngram3-s2 29ms。结论：图变大有用但看层（位置专属 n-gram 核 + stride 2 白看上下文），层数 1→5 涨、8/11 崩（优化问题不是过拟合），池化是深栈活下来的关键，81.5% 仍低于 PixelNet 4→8 82.9%；换来的是每层一张 32×32 RGBA 图可逐张摊开。训练代码与权重随仓库发布；`chat_multi.py --big/--big-deep`、`start.bat` 30/31 项（菜单 31 项，viz_all 12 步）、版本 0.12.0。
- 新图 `experiments/textures/big_picture_network.png`（1640×2204）：A 16 vs 32 纹理（RGB+A+稀疏度）、B 层数×尺寸对照表、C 5 层深栈逐层摊开（RGB+A 并排）+ 最佳 1 层 n-gram 对照、D 逐层流水账、E 结论。

### v0.11.0 — 2026-12-15
- **乘法题量实验 `scripts/eval_math_scale.py`**（数据 `experiments/math_scale_results.json`，纯 CPU 约 12 分钟）：两位空间给满 8000 题后，把操作数扩到三位 0–999（100 万对），抽样 2 千 / 1 万 / 10 万题，heldout 4000 道严格不相交；向量化特征（与 `MathCodec.extract(pairwise)` 核对一致）支持 `sum`（235 维）与 `outer`（973 维 = 数位对外积取值直方图 9×82，即 `math_ops` 外积图摊平）。三位全域 40ep：2千 0.0/0.1%、1万 0.2/0.4%、10万 sum 17.0%、outer 48.5%；outer 150ep 10万 **88.6%**（train 94.2%，逐位 99.9/99.8/97.2/94.7/96.2/99.5%）、hidden 192 40ep 81.0%（246,066 参）；10万 outer 逐轮 1.8%→10.7%→…→48.5%→（150ep）88.6%。半区（a,b<500）10万 outer 87.2%；range 500–999 整题 0% 但个位/十位 99.9%/97.6%。结论：题量阈值在 1万~10万之间；关系特征与题量缺一不可（1万+outer+150ep 仍 0.4%）；容量是第二门槛。踩坑：`_digits` 用 int8 在 `100×百位` 溢出写坏真值、坏样本又被 `Y<0` 跳过致全对率虚高，首轮作废，改 int64 重跑；两位 33.7% 锚点复现。
- 新图 `experiments/textures/math_scale.png`（题量曲线 + 外积图解剖 + 结论），出图脚本 `scripts/make_math_scale_visual.py`。

### v0.10.0 — 2026-12-15
- **稀疏注意力图片层 `ppn/sparse_attention.py`**：把注意力看成像素之间的一张 N×N 邻接图（亮 = 有边/在工作，黑 = 被 mask 掉、权重恒 0、不参与加权与回传）。`SparseAttentionPicture`（一层多头，`heads=[{"mask": ...}]` 可异质）支持 `full` / `window(r)` / `dilated(r,d)` / `block(b)` / `global(r)`（窗口 + 8 个角落/边中点全局像素，全局像素自己看全图，Longformer 式）/ `topk(k)`（每行动态选 k 个，其余全黑）；每头共享 4→4 的 `Wq/Wk/Wv`，`A=softmax(QKᵀ/√4)`，`y=0.5(tanh(x+merge)+1)`；可选位置偏置 `P (N,4)`（`pos=True`）。窗口/空洞/块/全局走真正的邻居表稀疏收集（前向 gather，反向 bincount scatter），TopK 先给全 N 个点打分再选 k 个。`AttentionPictureNet`（若干注意力层 + 全图求和读出，手写 backward + Adam，余弦退火/`restore_best`/`save/load`）；`layer_head_attention` / `attention_row_to_pixels` 把训练后的注意力摊回 (N,N) / 16×16 图片。数值梯度自检：静态稀疏 3.0e-3、TopK 8.2e-3、+pos 7.5e-3；64 条小样本 2 层异质 4 头（540 参，密度 5.4%）过拟合 100%。
- **评测 `scripts/eval_attention.py`（+ `scripts/eval_attention_pos.py`）**（7 领域 3500/840，16×16，batch 32，30ep lr 8e-3 余弦退火到 5e-4；80ep 长训练；`--jobs` 并行、`--bench` 单步基准）：单头 30ep：full 46.7%、win1 46.3%、win2 46.8%、dil2 47.3%、block4 46.3%、global1 45.0%、topk8/topk16 44.2%；4 头：全注意力 46.6% vs 异质稀疏 50.4%（密度 5.4%，+3.8pt），80ep：47.0% vs 54.5%（+7.5pt）；2 层：异质 46.3%、纯窗口 46.7%；加位置偏置 P：win2 46.8→53.7%（+6.9pt）、异质 4 头 50.4→56.8%（+6.4pt，1,319 参，最终最佳）。单步耗时（batch 32）：全注意力 40ms、topk8 49ms（先全打分，省不掉）、滑窗 win1 15ms（×2.6）、块稀疏 31ms。结论：稀疏本身不掉点、反而更好（5.4% 的边 → 更高准确率），真省算力靠不用打分的静态稀疏；纯内容注意力对像素置换等变、缺「位置身份」，加 P 才涨（与 v0.9 共享卷积丢位置身份同一病根）；仍低于 PixelNet 逐像素 4→8 的 82.9%（容量只有共享 4→4 投影），换来的是每头 N×N 注意力图可直接画：关注哪个区域、哪些点不工作一目了然。
- **前沿技术图片词典 `scripts/make_frontier_visual.py` → `experiments/textures/frontier_map.png`**：17 张卡片（一张 RGBA 图 / 注意力 / 稀疏注意力 / 空洞 / 块稀疏 / 全局+窗口 / TopK 动态 / 多头 / MoE / KV Cache / RoPE / 残差 / LayerNorm / 扩散 / LoRA / Token 合并池化 / 量化剪枝），绿色 = 本仓库真训练过（v0.8 / v0.10），金色 = 图片类比。
- 新图 `experiments/textures/attention_network.png`（mask 图谱 + 架构对照 + 训练后每头真实注意力矩阵与查询像素关注区域 + 结论），数据 `experiments/attention_net_results.json`，模型 `experiments/attention_stack_model.npz`（attn-mha-mixed4+pos，1,319 参，密度 5.4%），样本 `experiments/textures/attention_net_sample.npz`。
- `chat_multi.py --attn` 用稀疏注意力图片网络路由；`start.bat` 扩到 29 项（28 注意力对话 / 29 评测出图，viz_all 扩到 11 步）；`ppn` 导出 `SparseAttentionPicture` / `AttentionPictureNet` / `attention_mask_matrix` / `mask_density` / `layer_head_attention` 等，版本 0.10.0。

### v0.9.0 — 2026-12-15
- **卷积 / n-gram 单图片层 `ppn/conv_net.py`**：`PatchConv2d`（共享 k×k 4→4 卷积核 + stride 改尺寸 + 可选位置偏置 P + 可选邻居颜色关系）与 `LocalPatch2d`（位置专属 k×k×4→4 n-gram 卷积核，可选 hidden 隐藏层与 stride/线性输出）。均继承 `PictureLayer`，可直接放进 `PictureStack`。数值梯度自检 5 种设置最大误差 6.3e-4，小样本过拟合 100%。
- **多通道卷积图片网络 `ppn/conv_cnn.py`**：`MultiPatchConv2d`（Cin→Cout，每 4 通道 = 一张 RGBA 图，共享 k×k 卷积核 + 位置偏置 P，支持 stride）与 `ConvPictureNet`（逐层可不同尺寸/通道数，MaxPool/AvgPool，读出先减 0.5 中心化）。手写 backward + Adam；数值梯度最大误差 8.1e-5，小样本过拟合 100%。
- **`scripts/eval_conv_net.py`**（7 领域 3500/840，16×16，30ep lr 8e-3 余弦退火到 5e-4）：共享卷积 `conv3` 46.0%、+位置偏置 56.0%、k=5 53.1%；位置专属 n-gram `k2` 70.1%、`k3` 71.1%、`k3 stride2` 70.7%（9,507 参）；逐层不同尺寸 n-gram 栈 16→8→4→2 61.1%；多通道卷积网 4→12→16→16 / 16→8→4 70.6%（8,979 参），去位置偏置 54.9%。120ep 长训练：`ngram3` 78.8%（验证 80.2%@119，199s）、`ngram3-s2` 78.8%（验证 80.1%@95，54s，9,507 参）。结论：卷积/n-gram 纯 CPU 可跑、长训练 +7.7~8.1pt，但仍低于 PixelNet 每像素 4→8 的 82.9%（−4.1pt）；输在位置身份与每像素 32 权的正则化。
- 新增图 `experiments/textures/conv_network.png`（层卡片 / 架构对照表 / 摊开图片链 / 卷积核 3×3×4→4 解剖 / 结论），数据 `experiments/conv_net_results.json`，模型 `experiments/conv_stack_model.npz`（ngram3 长训练，37,923 参），样本 `experiments/textures/conv_net_sample.npz`。
- `PictureStack.fit` / `ConvPictureNet.fit` 新增余弦退火 `lr_final` 与 `restore_best`；`chat_multi.py --conv` 用训练好的卷积/n-gram 图片栈路由；`start.bat` 扩到 27 项（26 卷积/n-gram 对话 / 27 评测出图，viz_all 扩到 9 步）；`ppn` 导出 `PatchConv2d` / `LocalPatch2d` / `MultiPatchConv2d` / `ConvPictureNet`，版本 0.9.0。

### v0.8.0 — 2026-12-15
- **图片层抽象 `ppn/picture_layers.py`**：统一接口 `PictureLayer.forward/backward`，每层 (h,w,4) RGBA 图 → (h',w',4) RGBA 图。六种层：`PixelFeedForward`（逐像素 4→4 前馈 + 邻居颜色关系）、`SharedFeedForward`（1×1 卷积，20 参）、`ColorRelationLayer`（0 参凸组合传播）、`AvgPool2d` / `MaxPool2d`（2×2 块，0 参，图减半）、`Readout`；`PictureStack(spec)` 按顺序叠层 + 求和读出，`forward_layers` 返回每层一张图，`arch_summary` / `describe` 打印结构与参数。手写 backward + Adam，六种层数值梯度自检最大误差 3.2e-4，小样本过拟合 100%。
- **评测 `scripts/eval_picture_layers.py`**（7 领域 3500/840，16×16）：30ep：ff 69.3%、ff+avgpool 70.2%、ff+avgpool+ff 70.2%、ff+avgpool×2+ff×2 67.1%、ff+maxpool+ff 73.3%、ff+maxpool×2+ff×2 71.2%、shared×3 池化栈 47.3%（95 参）、shared×3 46.7%、rel 池化栈 45.2%（35 参）；80ep + lr 1.5e-2：avg 三级 74.3%、**max 三级 76.2%**（6,755 参，训练 93.9%）。结论：池化 0 参数把后面层参数砍到 1/4，max 池化比 avg 高 3~4pt；但整体仍不及单层 4→8 PixelNet 82.9%，三级 max 栈用 44% 参数差 LayeredPixelNet depth3 80ep 1.2pt。
- 新图 `experiments/textures/picture_layers.png`（层卡片 / 架构对照表 / 摊开的 6 张图片链 / 池化 2×2 块解剖 + 结论），数据 `experiments/picture_layers_results.json`，模型 `experiments/picture_stack_model.npz`（5 层，6,755 参数），样本 `experiments/textures/picture_layers_sample.npz`。
- `chat_multi.py --stack` 用图片层栈路由；`start.bat` 扩到 25 项（24 图片层对话 / 25 图片层评测出图）；`ppn` 导出 `PictureStack` 等，版本 0.8.0。

### v0.7.0 — 2026-12-15
- **多层图片网络 `ppn/layered_net.py`**：`LayeredPixelNet(depth, size, n_classes)`，每一层是一张 16×16 RGBA 图（RGB=特征，A=门控），图内每像素独立 4→4 小网络 + 邻域颜色关系传播，层输出用 0.5(tanh+1) 保持 0..1；手写反向传播 + Adam，数值梯度自检最大误差 7.6e-3，小样本过拟合 100%。
- **点对点关系解剖 `LayerAnatomy`**：`layers()` 每层纹理、`point_relation()` 相邻两层 256×256 点对点 RGB 余弦矩阵、`neighbor_affinity()` 邻域亲和、`channel_binding()` 上下层 4×4 通道绑定、`influence()` 逐层影响图 + 扩散熵、`dissect()` 探针像素报告。
- **评测 `scripts/eval_layered_net.py`**（7 领域 3500/840）：30ep 深度 1/2/3/4 = 68.1% / 64.9% / 61.8% / 66.9%；关颜色关系 深度 2 62.0%、深度 3 61.4%；80ep + lr 1.5e-2 深度 2/3 = 76.4% / 77.4%；参照 PixelNet 4→8 单层 82.9%。结论：固定 RGBA 四通道下堆层不如把每像素小网络加宽，深层能学但更吃优化预算。
- **解剖发现**：同位置上下层余弦 ≈ 任意点对余弦（×0.99–1.01），层间信息靠该点自己的 W_l[p] 改写颜色而非颜色自相似；深层颜色趋同（0.8+）关系矩阵退化为全连接；影响扩散熵 0.77→0.83→0.92（末层因求和池化恒为 1.0）。
- 新图 `experiments/textures/layered_network.png`（655 KB），数据 `experiments/layered_net_results.json`，模型 `experiments/layered_net_model.npz`（深度 3，15,395 参数），解剖样本 `experiments/textures/layered_anatomy.npz`。
- `chat_multi.py --layered` 用多层图片网络路由；`start.bat` 扩到 23 项（新增 22 多层网络对话 / 23 多层网络评测出图，viz_all 扩到 8 步）。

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
