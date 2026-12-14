---
license: Apache License 2.0
language:
  - zh
models:
  - xuanxixue/NeuroSSM-Fusion
tags:
  - AI生成
  - 闲聊
  - 对话数据集
---
# HANA 中文闲聊对话数据集

<p align="center">
  <img src="https://img.shields.io/badge/数据集名称-HANA中文闲聊对话数据集-blue?style=for-the-badge" alt="数据集名称">
  <img src="https://img.shields.io/badge/版本-v1.0-green?style=for-the-badge" alt="版本">
  <img src="https://img.shields.io/badge/数据量-100,000条-orange?style=for-the-badge" alt="数据量">
  <img src="https://img.shields.io/badge/语言-中文-yellow?style=for-the-badge" alt="语言">
</p>

---
数据集文件元信息以及数据文件，请浏览“数据集文件”页面获取。

当前数据集卡片使用的是默认模版，数据集的贡献者未提供更加详细的数据集介绍，但是您可以通过如下GIT Clone命令，或者ModelScope SDK来下载数据集

---

## 📋 数据集概览

| 属性 | 详情 |
|------|------|
| **数据集名称** | HANA 中文闲聊对话数据集 |
| **作者** | 玄曦雪 |
| **公司** | 南京绮梦星绘科技有限公司 |
| **数据来源** | WorkBuddy AI生成 |
| **版本** | v1.0 |
| **发布日期** | 2026-04-01 |
| **数据总量** | 100,000 条对话 |
| **数据格式** | JSON |
| **话题类别** | 8 大类 |
| **对话轮数** | 3-6 轮/条 |

---

## 🎯 数据集特点

### ✅ 高质量标准

1. **多样性覆盖**
   - 涵盖 8 大话题领域：日常生活、工作学习、兴趣爱好、情感社交、健康生活、科技数码、财经消费、时事热点
   - 每条对话包含丰富的话题关键词和场景
   
2. **自然流畅**
   - 对话符合中文表达习惯
   - 包含口语化表达和语气词
   - 多轮对话上下文连贯

3. **情感丰富**
   - 包含多种情感表达：开心、失落、鼓励、共情、调侃等
   - 涵盖不同的对话类型：日常问候、情感表达、观点讨论、信息分享等

4. **去重保障**
   - 使用 MD5 哈希算法确保每条对话唯一性
   - 50次重试机制保障数据唯一

5. **结构化元数据**
   - 每条对话包含完整的话题分类、人物角色、时间场景等信息
   - 方便进行细粒度的数据筛选和分析

---

## 📁 文件结构

```
HANA-Chat-Dataset/
├── README.md                 # 本文档
├── generate_dataset.py       # 数据生成脚本
├── batches/                  # 批次数据目录
│   ├── batch_001.json        # 第1批 (1000条)
│   ├── batch_002.json        # 第2批 (1000条)
│   ├── ...                   # ...
│   └── batch_100.json        # 第100批 (1000条)
└── sample/                   # 样例数据
    └── sample_1000.json      # 1000条样例数据
```

---

## 📊 数据格式

### 单条对话数据结构

```json
{
  "id": "对话唯一标识符 (16位MD5)",
  "created_at": "ISO8601格式创建时间",
  "metadata": {
    "author": "玄曦雪",
    "organization": "南京绮梦星绘科技有限公司",
    "data_source": "WorkBuddy AI生成",
    "topic_category": "话题大类",
    "topic": "具体话题",
    "conversation_type": "对话类型",
    "num_turns": 对话轮数,
    "persona": {
      "name": "人物名称",
      "age": "年龄",
      "job": "职业",
      "personality": "性格特点"
    }
  },
  "conversations": [
    {"role": "user", "content": "用户消息"},
    {"role": "assistant", "content": "助手回复"},
    ...
  ]
}
```

### 批次文件格式

```json
{
  "batch_info": {
    "batch_number": 1,
    "total_batches": 100,
    "batch_size": 1000,
    "generated_at": "生成时间"
  },
  "dialogues": [/* 1000条对话数组 */]
}
```

---

## 🏷️ 话题分类

| 类别 | 话题示例 | 占比 |
|------|---------|------|
| 日常生活 | 早餐、午餐、晚餐、购物、出行、天气 | ~12.5% |
| 工作学习 | 项目、会议、学习、考试、求职、技能 | ~12.5% |
| 兴趣爱好 | 追剧、游戏、音乐、健身、旅行、美食 | ~12.5% |
| 情感社交 | 恋爱、家庭、友情、聚会、祝福、礼物 | ~12.5% |
| 健康生活 | 减肥、养生、心理、睡眠、饮食、美容 | ~12.5% |
| 科技数码 | 手机、电脑、软件、数码、AI、智能家居 | ~12.5% |
| 财经消费 | 理财、投资、省钱、消费、购物、社保 | ~12.5% |
| 时事热点 | 新闻、社会、明星、体育、综艺、文化 | ~12.5% |

---

## 💬 对话类型分布

| 类型 | 说明 | 示例 |
|------|------|------|
| 日常问候 | 打招呼、寒暄 | "早上好呀，今天感觉怎么样？" |
| 情感表达 | 表达情绪、共情 | "太开心了！这个消息太棒了！" |
| 观点讨论 | 分享看法、讨论 | "我觉得这个问题要辩证地看" |
| 信息分享 | 分享知识、推荐 | "告诉你一个好消息！" |
| 建议推荐 | 提供建议、方法 | "我觉得你可以试试这种方法" |
| 疑问求助 | 提问、请教 | "有没有人知道怎么解决？" |
| 调侃幽默 | 幽默、段子 | "哈哈哈，这你也信？" |
| 理解共情 | 安慰、理解 | "完全理解你的感受" |

---

## 🎭 人物角色

数据集包含 8 种不同的人物角色，增加对话多样性：

| 角色 | 年龄 | 职业 | 性格特点 |
|------|------|------|---------|
| 小李 | 25岁 | 程序员 | 理性、严谨、偶尔幽默 |
| 小王 | 22岁 | 大学生 | 活泼、爱社交、好奇心强 |
| 张姐 | 35岁 | 教师 | 温和、有耐心、善于倾听 |
| 阿明 | 30岁 | 设计师 | 感性、追求美感、有点完美主义 |
| 老陈 | 45岁 | 医生 | 细心、稳重、说话直接 |
| 小雪 | 28岁 | 销售 | 热情、善交际、有点话痨 |
| 阿杰 | 26岁 | 新媒体运营 | 网感强、段子手、跟热点 |
| 刘叔 | 50岁 | 退休 | 悠闲、爱养生、关心晚辈 |

---

## 🛠️ 使用方法

### Python 加载数据

```python
import json

# 加载单个批次
with open('batches/batch_001.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    dialogues = data['dialogues']

# 遍历所有对话
for dialogue in dialogues:
    print(f"ID: {dialogue['id']}")
    print(f"话题: {dialogue['metadata']['topic']}")
    for turn in dialogue['conversations']:
        print(f"{turn['role']}: {turn['content']}")
    print("---")
```

### 加载全部数据

```python
import json
import os
from glob import glob

all_dialogues = []
batch_files = glob('batches/batch_*.json')

for batch_file in sorted(batch_files):
    with open(batch_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        all_dialogues.extend(data['dialogues'])

print(f"共加载 {len(all_dialogues)} 条对话")
```

### 数据筛选示例

```python
# 按话题筛选
daily_life = [d for d in dialogues 
              if d['metadata']['topic_category'] == '日常生活']

# 按对话轮数筛选
multi_turn = [d for d in dialogues if d['metadata']['num_turns'] >= 4]

# 按人物角色筛选
student_talks = [d for d in dialogues 
                 if d['metadata']['persona']['job'] == '大学生']
```

---

## 📈 数据统计

| 统计项 | 数值 |
|--------|------|
| 总对话数 | 100,000 条 |
| 总批次数 | 100 批 |
| 每批数量 | 1,000 条 |
| 平均对话轮数 | 4.5 轮 |
| 话题类别数 | 8 类 |
| 话题关键词数 | 100+ |
| 人物角色数 | 8 种 |
| 去重检测 | MD5哈希 |

---

## ⚙️ 数据生成说明

### 生成参数

- **随机种子**: 基于时间戳动态生成
- **去重机制**: MD5哈希检测，50次重试上限
- **对话轮数**: 随机3-6轮
- **模板变体**: 多种口语化表达和语气词

### 质量控制

1. **唯一性保证**: 每条对话经过哈希检测，确保不重复
2. **上下文连贯**: 多轮对话内容前后关联
3. **自然语言**: 包含丰富的口语化表达
4. **结构化标注**: 完整的元数据信息

---

## 📋 适用场景

本数据集适用于以下应用场景：

- ✅ **对话系统训练**: 训练中文闲聊机器人
- ✅ **NLP研究**: 对话理解、意图识别研究
- ✅ **数据增强**: 扩充训练语料
- ✅ **模型评测**: 对话质量评估
- ✅ **学术研究**: 对话相关学术论文

---

## ⚠️ 使用注意

1. 本数据集由 AI 生成，可能存在一定的局限性
2. 数据仅供研究和学习使用
3. 如需商用，请自行评估数据质量
4. 欢迎反馈数据问题和建议

---

## 📧 联系方式

- **作者**: 玄曦雪
- **公司**: 南京绮梦星绘科技有限公司
- **数据来源**: WorkBuddy AI

---

## 📄 许可证

本数据集仅供研究和学习使用。

---

<p align="center">
  <strong>Made with ❤️ by 玄曦雪 @ 南京绮梦星绘科技有限公司</strong>
  <br>
  <strong>Generated by WorkBuddy AI</strong>
</p>


#### 下载方法 
:modelscope-code[]{type="sdk"}
:modelscope-code[]{type="git"}

