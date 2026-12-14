# 发布脚手架（不自动发布）

本目录已备好发布所需材料，但**不会自动推送**。请在你有凭证的环境按下面步骤执行。

## GitHub

1. 创建空仓库（建议名 `PicturePointNet`，License 选 Apache-2.0，不要勾选 README）。
2. 在项目根目录执行：

```bash
git init
git add .
git commit -m "feat: PicturePointNet - layers as RGBA pictures, zero-CUDA QA"
git branch -M main
git remote add origin https://github.com/<你的用户名>/PicturePointNet.git
git push -u origin main
```

本机已检测到 `gh` CLI（v2.96），也可用：

```bash
gh repo create PicturePointNet --public --source=. --push
```

3. Topics 建议：`neural-network`, `image-processing`, `npu`, `no-cuda`, `question-answering`, `statistics`。

## 魔搭社区 ModelScope

1. 安装并登录（需要你的 token）：

```bash
pip install modelscope
modelscope login --token <你的token>
```

2. 上传项目作为模型仓库：

```bash
python scripts/publish_modelscope.py --model-id <你的用户名>/PicturePointNet
```

或手动：在魔搭创建"模型"仓库，把 `publish/modelscope/` 下的 README 和 `experiments/results.json` 上传到对应位置，代码仓库填 GitHub 链接。

3. ModelScope README 已放在 `publish/modelscope/README.md`，可直接用作模型卡片。

## 发布前检查

- [ ] `experiments/results.json` 已用你满意的数据规模重跑
- [ ] README 中的数据集引用、作者署名正确
- [ ] LICENSE 年份/署名无误
- [ ] 确认没有把任何 token / 凭证写进仓库

> 本项目明确不使用 NVIDIA CUDA 专有加速。若你在魔搭卡片上勾选标签，选 `CPU` / `NPU` / `ONNX` 而非 `CUDA`。
