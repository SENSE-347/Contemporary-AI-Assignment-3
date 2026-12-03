# 当代人工智能实验三 · CIFAR-10 图像分类

自建 CNN 在官方测试集上正确分类 8,855／10,000 张，Top-1 为 **88.55%**。微调 ResNet-18 正确分类 9,297 张，Top-1 为 **92.97%**，提升 **4.42 个百分点**。报告进一步检验了新增的狗到猫错例。灰度化与翻转各纠正特选错例中的 10 张，但在全部 500 张验证狗图上无净收益。等面积框内外配对遮挡也未支持背景干扰是这些错例的共同原因。

## 环境与准备

实测训练平台为 macOS MPS，配置记录 PyTorch 2.15.0、Torchvision 0.29.2。Python 实测版本未写入运行配置。所用库还包括 NumPy、Matplotlib 和 Pillow。训练迁移模型首次运行会下载 ImageNet 权重。安装时从官方页面选择适配操作系统和计算设备的 PyTorch／Torchvision 组合。 [PyTorch 安装](https://pytorch.org/get-started/locally/)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 torchvision==0.29.2 numpy matplotlib pillow
python CIFAR-10Download.py
```

安装命令适用于有对应版本 wheel 的平台。历史权重可直接在 CPU 上评估。对照脚本会读取参照运行记录的设备；从头复跑时，先在目标设备重建该参照，避免把历史 MPS 耗时用作其他设备的对照。

## 用已保存权重复查结果

在仓库根目录执行，输出会写入新目录。

```bash
python final_test.py --device cpu --out reproduce/test
python analyze_validation_errors.py --device cpu --out reproduce/validation
```

第一条生成 `test_summary.csv`、`per_class.csv`、`confusion_counts.csv`、`test_predictions.csv` 及两张图。第二条生成逐样本预测、扰动结果和遮挡统计。诊断输出目录若已存在 `val_predictions.csv`，脚本会复用，所以更换权重时使用新输出目录。同一模型的预测应按样本 ID 核对，设备和库版本差异可能影响边界样本。

## 从头训练和对照

```bash
python tune_baseline.py
python main.py --epochs 30
python compare_cosine_lr.py --baseline formal_runs/20261202_214018_408630
python compare_se_attention.py --reference formal_runs/cosine_lr_20261202_232511_384045
python compare_label_smoothing.py --smooth 0.05 --baseline formal_runs/cosine_lr_20261202_232511_384045
python replay_early_stopping.py --patience 5
python compare_pretrained_resnet18.py --reference formal_runs/cosine_lr_20261202_232511_384045
python analyze_crop_shift.py
```

以上参数演示本次历史目录。从头训练时用本次新生成的目录替换各参照路径。早停回放用 `--history` 指定新日志。随后若要评估新权重，更新 `final_test.py` 的 `RUNS`。裁剪位移脚本中的四组实验目录同样需指向新产物。原始运行训练与划分均用种子 34，固定 45,000 张训练与 5,000 张验证，官方测试另有 10,000 张。验证用于选模，测试用于冻结模型的最终评估。

## 目录索引

| 目录 | 内容 |
| --- | --- |
| [data](data/README.md) | CIFAR-10 输入和下载方法 |
| [baseline_tuning](baseline_tuning/README.md) | 基线学习率、权重衰减和划分 |
| [formal_runs](formal_runs/README.md) | 增强、调度、注意力、标签平滑和迁移权重 |
| [final_test_results](final_test_results/README.md) | 测试集指标、预测、混淆矩阵 |
| [validation_diagnostics](validation_diagnostics/README.md) | 验证集猫狗误分及干预 |
| [实验报告](实验三-CIFAR-10图像分类实验报告.pdf) | 五页正文与图表 |

验证集上的小幅提升是单一种子结果。训练计时包含训练、验证与保存日志和权重。标签平滑与预训练模型输入、优化策略不同，测试表比较的是完整方案。
