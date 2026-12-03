# 预训练 ResNet-18 正式结果

`python compare_pretrained_resnet18.py --reference formal_runs/cosine_lr_20261202_232511_384045`。ImageNet 权重冻结主干训练头部 3 轮，再解冻 layer4 微调 5 轮。验证峰值 93.36%。`resnet18_validation.png` 显示两阶段。`best.pt` 用于官方测试。

同目录的配置和划分用于复跑。逐轮数据包括训练与验证的交叉熵、准确率和计时。
