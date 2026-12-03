# 标签平滑与最终自建 CNN

`python compare_label_smoothing.py --smooth 0.05 --baseline formal_runs/cosine_lr_20261202_232511_384045`。验证沿用普通交叉熵，峰值为 88.32%，第 29 轮。`label_smoothing_comparison.png` 展示损失与准确率。`best.pt` 是最终测试的自建 CNN 权重。

同目录的配置和划分用于复跑。逐轮数据包括训练与验证的交叉熵、准确率和计时。
