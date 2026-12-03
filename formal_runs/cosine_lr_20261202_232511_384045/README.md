# 余弦学习率

`python compare_cosine_lr.py --baseline formal_runs/20261202_214018_408630`。使用第 3 组增强，固定其余训练条件。验证 Top-1 由 86.08% 提至 88.16%，最佳第 27 轮。`cosine_lr_comparison.png` 对照学习率与验证准确率。

同目录的配置和划分用于复跑。逐轮数据包括训练与验证的交叉熵、准确率和计时。
