# SE 通道注意力

`python compare_se_attention.py --reference formal_runs/cosine_lr_20261202_232511_384045`。模型增至 292,986 参数，验证 88.26%。`per_class.csv` 与 `se_class_accuracy_delta.png` 是逐类变化，`misclassification_directions.csv` 给出非对角误分方向。

同目录的配置和划分用于复跑。逐轮数据包括训练与验证的交叉熵、准确率和计时。
