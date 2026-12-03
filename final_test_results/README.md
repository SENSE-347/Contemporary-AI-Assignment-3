# 官方测试集结果

从根目录运行 `python final_test.py --device cpu --out reproduce/test`。本目录记录自建 CNN 88.55% 和微调 ResNet-18 92.97%。`test_predictions.csv` 含样本 ID、真实标签、两模型预测及置信度。`test_summary.csv` 给出正确数和权重路径，绝对路径是生成机器上的记录。`per_class.csv` 给出逐类正确数、样本数与准确率。`confusion_counts.csv` 为整数计数，行是真实类，列是预测类。混淆矩阵图按行归一化，逐类比较图对应准确率。
