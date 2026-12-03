# 基线参数搜索

从根目录运行 `python tune_baseline.py`。无增强 CNN 以种子 34 比较两种学习率和两种权重衰减，每组 8 轮。`tuning_history.csv` 包含逐轮损失、准确率和时长。`tuning_curves.png` 展示验证曲线。`baseline_config.json` 记录选中的学习率 0.05、权重衰减 0 和 80.50% 验证准确率。`splits.json` 的 `train` 和 `val` 存放训练与验证原始索引。
