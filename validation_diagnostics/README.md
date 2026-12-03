# 留出验证集误分诊断

从根目录运行 `python analyze_validation_errors.py --device cpu --out reproduce/validation`。`val_predictions.csv` 记录全部 5,000 张验证图的预测。`val_new_dog_to_cat.csv` 记录新增的 22 张错例，配对参照由种子 34 抽取。`all_validation_dogs.csv` 汇总 500 张真实狗图。`diagnosis_per_image.csv` 记录模型、组别、样本、条件、变体数量、狗减猫 logits 及变化、狗类预测比例。`diagnosis_summary.csv` 按组聚合。`dog_boxes.csv` 是可选输入，`dog_boxes_used.csv` 记录实际框与来源，`occlusion_skipped.csv` 列出 3 张不满足条件的图，`dog_boxes_preview.png` 是框预览。自动框反映局部反差与位置，框内外实验以此解释。
