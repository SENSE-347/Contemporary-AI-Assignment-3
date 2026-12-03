# 四组增强对照

`python main.py --epochs 30`。四组按照无增强、翻转、裁剪、两者合用排列。验证峰值分别为 85.16%、84.18%、86.08%、86.08%。`effects.csv` 记录边际差与交互，`curves.png` 和 `interaction.png` 展示曲线和交互。另运行 `python analyze_crop_shift.py` 生成 `crop_shift.png` 与 `crop_cam.png`。

同目录的配置和划分用于复跑。逐轮数据包括训练与验证的交叉熵、准确率和计时。
