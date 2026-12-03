# CIFAR-10 数据目录

`cifar-10-python.tar.gz` 为官方 Python 归档。`cifar-10-batches-py/` 为解包后的目录。若归档分卷保存在仓库中，在此目录执行 `cat cifar-10-python.tar.gz.part-* > cifar-10-python.tar.gz` 可按顺序还原。也可在项目根目录执行 `python CIFAR-10Download.py` 由 Torchvision 校验下载。 [CIFAR-10 官方数据](https://www.cs.toronto.edu/~kriz/cifar.html)
