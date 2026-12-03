from collections import defaultdict
from pathlib import Path
from random import Random

DATA_DIR = Path(__file__).resolve().parent / "data"


def make_split(labels, seed=34, val_per_class=500):
    indices_by_class = defaultdict(list)
    for index, label in enumerate(labels):
        indices_by_class[label].append(index)

    rng = Random(seed)
    train_indices = []
    val_indices = []

    for label in sorted(indices_by_class):
        indices = indices_by_class[label]
        if not 0 < val_per_class < len(indices):
            raise ValueError(f"类别 {label} 的验证样本数必须小于该类样本总数，且大于 0")

        rng.shuffle(indices)
        val_indices.extend(indices[:val_per_class])
        train_indices.extend(indices[val_per_class:])

    return sorted(train_indices), sorted(val_indices)


if __name__ == "__main__":
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=DATA_DIR, train=True, download=False)
    train_indices, val_indices = make_split(dataset.targets)

    print(f"训练集：{len(train_indices)} ")
    print(f"验证集：{len(val_indices)} ")
    print(f"两份名单是否重叠：{bool(set(train_indices) & set(val_indices))}")

    first_index = val_indices[0]
    image, label = dataset[first_index]
    print(f"第一张验证图片的原始编号：{first_index}，类别：{dataset.classes[label]}")