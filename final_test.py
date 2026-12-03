import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights

PROJECT = Path(__file__).resolve().parent
RUNS = {
    "cnn": "label_smoothing_20261203_090153_772748",
    "resnet18": "pretrained_resnet18_20261203_002715_202172",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_split(run_dir, config):
    split = read_json(run_dir / config["split_file"])
    train_ids, val_ids = set(split["train"]), set(split["val"])
    if len(split["train"]) != 45_000 or len(train_ids) != 45_000:
        raise ValueError(f"训练索引有重复或数量错误：{run_dir}")
    if len(split["val"]) != 5_000 or len(val_ids) != 5_000:
        raise ValueError(f"验证索引有重复或数量错误：{run_dir}")
    if train_ids & val_ids or train_ids | val_ids != set(range(50_000)):
        raise ValueError(f"训练与验证索引重叠，或未覆盖官方训练集：{run_dir}")
    return train_ids, val_ids


def load_model(name, config, checkpoint):
    if name == "cnn":
        from model import CNN
        from train import build_transforms

        model = CNN()
        _, transform = build_transforms(config["baseline_group"])
    else:
        from compare_pretrained_resnet18 import TransferResNet18

        model = TransferResNet18(weights=None, class_count=10)
        weights = ResNet18_Weights[config["weights"]]
        transform = weights.transforms(
            crop_size=config["crop_size"],
            resize_size=config["resize_size"],
        )

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model, transform


@torch.inference_mode()
def predict(model, dataset, device, batch_size):
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    labels, predictions, confidences = [], [], []

    for images, targets in loader:
        logits = model(images.to(device))
        if not torch.isfinite(logits).all().item():
            raise ValueError("模型输出包含 NaN 或 Inf")
        confidence, prediction = logits.softmax(dim=1).max(dim=1)
        labels.append(targets)
        predictions.append(prediction.cpu())
        confidences.append(confidence.cpu())

    return torch.cat(labels), torch.cat(predictions), torch.cat(confidences)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def export_results(output, classes, labels, results):
    output.mkdir(parents=True, exist_ok=True)
    summary, per_class, confusion = [], [], []
    matrices = {}
    for name, (predictions, _, checkpoint) in results.items():
        matrix = torch.bincount(
            labels * 10 + predictions, minlength=100
        ).reshape(10, 10)
        matrices[name] = matrix
        correct = int(matrix.diag().sum())
        top1 = 100 * correct / len(labels)
        summary.append((name, correct, len(labels), top1, str(checkpoint)))
        print(f"{name}: {top1:.2f}% ({correct}/{len(labels)})")

        for i, true_class in enumerate(classes):
            class_correct = int(matrix[i, i])
            total = int(matrix[i].sum())
            per_class.append(
                (name, true_class, class_correct, total, 100 * class_correct / total)
            )
            for j, predicted_class in enumerate(classes):
                confusion.append((name, true_class, predicted_class, int(matrix[i, j])))

    write_csv(
        output / "test_summary.csv",
        ("model", "correct", "total", "top1_pct", "checkpoint"),
        summary,
    )
    write_csv(
        output / "per_class.csv",
        ("model", "class", "correct", "total", "accuracy_pct"),
        per_class,
    )
    write_csv(
        output / "confusion_counts.csv",
        ("model", "true_class", "predicted_class", "count"),
        confusion,
    )
    cnn_pred, cnn_conf, _ = results["cnn"]
    resnet_pred, resnet_conf, _ = results["resnet18"]
    write_csv(
        output / "test_predictions.csv",
        (
            "sample_id", "true_label", "cnn_prediction", "cnn_confidence",
            "resnet18_prediction", "resnet18_confidence",
        ),
        (
            (i, classes[y], classes[a], ca, classes[b], cb)
            for i, (y, a, ca, b, cb) in enumerate(
                zip(labels.tolist(), cnn_pred.tolist(), cnn_conf.tolist(),
                    resnet_pred.tolist(), resnet_conf.tolist())
            )
        ),
    )

    plot_results(output, classes, matrices)


def plot_results(output, classes, matrices):
    """从本次评估的计数矩阵计算绘图数据。"""
    names = {"cnn": "Custom CNN", "resnet18": "Fine-tuned ResNet-18"}
    rates = {
        key: counts / counts.sum(dim=1, keepdim=True) * 100
        for key, counts in matrices.items()
    }
    ix = list(range(len(classes)))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for i, (key, rate) in enumerate(rates.items()):
        y = [position + 0.18 * (2 * i - 1) for position in ix]
        ax.scatter(rate.diag().tolist(), y, label=names[key], s=44)
    ax.set(yticks=ix, yticklabels=classes, xlabel="Test accuracy (%)",
           xlim=(0, 100), title="CIFAR-10 test accuracy by class")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower left")
    fig.savefig(output / "per_class_comparison.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, (key, rate) in zip(axes, rates.items()):
        counts = matrices[key]
        top1 = 100 * counts.trace().item() / counts.sum().item()
        heatmap = ax.imshow(rate.numpy(), vmin=0, vmax=100, cmap="Blues")
        ax.set(title=f"{names[key]} | Top-1 {top1:.2f}%",
               xlabel="Predicted class", ylabel="True class")
        ax.set_xticks(ix, classes, rotation=45, ha="right")
        ax.set_yticks(ix, classes)
        for i in ix:
            for j in ix:
                value = rate[i, j].item()
                if value:
                    ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                            fontsize=7, color="white" if value > 55 else "#17324a")
    fig.colorbar(heatmap, ax=axes, label="% within true class", shrink=0.78)
    fig.savefig(output / "confusion_comparison.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--project-dir", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须大于 0")

    project = args.project_dir.resolve()
    sys.path.insert(0, str(project))
    output = args.out if args.out is not None else project / "final_test_results"

    frozen_runs = {}
    reference_split = None
    for name, run_id in RUNS.items():
        run_dir = project / "formal_runs" / run_id
        config = read_json(run_dir / "config.json")
        split = check_split(run_dir, config)
        if reference_split is not None and split != reference_split:
            raise ValueError("两个检查点使用了不同的训练／验证划分")
        reference_split = split
        checkpoint = run_dir / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        frozen_runs[name] = (config, checkpoint)

    labels, classes = None, None
    results = {}
    for name, (config, checkpoint) in frozen_runs.items():
        model, transform = load_model(name, config, checkpoint)
        test = CIFAR10(
            root=project / "data",
            train=False,
            transform=transform,
            download=False,
        )
        if len(test) != 10_000 or len(test.classes) != 10:
            raise ValueError("官方测试集应有 10,000 张图和 10 个类别")

        actual, predictions, confidences = predict(
            model, test, torch.device(args.device), args.batch_size
        )
        if labels is None:
            labels, classes = actual, test.classes
            counts = torch.bincount(labels, minlength=10)
            if counts.tolist() != [1000] * 10:
                raise ValueError("官方测试集每类应有 1,000 张图")
        elif classes != test.classes or not torch.equal(labels, actual):
            raise ValueError("两次评估的类别顺序或标签顺序不同")

        results[name] = (predictions, confidences, checkpoint)

    export_results(output, classes, labels, results)


if __name__ == "__main__":
    main()