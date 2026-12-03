import argparse
import csv
import json
import random
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import perf_counter

import matplotlib
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import CNN
from splits import DATA_DIR
from train import build_transforms, rank, run_epoch, write_csv


class SE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(128, 16),
            nn.ReLU(),
            nn.Linear(16, 128),
            nn.Sigmoid(),
        )

    def forward(self, features):
        return features * self.gate(features)[:, :, None, None]


class SECNN(CNN):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.se = SE()

    def forward(self, images):
        return self.head(self.se(self.feat(images)))


@torch.inference_mode()
def confusion_matrix(model, loader, device, class_count):
    model.eval()
    counts = torch.zeros(class_count ** 2, dtype=torch.long)
    for images, labels in loader:
        predictions =model(images.to(device)).argmax(dim=1).cpu()
        pairs =labels * class_count + predictions
        counts+= torch.bincount(pairs, minlength=counts.numel())
    return counts.reshape(class_count, class_count)


def draw_class_deltas(classes, deltas, path):
    order = sorted(range(len(classes)), key=lambda index: deltas[index])
    values = [deltas[index] for index in order]
    colors = ["#287D72" if value >= 0 else "#BA5B41" for value in values]

    fig, ax=plt.subplots(figsize=(7.5, 4.5))
    ax.barh([classes[index] for index in order], values, color=colors)
    ax.axvline(0, color="#444444", linewidth=0.9)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("Validation accuracy change: SE − baseline (percentage points)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    root=Path(__file__).resolve().parent
    parser =argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("formal_runs/cosine_lr_20261202_232511_384045"),
    )
    args = parser.parse_args()

    reference = (root / args.reference).resolve()
    config = json.loads((reference / "config.json").read_text(encoding="utf-8"))
    split = json.loads((reference / config["split_file"]).read_text(encoding="utf-8"))
    epochs = config["formal_epochs"]
    if (
        config["baseline_group"] != 3
        or config["scheduler"] != "CosineAnnealingLR"
        or config["optimizer"] != "sgd"
        or config["loss"] != "cross_entropy"
    ):
        raise ValueError("Expected the group 3 cosine-LR reference with SGD and cross-entropy.")

    with (reference / "summary.csv").open(encoding="utf-8", newline="") as stream:
        baseline = next(row for row in csv.DictReader(stream) if row["schedule"] == "cosine")

    device = torch.device(config["formal_device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("The reference device CUDA is unavailable.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The reference device MPS is unavailable.")

    seed = config["train_seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    train_transform, val_transform = build_transforms(config["baseline_group"])
    train_data = CIFAR10(DATA_DIR, train=True, transform=train_transform, download=False)
    val_data = CIFAR10(DATA_DIR, train=True, transform=val_transform, download=False)
    train_loader = DataLoader(
        Subset(train_data, split["train"]),
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(val_data, split["val"]),
        batch_size=config["batch_size"],
        num_workers=0,
    )

    model = SECNN().to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != 292_986:
        raise RuntimeError(f"Unexpected SE model parameter count: {parameter_count}.")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["lr"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["T_max"], eta_min=config["eta_min"],
    )

    output = root / "formal_runs" / f"se_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir()
    saved_config = {
        **config,
        "formal_torch_version": str(torch.__version__),
        "reference": str(Path(args.reference)),
        "model": "CNN+SE",
        "split_file": "splits.json",
        "trainable_params": parameter_count,
    }
    (output / "config.json").write_text(json.dumps(saved_config, indent=2), encoding="utf-8")
    (output / "splits.json").write_text(json.dumps(split), encoding="utf-8")

    history = []
    best = None
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        if not all(map(isfinite, (train_loss, train_acc, val_loss, val_acc))):
            raise RuntimeError(f"Non-finite metric at epoch {epoch}.")

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc_pct": train_acc,
            "val_loss": val_loss,
            "val_acc_pct": val_acc,
            "epoch_sec": perf_counter() - tick,
        }
        history.append(row)
        if best is None or rank(row) < rank(best):
            best = row
            torch.save(model.state_dict(), output / "best.pt")
        write_csv(output / "history.csv", history)
        scheduler.step()
    elapsed = perf_counter() - start

    baseline_model = CNN().to(device)
    baseline_model.load_state_dict(
        torch.load(reference / "best.pt", map_location="cpu", weights_only=True)
    )
    model.load_state_dict(
        torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    )
    classes = val_data.classes
    counts_before =confusion_matrix(baseline_model, val_loader, device, len(classes))
    counts_after =confusion_matrix(model, val_loader, device, len(classes))
    support = counts_before.sum(dim=1)
    if not torch.equal(support, counts_after.sum(dim=1)) or (support == 0).any():
        raise RuntimeError("Validation class counts do not match.")

    acc_before=100 * counts_before.diag().double() / support
    acc_after=100 * counts_after.diag().double() / support
    deltas=(acc_after - acc_before).tolist()
    baseline_acc=100 * counts_before.diag().sum().item() / support.sum().item()
    se_acc=100 * counts_after.diag().sum().item() / support.sum().item()
    if abs(baseline_acc - float(baseline["val_acc_pct"])) > 0.005:
        raise RuntimeError("The E3 checkpoint accuracy does not match its saved summary.")
    if abs(se_acc - best["val_acc_pct"]) > 0.005:
        raise RuntimeError("The E4 checkpoint accuracy does not match its training history.")

    write_csv(output / "summary.csv", [
        {
            "model": "CNN",
            "best_epoch":int(baseline["best_epoch"]),
            "val_acc_pct":baseline_acc,
            "val_loss_at_best":float(baseline["val_loss_at_best"]),
            "trainable_params":sum(
                p.numel() for p in baseline_model.parameters() if p.requires_grad
            ),
            "total_sec": float(baseline["total_sec"]),
        },
        {
            "model": "CNN+SE",
            "best_epoch":best["epoch"],
            "val_acc_pct": se_acc,
            "val_loss_at_best":best["val_loss"],
            "trainable_params":parameter_count,
            "total_sec": elapsed,
        },
    ])

    write_csv(output / "per_class.csv", [
        {
            "class": name,
            "support": support[index].item(),
            "baseline_acc_pct": acc_before[index].item(),
            "se_acc_pct": acc_after[index].item(),
            "delta_pp": deltas[index],
        }
        for index, name in enumerate(classes)
    ])

    errors = [
        {
            "true_class": true_class,
            "pred_class": pred_class,
            "baseline_count": counts_before[i, j].item(),
            "se_count": counts_after[i, j].item(),
            "delta_count": (counts_after[i, j] - counts_before[i, j]).item(),
        }
        for i, true_class in enumerate(classes)
        for j, pred_class in enumerate(classes)
        if i != j
    ]
    errors.sort(key=lambda row: (-row["baseline_count"], -row["se_count"]))
    write_csv(output / "misclassification_directions.csv", errors)
    draw_class_deltas(classes, deltas, output / "se_class_accuracy_delta.png")


if __name__ == "__main__":
    main()