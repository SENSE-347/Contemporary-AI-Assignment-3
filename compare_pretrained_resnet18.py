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
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from splits import DATA_DIR
from train import rank, run_epoch, write_csv


class TransferResNet18(nn.Module):
    def __init__(self, weights, class_count):
        super().__init__()
        self.net = resnet18(weights=weights, progress=False)
        self.net.requires_grad_(False)
        self.net.fc = nn.Linear(self.net.fc.in_features, class_count)
        self.finetune_layer4 = False

    def forward(self, images):
        return self.net(images)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.net.eval()
            self.net.fc.train()
            if self.finetune_layer4:
                self.net.layer4.train()
        return self


def draw_results(history, baseline, best, head_epochs, output):
    fig, ax=plt.subplots(figsize=(8, 4.5))
    ax.plot(
        [row["epoch"] for row in history],
        [row["val_acc_pct"] for row in history],
        marker="o",
        markersize=4,
        label="Pretrained ResNet-18",
    )
    ax.scatter(best["epoch"], best["val_acc_pct"], color="#172A3A", zorder=4)
    ax.axhline(
        float(baseline["val_acc_pct"]),
        color="#706A64",
        linestyle="--",
        label="E3 CNN best",
    )
    if len(history) >head_epochs:
        ax.axvline(
            head_epochs + 0.5,
            color="#9A693D",
            linestyle=":",
            label="Unfreeze layer4",
        )
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)")
    ax.set_xticks([row["epoch"] for row in history])
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("formal_runs/cosine_lr_20261202_232511_384045"),
    )
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    if min(args.head_epochs, args.batch_size, args.image_size) < 1:
        parser.error("Head epochs, batch size, and image size must be positive.")
    if args.finetune_epochs < 0:
        parser.error("Fine-tuning epochs cannot be negative.")

    reference =(root / args.reference).resolve()
    config= json.loads((reference / "config.json").read_text(encoding="utf-8"))
    split=json.loads((reference / config["split_file"]).read_text(encoding="utf-8"))
    train_indices, val_indices = split["train"], split["val"]
    if (
        len(train_indices) !=config["train_size"]
        or len(val_indices) !=config["val_size"]
        or set(train_indices + val_indices) != set(range(50_000))
        or set(train_indices).intersection(val_indices)
        or split["seed"]!=config["split_seed"]
    ):
        raise ValueError("The saved E3 split does not match its configuration.")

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

    weights = ResNet18_Weights.IMAGENET1K_V1
    resize_size = round(args.image_size * 256 / 224)
    val_transform = weights.transforms(
        crop_size=args.image_size,
        resize_size=resize_size,
    )
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
        val_transform,
    ])
    train_data = CIFAR10(DATA_DIR, train=True, transform=train_transform, download=False)
    val_data = CIFAR10(DATA_DIR, train=True, transform=val_transform, download=False)
    train_loader = DataLoader(
        Subset(train_data, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(val_data, val_indices),
        batch_size=args.batch_size,
        num_workers=0,
    )

    print("E5 | loading pretrained ResNet-18 weights", flush=True)
    model = TransferResNet18(weights, len(train_data.classes)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    head_lr, finetune_head_lr, layer4_lr = 0.001, 0.0005, 0.0001
    weight_decay = 0.01
    optimizer = torch.optim.AdamW(
        model.net.fc.parameters(), lr=head_lr, weight_decay=weight_decay,
    )

    output = root / "formal_runs" / f"pretrained_resnet18_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({
        "model": "ResNet-18",
        "weights": weights.name,
        "reference": str(args.reference),
        "split_file": "splits.json",
        "train_seed": seed,
        "split_seed": split["seed"],
        "train_size": len(train_indices),
        "val_size": len(val_indices),
        "batch_size": args.batch_size,
        "resize_size": resize_size,
        "crop_size": args.image_size,
        "mean": val_transform.mean,
        "std": val_transform.std,
        "train_augmentation": "RandomCrop(32, padding=4, reflect), HorizontalFlip(0.5)",
        "head_epochs": args.head_epochs,
        "finetune_epochs": args.finetune_epochs,
        "head_lr": head_lr,
        "finetune_head_lr": finetune_head_lr,
        "layer4_lr": layer4_lr,
        "optimizer": "AdamW",
        "weight_decay": weight_decay,
        "loss": "cross_entropy",
        "device": str(device),
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "timing": "Training, validation, checkpoint and epoch log writes",
    }, indent=2), encoding="utf-8")
    (output / "splits.json").write_text(json.dumps(split), encoding="utf-8")

    history = []
    best = None
    total_epochs = args.head_epochs + args.finetune_epochs
    start = perf_counter()
    for epoch in range(1, total_epochs + 1):
        tick = perf_counter()
        if epoch == args.head_epochs + 1:
            model.load_state_dict(
                torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            )
            model.net.layer4.requires_grad_(True)
            model.finetune_layer4 = True
            optimizer = torch.optim.AdamW([
                {"params": model.net.fc.parameters(), "lr": finetune_head_lr},
                {"params": model.net.layer4.parameters(), "lr": layer4_lr},
            ], weight_decay=weight_decay)

        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        if not all(map(isfinite, (train_loss, train_acc, val_loss, val_acc))):
            raise RuntimeError(f"Non-finite metric at epoch {epoch}.")

        phase = "layer4+head" if model.finetune_layer4 else "head"
        row = {
            "epoch": epoch,
            "phase": phase,
            "head_lr": optimizer.param_groups[0]["lr"],
            "layer4_lr": layer4_lr if model.finetune_layer4 else 0.0,
            "train_loss": train_loss,
            "train_acc_pct": train_acc,
            "val_loss": val_loss,
            "val_acc_pct": val_acc,
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "epoch_sec": perf_counter() - tick,
        }
        history.append(row)
        if best is None or rank(row) < rank(best):
            best=row
            torch.save(model.state_dict(), output / "best.pt")
        write_csv(output / "history.csv", history)
        print(
            f"E5 | {epoch:02d}/{total_epochs:02d} | {phase} | val acc {val_acc:.2f}%",
            flush=True,
        )
    elapsed = perf_counter() - start

    write_csv(output / "summary.csv", [
        {
            "model": "E3 CNN",
            "weights": "random initialization",
            "input_size": 32,
            "best_phase": "cosine",
            "best_epoch": int(baseline["best_epoch"]),
            "val_acc_pct": float(baseline["val_acc_pct"]),
            "val_loss_at_best": float(baseline["val_loss_at_best"]),
            "total_params": 288_746,
            "trainable_params_at_best": 288_746,
            "total_sec": float(baseline["total_sec"]),
        },
        {
            "model": "E5 ResNet-18",
            "weights": weights.name,
            "input_size": args.image_size,
            "best_phase": best["phase"],
            "best_epoch": best["epoch"],
            "val_acc_pct": best["val_acc_pct"],
            "val_loss_at_best": best["val_loss"],
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params_at_best": best["trainable_params"],
            "total_sec": elapsed,
        },
    ])
    draw_results(history, baseline, best, args.head_epochs, output / "resnet18_validation.png")


if __name__ == "__main__":
    main()