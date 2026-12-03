import argparse
import csv
import json
from datetime import datetime
from math import isfinite
from pathlib import Path
import random
import sys
from time import perf_counter


def draw_comparison(baseline, scheduled, path):
    import matplotlib.pyplot as plt

    fig, (accuracy_ax, lr_ax) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for label, rows in (("Constant LR", baseline), ("Cosine LR", scheduled)):
        epochs= [row["epoch"] for row in rows]
        line, = accuracy_ax.plot(epochs, [row["val_acc_pct"] for row in rows], label=label)
        best=min(rows, key=lambda row: (-row["val_acc_pct"], row["val_loss"], row["epoch"]))
        accuracy_ax.scatter(best["epoch"], best["val_acc_pct"], color=line.get_color())
        lr_ax.plot(epochs, [row["lr"] for row in rows], color=line.get_color())
    accuracy_ax.set_ylabel("Validation accuracy (%)")
    accuracy_ax.legend()
    lr_ax.set(xlabel="Epoch", ylabel="Learning rate", xlim=(1, len(baseline)))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    local = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare cosine and constant learning rates for group 3.")
    parser.add_argument("--project-root", type=Path, default=local, help="Project folder, defaults to this script’s folder")
    parser.add_argument("--baseline", type=Path, help="Existing formal run containing config.json and group_3")
    args = parser.parse_args()

    project = args.project_root.resolve()
    baseline_dir = args.baseline or project / "formal_runs" / "20261202_214018_408630"
    if not baseline_dir.is_absolute():
        baseline_dir = project / baseline_dir
    config = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    split = json.loads((baseline_dir / config["split_file"]).read_text(encoding="utf-8"))
    epochs = config["formal_epochs"]
    with (baseline_dir / "group_3" / "history.csv").open(encoding="utf-8", newline="") as stream:
        baseline = [
            {key: int(value) if key == "epoch" else float(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]
    if epochs < 2 or [row["epoch"] for row in baseline] != list(range(1, epochs + 1)):
        raise ValueError("The baseline must contain every epoch in its saved configuration.")
    if any(abs(row["lr"] - config["lr"]) > 1e-12 for row in baseline):
        raise ValueError("The saved group 3 history does not use the configured constant learning rate.")
    if (config["optimizer"], config["loss"]) != ("sgd", "cross_entropy"):
        raise ValueError("Expected the saved SGD and cross-entropy protocol.")

    with (baseline_dir / "summary.csv").open(encoding="utf-8", newline="") as stream:
        baseline_sec = float(next(row for row in csv.DictReader(stream) if row["group"] == "3")["total_sec"])

    sys.path.insert(0, str(project))
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR10

    from model import CNN
    from splits import DATA_DIR
    from train import build_transforms, rank, run_epoch, write_csv

    device = torch.device(config["formal_device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("The baseline used CUDA, which is unavailable.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The baseline used MPS, which is unavailable.")

    seed = config["train_seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    train_transform, val_transform = build_transforms(3)
    train_data = CIFAR10(DATA_DIR, train=True, transform=train_transform, download=False)
    val_data = CIFAR10(DATA_DIR, train=True, transform=val_transform, download=False)
    train_loader = DataLoader(
        Subset(train_data, split["train"]), batch_size=config["batch_size"],
        shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    val_loader = DataLoader(
        Subset(val_data, split["val"]), batch_size=config["batch_size"], num_workers=0,
    )
    model = CNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config["lr"],
        momentum=config["momentum"], weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)

    output = project / "formal_runs" / f"cosine_lr_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir()
    (output / "config.json").write_text(json.dumps({
        **config, "formal_torch_version": str(torch.__version__),
        "baseline": str(baseline_dir.resolve()), "baseline_group": 3,
        "scheduler": "CosineAnnealingLR", "T_max": epochs, "eta_min": 0.0,
    }, indent=2), encoding="utf-8")
    (output / config["split_file"]).write_text(json.dumps(split), encoding="utf-8")

    history = []
    best = None
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        if not all(map(isfinite, (train_loss, train_acc, val_loss, val_acc))):
            raise RuntimeError(f"Non-finite metric at epoch {epoch}.")
        row = {
            "epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc_pct": train_acc,
            "val_loss": val_loss, "val_acc_pct": val_acc, "epoch_sec": perf_counter() - tick,
        }
        history.append(row)
        if best is None or rank(row) < rank(best):
            best = row
            torch.save(model.state_dict(), output / "best.pt")
        write_csv(output / "history.csv", history)
        scheduler.step()
        print(f"E3 | epoch {epoch:02d}/{epochs} | lr {lr:.6f} | val acc {val_acc:.2f}%", flush=True)
    elapsed = perf_counter() - started

    summary = []
    for label, row, total_sec in (
        ("constant", min(baseline, key=rank), baseline_sec), ("cosine", best, elapsed),
    ):
        summary.append({
            "schedule": label, "best_epoch": row["epoch"], "val_acc_pct": row["val_acc_pct"],
            "val_loss_at_best": row["val_loss"], "total_sec": total_sec,
        })
    write_csv(output / "summary.csv", summary)
    draw_comparison(baseline, history, output / "cosine_lr_comparison.png")
    print(output)


if __name__ == "__main__":
    main()
