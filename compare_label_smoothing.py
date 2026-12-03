import argparse
import csv
import json
import random
from datetime import datetime
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from model import CNN
from splits import DATA_DIR
from train import build_transforms, rank, run_epoch, write_csv


def read_history(
    path,  # saved baseline history
):
    with path.open(encoding="utf-8", newline="") as file:
        return [
            {
                key: int(val) if key == "epoch" else float(val)
                for key, val in row.items()
            }
            for row in csv.DictReader(file)
        ]


def draw_curves(
    ref,   # baseline epoch records
    rows,  # smoothed training records
    eps,   # training smoothing factor
    out,   # output image path
):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    spec = (
        ("val_loss", "Validation cross-entropy"),
        ("val_acc_pct", "Validation accuracy (%)"),
    )

    for ax, (key, ylab) in zip(axes, spec):
        for name, hist in (
            ("Standard CE", ref),
            (f"Label smoothing {eps:g}", rows),
        ):
            ep = [row["epoch"] for row in hist]
            vals = [row[key] for row in hist]
            line, = ax.plot(ep, vals, label=name)
            best = min(hist, key=rank)
            ax.scatter(best["epoch"], best[key], color=line.get_color(), zorder=3)

        ax.set(xlabel="Epoch", ylabel=ylab)
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle("Label smoothing comparison on the validation set")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    par = argparse.ArgumentParser(description="Compare label smoothing with standard cross-entropy.")  # CLI parser
    par.add_argument("--smooth", type=float, default=0.05)
    par.add_argument("--baseline", type=Path)
    args = par.parse_args()
    eps = args.smooth
    if not 0 < eps < 1:
        par.error("--smooth must be between 0 and 1, excluding both endpoints.")

    root = Path(__file__).resolve().parent
    base = args.baseline or Path("formal_runs/cosine_lr_20261202_232511_384045")
    base = (root / base).resolve()
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((base / cfg["split_file"]).read_text(encoding="utf-8"))
    ref = read_history(base / "history.csv")
    n_ep = cfg["formal_epochs"]

    if [row["epoch"] for row in ref] != list(range(1, n_ep + 1)):
        raise ValueError("The baseline history must contain all configured epochs.")

    if (cfg["optimizer"], cfg["loss"], cfg["scheduler"]) != (
        "sgd", "cross_entropy", "CosineAnnealingLR"
    ) or cfg.get("label_smoothing", 0.0) != 0.0:
        raise ValueError("Expected the standard cross-entropy cosine baseline.")

    tr_id, va_id = idx["train"], idx["val"]
    if (
        len(tr_id) != cfg["train_size"]
        or len(va_id) != cfg["val_size"]
        or len(tr_id) + len(va_id) != 50_000
        or set(tr_id + va_id) != set(range(50_000))
        or idx["seed"] != cfg["split_seed"]
    ):
        raise ValueError("The saved split does not match the baseline configuration.")

    with (base / "summary.csv").open(encoding="utf-8", newline="") as file:
        sums = list(csv.DictReader(file))
    base_s = float(next(row["total_sec"] for row in sums if row["schedule"] == "cosine"))

    dev = torch.device(cfg["formal_device"])
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("The baseline used CUDA, which is unavailable.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The baseline used MPS, which is unavailable.")

    seed = cfg["train_seed"]
    grp = cfg["baseline_group"]
    batch = cfg["batch_size"]
    random.seed(seed)
    torch.manual_seed(seed)

    tr_tf, va_tf = build_transforms(grp)
    tr_ds = CIFAR10(DATA_DIR, train=True, transform=tr_tf, download=False)
    va_ds = CIFAR10(DATA_DIR, train=True, transform=va_tf, download=False)
    gen = torch.Generator().manual_seed(seed)
    tr_ld = DataLoader(
        Subset(tr_ds, tr_id), batch_size=batch,
        shuffle=True, generator=gen, num_workers=0,
    )
    va_ld = DataLoader(
        Subset(va_ds, va_id), batch_size=batch, num_workers=0,
    )

    net = CNN().to(dev)
    tr_ce = nn.CrossEntropyLoss(label_smoothing=eps)
    va_ce = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(
        net.parameters(),
        lr=cfg["lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["T_max"], eta_min=cfg["eta_min"],
    )

    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = root / "formal_runs" / f"label_smoothing_{tag}" 
    out.mkdir(parents=True)
    meta = {
        **cfg,
        "reference": str(base),
        "label_smoothing": eps,
        "validation_label_smoothing": 0.0,
        "formal_torch_version": str(torch.__version__),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / cfg["split_file"]).write_text(json.dumps(idx), encoding="utf-8")

    rows = []
    best = None
    start = perf_counter()

    for ep in range(1, n_ep + 1):
        tick = perf_counter()
        lr = opt.param_groups[0]["lr"]

        if not isclose(lr, ref[ep - 1]["lr"], rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Learning-rate mismatch at epoch {ep}.")

        tr_ls, tr_ac = run_epoch(net, tr_ld, tr_ce, dev, opt)
        va_ls, va_ac = run_epoch(net, va_ld, va_ce, dev)
        if not all(map(isfinite, (tr_ls, tr_ac, va_ls, va_ac))):
            raise RuntimeError(f"Non-finite metric at epoch {ep}.")

        row = {
            "epoch": ep,
            "lr": lr,
            "train_loss": tr_ls,
            "train_acc_pct": tr_ac,
            "val_loss": va_ls,
            "val_acc_pct": va_ac,
            "epoch_sec": perf_counter() - tick,
        }
        rows.append(row)

        if best is None or rank(row) < rank(best):
            best = row
            torch.save(net.state_dict(), out / "best.pt")

        write_csv(out / "history.csv", rows)
        sch.step()
        print(f"Epoch {ep:02d}/{n_ep} | val acc {va_ac:.2f}% | val CE {va_ls:.4f}", flush=True)

    secs = perf_counter() - start
    old = min(ref, key=rank)
    summ = []

    for sm, row, tm in ((0.0, old, base_s), (eps, best, secs)):
        summ.append({
            "label_smoothing": sm,
            "best_epoch": row["epoch"],
            "val_acc_pct": row["val_acc_pct"],
            "val_loss_at_best": row["val_loss"],
            "delta_acc_pp": row["val_acc_pct"] - old["val_acc_pct"],
            "delta_val_loss": row["val_loss"] - old["val_loss"],
            "total_sec": tm,
        })

    write_csv(out / "summary.csv", summ)
    draw_curves(ref, rows, eps, out / "label_smoothing_comparison.png")
    print(f"Accuracy change: {summ[1]['delta_acc_pp']:+.2f} percentage points")
    print(f"Standard validation CE change: {summ[1]['delta_val_loss']:+.4f}")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()