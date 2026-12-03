import csv
import random
from math import isfinite
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from model import CNN
from splits import DATA_DIR
from tune_baseline import run_epoch


def build_transforms(
    num,  # group number
):
    if num not in (0, 1, 2, 3):
        raise ValueError("Group number must be 0, 1, 2, or 3.")

    aug = []

    if num in (2, 3):
        aug.append(transforms.RandomCrop(32, padding=4, padding_mode="reflect"))
    if num in (1, 3):
        aug.append(transforms.RandomHorizontalFlip(p=0.5))

    base = [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ]

    return transforms.Compose(aug + base), transforms.Compose(base)


def write_csv(path,rows):
    with path.open("w", encoding="utf-8", newline="") as file: 
        write = csv.DictWriter(file, fieldnames=list(rows[0]))
        write.writeheader()
        write.writerows(rows)


def rank(row):
    return (-row["val_acc_pct"], row["val_loss"], row["epoch"])


def train_group(num,cfg,idx,n_ep,dev,out):
    out.mkdir()
    seed =cfg["train_seed"]
    batch =cfg["batch_size"]
    random.seed(seed)
    torch.manual_seed(seed)

    tr_tf, va_tf=build_transforms(num)
    tr_ds =CIFAR10(DATA_DIR, train=True, transform=tr_tf, download=False)
    va_ds= CIFAR10(DATA_DIR, train=True, transform=va_tf, download=False)
    gen = torch.Generator().manual_seed(seed)

    tr_ld = DataLoader(
        Subset(tr_ds, idx["train"]),
        batch_size=batch,
        shuffle=True,
        generator=gen,
        num_workers=0,
    )
    va_ld = DataLoader(
        Subset(va_ds, idx["val"]),
        batch_size=batch,
        num_workers=0,
    )

    net=CNN().to(dev)
    loss = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(
        net.parameters(),
        lr=cfg["lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )
    npar = sum(p.numel() for p in net.parameters() if p.requires_grad)
    rows=[]
    best = None
    start = perf_counter()

    for ep in range(1, n_ep + 1):
        tick = perf_counter()
        tr_ls, tr_ac = run_epoch(net, tr_ld, loss, dev, opt)
        va_ls, va_ac = run_epoch(net, va_ld, loss, dev)

        if not all(map(isfinite, (tr_ls, tr_ac, va_ls, va_ac))):
            raise RuntimeError(f"Non-finite metric in group {num}, epoch {ep}.")

        row = {
            "epoch": ep,
            "lr": opt.param_groups[0]["lr"],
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
        print(f"Group {num} | epoch {ep:02d}/{n_ep} | "
              f"val acc {va_ac:.2f}% | val loss {va_ls:.4f}", flush=True)

    secs = perf_counter() - start  # total time including validation and saving
    vals = {
        "group": num,
        "flip": num in (1, 3),
        "crop": num in (2, 3),
        "epochs": n_ep,
        "best_epoch": best["epoch"],
        "val_acc_pct": best["val_acc_pct"],
        "val_loss_at_best": best["val_loss"],
        "trainable_params": npar,
        "total_sec": secs,
        "checkpoint": f"group_{num}/best.pt",
    }
    return rows, vals