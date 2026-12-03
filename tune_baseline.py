import csv
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from data import build_transforms
from model import CNN
from splits import DATA_DIR, make_split


def run_epoch(
    net,          # model
    load,         # data loader
    loss,         # loss function
    dev,          # compute device
    opt=None,     # optimizer, if training
):
    fit = opt is not None  # training mode
    net.train(fit)

    total = torch.zeros((), device=dev)  # summed sample loss
    hits = torch.zeros((), dtype=torch.long, device=dev)  # correct predictions
    count = 0  # processed samples
    ctx = torch.enable_grad() if fit else torch.inference_mode()  # gradient context

    with ctx:
        for img, lab in load:  # images and labels
            img, lab = img.to(dev), lab.to(dev)

            if fit:
                opt.zero_grad(set_to_none=True)

            pred = net(img)  # class logits
            val = loss(pred, lab)  # mean batch loss

            if fit:
                val.backward()
                opt.step()

            size = lab.size(0)  # batch sample count
            total += val.detach() * size
            hits += (pred.argmax(dim=1) == lab).sum()
            count += size

    # 按样本数统计，最后一个小批次仍计入。
    return total.item() / count, 100.0 * hits.item() / count


def draw_curves(
    rows,  # epoch records
    path,  # PNG output path
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))  # figure and panels
    names = dict.fromkeys(row["run"] for row in rows)  # runs in execution order

    for name in names:  # current run name
        part = [row for row in rows if row["run"] == name]  # one run's records
        ep = [row["epoch"] for row in part]  # epoch numbers
        axes[0].plot(ep, [row["val_loss"] for row in part], marker="o", label=name)
        axes[1].plot(ep, [row["val_acc"] for row in part], marker="o", label=name)

    axes[0].set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy (%)")

    for ax in axes:  # current plot panel
        ax.set_xticks(ep)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    seed = 34  # model and shuffle seed
    split = 34  # dataset split seed
    batch = 128  # batch size
    steps = 8  # epochs per candidate
    mom = 0.9  # SGD momentum
    grid = [(0.02, 0.0), (0.02, 0.0005), (0.05, 0.0), (0.05, 0.0005)]  # LR and decay pairs
    out = Path(__file__).resolve().parent / "baseline_tuning"  # output folder
    out.mkdir(exist_ok=True)

    if torch.cuda.is_available():
        dev = torch.device("cuda")  # compute device
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    # 显式指定 E0，避免用到 data.py 里默认的 E2 变换。
    tr_tf, va_tf = build_transforms("E0")  # training and validation transforms
    tr_ds = CIFAR10(DATA_DIR, train=True, transform=tr_tf, download=False)  # training view
    va_ds = CIFAR10(DATA_DIR, train=True, transform=va_tf, download=False)  # validation view

    tr_id, va_id = make_split(tr_ds.targets, seed=split)  # train and validation indices
    if len(tr_id) != 45_000 or len(va_id) != 5_000 or set(tr_id) & set(va_id):
        raise ValueError("Expected disjoint splits of 45,000 train and 5,000 validation samples.")

    with (out / "splits.json").open("w", encoding="utf-8") as file:  # split output file
        json.dump({"seed": split, "train": tr_id, "val": va_id}, file)

    va_ld = DataLoader(Subset(va_ds, va_id), batch_size=batch)  # validation loader
    loss = nn.CrossEntropyLoss()  # shared evaluation and training loss
    rows = []  # all epoch records

    print(f"Device: {dev} | Train: {len(tr_id)} | Validation: {len(va_id)}")

    for lr, wd in grid:  # learning rate and weight decay
        random.seed(seed)
        torch.manual_seed(seed)
        net = CNN().to(dev)  # fresh model with the same initialization
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=mom, weight_decay=wd)  # optimizer
        gen = torch.Generator().manual_seed(seed)  # shuffle random generator
        tr_ld = DataLoader(  # training loader
            Subset(tr_ds, tr_id),
            batch_size=batch,
            shuffle=True,
            generator=gen,
            num_workers=0,
        )
        name = f"lr={lr:g}, wd={wd:g}"  # run label

        for ep in range(1, steps + 1):  # epoch number
            start = perf_counter()  # epoch start time
            tr_ls, tr_ac = run_epoch(net, tr_ld, loss, dev, opt)  # train loss and accuracy
            va_ls, va_ac = run_epoch(net, va_ld, loss, dev)  # validation loss and accuracy
            secs = perf_counter() - start  # epoch duration in seconds

            if not all(map(lambda val: float("-inf") < val < float("inf"), (tr_ls, va_ls))):
                raise RuntimeError(f"Non-finite loss in {name}, epoch {ep}.")

            rows.append({
                "run": name,
                "epoch": ep,
                "lr": lr,
                "weight_decay": wd,
                "train_loss": tr_ls,
                "train_acc": tr_ac,
                "val_loss": va_ls,
                "val_acc": va_ac,
                "epoch_sec": secs,
            })
            print(f"{name} | epoch {ep:02d} | val loss {va_ls:.4f} | val acc {va_ac:.2f}% | {secs:.1f}s")

    # 先看验证准确率，同分看该轮验证损失，再同分取较早轮次。
    best = min(rows, key=lambda row: (-row["val_acc"], row["val_loss"], row["epoch"]))  # selected record

    with (out / "tuning_history.csv").open("w", encoding="utf-8", newline="") as file:  # CSV output file
        write = csv.DictWriter(file, fieldnames=list(rows[0]))  # CSV writer
        write.writeheader()
        write.writerows(rows)

    cfg = {  # selected baseline settings and tuning evidence
        "loss": "cross_entropy",
        "optimizer": "sgd",
        "lr": best["lr"],
        "weight_decay": best["weight_decay"],
        "momentum": mom,
        "batch_size": batch,
        "train_seed": seed,
        "split_seed": split,
        "split_file": "splits.json",
        "tune_epochs": steps,
        "tune_best_epoch": best["epoch"],
        "tune_val_acc_pct": best["val_acc"],
        "tune_val_loss": best["val_loss"],
        "device": str(dev),
        "torch_version": str(torch.__version__),
    }

    with (out / "baseline_config.json").open("w", encoding="utf-8") as file:  # config output file
        json.dump(cfg, file, indent=2)

    draw_curves(rows, out / "tuning_curves.png")
    print(f"Selected: {best['run']} | validation accuracy: {best['val_acc']:.2f}%")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()