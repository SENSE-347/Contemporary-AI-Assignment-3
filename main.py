import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from train import train_group, write_csv


NAMES=("0 None", "1 Flip", "2 Crop", "3 Flip + crop")  


def draw_curves(logs,  out):
    fig, axes=plt.subplots(2, 2, figsize=(11, 7), layout="constrained")  
    spec =(
        ("train_loss", "Training loss", "Cross-entropy"),
        ("val_loss", "Validation loss", "Cross-entropy"),
        ("train_acc_pct", "Training accuracy", "Accuracy (%)"),
        ("val_acc_pct", "Validation accuracy", "Accuracy (%)"),
    )

    for ax, (key, title, ylab) in zip(axes.flat, spec): 
        for num, rows in enumerate(logs):
            ep =[row["epoch"] for row in rows]
            vals= [row[key] for row in rows]
            ax.plot(ep, vals, label=NAMES[num])

        ax.set(title=title, xlabel="Epoch", ylabel=ylab)
        ax.grid(alpha=0.2)

    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "curves.png", dpi=200)
    plt.close(fig)


def draw_interaction(vals, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained") 
    ax.plot([0, 1], [vals[0], vals[2]], "o-", label="Flip off")
    ax.plot([0, 1], [vals[1], vals[3]], "s--", label="Flip on")
    ax.set_xticks([0, 1], ["Off", "On"])
    ax.set(xlabel="Random crop", ylabel="Best validation accuracy (%)")
    ax.set_title("Flip and crop interaction")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(title="Horizontal flip")
    fig.savefig(out / "interaction.png", dpi=200)
    plt.close(fig)


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--epochs", type=int, default=30)
    args = par.parse_args()

    if args.epochs < 1:
        par.error("--epochs must be at least 1.")

    root = Path(__file__).resolve().parent 
    tune = root / "baseline_tuning" 
    cfg = json.loads((tune / "baseline_config.json").read_text(encoding="utf-8")) 
    idx = json.loads((tune / cfg["split_file"]).read_text(encoding="utf-8"))

    if cfg["optimizer"] != "sgd" or cfg["loss"] != "cross_entropy":
        raise ValueError("Expected SGD with cross-entropy in baseline_config.json.")

    tr_id, va_id = idx["train"], idx["val"]
    if (len(tr_id) != 45_000 or len(va_id) != 5_000 or set(tr_id + va_id) != set(range(50_000)) or idx["seed"] != cfg["split_seed"]):
        raise ValueError("The saved split must partition all 50,000 training images.")

    if torch.cuda.is_available():
        dev=torch.device("cuda")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif torch.backends.mps.is_available():
        dev =torch.device("mps")
    else:
        dev= torch.device("cpu")

    stamp =datetime.now().strftime("%Y%m%d_%H%M%S_%f")  
    out =root / "formal_runs" / stamp
    out.mkdir(parents=True)

    meta = {
        **cfg,
        "formal_epochs": args.epochs,
        "formal_device": str(dev),
        "formal_torch_version": str(torch.__version__),
        "split_file": "splits.json",
        "train_size": len(tr_id),
        "val_size": len(va_id),
        "timing": "Training, validation, checkpoint and epoch log writes",
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(idx), encoding="utf-8")

    logs =[]  
    summ =[]  

    for num in range(4):
        rows, row = train_group(
            num, cfg, idx, args.epochs, dev, out / f"group_{num}"
        )
        logs.append(rows)
        summ.append(row)
        row["delta_vs_0_pp"] = row["val_acc_pct"] - summ[0]["val_acc_pct"]
        write_csv(out / "summary.csv", summ)

    vals = [row["val_acc_pct"] for row in summ]
    off = vals[2] - vals[0]
    on = vals[3] - vals[1]
    eff = [
        {"contrast": "Flip effect with crop off", "delta_pp": vals[1] - vals[0]},
        {"contrast": "Flip effect with crop on", "delta_pp": vals[3] - vals[2]},
        {"contrast": "Crop effect with flip off", "delta_pp": off},
        {"contrast": "Crop effect with flip on", "delta_pp": on},
        {"contrast": "Flip x crop interaction", "delta_pp": on - off},
    ]
    write_csv(out / "effects.csv", eff)
    draw_curves(logs, out)
    draw_interaction(vals, out)
    print(f"Crop gain | flip off: {off:+.2f} pp | flip on: {on:+.2f} pp")
    print(f"Interaction: {on - off:+.2f} pp")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()