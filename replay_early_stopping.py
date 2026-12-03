import argparse
import csv
from pathlib import Path

from train import rank


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Replay early stopping on E3 validation logs.")
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("formal_runs/cosine_lr_20261202_232511_384045/history.csv"),
    )
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    if args.patience < 1:
        parser.error("--patience must be at least 1.")

    with (root / args.history).open(encoding="utf-8", newline="") as file:
        rows = [
            {
                "epoch": int(row["epoch"]),
                "val_acc_pct": float(row["val_acc_pct"]),
                "val_loss": float(row["val_loss"]),
                "epoch_sec": float(row["epoch_sec"]),
            }
            for row in csv.DictReader(file)
        ]

    if not rows or [row["epoch"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("The history must contain consecutive epochs starting at 1.")

    peak_acc = float("-inf")
    stale_epochs = 0
    trigger_epoch = None

    for row in rows:
        if row["val_acc_pct"] > peak_acc:
            peak_acc = row["val_acc_pct"]
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= args.patience:
            trigger_epoch = row["epoch"]
            break

    completed_epochs = trigger_epoch if trigger_epoch is not None else len(rows)
    best_replay = min(rows[:completed_epochs], key=rank)
    best_full = min(rows, key=rank)
    saved_seconds = sum(row["epoch_sec"] for row in rows[completed_epochs:])
    delta_pp = best_replay["val_acc_pct"] - best_full["val_acc_pct"]

    columns = [
        "patience", "trigger_epoch", "completed_epochs", "best_epoch",
        "best_val_acc_pct", "full_best_epoch", "full_best_val_acc_pct",
        "delta_vs_full_pp", "saved_epochs", "estimated_saved_sec",
    ]
    values = [
        args.patience, trigger_epoch if trigger_epoch is not None else "not_triggered",
        completed_epochs, best_replay["epoch"], f"{best_replay['val_acc_pct']:.2f}",
        best_full["epoch"], f"{best_full['val_acc_pct']:.2f}", f"{delta_pp:.2f}",
        len(rows) - completed_epochs, f"{saved_seconds:.2f}",
    ]
    print(",".join(columns))
    print(",".join(map(str, values)))


if __name__ == "__main__":
    main()