import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from model import CNN
from splits import DATA_DIR
from train import build_transforms


DIRS = (
    ("Up", 0, -1),
    ("Down", 0, 1),
    ("Left", -1, 0),
    ("Right", 1, 0),
)
NAMES = ("Both wrong", "Wrong to right", "Right to wrong", "Both right")


def shift(img, d, dx, dy):
    if d == 0:
        return img

    pad = F.pad(img, (d, d, d, d), mode="reflect")
    x, y = d - dx, d - dy
    return pad[..., y:y + 32, x:x + 32]


def check_shift():
    dot = torch.zeros(1, 1, 32, 32)
    dot[0, 0, 16, 16] = 1

    for d in (2, 4):
        for _, dx, dy in DIRS:
            got = shift(dot, d, d * dx, d * dy)
            want = torch.zeros_like(dot)
            want[0, 0, 16 + d * dy, 16 + d * dx] = 1
            torch.testing.assert_close(got, want, rtol=0, atol=0)


@torch.inference_mode()
def score_shift(nets, load, dev):
    cases = [(0, 0, 0)] + [
        (d, d * dx, d * dy)
        for d in (2, 4)
        for _, dx, dy in DIRS
    ]
    hits = [[0] * len(cases) for _ in nets]
    cnt = [0] * 4
    picks = [None] * 4
    seen = 0

    for img, lab in load:
        lab = lab.to(dev)

        for pos, (d, dx, dy) in enumerate(cases):
            view = shift(img, d, dx, dy).to(dev)
            pred = [net(view).argmax(1) for net in nets]

            for num, cls in enumerate(pred):
                hits[num][pos] += int((cls == lab).sum().item())

            if pos == 0:
                code = 2 * (pred[0] == lab).long() + (pred[1] == lab).long()
                for off, grp in enumerate(code.cpu().tolist()):
                    cnt[grp] += 1
                    if picks[grp] is None:
                        picks[grp] = seen + off

        seen += img.size(0)

    if seen != 5_000 or sum(cnt) != seen:
        raise RuntimeError("Expected 5,000 paired validation samples.")

    acc = [[100 * hit / seen for hit in row] for row in hits]
    return acc, cnt, picks


def draw_shift(acc, path):
    fig, (ax, tab) = plt.subplots(
        1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.55]},
        layout="constrained",
    )
    rows = [["Clean", *(f"{row[0]:.2f}" for row in acc)]]
    avg = [[row[0]] for row in acc]

    for d, start in ((2, 1), (4, 5)):
        part = [row[start:start + 4] for row in acc]
        mean = [sum(row) / 4 for row in part]

        for pos, (name, _, _) in enumerate(DIRS):
            rows.append([f"{d} px {name}", *(f"{row[pos]:.2f}" for row in part)])

        rows.append([f"{d} px mean", *(f"{val:.2f}" for val in mean)])
        rows.append([f"{d} px worst", *(f"{min(row):.2f}" for row in part)])
        rows.append([
            f"{d} px drop (pp)",
            *(f"{row[0] - val:+.2f}" for row, val in zip(acc, mean)),
        ])

        for num, val in enumerate(mean):
            avg[num].append(val)

    for vals, name, mark in zip(avg, ("Group 1: Flip", "Group 3: Flip + crop"), ("o-", "s--")):
        ax.plot([0, 2, 4], vals, mark, label=name)

    ax.set_xticks([0, 2, 4])
    ax.set(
        xlabel="Shift magnitude (pixels)",
        ylabel="Validation accuracy (%)",
        title="Clean and four-direction mean",
    )
    ax.grid(alpha=0.2)
    ax.legend()

    tab.axis("off")
    tbl = tab.table(
        cellText=rows,
        colLabels=["Validation condition", "Group 1", "Group 3"],
        colWidths=[0.46, 0.24, 0.24],
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.28)
    fig.suptitle("CIFAR-10 validation: crop robustness under translation")
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.inference_mode()
def make_cam(net, img, lab):
    feat = net.feat(img)
    logit = net.head(feat)
    head = net.head[-1]
    raw = (feat[0] * head.weight[lab, :, None, None]).sum(dim=0)

    torch.testing.assert_close(
        (raw.mean() + head.bias[lab]).cpu(),
        logit[0, lab].cpu(),
        rtol=1e-4,
        atol=1e-4,
    )

    heat = F.interpolate(
        raw.clamp_min(0)[None, None].cpu(),
        size=(32, 32),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    pred = int(logit.argmax(1).item())
    return heat, pred


def draw_cam(nets, data, ids, cnt, picks, dev, path):
    shown = [(grp, pos) for grp, pos in enumerate(picks) if pos is not None]
    fig, axes = plt.subplots(
        len(shown), 3, figsize=(8, 2.35 * len(shown) + 0.8),
        squeeze=False, layout="constrained",
    )

    for col, name in enumerate(("Original", "Group 1: Flip", "Group 3: Flip + crop")):
        axes[0, col].set_title(name)

    for row, (grp, pos) in zip(axes, shown):
        sid = ids[pos]
        img, lab = data[sid]
        pix = img.mul(0.5).add(0.5).clamp(0, 1).permute(1, 2, 0).numpy()
        inp = img.unsqueeze(0).to(dev)
        cams = [make_cam(net, inp, lab) for net in nets]
        peak = max(float(heat.max()) for heat, _ in cams)

        row[0].imshow(pix)
        row[0].set_xlabel(f"{NAMES[grp]} (n={cnt[grp]})\nID {sid} | True: {data.classes[lab]}")

        for ax, (heat, pred) in zip(row[1:], cams):
            vals = (heat / peak if peak > 0 else heat).numpy()
            ax.imshow(pix)
            ax.imshow(vals, cmap="inferno", vmin=0, vmax=1, alpha=0.65 * vals)
            ax.set_xlabel(f"Pred: {data.classes[pred]}\nCAM target: {data.classes[lab]}")

        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Paired CAM on clean validation images\n"
                 + " | ".join(f"{name}: {n}" for name, n in zip(NAMES, cnt)))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    run = root / "formal_runs" / "20261202_214018_408630"
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((run / cfg["split_file"]).read_text(encoding="utf-8"))
    ids = sorted(idx["val"])

    if len(ids) != 5_000 or len(set(ids)) != 5_000 or ids[0] < 0 or ids[-1] >= 50_000:
        raise ValueError("Expected 5,000 unique official training-set indices.")

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    check_shift()
    _, tf = build_transforms(0)
    data = CIFAR10(DATA_DIR, train=True, transform=tf, download=False)
    load = DataLoader(Subset(data, ids), batch_size=cfg["batch_size"], shuffle=False)

    nets = []
    for num in (1, 3):
        net = CNN()
        state = torch.load(
            run / f"group_{num}" / "best.pt",
            map_location="cpu",
            weights_only=True,
        )
        net.load_state_dict(state)
        nets.append(net.to(dev).eval())

    acc, cnt, picks = score_shift(nets, load, dev)
    draw_shift(acc, run / "crop_shift.png")
    draw_cam(nets, data, ids, cnt, picks, dev, run / "crop_cam.png")


if __name__ == "__main__":
    main()