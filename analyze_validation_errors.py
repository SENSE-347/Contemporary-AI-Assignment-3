import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10

from final_test import RUNS, check_split, load_model, predict, read_json, write_csv

PREDICTION_COLUMNS = (
    "sample_id", "true_label", "cnn_prediction", "cnn_confidence",
    "resnet18_prediction", "resnet18_confidence",
)


def analyze_validation_errors(project, output, device, batch_size):
    project = project.resolve()
    sys.path.insert(0, str(project))
    reference_split = None
    runs = {}

    for name, run_id in RUNS.items():
        folder = project / "formal_runs" / run_id
        config = read_json(folder / "config.json")
        split = check_split(folder, config)
        if reference_split is not None and split != reference_split:
            raise ValueError("两份权重的训练／验证划分不同")
        reference_split = split
        runs[name] = (config, folder / "best.pt")

    val_ids = sorted(reference_split[1])
    labels, classes = None, None
    results = {}

    for name, (config, checkpoint) in runs.items():
        model, transform = load_model(name, config, checkpoint)
        dataset = CIFAR10(
            root=project / "data", train=True, transform=transform, download=False
        )
        actual, predictions, confidences = predict(
            model, Subset(dataset, val_ids), device, batch_size
        )
        if labels is None:
            labels, classes = actual, dataset.classes
        elif classes != dataset.classes or not torch.equal(actual, labels):
            raise ValueError("两组验证样本的标签或类别顺序不一致")
        results[name] = (predictions.tolist(), confidences.tolist())

    actual = [classes[i] for i in labels.tolist()]
    cnn, cnn_conf = results["cnn"]
    resnet, resnet_conf = results["resnet18"]
    rows = [
        (sample_id, label, classes[a], ac, classes[b], bc)
        for sample_id, label, a, ac, b, bc in zip(
            val_ids, actual, cnn, cnn_conf, resnet, resnet_conf
        )
    ]
    new_errors = select_new_dog_to_cat(rows)
    support = Counter(actual)
    summary = []

    for model, column in (("cnn", 2), ("resnet18", 4)):
        counts = Counter((row[1], row[column]) for row in rows)
        for true, predicted_label in (("dog", "cat"), ("cat", "dog")):
            count = counts[true, predicted_label]
            summary.append((
                model, true, predicted_label, count, support[true],
                100 * count / support[true],
            ))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "val_predictions.csv", PREDICTION_COLUMNS, rows)
    write_csv(
        output / "val_cat_dog_summary.csv",
        ("model", "true_label", "predicted_label", "count", "true_class_total", "error_pct"),
        summary,
    )
    write_csv(output / "val_new_dog_to_cat.csv", PREDICTION_COLUMNS, new_errors)
    print(f"验证样本 {len(rows)} 张。新增 dog→cat 错例 {len(new_errors)} 张。")
    print(f"输出目录：{output.resolve()}")


def select_new_dog_to_cat(rows):
    return [
        row for row in rows
        if row[1] == "dog" and row[2] == "dog" and row[4] == "cat"
    ]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def prepare_diagnosis(project, output, predictions):
    sys.path.insert(0, str(project))
    splits = []

    for run in RUNS.values():
        folder = project / "formal_runs" / run
        splits.append(check_split(folder, read_json(folder / "config.json")))

    if splits[0] != splits[1]:
        raise ValueError("两份权重的训练／验证划分不同")

    dataset = CIFAR10(project / "data", train=True, download=False)
    rows = read_rows(predictions)
    ids = [int(row["sample_id"]) for row in rows]

    if len(ids) != len(set(ids)) or set(ids) != splits[0][1]:
        raise ValueError("预测 CSV 必须完整覆盖这两份权重的验证索引")
    if any(
        dataset.classes[dataset.targets[i]] != row["true_label"]
        for i, row in zip(ids, rows)
    ):
        raise ValueError("预测标签与原始验证图不一致")

    failures, controls = [], []
    for row in rows:
        if row["true_label"] == row["cnn_prediction"] == "dog":
            if row["resnet18_prediction"] == "cat":
                failures.append(int(row["sample_id"]))
            elif row["resnet18_prediction"] == "dog":
                controls.append(int(row["sample_id"]))

    if not failures or len(controls) < len(failures):
        raise ValueError("没有足够的新增错例或正确参照")

    controls = random.Random(34).sample(sorted(controls), len(failures))
    groups = dict.fromkeys(sorted(failures), "new_dog_to_cat")
    groups.update(dict.fromkeys(sorted(controls), "both_correct"))
    output.mkdir(parents=True, exist_ok=True)
    return dataset, groups, dict(zip(ids, rows))


def candidate_patches(box, size=6, stride=4):
    left, top, right, bottom = box
    inside, outside = [], []

    for y in range(0, 33 - size, stride):
        for x in range(0, 33 - size, stride):
            end_x, end_y = x + size, y + size
            patch = (x, y, end_x, end_y)
            if left <= x and top <= y and end_x <= right and end_y <= bottom:
                inside.append(patch)
            elif end_x <= left or x >= right or end_y <= top or y >= bottom:
                outside.append(patch)

    return inside, outside


@torch.inference_mode()
def score_images(model, transform, images, dog, cat, device, batch_size):
    margins, winners = [], []

    for start in range(0, len(images), batch_size):
        batch = torch.stack([
            transform(img) for img in images[start:start + batch_size]
        ])
        logits = model(batch.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("模型输出包含 NaN 或 Inf")
        margins.extend((logits[:, dog] - logits[:, cat]).cpu().tolist())
        winners.extend(logits.argmax(dim=1).cpu().tolist())

    return margins, winners


def occlude(image, patch):
    x, y, right, bottom = patch
    variant = image.copy()
    ImageDraw.Draw(variant).rectangle(
        (x, y, right - 1, bottom - 1), fill=(128, 128, 128)
    )
    return variant


def load_boxes(boxes_path):
    if boxes_path is None:
        return {}

    boxes = {}
    seen = set()

    for row in read_rows(boxes_path):
        sample_id = int(row["sample_id"])
        if sample_id in seen:
            raise ValueError(f"标注 CSV 存在重复样本 ID：{sample_id}")
        seen.add(sample_id)

        values = [row[k].strip() for k in ("left", "top", "right", "bottom")]
        if not any(values):
            continue
        if not all(values):
            raise ValueError(f"主体框坐标未填完整：{sample_id}")

        box = tuple(map(int, values))
        x, y, right, bottom = box
        if not (0 <= x < right <= 32 and 0 <= y < bottom <= 32):
            raise ValueError(f"主体框无效：{sample_id}")
        boxes[sample_id] = box

    return boxes


def estimate_box(image):
    pixels = np.asarray(
        image.filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32
    )
    if pixels.shape != (32, 32, 3):
        raise ValueError("自动候选框需要 32×32 RGB 原图")

    border = np.concatenate((
        pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]
    ))
    differences = pixels[:, :, None, :] - border[None, None, :, :]
    squared = (differences ** 2).sum(axis=3)
    contrast = np.partition(squared, 7, axis=2)[:, :, :8].mean(axis=2) ** 0.5

    if float(np.percentile(contrast, 90)) < 8:
        return None

    y, x = np.ogrid[:32, :32]
    center_weight = 0.4 + np.exp(
        -((x - 15.5) ** 2 + (y - 15.5) ** 2) / (2 * 10 ** 2)
    )
    weights = np.maximum(contrast - np.percentile(contrast, 55), 0) * center_weight
    if weights.sum() <= 0:
        return None

    def bounds(mass):
        cumulative = mass.cumsum() / mass.sum()
        low, high = np.searchsorted(cumulative, (0.12, 0.88))
        return max(0, int(low) - 1), min(32, int(high) + 2)

    left, right = bounds(weights.sum(axis=0))
    top, bottom = bounds(weights.sum(axis=1))
    return left, top, right, bottom


def resolve_boxes(dataset, groups, manual_boxes, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, boxes = [], {}
    columns = 8
    rows_per_sheet = (len(groups) + columns - 1) // columns
    preview = Image.new("RGB", (columns * 112, rows_per_sheet * 124), "white")
    draw = ImageDraw.Draw(preview)

    for index, (sample_id, group) in enumerate(groups.items()):
        image, _ = dataset[sample_id]

        if sample_id in manual_boxes:
            box, source = manual_boxes[sample_id], "manual"
        else:
            box, source = estimate_box(image), "auto_border_contrast"

        if box is None:
            rows.append((sample_id, group, "unavailable", "", "", "", ""))
        else:
            boxes[sample_id] = box
            rows.append((sample_id, group, source, *box))

        x = index % columns * 112 + 8
        y = index // columns * 124 + 4
        preview.paste(image.resize((96, 96), Image.Resampling.NEAREST), (x, y))

        if box is not None:
            left, top, right, bottom = box
            draw.rectangle(
                (
                    x + 3 * left, y + 3 * top,
                    x + 3 * right - 1, y + 3 * bottom - 1,
                ),
                outline="#ff4027" if source == "auto_border_contrast" else "#19b184",
                width=2,
            )

        role = "error" if group == "new_dog_to_cat" else "correct"
        draw.text((x, y + 99), f"{sample_id} {role}", fill="black")

    write_csv(
        output / "dog_boxes_used.csv",
        ("sample_id", "group", "source", "left", "top", "right", "bottom"),
        rows,
    )
    preview.save(output / "dog_boxes_preview.png")
    return boxes


def run_diagnosis(project, output, dataset, groups, prediction_rows, boxes, device,
                  batch_size):
    dog, cat = map(dataset.classes.index, ("dog", "cat"))
    evidence, skipped, cohort = [], [], []
    dog_ids = sorted(i for i, row in prediction_rows.items() if row["true_label"] == "dog")
    dog_images = [dataset[i][0] for i in dog_ids]

    for name, run in RUNS.items():
        folder = project / "formal_runs" / run
        config = read_json(folder / "config.json")
        model, transform = load_model(name, config, folder / "best.pt")
        model.to(device).eval()

        for sample_id, group in groups.items():
            image, _ = dataset[sample_id]
            variants = {
                "original": [image],
                "grayscale": [ImageOps.grayscale(image).convert("RGB")],
                "blur_1px": [image.filter(ImageFilter.GaussianBlur(radius=1))],
                "horizontal_flip": [ImageOps.mirror(image)],
            }

            inside, outside = (
                candidate_patches(boxes[sample_id]) if sample_id in boxes else ([], [])
            )
            if inside and outside:
                variants["subject_box_mask"] = [
                    occlude(image, patch) for patch in inside
                ]
                variants["background_mask"] = [
                    occlude(image, patch) for patch in outside
                ]
            elif name == "cnn":
                reason = (
                    "missing_box" if sample_id not in boxes
                    else "no_equal_area_patch_in_both_regions"
                )
                skipped.append((sample_id, group, reason))

            images = [img for items in variants.values() for img in items]
            margins, winners = score_images(
                model, transform, images, dog, cat, device, batch_size
            )
            saved_label = prediction_rows[sample_id][f"{name}_prediction"]
            if dataset.classes[winners[0]] != saved_label:
                raise ValueError(f"原图重跑与验证 CSV 的预测不同：{name} / {sample_id}")

            start = 0
            for condition, items in variants.items():
                stop = start + len(items)
                average = mean(margins[start:stop])
                dog_fraction = winners[start:stop].count(dog) / len(items)
                evidence.append((
                    name, group, sample_id, condition, len(items), margins[0],
                    average, average - margins[0], dog_fraction,
                ))
                start = stop

        original = [prediction_rows[i][f"{name}_prediction"] for i in dog_ids]
        for condition, images in (
            ("original", dog_images),
            ("grayscale", [ImageOps.grayscale(img).convert("RGB") for img in dog_images]),
            ("horizontal_flip", [ImageOps.mirror(img) for img in dog_images]),
        ):
            _, winners = score_images(
                model, transform, images, dog, cat, device, batch_size
            )
            predicted = [dataset.classes[i] for i in winners]
            if condition == "original" and predicted != original:
                raise ValueError(f"全体狗图重跑结果与验证 CSV 不一致：{name}")

            rescued = sum(a != "dog" and b == "dog" for a, b in zip(original, predicted))
            lost = sum(a == "dog" and b != "dog" for a, b in zip(original, predicted))
            cohort.append((
                name, condition, len(predicted), predicted.count("dog"),
                predicted.count("cat"), rescued, lost,
            ))

    buckets = {}
    for row in evidence:
        buckets.setdefault((row[0], row[1], row[3]), []).append(row)

    summary = [
        (
            *key, len(rows), mean(row[7] for row in rows),
            mean(row[8] for row in rows), sum(row[8] > 0 for row in rows),
        )
        for key, rows in buckets.items()
    ]

    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / "diagnosis_per_image.csv",
        (
            "model", "group", "sample_id", "condition", "variants", "original_margin",
            "mean_margin", "margin_change", "dog_top1_fraction",
        ),
        evidence,
    )
    write_csv(
        output / "diagnosis_summary.csv",
        (
            "model", "group", "condition", "images", "mean_margin_change",
            "mean_dog_top1_fraction", "images_with_any_dog_prediction",
        ),
        summary,
    )
    write_csv(
        output / "all_validation_dogs.csv",
        (
            "model", "condition", "images", "predicted_dog", "predicted_cat",
            "wrong_to_dog", "dog_to_wrong",
        ),
        cohort,
    )
    write_csv(
        output / "occlusion_skipped.csv", ("sample_id", "group", "reason"), skipped
    )
    print(f"诊断完成，共 {len(groups)} 张验证图，{len(groups) - len(skipped)} 张完成配对遮挡。")


def main():
    parser = argparse.ArgumentParser(
        description="分析冻结模型在 CIFAR-10 留出验证集上的猫狗误分"
    )
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--predictions", type=Path, help="本次验证诊断的 val_predictions.csv")
    parser.add_argument("--annotations", type=Path, help="可选，使用自定义主体框 CSV")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size 必须大于 0")

    project = args.project_dir.resolve()
    out = args.out if args.out is not None else project / "validation_diagnostics"

    if args.annotations is not None and not args.annotations.is_file():
        parser.error(f"找不到指定的标注 CSV：{args.annotations}")

    default_boxes = project / "validation_diagnostics" / "dog_boxes.csv"
    boxes_path = args.annotations
    if boxes_path is None and default_boxes.is_file():
        boxes_path = default_boxes

    manual_boxes = load_boxes(boxes_path)
    predictions = args.predictions
    device = torch.device(args.device)

    if predictions is None:
        predictions = out / "val_predictions.csv"
        if predictions.is_file():
            print(f"复用已保存的验证预测：{predictions}", flush=True)
        else:
            analyze_validation_errors(project, out, device, args.batch_size)

    dataset, groups, rows = prepare_diagnosis(project, out, predictions)
    boxes = resolve_boxes(dataset, groups, manual_boxes, out)
    run_diagnosis(project, out, dataset, groups, rows, boxes, device, args.batch_size)


if __name__ == "__main__":
    main()