from torchvision import transforms


def build_transforms(run: str) -> tuple[transforms.Compose, transforms.Compose]:
    augmentation_by_run={
        "E0": (False, False),
        "E1": (False, True),
        "E2C": (True, False),
        "E2": (True, True),
    }

    if run not in augmentation_by_run:
        raise ValueError(f"未知实验组 {run!r}，请选择 E0、E1、E2C 或 E2。")

    use_crop, use_flip = augmentation_by_run[run]
    train_steps = []

    if use_crop:
        train_steps.append(transforms.RandomCrop(32, padding=4, padding_mode="reflect"))
    if use_flip:
        train_steps.append(transforms.RandomHorizontalFlip(p=0.5))

    base_steps=[
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5),std=(0.5, 0.5, 0.5),),
    ]

    train_transform = transforms.Compose(train_steps + base_steps)
    eval_transform = transforms.Compose(base_steps)
    return train_transform, eval_transform

train_transform, eval_transform = build_transforms("E2")
