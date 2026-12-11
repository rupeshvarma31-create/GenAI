from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd,
    RandFlipd, RandRotate90d, RandGaussianNoised, RandAdjustContrastd,
    EnsureTyped, ToTensord,
)


def get_train_transforms() -> Compose:
    return Compose([
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        ScaleIntensityd(keys=["image"]),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
        RandRotate90d(keys=["image"], prob=0.5, max_k=3),
        RandGaussianNoised(keys=["image"], prob=0.3, std=0.05),
        RandAdjustContrastd(keys=["image"], prob=0.3),
        EnsureTyped(keys=["image"], dtype="float32"),
    ])


def get_val_transforms() -> Compose:
    return Compose([
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        ScaleIntensityd(keys=["image"]),
        EnsureTyped(keys=["image"], dtype="float32"),
    ])
