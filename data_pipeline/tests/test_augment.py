import numpy as np
import torch
from data_pipeline.augment import get_train_transforms, get_val_transforms

def test_train_transforms_return_tensor():
    transforms = get_train_transforms()
    sample = {"image": np.random.rand(1, 128, 128, 128).astype(np.float32)}
    result = transforms(sample)
    assert isinstance(result["image"], torch.Tensor)
    assert result["image"].shape == (1, 128, 128, 128)

def test_val_transforms_are_deterministic():
    transforms = get_val_transforms()
    sample = {"image": np.random.rand(1, 128, 128, 128).astype(np.float32)}
    r1 = transforms(sample)["image"]
    r2 = transforms(sample)["image"]
    assert torch.allclose(r1, r2)
