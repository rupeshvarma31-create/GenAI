import pytest
import numpy as np
import tempfile
import os
import nibabel as nib
from data_pipeline.preprocess import preprocess_volume, normalize_intensity, resize_volume

def make_test_nifti(path: str, shape=(64, 64, 64)) -> str:
    data = np.random.rand(*shape).astype(np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    nib.save(img, path)
    return path

def test_resize_volume_outputs_target_shape():
    vol = np.random.rand(64, 64, 40).astype(np.float32)
    resized = resize_volume(vol, target_shape=(128, 128, 128))
    assert resized.shape == (128, 128, 128)

def test_normalize_intensity_zero_mean_unit_std():
    vol = np.random.rand(32, 32, 32).astype(np.float32) * 100 + 50
    normed = normalize_intensity(vol)
    assert abs(normed.mean()) < 0.1
    assert abs(normed.std() - 1.0) < 0.1

def test_preprocess_volume_saves_nifti():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "input.nii.gz")
        dst = os.path.join(tmpdir, "output.nii.gz")
        make_test_nifti(src, shape=(64, 64, 64))
        result = preprocess_volume(src, dst, target_shape=(128, 128, 128))
        assert result == dst
        img = nib.load(dst)
        assert img.shape == (128, 128, 128)

def test_preprocess_volume_output_is_normalized():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "input.nii.gz")
        dst = os.path.join(tmpdir, "output.nii.gz")
        make_test_nifti(src)
        preprocess_volume(src, dst)
        img = nib.load(dst)
        data = img.get_fdata()
        assert abs(data.mean()) < 0.5
