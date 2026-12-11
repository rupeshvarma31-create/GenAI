import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import zoom


def normalize_intensity(volume: np.ndarray) -> np.ndarray:
    mean = volume.mean()
    std = volume.std()
    if std < 1e-8:
        return volume - mean
    return (volume - mean) / std


def resize_volume(volume: np.ndarray, target_shape: tuple = (128, 128, 128)) -> np.ndarray:
    factors = [t / s for t, s in zip(target_shape, volume.shape)]
    return zoom(volume, factors, order=1).astype(np.float32)


def n4_bias_correction(sitk_image: sitk.Image) -> sitk.Image:
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    return corrector.Execute(sitk.Cast(sitk_image, sitk.sitkFloat32))


def preprocess_volume(
    input_nifti: str,
    output_path: str,
    target_shape: tuple = (128, 128, 128),
    apply_n4: bool = True,
) -> str:
    sitk_img = sitk.ReadImage(input_nifti)
    if apply_n4:
        sitk_img = n4_bias_correction(sitk_img)
    volume = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    volume = resize_volume(volume, target_shape)
    volume = normalize_intensity(volume)
    nib.save(nib.Nifti1Image(volume, affine=np.eye(4)), output_path)
    return output_path
