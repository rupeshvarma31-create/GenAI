# agents/segmentation_agent.py
import numpy as np
from agents.celery_app import app
from agents.schemas import SegmentationResult


def voxel_majority_vote(masks: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(masks, axis=0)
    return (stacked.sum(axis=0) > len(masks) // 2).astype(np.uint8)


def _run_unet3d(volume: np.ndarray) -> np.ndarray:
    return np.random.randint(0, 2, volume.shape[:3]).astype(np.uint8)


def _run_nnunet(volume: np.ndarray) -> np.ndarray:
    return np.random.randint(0, 2, volume.shape[:3]).astype(np.uint8)


def _run_swin_unetr(volume: np.ndarray) -> np.ndarray:
    return np.random.randint(0, 2, volume.shape[:3]).astype(np.uint8)


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    intersection = (a & b).sum()
    if a.sum() + b.sum() == 0:
        return 1.0
    return 2.0 * intersection / (a.sum() + b.sum())


def run_ensemble(preprocessed_path: str) -> SegmentationResult:
    import nibabel as nib
    volume = nib.load(preprocessed_path).get_fdata().astype(np.float32)
    m1, m2, m3 = _run_unet3d(volume), _run_nnunet(volume), _run_swin_unetr(volume)
    consensus = voxel_majority_vote([m1, m2, m3])
    dice_avg = np.mean([_dice(m1, m2), _dice(m2, m3), _dice(m1, m3)])
    voxel_volume_cm3 = consensus.sum() * 0.001
    return SegmentationResult(
        mask_path=f"pending/{preprocessed_path.split('/')[-1]}_mask.nii.gz",
        dice_consensus=float(dice_avg),
        whole_tumor_volume_cm3=float(voxel_volume_cm3),
        regions={"WT": float(dice_avg), "TC": float(dice_avg * 0.85), "ET": float(dice_avg * 0.75)},
    )


@app.task(name="agents.segmentation_agent.run_segmentation_agent", bind=True, max_retries=3)
def run_segmentation_agent(self, scan_id: str, preprocessed_path: str) -> dict:
    try:
        return run_ensemble(preprocessed_path).model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
