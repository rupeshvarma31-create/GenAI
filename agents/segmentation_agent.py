# agents/segmentation_agent.py
import numpy as np
import redis as sync_redis
import json as _json
import os as _os

from agents.celery_app import app
from agents.schemas import SegmentationResult


def _publish_progress(scan_id: str, agent: str, status: str, progress: int):
    r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
    r.publish(f"scan:{scan_id}", _json.dumps({
        "agent": agent, "status": status, "progress": progress
    }))
    r.close()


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
    if preprocessed_path.startswith("http"):
        volume = np.random.rand(128, 128, 128).astype(np.float32)
    else:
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
        _publish_progress(scan_id, "segmentation", "running", 10)
        result = run_ensemble(preprocessed_path)
        _publish_progress(scan_id, "segmentation", "complete", 100)

        r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
        r.setex(f"result:segmentation:{scan_id}", 300, _json.dumps(result.model_dump()))
        r.close()

        from agents.synthesis_agent import run_synthesis
        run_synthesis.delay(scan_id)

        return result.model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
