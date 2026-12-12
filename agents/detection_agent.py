# agents/detection_agent.py
import numpy as np
import redis as sync_redis
import json as _json
import os as _os

from agents.celery_app import app
from agents.schemas import DetectionResult


def _publish_progress(scan_id: str, agent: str, status: str, progress: int):
    r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
    r.publish(f"scan:{scan_id}", _json.dumps({
        "agent": agent, "status": status, "progress": progress
    }))
    r.close()


def soft_vote_detection(probabilities: list[float]) -> float:
    return float(np.mean(probabilities))


def _load_volume(path: str) -> np.ndarray:
    # Return dummy volume when path is a URL (stub/scaffold mode — no real NIfTI on disk)
    if path.startswith("http"):
        return np.random.rand(128, 128, 128).astype(np.float32)
    import nibabel as nib
    return nib.load(path).get_fdata().astype(np.float32)


def _run_resnet3d(volume: np.ndarray) -> tuple[float, list[float]]:
    # Returns (tumor_probability, cnn_embedding)
    # In production: load model from MLflow registry and run inference
    # Stub returns random values for scaffolding tests
    import torch
    prob = float(np.random.rand())
    embedding = np.random.rand(512).tolist()
    return prob, embedding


def _run_vit25d(volume: np.ndarray) -> float:
    return float(np.random.rand())


def _run_radiomics_rf(volume: np.ndarray) -> float:
    return float(np.random.rand())


def run_ensemble(preprocessed_path: str) -> DetectionResult:
    volume = _load_volume(preprocessed_path)
    prob_resnet, embedding = _run_resnet3d(volume)
    prob_vit = _run_vit25d(volume)
    prob_rf = _run_radiomics_rf(volume)
    avg_prob = soft_vote_detection([prob_resnet, prob_vit, prob_rf])
    uncertainty = float(np.std([prob_resnet, prob_vit, prob_rf]))
    return DetectionResult(
        present=avg_prob >= 0.5,
        confidence=avg_prob,
        uncertainty=uncertainty,
        cnn_embedding=embedding,
    )


@app.task(name="agents.detection_agent.run_detection_agent", bind=True, max_retries=3)
def run_detection_agent(self, scan_id: str, preprocessed_path: str) -> dict:
    try:
        _publish_progress(scan_id, "detection", "running", 10)
        result = run_ensemble(preprocessed_path)
        _publish_progress(scan_id, "detection", "complete", 100)

        # Store embedding for risk agent
        r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
        r.setex(f"embedding:detection:{scan_id}", 300, _json.dumps(result.cnn_embedding))
        r.setex(f"result:detection:{scan_id}", 300, _json.dumps(result.model_dump()))
        r.close()

        from agents.synthesis_agent import run_synthesis
        run_synthesis.delay(scan_id)

        return result.model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
