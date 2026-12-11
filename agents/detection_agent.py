# agents/detection_agent.py
import numpy as np
from agents.celery_app import app
from agents.schemas import DetectionResult


def soft_vote_detection(probabilities: list[float]) -> float:
    return float(np.mean(probabilities))


def _load_volume(path: str) -> np.ndarray:
    import nibabel as nib
    img = nib.load(path)
    return img.get_fdata().astype(np.float32)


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
        result = run_ensemble(preprocessed_path)
        return result.model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
