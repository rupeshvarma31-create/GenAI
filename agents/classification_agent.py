# agents/classification_agent.py
import numpy as np
from agents.celery_app import app
from agents.schemas import ClassificationResult, TumorType, TumorGrade

CLASSES = [TumorType.GLIOMA, TumorType.MENINGIOMA, TumorType.PITUITARY, TumorType.NONE]
GRADES = [TumorGrade.I, TumorGrade.II, TumorGrade.III, TumorGrade.IV]


def _run_efficientnet(volume: np.ndarray) -> tuple[np.ndarray, list[float]]:
    probs = np.random.dirichlet(np.ones(4)).astype(np.float32)
    embedding = np.random.rand(256).tolist()
    return probs, embedding


def _run_vit_classifier(volume: np.ndarray) -> np.ndarray:
    return np.random.dirichlet(np.ones(4)).astype(np.float32)


def _run_resnet_cbam(volume: np.ndarray) -> np.ndarray:
    return np.random.dirichlet(np.ones(4)).astype(np.float32)


def run_ensemble(preprocessed_path: str) -> ClassificationResult:
    import nibabel as nib
    volume = nib.load(preprocessed_path).get_fdata().astype(np.float32)
    p1, embedding = _run_efficientnet(volume)
    p2 = _run_vit_classifier(volume)
    p3 = _run_resnet_cbam(volume)
    avg = (p1 + p2 + p3) / 3.0
    idx = int(np.argmax(avg))
    grade_idx = min(idx, len(GRADES) - 1)
    return ClassificationResult(
        tumor_type=CLASSES[idx],
        grade=GRADES[grade_idx] if CLASSES[idx] != TumorType.NONE else TumorGrade.UNKNOWN,
        confidence=float(avg[idx]),
        cnn_embedding=embedding,
    )


@app.task(name="agents.classification_agent.run_classification_agent", bind=True, max_retries=3)
def run_classification_agent(self, scan_id: str, preprocessed_path: str) -> dict:
    try:
        return run_ensemble(preprocessed_path).model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
