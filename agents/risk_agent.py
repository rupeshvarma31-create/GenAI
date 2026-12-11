# agents/risk_agent.py
import numpy as np
from agents.celery_app import app
from agents.schemas import RiskResult, UrgencyLevel


def score_to_urgency(score: float) -> UrgencyLevel:
    if score < 30:
        return UrgencyLevel.LOW
    if score < 55:
        return UrgencyLevel.MODERATE
    if score < 80:
        return UrgencyLevel.HIGH
    return UrgencyLevel.CRITICAL


def _run_xgboost(features: np.ndarray) -> float:
    return float(np.clip(np.random.rand() * 100, 0, 100))


def _run_gbm(features: np.ndarray) -> float:
    return float(np.clip(np.random.rand() * 100, 0, 100))


def _run_mlp(detection_emb: list[float], classification_emb: list[float]) -> float:
    combined = np.array(detection_emb + classification_emb, dtype=np.float32)
    return float(np.clip(combined.mean() * 100, 0, 100))


def run_ensemble(
    preprocessed_path: str,
    detection_embedding: list[float],
    classification_embedding: list[float],
) -> RiskResult:
    features = np.random.rand(20).astype(np.float32)
    s1 = _run_xgboost(features)
    s2 = _run_gbm(features)
    s3 = _run_mlp(detection_embedding, classification_embedding)
    avg_score = (s1 + s2 + s3) / 3.0
    factors = ["tumor detected", "classification confidence"]
    if avg_score > 70:
        factors.append("high volume estimated")
    return RiskResult(
        risk_score=round(avg_score, 2),
        urgency=score_to_urgency(avg_score),
        contributing_factors=factors,
    )


@app.task(name="agents.risk_agent.run_risk_agent", bind=True, max_retries=3)
def run_risk_agent(
    self,
    scan_id: str,
    preprocessed_path: str,
    detection_embedding: list[float],
    classification_embedding: list[float],
) -> dict:
    try:
        return run_ensemble(preprocessed_path, detection_embedding, classification_embedding).model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
