# agents/risk_agent.py
import numpy as np
import redis as sync_redis
import json as _json
import os as _os

from agents.celery_app import app
from agents.schemas import RiskResult, UrgencyLevel


def _publish_progress(scan_id: str, agent: str, status: str, progress: int):
    r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
    r.publish(f"scan:{scan_id}", _json.dumps({
        "agent": agent, "status": status, "progress": progress
    }))
    r.close()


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
    if not detection_emb and not classification_emb:
        return float(np.random.rand() * 100)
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
        _publish_progress(scan_id, "risk", "running", 10)

        # Try to get embeddings from Redis if not passed
        if not detection_embedding:
            r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
            det_raw = r.get(f"embedding:detection:{scan_id}")
            cls_raw = r.get(f"embedding:classification:{scan_id}")
            detection_embedding = _json.loads(det_raw) if det_raw else []
            classification_embedding = _json.loads(cls_raw) if cls_raw else []
            r.close()

        result = run_ensemble(preprocessed_path, detection_embedding, classification_embedding)
        _publish_progress(scan_id, "risk", "complete", 100)

        r = sync_redis.from_url(_os.environ.get("REDIS_URL", "redis://redis:6379/0"))
        r.setex(f"result:risk:{scan_id}", 300, _json.dumps(result.model_dump()))
        r.close()

        from agents.synthesis_agent import run_synthesis
        run_synthesis.delay(scan_id)

        return result.model_dump()
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)
