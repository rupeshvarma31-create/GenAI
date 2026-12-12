# agents/celery_app.py
import os
from celery import Celery

app = Celery(
    "cancer_agents",
    broker=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    backend=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
    include=[
        "agents.detection_agent",
        "agents.segmentation_agent",
        "agents.classification_agent",
        "agents.risk_agent",
        "agents.synthesis_agent",
    ],
)
app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_concurrency=4,
)
