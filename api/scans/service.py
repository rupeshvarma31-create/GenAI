# api/scans/service.py
import uuid
import os
import tempfile

from api.db.session import get_session
from api.db.models import Patient, Scan, Job, ScanStatus, JobStatus
from data_pipeline.deidentify import deidentify_dicom
from data_pipeline.storage import StorageClient
from api.config import get_settings
from celery import Celery
import os as _os

# Send tasks by name — avoids importing ML-heavy agent modules into the API process
_celery = Celery(broker=_os.environ.get("REDIS_URL", "redis://redis:6379/0"))


async def process_upload(file_bytes: bytes, user_id: str) -> str:
    settings = get_settings()
    scan_id = str(uuid.uuid4())

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = os.path.join(tmpdir, f"{scan_id}_raw.dcm")
        clean_path = os.path.join(tmpdir, f"{scan_id}_clean.dcm")
        with open(raw_path, "wb") as f:
            f.write(file_bytes)
        deidentify_dicom(raw_path, clean_path)
        storage = StorageClient(
            settings.minio_endpoint,
            settings.minio_root_user,
            settings.minio_root_password,
            settings.minio_secure,
        )
        storage.ensure_bucket(settings.minio_bucket_raw)
        minio_path = storage.upload_file(
            settings.minio_bucket_raw, f"scans/{scan_id}.dcm", clean_path
        )

    async with get_session() as session:
        patient = Patient(pseudonym_id=scan_id[:8])
        session.add(patient)
        await session.flush()
        scan = Scan(
            id=uuid.UUID(scan_id),
            patient_id=patient.id,
            uploaded_by=uuid.UUID(user_id),
            status=ScanStatus.PROCESSING,
            minio_path=minio_path,
        )
        session.add(scan)
        for agent_name in ["detection", "segmentation", "classification", "risk"]:
            session.add(
                Job(
                    scan_id=uuid.UUID(scan_id),
                    agent=agent_name,
                    status=JobStatus.PENDING,
                )
            )

    _celery.send_task("agents.detection_agent.run_detection_agent", args=[scan_id, minio_path])
    _celery.send_task("agents.segmentation_agent.run_segmentation_agent", args=[scan_id, minio_path])
    _celery.send_task("agents.classification_agent.run_classification_agent", args=[scan_id, minio_path])
    _celery.send_task("agents.risk_agent.run_risk_agent", args=[scan_id, minio_path, [], []])
    return scan_id
