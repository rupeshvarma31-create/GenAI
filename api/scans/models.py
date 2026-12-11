# api/scans/models.py
from pydantic import BaseModel


class ScanUploadResponse(BaseModel):
    scan_id: str
    status: str
    message: str


class ReportResponse(BaseModel):
    scan_id: str
    report_json: dict
    overall_confidence: float
    urgency: str
    disclaimer_shown: bool = True
