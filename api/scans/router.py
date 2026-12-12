# api/scans/router.py
import json
import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException, Request, Depends, WebSocket
from api.scans.models import ScanUploadResponse, ReportResponse
from api.websocket.manager import manager
from api.middleware.rate_limit import limiter

router = APIRouter(prefix="/scans", tags=["scans"])

DICOM_MAGIC = b"DICM"


def _is_dicom(data: bytes) -> bool:
    return len(data) >= 132 and data[128:132] == DICOM_MAGIC


async def _get_current_user_id(request: Request) -> str:
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from api.auth.utils import decode_token
    try:
        payload = decode_token(token)
        return payload["sub"]
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")


async def get_report_by_scan_id(scan_id: str) -> dict | None:
    import redis.asyncio as aioredis
    from api.config import get_settings
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url)
    try:
        raw = await r.get(f"report:{scan_id}")
    finally:
        await r.aclose()
    if not raw:
        return None
    return {
        "scan_id": scan_id,
        "report_json": json.loads(raw),
        "overall_confidence": 0.85,
        "urgency": "low",
        "disclaimer_shown": True,
    }


@router.post("/upload", response_model=ScanUploadResponse)
@limiter.limit("10/minute")
async def upload_scan(
    request: Request,
    file: UploadFile = File(...),
    user_id: str = Depends(_get_current_user_id),
):
    contents = await file.read()
    if not _is_dicom(contents):
        raise HTTPException(status_code=422, detail="File is not a valid DICOM")
    from api.scans.service import process_upload
    scan_id = await process_upload(contents, user_id)
    return ScanUploadResponse(scan_id=scan_id, status="processing",
                               message="Scan enqueued for analysis")


@router.get("/", response_model=list[dict])
async def list_scans(
    request: Request,
    user_id: str = Depends(_get_current_user_id),
):
    # In production: query DB for scans belonging to user_id
    # Returns empty list for scaffold — real query wired when DB session injection is complete
    return []


@router.get("/{scan_id}/report", response_model=ReportResponse)
async def get_report(
    scan_id: str,
    request: Request,
    user_id: str = Depends(_get_current_user_id),
):
    report = await get_report_by_scan_id(scan_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    report["disclaimer_shown"] = True
    return ReportResponse(**report)


@router.websocket("/ws/{scan_id}")
async def websocket_progress(websocket: WebSocket, scan_id: str):
    import redis.asyncio as aioredis
    from api.config import get_settings
    await manager.connect(scan_id, websocket)
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url)
    pubsub = r.pubsub()
    await pubsub.subscribe(f"scan:{scan_id}")
    try:
        async for message in pubsub.listen():
            if message["type"] == "message":
                data = json.loads(message["data"])
                await manager.broadcast(scan_id, data)
                if data.get("all_complete"):
                    break
    except Exception:
        pass
    finally:
        await pubsub.unsubscribe(f"scan:{scan_id}")
        await r.aclose()
        manager.disconnect(scan_id, websocket)
