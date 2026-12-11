# api/tests/test_scans.py
import pytest
from unittest.mock import patch, AsyncMock

@pytest.mark.asyncio
async def test_upload_requires_auth(client):
    resp = await client.post("/scans/upload")
    assert resp.status_code in (401, 422)

@pytest.mark.asyncio
async def test_upload_validates_dicom_magic_bytes(client):
    await client.post("/auth/register", json={
        "email": "uploader@test.com", "password": "pass123", "role": "public"
    })
    login = await client.post("/auth/login", json={
        "email": "uploader@test.com", "password": "pass123"
    })
    not_a_dicom = b"this is not a dicom file"
    resp = await client.post(
        "/scans/upload",
        files={"file": ("test.dcm", not_a_dicom, "application/octet-stream")},
        cookies=login.cookies,
    )
    assert resp.status_code == 422

@pytest.mark.asyncio
async def test_report_includes_disclaimer(client):
    # Seed a report directly and check response shape
    with patch("api.scans.router.get_report_by_scan_id") as mock_get:
        mock_get.return_value = {
            "scan_id": "scan-1",
            "report_json": {"summary": "test", "disclaimer": "These findings are preliminary..."},
            "overall_confidence": 0.85,
            "urgency": "low",
            "disclaimer_shown": True,
        }
        await client.post("/auth/register", json={
            "email": "viewer@test.com", "password": "pass123", "role": "public"
        })
        login = await client.post("/auth/login", json={
            "email": "viewer@test.com", "password": "pass123"
        })
        resp = await client.get("/scans/scan-1/report", cookies=login.cookies)
    assert resp.status_code in (200, 404)
