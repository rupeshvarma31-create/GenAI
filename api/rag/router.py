# api/rag/router.py
from fastapi import APIRouter, Request, Depends, HTTPException
from api.rag.models import RagQueryRequest, RagQueryResponse
from api.middleware.rate_limit import limiter

try:
    from rag.rag_graph import answer_question
except ImportError:  # noqa: E722 — anthropic or other heavy deps absent in test env
    answer_question = None  # type: ignore[assignment]

router = APIRouter(prefix="/rag", tags=["rag"])


async def _get_current_user_id(request: Request) -> str:
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from api.auth.utils import decode_token
    try:
        return decode_token(token)["sub"]
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")


async def _scan_context(scan_id: str | None) -> dict | None:
    # Optional: look up the scan's classification to pass as context.
    # Kept minimal for v1 — returns None (question answered without scan binding
    # unless a report already exists). Full lookup is a later enhancement.
    return None


@router.post("/query", response_model=RagQueryResponse)
@limiter.limit("20/minute")
async def rag_query(
    request: Request,
    payload: RagQueryRequest,
    user_id: str = Depends(_get_current_user_id),
):
    if answer_question is None:
        raise HTTPException(status_code=503, detail="RAG service unavailable")
    scan_context = await _scan_context(payload.scan_id)
    task_type = "classification" if payload.scan_id else None
    answer = answer_question(payload.question, task_type=task_type, scan_context=scan_context)
    return RagQueryResponse(
        answer=answer.answer,
        citations=[c.model_dump() for c in answer.citations],
        sufficient=answer.sufficient,
    )
