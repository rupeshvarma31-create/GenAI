from pydantic import BaseModel


class RagQueryRequest(BaseModel):
    question: str
    scan_id: str | None = None


class RagCitationModel(BaseModel):
    doc_title: str
    source: str
    snippet: str


class RagQueryResponse(BaseModel):
    answer: str
    citations: list[RagCitationModel]
    sufficient: bool
