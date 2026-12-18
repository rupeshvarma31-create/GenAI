from pydantic import BaseModel, Field


class RagQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    scan_id: str | None = None


class RagCitationModel(BaseModel):
    doc_title: str
    source: str
    snippet: str


class RagQueryResponse(BaseModel):
    answer: str
    citations: list[RagCitationModel]
    sufficient: bool
