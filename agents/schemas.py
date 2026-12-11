# agents/schemas.py
from enum import Enum
from pydantic import BaseModel, Field


class TumorType(str, Enum):
    GLIOMA = "glioma"
    MENINGIOMA = "meningioma"
    PITUITARY = "pituitary"
    NONE = "none"


class TumorGrade(str, Enum):
    I = "I"
    II = "II"
    III = "III"
    IV = "IV"
    UNKNOWN = "unknown"


class UrgencyLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class DetectionResult(BaseModel):
    present: bool
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    cnn_embedding: list[float]


class SegmentationResult(BaseModel):
    mask_path: str
    dice_consensus: float = Field(ge=0.0, le=1.0)
    whole_tumor_volume_cm3: float = Field(ge=0.0)
    regions: dict[str, float]


class ClassificationResult(BaseModel):
    tumor_type: TumorType
    grade: TumorGrade
    confidence: float = Field(ge=0.0, le=1.0)
    cnn_embedding: list[float]


class RiskResult(BaseModel):
    risk_score: float = Field(ge=0.0, le=100.0)
    urgency: UrgencyLevel
    contributing_factors: list[str]
