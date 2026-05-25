from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum
class ConfidenceLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    VERY_LOW = "Very Low"
    NO_MATCH = "No Match"
class ExtractedMedicine:
    __slots__ = (
        "raw_input",
        "brand_name",
        "brand_variant",
        "form",
        "frequency",
        "frequency_per_day",
        "duration",
        "duration_days",
        "additional_instructions",
    )
    def __init__(
        self,
        raw_input: str,
        brand_name: Optional[str] = None,
        brand_variant: Optional[str] = None,
        form: Optional[str] = None,
        frequency: Optional[str] = None,
        frequency_per_day: Optional[int] = None,
        duration: Optional[str] = None,
        duration_days: Optional[int] = None,
        additional_instructions: Optional[list[str]] = None,
    ):
        self.raw_input = raw_input
        self.brand_name = brand_name
        self.brand_variant = brand_variant
        self.form = form
        self.frequency = frequency
        self.frequency_per_day = frequency_per_day
        self.duration = duration
        self.duration_days = duration_days
        self.additional_instructions = additional_instructions or []
    def __repr__(self) -> str:
        return (
            f"ExtractedMedicine("
            f"brand={self.brand_name!r}, "
            f"variant={self.brand_variant!r}, "
            f"form={self.form!r}, "
            f"freq_per_day={self.frequency_per_day}, "
            f"duration_days={self.duration_days})"
        )
class TextExtractionRequest(BaseModel):
    prescription_text: str = Field(
        ...,
        min_length=2,
        max_length=10_000,
        description="Raw prescription text",
    )
    model_config = {
        "json_schema_extra": {
            "example": {
                "prescription_text": (
                    "Amoxiclav 625 Tab BD x 5 days\n"
                    "Paracetamol 500 Tab TDS x 3 days"
                )
            }
        }
    }
class MedicineAddRequest(BaseModel):
    id: str
    brand_name: str
    brand_variant: Optional[str] = None
    generic_name: str
    strength: str
    form: str
    is_combination: bool = False
    components: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    category: Optional[str] = None
class StructuredData(BaseModel):
    brand_name: Optional[str] = None
    brand_variant: Optional[str] = None
    form: Optional[str] = None
    frequency: Optional[str] = None
    frequency_per_day: Optional[int] = None
    duration: Optional[str] = None
    duration_days: Optional[int] = None
class ScoreDetails(BaseModel):
    exact_score: float
    fuzzy_score: float
    vector_score: float
    composite_before_validation: float
    variant_adjustment: float
    form_adjustment: float
class MatchedMedicine(BaseModel):
    id: str
    brand_name: str
    generic_name: str
    strength: str
    form: str
    is_combination: bool
    similarity_percentage: float
    confidence: ConfidenceLevel
    match_type: str
    score_details: ScoreDetails
class AlternativeMatch(BaseModel):
    id: str
    brand_name: str
    generic_name: str
    strength: str
    form: str
    similarity_percentage: float
    confidence: ConfidenceLevel
class ValidationInfo(BaseModel):
    is_valid: bool
    warnings: list[str]
    errors: list[str]
class ExtractedMedicineResult(BaseModel):
    input_text: str
    ner_extracted: StructuredData
    matched_medicine: Optional[MatchedMedicine] = None
    alternative_matches: list[AlternativeMatch] = Field(
        default_factory=list
    )
    validation: ValidationInfo
class OCRInfo(BaseModel):
    extracted_text: str
    ocr_confidence: float
    engine_used: str
    preprocessing_applied: bool
class ExtractionResponse(BaseModel):
    status: str
    medicines_found: int
    extracted_medicines: list[ExtractedMedicineResult]
    ocr_info: Optional[OCRInfo] = None
