from __future__ import annotations
import os
from typing import Union
from loguru import logger
from PIL import Image
from config import settings
from core.models import (
    AlternativeMatch,
    ConfidenceLevel,
    ExtractionResponse,
    ExtractedMedicineResult,
    MatchedMedicine,
    OCRInfo,
    ScoreDetails,
    StructuredData,
    ValidationInfo,
)
from modules.database.embedding_manager import EmbeddingManager
from modules.database.medicine_db import MedicineDatabase
from modules.matching.exact_matcher import ExactMatcher
from modules.matching.fuzzy_matcher import FuzzyMatcher
from modules.matching.hybrid_matcher import HybridMatcher
from modules.matching.vector_search import VectorSearchEngine
from modules.ner.medicine_ner import MedicineNER
from modules.ocr.ocr_engine import OCREngine
from modules.validation.medicine_validator import MedicineValidator
class MedicineExtractionPipeline:
    def __init__(self) -> None:
        logger.info("=" * 60)
        logger.info(
            f"Initialising {settings.APP_NAME} "
            f"v{settings.APP_VERSION}"
        )
        logger.info("=" * 60)
        self.db = MedicineDatabase(settings.MEDICINE_DB_PATH)
        self.ocr = OCREngine(engine=settings.OCR_ENGINE)
        self.ner = MedicineNER()
        _exact = ExactMatcher()
        _fuzzy = FuzzyMatcher()
        _vector = VectorSearchEngine(
            model_name=settings.EMBEDDING_MODEL,
            milvus_host=settings.MILVUS_HOST,
            milvus_port=settings.MILVUS_PORT,
            dim=settings.EMBEDDING_DIM,
        )
        self.matcher = HybridMatcher(_exact, _fuzzy, _vector)
        self.validator = MedicineValidator()
        self.em = EmbeddingManager(
            db_path=settings.MEDICINE_DB_PATH,
            refresh_callback=self._refresh,
            poll_interval=5.0,
        )
        self._refresh()
        self.em.start_watching()
        logger.info("Pipeline ready ✓")
    def _refresh(self) -> None:
        self.db.reload()
        medicines = self.db.get_all()
        self.matcher.load(medicines)
        logger.info(
            f"Pipeline refreshed: "
            f"{len(medicines)} medicines indexed"
        )
    def force_refresh(self) -> None:
        self._refresh()
    def shutdown(self) -> None:
        self.em.stop_watching()
    def process_text(self, text: str) -> ExtractionResponse:
        logger.info(
            f"process_text: {text[:80]!r}"
            f"{'...' if len(text) > 80 else ''}"
        )
        medicines = self.ner.extract(text)
        if not medicines:
            return ExtractionResponse(
                status="no_medicines_found",
                medicines_found=0,
                extracted_medicines=[],
            )
        results = [self._process_one(m) for m in medicines]
        return ExtractionResponse(
            status="success",
            medicines_found=len(results),
            extracted_medicines=results,
        )
    def process_image(
        self,
        source: Union[str, bytes, Image.Image],
    ) -> ExtractionResponse:
        logger.info("process_image: running OCR...")
        ocr_result = self.ocr.extract(source)
        text = ocr_result["text"]
        response = self.process_text(text)
        response.ocr_info = OCRInfo(
            extracted_text=text,
            ocr_confidence=ocr_result["confidence"],
            engine_used=ocr_result["engine"],
            preprocessing_applied=ocr_result.get(
                "preprocessing_applied", True
            ),
        )
        return response
    def process_pdf(self, pdf_path: str) -> ExtractionResponse:
        logger.info(f"process_pdf: {pdf_path}")
        ocr_result = self.ocr.extract_from_pdf(pdf_path)
        text = ocr_result["text"]
        response = self.process_text(text)
        response.ocr_info = OCRInfo(
            extracted_text=text,
            ocr_confidence=ocr_result["confidence"],
            engine_used=ocr_result["engine"],
            preprocessing_applied=True,
        )
        return response
    def _process_one(
        self, extracted
    ) -> ExtractedMedicineResult:
        candidates = self.matcher.match(
            brand_name=extracted.brand_name or "",
            brand_variant=extracted.brand_variant,
            form=extracted.form,
            top_k=5,
        )
        best, validation_info = self.validator.validate(
            extracted, candidates
        )
        structured = StructuredData(
            brand_name=extracted.brand_name,
            brand_variant=extracted.brand_variant,
            form=extracted.form,
            frequency=extracted.frequency,
            frequency_per_day=extracted.frequency_per_day,
            duration=extracted.duration,
            duration_days=extracted.duration_days,
        )
        matched: MatchedMedicine | None = None
        if best:
            med = best["medicine"]
            sd = best["score_details"]
            matched = MatchedMedicine(
                id=med["id"],
                brand_name=med["brand_name"],
                generic_name=med["generic_name"],
                strength=med["strength"],
                form=med["form"],
                is_combination=med.get(
                    "is_combination", False
                ),
                similarity_percentage=best[
                    "similarity_percentage"
                ],
                confidence=ConfidenceLevel(
                    best["confidence"]
                ),
                match_type="EXACT" if sd["exact_score"] >= 90 else ("FUZZY" if sd["fuzzy_score"] >= 60 else "VECTOR"),
                score_details=ScoreDetails(
                    exact_score=sd["exact_score"],
                    fuzzy_score=sd["fuzzy_score"],
                    vector_score=sd["vector_score"],
                    composite_before_validation=sd[
                        "composite_before_validation"
                    ],
                    variant_adjustment=sd["variant_adjustment"],
                    form_adjustment=sd["form_adjustment"],
                ),
            )
        start = 1 if best else 0
        alternatives = [
            AlternativeMatch(
                id=alt["medicine"]["id"],
                brand_name=alt["medicine"]["brand_name"],
                generic_name=alt["medicine"]["generic_name"],
                strength=alt["medicine"]["strength"],
                form=alt["medicine"]["form"],
                similarity_percentage=alt[
                    "similarity_percentage"
                ],
                confidence=ConfidenceLevel(alt["confidence"]),
            )
            for alt in candidates[start:4]
        ]
        return ExtractedMedicineResult(
            input_text=extracted.raw_input,
            ner_extracted=structured,
            matched_medicine=matched,
            alternative_matches=alternatives,
            validation=validation_info,
        )
