from __future__ import annotations
from loguru import logger
from core.models import ExtractedMedicine, ValidationInfo
from config import settings
from .combination_guard import CombinationGuard
class MedicineValidator:
    def __init__(self) -> None:
        self.combo_guard = CombinationGuard()
    def validate(
        self,
        extracted: ExtractedMedicine,
        candidates: list[dict],
    ) -> tuple[dict | None, ValidationInfo]:
        warnings: list[str] = []
        errors: list[str] = []
        candidates = self.combo_guard.enforce(
            candidates, extracted.brand_name or ""
        )
        if not candidates:
            errors.append(
                "No medicine found in the database matching the input."
            )
            return None, ValidationInfo(
                is_valid=False,
                warnings=warnings,
                errors=errors,
            )
        best = candidates[0]
        med = best["medicine"]
        score = best["similarity_percentage"]
        if score < settings.MINIMUM_MATCH_SCORE:
            errors.append(
                f"Best match score {score:.1f}% is below the "
                f"minimum safety threshold "
                f"({settings.MINIMUM_MATCH_SCORE}%). "
                "Match rejected."
            )
            return None, ValidationInfo(
                is_valid=False,
                warnings=warnings,
                errors=errors,
            )
        if not med.get("strength"):
            warnings.append(
                "Database entry is missing strength information. "
                "Please update the medicine database."
            )
        if extracted.brand_variant:
            db_variant = str(med.get("brand_variant", "")).strip()
            input_variant = str(extracted.brand_variant).strip()
            if db_variant != input_variant:
                warnings.append(
                    f"Variant mismatch: "
                    f"input='{input_variant}', "
                    f"matched='{db_variant}'. "
                    "Please verify with the prescriber."
                )
        if (
            extracted.form
            and med.get("form")
            and extracted.form.lower() != med["form"].lower()
        ):
            warnings.append(
                f"Form mismatch: "
                f"input='{extracted.form}', "
                f"matched='{med['form']}'."
            )
        if med.get("is_combination"):
            comps = med.get("components", [])
            strength = med.get("strength", "")
            if len(comps) < 2:
                warnings.append(
                    "Combination flag is set but fewer than 2 "
                    "components are listed in the database record."
                )
            if comps and "+" not in strength:
                warnings.append(
                    f"Combination strength '{strength}' should use "
                    "'+' format, e.g. '500mg + 125mg'."
                )
        logger.info(
            f"Validated '{med['brand_name']}' "
            f"score={score:.1f}% "
            f"warnings={len(warnings)} "
            f"errors={len(errors)}"
        )
        return best, ValidationInfo(
            is_valid=True,
            warnings=warnings,
            errors=errors,
        )
