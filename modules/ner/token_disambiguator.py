from __future__ import annotations
import re
from loguru import logger
class NumericTokenDisambiguator:
    _STRENGTH_WITH_UNIT = re.compile(
        r"\b(\d+(?:\.\d+)?)\s*(mg|ml|mcg|µg|g|iu|mmol|meq|%)\b",
        re.IGNORECASE,
    )
    _QUANTITY = re.compile(
        r"\b(\d+)\s*"
        r"(?:tablet|tab|capsule|cap|puff|drop|patch|unit)s?\b",
        re.IGNORECASE,
    )
    _ALPHA_VARIANTS = re.compile(
        r"\b(DS|XR|SR|ER|CR|LA|SA|MR|XL|Forte|Plus|"
        r"Junior|Pediatric|Duo|Extra|Max|Mini)\b",
        re.IGNORECASE,
    )
    _TRAILING_NUMERIC = re.compile(
        r"(?<=[A-Za-z])\s+(\d{1,5}(?:\.\d+)?)\s*$"
    )
    def disambiguate(self, text: str) -> dict:
        result: dict = {
            "brand_variant": None,
            "quantity": None,
            "strength_hint": None,
            "cleaned_text": text,
        }
        work = text.strip()
        strength_matches = list(self._STRENGTH_WITH_UNIT.finditer(work))
        if strength_matches:
            hints = [m.group() for m in strength_matches]
            result["strength_hint"] = " + ".join(hints)
            logger.debug(
                f"Strength hint detected (NOT stored in output, "
                f"DB lookup required): {hints}"
            )
            for m in reversed(strength_matches):
                work = work[: m.start()] + work[m.end():]
            work = work.strip()
        qty_m = self._QUANTITY.search(work)
        if qty_m:
            result["quantity"] = int(qty_m.group(1))
            work = (
                work[: qty_m.start()] + work[qty_m.end():]
            ).strip()
        num_m = self._TRAILING_NUMERIC.search(work)
        if num_m:
            result["brand_variant"] = num_m.group(1)
            work = work[: num_m.start()].strip()
            result["cleaned_text"] = work
            logger.debug(
                f"Disambiguated '{text}' → {result}"
            )
            return result
        words = work.split()
        if len(words) >= 2:
            last_word = words[-1]
            if self._ALPHA_VARIANTS.fullmatch(last_word):
                result["brand_variant"] = last_word
                work = " ".join(words[:-1]).strip()
        result["cleaned_text"] = work
        logger.debug(f"Disambiguated '{text}' → {result}")
        return result
