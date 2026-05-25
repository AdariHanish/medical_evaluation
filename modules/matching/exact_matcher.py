from __future__ import annotations
import re
from loguru import logger
def _normalise(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
class ExactMatcher:
    def __init__(self) -> None:
        self._brand: dict[str, list[dict]] = {}
        self._alias: dict[str, list[dict]] = {}
        self._generic: dict[str, list[dict]] = {}
    def build_indexes(self, medicines: list[dict]) -> None:
        self._brand.clear()
        self._alias.clear()
        self._generic.clear()
        for med in medicines:
            brand = _normalise(med.get("brand_name", ""))
            if brand:
                self._brand.setdefault(brand, []).append(med)
            for alias in med.get("aliases", []):
                a = _normalise(alias)
                if a:
                    self._alias.setdefault(a, []).append(med)
            generic = _normalise(med.get("generic_name", ""))
            if generic:
                self._generic.setdefault(generic, []).append(med)
        logger.debug(
            f"ExactMatcher: {len(self._brand)} brand keys, "
            f"{len(self._alias)} alias keys, "
            f"{len(self._generic)} generic keys"
        )
    def match(
        self,
        brand_name: str,
        brand_variant: str | None,
    ) -> list[dict]:
        best: dict[str, dict] = {}
        def update(med: dict, score: float, src: str) -> None:
            mid = med["id"]
            if mid not in best or score > best[mid]["exact_score"]:
                best[mid] = {
                    "medicine": med,
                    "exact_score": score,
                    "match_source": src,
                }
        if brand_variant:
            q_full = _normalise(
                f"{brand_name} {brand_variant}"
            )
            for med in self._brand.get(q_full, []):
                update(med, 100.0, "brand+variant")
            for med in self._alias.get(q_full, []):
                update(med, 95.0, "alias+variant")
        q_brand = _normalise(brand_name)
        for med in self._brand.get(q_brand, []):
            update(med, 90.0, "brand_only")
        for med in self._alias.get(q_brand, []):
            update(med, 85.0, "alias_only")
        for med in self._generic.get(q_brand, []):
            update(med, 80.0, "generic")
        return sorted(
            best.values(),
            key=lambda x: x["exact_score"],
            reverse=True,
        )
