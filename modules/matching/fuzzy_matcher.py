from __future__ import annotations
import re
from rapidfuzz import fuzz
from loguru import logger
class FuzzyMatcher:
    _ALG_WEIGHTS = {
        "token_sort_ratio": 0.30,
        "token_set_ratio":  0.30,
        "partial_ratio":    0.25,
        "ratio":            0.15,
    }
    def __init__(self) -> None:
        self._medicines: list[dict] = []
    def set_medicines(self, medicines: list[dict]) -> None:
        self._medicines = medicines
    def match(
        self,
        brand_name: str,
        brand_variant: str | None,
        top_k: int = 15,
    ) -> list[dict]:
        query_full = (
            f"{brand_name} {brand_variant}"
            if brand_variant
            else brand_name
        )
        scored = [
            {
                "medicine": med,
                "fuzzy_score": self._score(
                    query_full, brand_variant, med
                ),
            }
            for med in self._medicines
        ]
        scored.sort(key=lambda x: x["fuzzy_score"], reverse=True)
        return scored[:top_k]
    def _score(
        self,
        query_full: str,
        query_variant: str | None,
        med: dict,
    ) -> float:
        targets = self._build_targets(med)
        best_sim = max(
            (self._weighted_fuzzy(query_full, t) for t in targets),
            default=0.0,
        )
        delta = self._variant_delta(
            query_variant, med.get("brand_variant")
        )
        return round(min(100.0, max(0.0, best_sim + delta)), 2)
    def _weighted_fuzzy(self, a: str, b: str) -> float:
        a, b = a.lower().strip(), b.lower().strip()
        if a == b:
            return 100.0
        return sum(
            getattr(fuzz, alg)(a, b) * w
            for alg, w in self._ALG_WEIGHTS.items()
        )
    @staticmethod
    def _build_targets(med: dict) -> list[str]:
        parts = [
            med.get("brand_name", ""),
            med.get("generic_name", ""),
        ] + med.get("aliases", [])
        return [p for p in parts if p]
    @staticmethod
    def _variant_delta(
        query_variant: str | None,
        db_variant: str | None,
    ) -> float:
        if query_variant is None and db_variant is None:
            return 0.0
        if query_variant is not None and db_variant is not None:
            nq = re.sub(
                r"[^0-9a-z]", "", str(query_variant).lower()
            )
            nd = re.sub(
                r"[^0-9a-z]", "", str(db_variant).lower()
            )
            return +10.0 if nq == nd else -30.0
        if query_variant is not None and db_variant is None:
            return -10.0
        return 0.0
