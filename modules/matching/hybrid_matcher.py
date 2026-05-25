from __future__ import annotations
import re
from loguru import logger
from .exact_matcher import ExactMatcher
from .fuzzy_matcher import FuzzyMatcher
from .vector_search import VectorSearchEngine
from config import settings
class HybridMatcher:
    def __init__(
        self,
        exact: ExactMatcher,
        fuzzy: FuzzyMatcher,
        vector: VectorSearchEngine,
    ) -> None:
        self.exact = exact
        self.fuzzy = fuzzy
        self.vector = vector
        self._id_index: dict[str, dict] = {}
    def load(self, medicines: list[dict]) -> None:
        self._id_index = {m["id"]: m for m in medicines}
        self.exact.build_indexes(medicines)
        self.fuzzy.set_medicines(medicines)
        self.vector.index(medicines)
        logger.info(
            f"HybridMatcher loaded {len(medicines)} medicines"
        )
    def match(
        self,
        brand_name: str,
        brand_variant: str | None = None,
        form: str | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        if not brand_name or not brand_name.strip():
            return []
        logger.info(
            f"Matching: brand='{brand_name}' "
            f"variant='{brand_variant}' form='{form}'"
        )
        exact_map = self._exact_scores(brand_name, brand_variant)
        fuzzy_map = self._fuzzy_scores(brand_name, brand_variant)
        vector_map = self._vector_scores(
            brand_name, brand_variant, form
        )
        all_ids = set(exact_map) | set(fuzzy_map) | set(vector_map)
        candidates: list[dict] = []
        for mid in all_ids:
            med = self._id_index.get(mid)
            if not med:
                continue
            e = exact_map.get(mid, 0.0)
            f = fuzzy_map.get(mid, 0.0)
            v = vector_map.get(mid, 0.0)
            composite = (
                e * settings.WEIGHT_EXACT
                + f * settings.WEIGHT_FUZZY
                + v * settings.WEIGHT_VECTOR
            )
            candidates.append({
                "medicine": med,
                "similarity_percentage": composite,
                "score_details": {
                    "exact_score": round(e, 2),
                    "fuzzy_score": round(f, 2),
                    "vector_score": round(v, 2),
                    "composite_before_validation": round(
                        composite, 2
                    ),
                    "variant_adjustment": 0.0,
                    "form_adjustment": 0.0,
                },
            })
        candidates.sort(
            key=lambda x: x["similarity_percentage"], reverse=True
        )
        if brand_variant is not None:
            for c in candidates:
                adj = self._variant_adj(
                    brand_variant,
                    c["medicine"].get("brand_variant"),
                )
                c["similarity_percentage"] += adj
                c["score_details"]["variant_adjustment"] = round(
                    adj, 2
                )
        if form is not None:
            for c in candidates:
                adj = self._form_adj(
                    form, c["medicine"].get("form")
                )
                c["similarity_percentage"] += adj
                c["score_details"]["form_adjustment"] = round(
                    adj, 2
                )
        for c in candidates:
            c["similarity_percentage"] = round(
                min(100.0, max(0.0, c["similarity_percentage"])),
                2,
            )
            c["confidence"] = self._label(
                c["similarity_percentage"]
            )
        candidates.sort(
            key=lambda x: x["similarity_percentage"], reverse=True
        )
        filtered = [
            c
            for c in candidates
            if c["similarity_percentage"]
            >= settings.MINIMUM_MATCH_SCORE
        ]
        if filtered:
            logger.info(
                f"Best match: "
                f"'{filtered[0]['medicine']['brand_name']}' "
                f"@ {filtered[0]['similarity_percentage']:.1f}% "
                f"({filtered[0]['confidence']})"
            )
        else:
            logger.warning(
                f"No candidates above minimum threshold "
                f"({settings.MINIMUM_MATCH_SCORE}%)"
            )
        return filtered[:top_k]
    def _exact_scores(
        self,
        brand_name: str,
        brand_variant: str | None,
    ) -> dict[str, float]:
        return {
            r["medicine"]["id"]: r["exact_score"]
            for r in self.exact.match(brand_name, brand_variant)
        }
    def _fuzzy_scores(
        self,
        brand_name: str,
        brand_variant: str | None,
    ) -> dict[str, float]:
        return {
            r["medicine"]["id"]: r["fuzzy_score"]
            for r in self.fuzzy.match(
                brand_name, brand_variant, top_k=20
            )
        }
    def _vector_scores(
        self,
        brand_name: str,
        brand_variant: str | None,
        form: str | None,
    ) -> dict[str, float]:
        query = " ".join(
            p for p in [brand_name, brand_variant, form] if p
        )
        return {
            r["medicine"]["id"]: r["vector_score"]
            for r in self.vector.search(query, top_k=20)
        }
    @staticmethod
    def _variant_adj(
        query_v: str, db_v: str | None
    ) -> float:
        if db_v is None:
            return -10.0
        nq = re.sub(r"[^0-9a-z]", "", str(query_v).lower())
        nd = re.sub(r"[^0-9a-z]", "", str(db_v).lower())
        return +10.0 if nq == nd else -30.0
    @staticmethod
    def _form_adj(query_f: str, db_f: str | None) -> float:
        if not db_f:
            return 0.0
        return (
            +5.0
            if query_f.lower() == db_f.lower()
            else -15.0
        )
    @staticmethod
    def _label(score: float) -> str:
        if score >= settings.HIGH_CONFIDENCE:
            return "High"
        if score >= settings.MEDIUM_CONFIDENCE:
            return "Medium"
        if score >= settings.LOW_CONFIDENCE:
            return "Low"
        return "Very Low"
