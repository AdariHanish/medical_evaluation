from __future__ import annotations
from loguru import logger
class CombinationGuard:
    @staticmethod
    def enforce(
        matches: list[dict],
        brand_name: str,
    ) -> list[dict]:
        if not matches:
            return matches
        best_med = matches[0]["medicine"]
        if best_med.get("is_combination"):
            comps = best_med.get("components", [])
            logger.debug(
                f"Combination product preserved as single entity: "
                f"'{best_med['brand_name']}' "
                f"= {' + '.join(comps)}"
            )
        query_lower = brand_name.lower()
        for m in matches:
            med = m["medicine"]
            if not med.get("is_combination"):
                continue
            comps = [c.lower() for c in med.get("components", [])]
            if any(c in query_lower for c in comps):
                m["similarity_percentage"] = min(
                    100.0,
                    m.get("similarity_percentage", 0.0) + 5.0,
                )
                logger.debug(
                    f"Combination boost applied to: "
                    f"'{med['brand_name']}'"
                )
        matches.sort(
            key=lambda x: x["similarity_percentage"], reverse=True
        )
        return matches
