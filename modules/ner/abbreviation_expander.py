from __future__ import annotations
import re
from loguru import logger
class AbbreviationExpander:
    FREQUENCY_MAP: dict[str, tuple[int, str]] = {
        "od":                (1, "Once daily"),
        "qd":                (1, "Once daily"),
        "q.d.":              (1, "Once daily"),
        "o.d.":              (1, "Once daily"),
        "once daily":        (1, "Once daily"),
        "once a day":        (1, "Once daily"),
        "once":              (1, "Once daily"),
        "mane":              (1, "In the morning"),
        "om":                (1, "Every morning"),
        "on":                (1, "Every night"),
        "nocte":             (1, "At bedtime"),
        "hs":                (1, "At bedtime"),
        "qhs":               (1, "At bedtime"),
        "sos":               (1, "If needed"),
        "prn":               (1, "As needed"),
        "p.r.n.":            (1, "As needed"),
        "stat":              (1, "Immediately"),
        "bd":                (2, "Twice daily"),
        "bid":               (2, "Twice daily"),
        "b.i.d.":            (2, "Twice daily"),
        "b.d.":              (2, "Twice daily"),
        "twice daily":       (2, "Twice daily"),
        "twice a day":       (2, "Twice daily"),
        "twice":             (2, "Twice daily"),
        "q12h":              (2, "Every 12 hours"),
        "q12hr":             (2, "Every 12 hours"),
        "tds":               (3, "Three times daily"),
        "tid":               (3, "Three times daily"),
        "t.i.d.":            (3, "Three times daily"),
        "t.d.s.":            (3, "Three times daily"),
        "thrice daily":      (3, "Three times daily"),
        "thrice a day":      (3, "Three times daily"),
        "three times daily": (3, "Three times daily"),
        "three times a day": (3, "Three times daily"),
        "q8h":               (3, "Every 8 hours"),
        "q8hr":              (3, "Every 8 hours"),
        "qid":               (4, "Four times daily"),
        "q.i.d.":            (4, "Four times daily"),
        "qds":               (4, "Four times daily"),
        "four times daily":  (4, "Four times daily"),
        "four times a day":  (4, "Four times daily"),
        "q6h":               (4, "Every 6 hours"),
        "q6hr":              (4, "Every 6 hours"),
        "q4h":               (6, "Every 4 hours"),
        "q4hr":              (6, "Every 4 hours"),
        "weekly":            (0, "Once weekly"),
        "fortnightly":       (0, "Every two weeks"),
        "monthly":           (0, "Once monthly"),
        "alternate day":     (0, "Alternate days"),
        "alternate days":    (0, "Alternate days"),
        "eod":               (0, "Every other day"),
    }
    FORM_MAP: dict[str, str] = {
        r"\btab(?:let)?s?\b":              "Tablet",
        r"\bcap(?:sule)?s?\b":            "Capsule",
        r"\bsyr(?:up)?\b":                "Syrup",
        r"\binj(?:ection)?s?\b":          "Injection",
        r"\bdrops?\b":                    "Drops",
        r"\bgt[ae]?\b":                   "Drops",
        r"\bcream\b":                     "Cream",
        r"\boint(?:ment)?\b":             "Ointment",
        r"\bgel\b":                       "Gel",
        r"\bsusp(?:ension)?\b":           "Suspension",
        r"\bpowder\b":                    "Powder",
        r"\bsachet\b":                    "Powder",
        r"\bpatch(?:es)?\b":              "Patch",
        r"\binh(?:aler?)?\b":             "Inhaler",
        r"\bpuffs?\b":                    "Inhaler",
        r"\bsuppos?(?:itory|itories)?\b": "Suppository",
        r"\bsol(?:ution)?\b":             "Solution",
        r"\blozenges?\b":                 "Lozenge",
        r"\bspray\b":                     "Spray",
        r"\bvial\b":                      "Injection",
        r"\bampou?le?\b":                 "Injection",
    }
    _DUR_PATTERNS = [
        re.compile(
            r"(?:x|×|for|X)\s+(\d+)\s*"
            r"(days|day|weeks|week|months|month)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(\d+)\s*(days|day|weeks|week|months|month)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(\d+)\s*/\s*7\b"),
        re.compile(r"\b(\d+)\s*/\s*52\b"),
    ]
    _DUR_MULTIPLIERS: dict[str, int] = {
        "day": 1, "days": 1,
        "week": 7, "weeks": 7,
        "month": 30, "months": 30,
    }
    def __init__(self) -> None:
        self._freq_keys_sorted = sorted(
            self.FREQUENCY_MAP.keys(), key=len, reverse=True
        )
        self._form_compiled = [
            (re.compile(pat, re.IGNORECASE), norm)
            for pat, norm in self.FORM_MAP.items()
        ]
        logger.debug(
            f"AbbreviationExpander ready: "
            f"{len(self.FREQUENCY_MAP)} frequencies, "
            f"{len(self.FORM_MAP)} forms"
        )
    def extract_duration(
        self, text: str
    ) -> tuple[tuple[int, str] | None, str]:
        for pat in self._DUR_PATTERNS:
            m = pat.search(text)
            if m:
                groups = [g for g in m.groups() if g is not None]
                if len(groups) == 1:
                    qty = int(groups[0])
                    mult = 1 if "/7" in m.group() else 7
                    days = qty * mult
                    label = f"{qty} {'days' if mult == 1 else 'weeks'}"
                else:
                    qty = int(groups[0])
                    unit = groups[1].lower()
                    days = qty * self._DUR_MULTIPLIERS.get(unit, 1)
                    label = f"{qty} {unit}"
                cleaned = self._remove_span(text, m.start(), m.end())
                return (days, label), cleaned
        return None, text
    def extract_frequency(
        self, text: str
    ) -> tuple[tuple[int, str] | None, str]:
        for key in self._freq_keys_sorted:
            pat = re.compile(
                r"(?<![A-Za-z])" + re.escape(key) + r"(?![A-Za-z])",
                re.IGNORECASE,
            )
            m = pat.search(text)
            if m:
                info = self.FREQUENCY_MAP[key]
                cleaned = self._remove_span(text, m.start(), m.end())
                return info, cleaned
        return None, text
    def extract_form(
        self, text: str
    ) -> tuple[str | None, str]:
        for pat, norm in self._form_compiled:
            m = pat.search(text)
            if m:
                cleaned = self._remove_span(text, m.start(), m.end())
                return norm, cleaned
        return None, text
    @staticmethod
    def _remove_span(text: str, start: int, end: int) -> str:
        return (
            text[:start].rstrip() + " " + text[end:].lstrip()
        ).strip()
