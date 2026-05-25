from __future__ import annotations
import re
from loguru import logger
from core.models import ExtractedMedicine
from .abbreviation_expander import AbbreviationExpander
from .token_disambiguator import NumericTokenDisambiguator
_NON_NAME_TOKENS: frozenset[str] = frozenset({
    "take", "use", "apply", "give", "administer",
    "with", "without", "after", "before",
    "food", "meals", "meal", "water", "milk",
    "morning", "afternoon", "evening", "night",
    "empty", "stomach", "full",
    "as", "per", "directed", "advised",
    "continue", "stop", "start",
    "refill", "repeat", "follow", "up",
    "call", "if", "worse", "returns",
    "patient", "name", "age", "date",
    "doctor", "dr", "rx", "sig",
})
_HEADER_PATTERNS: list[re.Pattern] = [
    re.compile(
        r"^\s*(rx|prescription|patient|dr\.?|doctor)\b", re.I
    ),
    re.compile(
        r"^\s*(date|clinic|hospital|address|phone|tel)\b", re.I
    ),
    re.compile(
        r"^\s*(diagnosis|advice|follow|allergies?|weight|bp)\b", re.I
    ),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*[-–—=*]+\s*$"),
]
_INSTRUCTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(r"\bafter\s+(?:food|meals?|eating)\b", re.I),
        "After food",
    ),
    (
        re.compile(r"\bbefore\s+(?:food|meals?|eating)\b", re.I),
        "Before food",
    ),
    (
        re.compile(r"\bwith\s+(?:food|meals?|eating)\b", re.I),
        "With food",
    ),
    (
        re.compile(r"\bempty\s+stomach\b", re.I),
        "Empty stomach",
    ),
    (
        re.compile(
            r"\bwith\s+(?:plenty\s+of\s+)?water\b", re.I
        ),
        "With water",
    ),
    (
        re.compile(
            r"\bat\s+bedtime\b|\bbefore\s+(?:sleep|bed)\b", re.I
        ),
        "At bedtime",
    ),
    (
        re.compile(r"\bdo\s+not\s+crush\b", re.I),
        "Do not crush",
    ),
    (
        re.compile(r"\bswallow\s+whole\b", re.I),
        "Swallow whole",
    ),
    (
        re.compile(r"\bwith\s+milk\b", re.I),
        "With milk",
    ),
]
class MedicineNER:
    def __init__(self) -> None:
        self.expander = AbbreviationExpander()
        self.disambiguator = NumericTokenDisambiguator()
        logger.info("MedicineNER initialised")
    def extract(self, text: str) -> list[ExtractedMedicine]:
        lines = self._split_lines(text)
        results: list[ExtractedMedicine] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if self._is_header(line):
                logger.debug(f"Skipped header line: {line!r}")
                continue
            med = self._extract_line(line)
            if med and med.brand_name:
                results.append(med)
                logger.debug(f"Extracted: {med}")
        logger.info(
            f"NER complete: {len(results)} medicine(s) extracted"
        )
        return results
    def _split_lines(self, text: str) -> list[str]:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines: list[str] = []
        raw_lines = text.split("\n")
        for r in raw_lines:
            for sub_line in r.split(";"):
                sub_line = sub_line.strip()
                if not sub_line:
                    continue
                sub_line = re.sub(r"^[\(\[]?\d+[\.\)\]]\s*", "", sub_line).strip()
                if sub_line:
                    lines.append(sub_line)
        return lines
    def _is_header(self, line: str) -> bool:
        return any(p.search(line) for p in _HEADER_PATTERNS)
    def _extract_line(self, line: str) -> ExtractedMedicine | None:
        med = ExtractedMedicine(raw_input=line)
        work = line
        dur_result, work = self.expander.extract_duration(work)
        if dur_result:
            med.duration_days = dur_result[0]
            med.duration = dur_result[1]
        freq_result, work = self.expander.extract_frequency(work)
        if freq_result:
            med.frequency_per_day = freq_result[0]
            med.frequency = freq_result[1]
        form_result, work = self.expander.extract_form(work)
        if form_result:
            med.form = form_result
        instructions, work = self._extract_instructions(work)
        med.additional_instructions = instructions
        dis = self.disambiguator.disambiguate(work)
        med.brand_variant = dis["brand_variant"]
        work = dis["cleaned_text"]
        brand_name = self._extract_brand_name(work)
        if not brand_name:
            logger.debug(f"No brand name found in: {line!r}")
            return None
        med.brand_name = brand_name
        return med
    def _extract_instructions(
        self, text: str
    ) -> tuple[list[str], str]:
        found: list[str] = []
        work = text
        for pat, label in _INSTRUCTION_PATTERNS:
            m = pat.search(work)
            if m:
                found.append(label)
                work = (
                    work[: m.start()].rstrip()
                    + " "
                    + work[m.end():].lstrip()
                ).strip()
        return found, work
    def _extract_brand_name(self, text: str) -> str | None:
        text = re.sub(r"[,;:.!?]+$", "", text.strip()).strip()
        if not text:
            return None
        words = text.split()
        name_words: list[str] = []
        for word in words:
            if re.fullmatch(r"[\d.]+", word):
                continue
            if word.lower() in _NON_NAME_TOKENS:
                continue
            if word in {"-", "+", "/", "&"}:
                break
            name_words.append(word)
        if not name_words:
            return None
        brand = " ".join(name_words)
        return brand[0].upper() + brand[1:]
