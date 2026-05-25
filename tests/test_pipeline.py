from __future__ import annotations
import pytest
from core.models import (
    ConfidenceLevel,
    ExtractedMedicine,
    MatchedMedicine,
    StructuredData,
)
from modules.matching.exact_matcher import ExactMatcher
from modules.matching.fuzzy_matcher import FuzzyMatcher
from modules.matching.hybrid_matcher import HybridMatcher
from modules.matching.vector_search import VectorSearchEngine
from modules.ner.abbreviation_expander import AbbreviationExpander
from modules.ner.medicine_ner import MedicineNER
from modules.ner.token_disambiguator import NumericTokenDisambiguator
from modules.validation.combination_guard import CombinationGuard
from modules.validation.medicine_validator import MedicineValidator
DB: list[dict] = [
    {
        "id": "MED001",
        "brand_name": "Amoxiclav 625",
        "brand_variant": "625",
        "generic_name": "Amoxicillin + Clavulanic Acid",
        "strength": "500mg + 125mg",
        "form": "Tablet",
        "is_combination": True,
        "components": ["Amoxicillin", "Clavulanic Acid"],
        "aliases": [
            "Augmentin 625",
            "Co-Amoxiclav 625",
            "Amoxyclav 625",
        ],
        "category": "Antibiotic",
    },
    {
        "id": "MED002",
        "brand_name": "Amoxiclav 375",
        "brand_variant": "375",
        "generic_name": "Amoxicillin + Clavulanic Acid",
        "strength": "250mg + 125mg",
        "form": "Tablet",
        "is_combination": True,
        "components": ["Amoxicillin", "Clavulanic Acid"],
        "aliases": ["Augmentin 375"],
        "category": "Antibiotic",
    },
    {
        "id": "MED003",
        "brand_name": "Amoxiclav DS Syrup",
        "brand_variant": "DS",
        "generic_name": "Amoxicillin + Clavulanic Acid",
        "strength": "400mg + 57mg per 5ml",
        "form": "Syrup",
        "is_combination": True,
        "components": ["Amoxicillin", "Clavulanic Acid"],
        "aliases": [],
        "category": "Antibiotic",
    },
    {
        "id": "MED004",
        "brand_name": "Paracetamol 500",
        "brand_variant": "500",
        "generic_name": "Paracetamol",
        "strength": "500mg",
        "form": "Tablet",
        "is_combination": False,
        "components": ["Paracetamol"],
        "aliases": ["Panadol 500", "Calpol 500"],
        "category": "Analgesic",
    },
    {
        "id": "MED005",
        "brand_name": "Paracetamol 650",
        "brand_variant": "650",
        "generic_name": "Paracetamol",
        "strength": "650mg",
        "form": "Tablet",
        "is_combination": False,
        "components": ["Paracetamol"],
        "aliases": ["Panadol 650", "Dolo 650"],
        "category": "Analgesic",
    },
    {
        "id": "MED006",
        "brand_name": "Metformin XR 500",
        "brand_variant": "XR",
        "generic_name": "Metformin HCl",
        "strength": "500mg",
        "form": "Tablet",
        "is_combination": False,
        "components": ["Metformin"],
        "aliases": ["Glucophage XR"],
        "category": "Antidiabetic",
    },
]
@pytest.fixture(scope="module")
def hybrid_matcher() -> HybridMatcher:
    exact = ExactMatcher()
    fuzzy = FuzzyMatcher()
    vector = VectorSearchEngine(
        model_name="all-MiniLM-L6-v2",
        milvus_host="localhost",
        milvus_port=19530,
        dim=384,
    )
    hm = HybridMatcher(exact, fuzzy, vector)
    hm.load(DB)
    return hm
@pytest.fixture(scope="module")
def ner() -> MedicineNER:
    return MedicineNER()
@pytest.fixture(scope="module")
def expander() -> AbbreviationExpander:
    return AbbreviationExpander()
@pytest.fixture(scope="module")
def disambiguator() -> NumericTokenDisambiguator:
    return NumericTokenDisambiguator()
@pytest.fixture(scope="module")
def validator() -> MedicineValidator:
    return MedicineValidator()
class TestBugFixes:
    def test_fix1_validator_does_not_modify_scores(
        self, validator: MedicineValidator
    ):
        extracted = ExtractedMedicine(
            raw_input="Amoxiclav 625 Tab BD x 5 days",
            brand_name="Amoxiclav",
            brand_variant="625",
            form="Tablet",
        )
        candidates = [
            {
                "medicine": DB[0],
                "similarity_percentage": 90.0,
                "confidence": "High",
                "score_details": {
                    "exact_score": 90.0,
                    "fuzzy_score": 90.0,
                    "vector_score": 80.0,
                    "composite_before_validation": 88.0,
                    "variant_adjustment": 10.0,
                    "form_adjustment": 5.0,
                },
            }
        ]
        best, info = validator.validate(extracted, candidates)
        assert best is not None, "Valid match should not be rejected"
        assert best["similarity_percentage"] == 90.0, (
            f"Validator must not change scores. "
            f"Expected 90.0, got {best['similarity_percentage']}"
        )
    def test_fix2_numeric_variant_extracted(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Amoxiclav 625")
        assert r["brand_variant"] == "625"
        assert r["strength_hint"] is None
    def test_fix2_alphabetic_variant_ds(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Amoxiclav DS")
        assert r["brand_variant"] == "DS"
    def test_fix2_alphabetic_variant_xr(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Metformin XR")
        assert r["brand_variant"] == "XR"
    def test_fix2_alphabetic_variant_sr(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Diltiazem SR")
        assert r["brand_variant"] == "SR"
    def test_fix3_milvus_imports_local_to_method(self):
        import inspect
        from modules.matching.vector_search import VectorSearchEngine
        src = inspect.getsource(VectorSearchEngine._index_milvus)
        assert "from pymilvus import" in src, (
            "pymilvus imports must be LOCAL inside _index_milvus"
        )
    def test_fix4_no_penalty_when_variant_not_specified(self):
        delta = FuzzyMatcher._variant_delta(None, "625")
        assert delta == 0.0, (
            f"variant_delta(None, '625') must be 0.0, got {delta}"
        )
    def test_fix4_penalty_when_wrong_variant_specified(self):
        delta = FuzzyMatcher._variant_delta("625", "375")
        assert delta == -30.0, (
            f"variant_delta('625', '375') must be -30.0, got {delta}"
        )
    def test_fix4_bonus_when_correct_variant_specified(self):
        delta = FuzzyMatcher._variant_delta("625", "625")
        assert delta == +10.0, (
            f"variant_delta('625', '625') must be +10.0, got {delta}"
        )
    def test_fix5_exact_brand_plus_variant_scores_100(self):
        em = ExactMatcher()
        em.build_indexes(DB)
        results = em.match("Amoxiclav", "625")
        assert results, "Should find a match"
        assert results[0]["exact_score"] == 100.0
    def test_fix5_brand_only_scores_90(self):
        em = ExactMatcher()
        em.build_indexes(DB)
        results = em.match("Paracetamol 500", None)
        assert results, "Should find Paracetamol 500"
        assert results[0]["exact_score"] >= 90.0
    def test_fix6_scoring_unchanged_end_to_end(
        self,
        hybrid_matcher: HybridMatcher,
        validator: MedicineValidator,
    ):
        extracted = ExtractedMedicine(
            raw_input="Amoxiclav 625 Tab BD x 5 days",
            brand_name="Amoxiclav",
            brand_variant="625",
            form="Tablet",
        )
        candidates = hybrid_matcher.match(
            "Amoxiclav", "625", "Tablet", top_k=5
        )
        assert candidates, "No candidates returned"
        score_before = candidates[0]["similarity_percentage"]
        best, info = validator.validate(extracted, candidates)
        assert best is not None
        assert best["similarity_percentage"] == score_before, (
            f"Score changed during validation: "
            f"{score_before} → {best['similarity_percentage']}. "
            "Validator must not modify scores."
        )
class TestNER:
    def test_hackathon_primary_example(self, ner: MedicineNER):
        results = ner.extract("Amoxiclav 625 Tab BD x 5 days")
        assert len(results) == 1
        m = results[0]
        assert m.brand_name == "Amoxiclav"
        assert m.brand_variant == "625"
        assert m.form == "Tablet"
        assert m.frequency_per_day == 2
        assert m.duration_days == 5
        assert not hasattr(m, "strength") or m.strength is None
    def test_strength_never_in_ner_output(self, ner: MedicineNER):
        inputs = [
            "Amoxiclav 625 Tab BD x 5 days",
            "Ibuprofen 400mg Tab TDS",
            "Paracetamol 650 Tab QID x 3 days",
        ]
        for text in inputs:
            for m in ner.extract(text):
                assert not hasattr(m, "strength") or (
                    m.strength is None
                ), (
                    f"VIOLATION '{text}': NER set strength. "
                    "Strength must come from DB only."
                )
    @pytest.mark.parametrize(
        "text,expected_freq",
        [
            ("Drug OD", 1),
            ("Drug BD", 2),
            ("Drug TDS", 3),
            ("Drug QID", 4),
            ("Drug HS", 1),
            ("Drug SOS", 1),
            ("Drug PRN", 1),
            ("Drug Q12H", 2),
            ("Drug Q8H", 3),
            ("Drug Q6H", 4),
        ],
    )
    def test_frequency_abbreviations(
        self, ner: MedicineNER, text: str, expected_freq: int
    ):
        r = ner.extract(text)
        assert r, f"No result for '{text}'"
        assert r[0].frequency_per_day == expected_freq, (
            f"'{text}': expected {expected_freq}, "
            f"got {r[0].frequency_per_day}"
        )
    @pytest.mark.parametrize(
        "text,expected_days",
        [
            ("Drug Tab OD x 7 days", 7),
            ("Drug Tab OD x 2 weeks", 14),
            ("Drug Tab OD x 1 month", 30),
        ],
    )
    def test_duration_units(
        self, ner: MedicineNER, text: str, expected_days: int
    ):
        r = ner.extract(text)
        assert r, f"No result for '{text}'"
        assert r[0].duration_days == expected_days
    @pytest.mark.parametrize(
        "text,expected_form",
        [
            ("Drug Tab OD", "Tablet"),
            ("Drug Cap OD", "Capsule"),
            ("Drug Syr BD", "Syrup"),
            ("Drug Inj OD", "Injection"),
        ],
    )
    def test_form_normalization(
        self, ner: MedicineNER, text: str, expected_form: str
    ):
        r = ner.extract(text)
        if r:
            assert r[0].form == expected_form
    def test_multiple_medicines(self, ner: MedicineNER):
        text = (
            "Amoxiclav 625 Tab BD x 5 days\n"
            "Paracetamol 500 Tab TDS x 3 days\n"
        )
        assert len(ner.extract(text)) == 2
    def test_numbered_list(self, ner: MedicineNER):
        text = (
            "1. Amoxiclav 625 Tab BD x 5 days\n"
            "2. Paracetamol 500 Tab TDS x 3 days\n"
        )
        assert len(ner.extract(text)) == 2
    def test_header_lines_filtered(self, ner: MedicineNER):
        text = (
            "Rx\n"
            "Patient: John Doe\n"
            "Date: 2024-01-01\n"
            "Amoxiclav 625 Tab BD x 5 days\n"
            "Follow up after 1 week\n"
        )
        r = ner.extract(text)
        assert len(r) == 1
        assert r[0].brand_name == "Amoxiclav"
    def test_additional_instructions(self, ner: MedicineNER):
        r = ner.extract(
            "Metformin 500 Tab BD x 30 days after food"
        )
        assert r
        assert "After food" in r[0].additional_instructions
    def test_semicolon_separated(self, ner: MedicineNER):
        text = (
            "Amoxiclav 625 Tab BD x 5 days; "
            "Paracetamol 500 Tab TDS x 3 days"
        )
        r = ner.extract(text)
        assert len(r) == 2
class TestDisambiguation:
    def test_numeric_variant(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Amoxiclav 625")
        assert r["brand_variant"] == "625"
        assert r["strength_hint"] is None
    def test_strength_with_unit_is_hint_only(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Ibuprofen 400mg")
        assert r["strength_hint"] is not None
        assert "400" in r["strength_hint"]
        assert r["brand_variant"] is None
    def test_quantity_detected(
        self, disambiguator: NumericTokenDisambiguator
    ):
        r = disambiguator.disambiguate("Drug 625 2 tablets")
        assert r["quantity"] == 2
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Amoxiclav DS", "DS"),
            ("Metformin XR", "XR"),
            ("Metformin SR", "SR"),
            ("Metformin ER", "ER"),
            ("Drug Forte", "Forte"),
        ],
    )
    def test_alphabetic_variants(
        self,
        disambiguator: NumericTokenDisambiguator,
        text: str,
        expected: str,
    ):
        r = disambiguator.disambiguate(text)
        assert r["brand_variant"] == expected, (
            f"'{text}': expected '{expected}', "
            f"got '{r['brand_variant']}'"
        )
class TestAbbreviations:
    @pytest.mark.parametrize(
        "abbr,count",
        [
            ("OD", 1),
            ("BD", 2),
            ("TDS", 3),
            ("QID", 4),
            ("HS", 1),
            ("SOS", 1),
            ("PRN", 1),
            ("Q12H", 2),
            ("Q8H", 3),
            ("Q6H", 4),
            ("Q4H", 6),
        ],
    )
    def test_frequency(
        self,
        expander: AbbreviationExpander,
        abbr: str,
        count: int,
    ):
        result, _ = expander.extract_frequency(f"Medicine {abbr}")
        assert result is not None, f"'{abbr}' not recognised"
        assert result[0] == count, (
            f"'{abbr}': expected {count}/day, got {result[0]}"
        )
    @pytest.mark.parametrize(
        "abbr,form",
        [
            ("Tab", "Tablet"),
            ("Tabs", "Tablet"),
            ("Cap", "Capsule"),
            ("Caps", "Capsule"),
            ("Syr", "Syrup"),
            ("Inj", "Injection"),
            ("Cream", "Cream"),
            ("Gel", "Gel"),
            ("Spray", "Spray"),
        ],
    )
    def test_form(
        self,
        expander: AbbreviationExpander,
        abbr: str,
        form: str,
    ):
        result, _ = expander.extract_form(f"Medicine {abbr}")
        assert result == form, (
            f"'{abbr}': expected '{form}', got '{result}'"
        )
    @pytest.mark.parametrize(
        "text,days",
        [
            ("Drug x 5 days", 5),
            ("Drug x 2 weeks", 14),
            ("Drug for 1 month", 30),
            ("Drug 5/7", 5),
        ],
    )
    def test_duration(
        self,
        expander: AbbreviationExpander,
        text: str,
        days: int,
    ):
        result, _ = expander.extract_duration(text)
        assert result is not None, f"No duration in '{text}'"
        assert result[0] == days, (
            f"'{text}': expected {days}d, got {result[0]}d"
        )
class TestMatching:
    def test_amoxiclav_625_top_result(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Amoxiclav", "625", "Tablet"
        )
        assert results, "No matches returned"
        assert results[0]["medicine"]["id"] == "MED001", (
            f"Expected MED001, got {results[0]['medicine']['id']}"
        )
        assert results[0]["similarity_percentage"] >= 85.0
    def test_amoxiclav_375_ranks_below_625(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Amoxiclav", "625", "Tablet"
        )
        ids = [r["medicine"]["id"] for r in results]
        if "MED002" in ids:
            s001 = next(
                r["similarity_percentage"]
                for r in results
                if r["medicine"]["id"] == "MED001"
            )
            s002 = next(
                r["similarity_percentage"]
                for r in results
                if r["medicine"]["id"] == "MED002"
            )
            assert s001 > s002, (
                f"625 ({s001}%) must beat 375 ({s002}%)"
            )
    def test_syrup_ranks_below_tablet(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Amoxiclav", "625", "Tablet"
        )
        ids = [r["medicine"]["id"] for r in results]
        if "MED003" in ids:
            s_tab = next(
                r["similarity_percentage"]
                for r in results
                if r["medicine"]["id"] == "MED001"
            )
            s_syr = next(
                r["similarity_percentage"]
                for r in results
                if r["medicine"]["id"] == "MED003"
            )
            assert s_tab > s_syr
    def test_spelling_error_amoxyclav(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Amoxyclav", "625", "Tablet"
        )
        assert results, "No match for 'Amoxyclav'"
        assert results[0]["medicine"]["id"] == "MED001"
    def test_alias_augmentin_resolves(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Augmentin", "625", "Tablet"
        )
        assert results
        assert results[0]["medicine"]["id"] == "MED001"
    def test_no_variant_no_penalty(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Paracetamol", None, "Tablet"
        )
        assert results, "Expected some Paracetamol matches"
        for r in results:
            assert r["similarity_percentage"] >= 30.0, (
                f"{r['medicine']['brand_name']} scored "
                f"{r['similarity_percentage']}% — too low "
                "when no variant specified"
            )
    def test_strength_from_db_not_input(
        self, hybrid_matcher: HybridMatcher
    ):
        results = hybrid_matcher.match(
            "Amoxiclav", "625", "Tablet"
        )
        assert results
        med = results[0]["medicine"]
        assert med["strength"] == "500mg + 125mg", (
            f"Expected '500mg + 125mg' from DB, got '{med['strength']}'"
        )
    def test_confidence_labels_follow_thresholds(
        self, hybrid_matcher: HybridMatcher
    ):
        from config import settings
        results = hybrid_matcher.match(
            "Amoxiclav", "625", "Tablet"
        )
        for r in results:
            score = r["similarity_percentage"]
            label = r["confidence"]
            if score >= settings.HIGH_CONFIDENCE:
                assert label == "High"
            elif score >= settings.MEDIUM_CONFIDENCE:
                assert label == "Medium"
            elif score >= settings.LOW_CONFIDENCE:
                assert label == "Low"
            else:
                assert label == "Very Low"
class TestCombinationProducts:
    def test_not_split_in_ner(self, ner: MedicineNER):
        r = ner.extract("Amoxiclav 625 Tab BD x 5 days")
        assert len(r) == 1
        assert r[0].brand_name == "Amoxiclav"
    def test_db_generic_has_plus(self):
        med = next(m for m in DB if m["id"] == "MED001")
        assert "+" in med["generic_name"]
    def test_db_strength_has_plus(self):
        med = next(m for m in DB if m["id"] == "MED001")
        assert "+" in med["strength"]
    def test_combination_guard_preserves_entry(self):
        guard = CombinationGuard()
        candidates = [
            {
                "medicine": DB[0],
                "similarity_percentage": 95.0,
                "confidence": "High",
                "score_details": {},
            }
        ]
        result = guard.enforce(candidates, "Amoxiclav")
        assert len(result) == 1
        assert result[0]["medicine"]["is_combination"] is True
        assert result[0]["medicine"]["id"] == "MED001"
class TestOutputSchema:
    def test_structured_data_has_no_strength_field(self):
        fields = set(StructuredData.model_fields.keys())
        assert "strength" not in fields, (
            "VIOLATION: StructuredData has a strength field. "
            "Strength must come from the database only."
        )
    def test_structured_data_has_required_fields(self):
        fields = set(StructuredData.model_fields.keys())
        for required in [
            "brand_name",
            "brand_variant",
            "form",
            "frequency",
            "frequency_per_day",
            "duration",
            "duration_days",
        ]:
            assert required in fields, (
                f"StructuredData missing field: '{required}'"
            )
    def test_matched_medicine_has_strength_field(self):
        fields = set(MatchedMedicine.model_fields.keys())
        assert "strength" in fields
    def test_matched_medicine_has_all_required_fields(self):
        fields = set(MatchedMedicine.model_fields.keys())
        for required in [
            "id",
            "brand_name",
            "generic_name",
            "strength",
            "form",
            "is_combination",
            "similarity_percentage",
            "confidence",
            "score_details",
        ]:
            assert required in fields, (
                f"MatchedMedicine missing field: '{required}'"
            )
    def test_extracted_medicine_has_no_strength_attribute(self):
        m = ExtractedMedicine(raw_input="test")
        assert "strength" not in m.__slots__, (
            "ExtractedMedicine must not have a strength slot"
        )
        assert not hasattr(m, "strength")
    def test_confidence_enum_values(self):
        assert ConfidenceLevel.HIGH.value == "High"
        assert ConfidenceLevel.MEDIUM.value == "Medium"
        assert ConfidenceLevel.LOW.value == "Low"
        assert ConfidenceLevel.VERY_LOW.value == "Very Low"
class TestValidatorSafety:
    def test_no_candidates_returns_invalid(
        self, validator: MedicineValidator
    ):
        extracted = ExtractedMedicine(raw_input="Unknown")
        _, info = validator.validate(extracted, [])
        assert not info.is_valid
        assert len(info.errors) > 0
    def test_low_score_rejected(self, validator: MedicineValidator):
        extracted = ExtractedMedicine(
            raw_input="Unknown Drug",
            brand_name="Unknown Drug",
        )
        candidates = [
            {
                "medicine": DB[0],
                "similarity_percentage": 20.0,
                "confidence": "Very Low",
                "score_details": {},
            }
        ]
        best, info = validator.validate(extracted, candidates)
        assert not info.is_valid
        assert best is None
    def test_valid_match_passes(self, validator: MedicineValidator):
        extracted = ExtractedMedicine(
            raw_input="Amoxiclav 625 Tab",
            brand_name="Amoxiclav",
            brand_variant="625",
            form="Tablet",
        )
        candidates = [
            {
                "medicine": DB[0],
                "similarity_percentage": 92.0,
                "confidence": "High",
                "score_details": {},
            }
        ]
        best, info = validator.validate(extracted, candidates)
        assert info.is_valid
        assert best is not None
    def test_variant_mismatch_is_warning_not_error(
        self, validator: MedicineValidator
    ):
        extracted = ExtractedMedicine(
            raw_input="Amoxiclav 625 Tab",
            brand_name="Amoxiclav",
            brand_variant="625",
        )
        candidates = [
            {
                "medicine": DB[1],
                "similarity_percentage": 55.0,
                "confidence": "Medium",
                "score_details": {},
            }
        ]
        best, info = validator.validate(extracted, candidates)
        assert info.is_valid is True
        assert len(info.warnings) > 0
        assert len(info.errors) == 0
class TestMasterIntegration:
    def test_exact_hackathon_output(
        self,
        ner: MedicineNER,
        hybrid_matcher: HybridMatcher,
        validator: MedicineValidator,
    ):
        results = ner.extract("Amoxiclav 625 Tab BD x 5 days")
        assert len(results) == 1
        m = results[0]
        assert m.brand_name == "Amoxiclav"
        assert m.brand_variant == "625"
        assert m.form == "Tablet"
        assert m.frequency_per_day == 2
        assert m.duration_days == 5
        assert not hasattr(m, "strength") or m.strength is None
        candidates = hybrid_matcher.match(
            m.brand_name, m.brand_variant, m.form, top_k=5
        )
        assert candidates
        top = candidates[0]
        best, info = validator.validate(m, candidates)
        assert info.is_valid
        assert best is not None
        med = best["medicine"]
        assert med["id"] == "MED001"
        assert med["brand_name"] == "Amoxiclav 625"
        assert med["generic_name"] == "Amoxicillin + Clavulanic Acid"
        assert med["strength"] == "500mg + 125mg"
        assert med["form"] == "Tablet"
        assert med["is_combination"] is True
        assert best["similarity_percentage"] >= 85.0
        assert best["confidence"] == "High"
        print("\n" + "=" * 60)
        print("✅  HACKATHON REQUIRED OUTPUT VERIFIED")
        print("=" * 60)
        print(f"  brand_name:        {m.brand_name!r}")
        print(f"  brand_variant:     {m.brand_variant!r}")
        print(f"  form:              {m.form!r}")
        print(f"  frequency_per_day: {m.frequency_per_day}")
        print(f"  duration_days:     {m.duration_days}")
        print(f"  strength (DB):     {med['strength']!r}")
        print(f"  matched_id:        {med['id']!r}")
        print(
            f"  similarity:        "
            f"{best['similarity_percentage']}%"
        )
        print(f"  confidence:        {best['confidence']!r}")
        print("=" * 60)
