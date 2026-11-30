"""Tests for China Resident Identity Card recognizer."""

import datetime
from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.predefined_recognizers import CnResidentIdRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result


@pytest.fixture(scope="module")
def recognizer():
    """Create a China Resident Identity Card recognizer."""
    return CnResidentIdRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the China Resident Identity Card entity type."""
    return ["CN_RESIDENT_ID"]


# Fixtures are synthetic numbers whose check codes were
# computed with the pinned ISO 7064 MOD 11-2 check.
# No fixture is a real person's number.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid Resident Identity Card numbers ---
        # synthetic numbers, check codes computed with the MOD 11-2 check
        ("11010519491231002X", 1, (0, 18), 0.5),  # female 1949-12-31, sum 167, check X
        ("34052419800101001X", 1, (0, 18), 0.5),  # male 1980-01-01, sum 189, check X
        ("360426199101010071", 1, (0, 18), 0.5),  # stdnum example, sum 231, check 1
        ("932682198501010017", 1, (0, 18), 0.5),  # foreigner form, sum 302, check 7
        ("310101200001010018", 1, (0, 18), 0.5),  # male 2000-01-01, Shanghai, sum 59
        ("440305199506150024", 1, (0, 18), 0.5),  # female 1995-06-15, sum 272
        ("650101198811110035", 1, (0, 18), 0.5),  # male 1988-11-11, Xinjiang, sum 216
        ("110105200002290048", 1, (0, 18), 0.5),  # male, leap day 2000-02-29, sum 136
        ("110105190001010052", 1, (0, 18), 0.5),  # year 1900 boundary, sum 76, check 2
        # a lowercase x check code is accepted
        ("11010519491231002x", 1, (0, 18), 0.5),
        ("34052419800101001x", 1, (0, 18), 0.5),
        # a number embedded in a sentence
        ("ID 11010519491231002X on file", 1, (3, 21), 0.5),
        ("ID 34052419800101001X", 1, (3, 21), 0.5),
        # a sentence period after the check code does not block the match
        ("ID 11010519491231002X.", 1, (3, 21), 0.5),
        # --- Invalid: wrong check code ---
        ("110101199003077734", 0, (0, 0), 0),  # DeepWiki example, computed check 1
        ("110105194912310021", 0, (0, 0), 0),
        ("340524198001010019", 0, (0, 0), 0),
        ("360426199101010072", 0, (0, 0), 0),
        ("932682198501010018", 0, (0, 0), 0),
        # --- Invalid: province prefix not in the known set ---
        ("100105199001010019", 0, (0, 0), 0),  # province 10
        ("16010519900101001X", 0, (0, 0), 0),  # province 16
        ("200105199001010012", 0, (0, 0), 0),  # province 20
        ("660105199001010018", 0, (0, 0), 0),  # province 66
        ("700105199001010010", 0, (0, 0), 0),  # province 70
        ("800105199001010014", 0, (0, 0), 0),  # province 80
        ("840105199001010011", 0, (0, 0), 0),  # province 84
        # --- Invalid: sequence code 000 ---
        ("110105199001010002", 0, (0, 0), 0),
        # --- Invalid: impossible birth date ---
        ("110105199032010013", 0, (0, 0), 0),  # day 32
        ("110105199902290013", 0, (0, 0), 0),  # 29 Feb 1999, not a leap year
        ("110105190002290017", 0, (0, 0), 0),  # 29 Feb 1900, century non-leap
        ("11010519900230001X", 0, (0, 0), 0),  # 30 Feb, impossible
        ("110105199013010018", 0, (0, 0), 0),  # month 13
        ("110105199000010019", 0, (0, 0), 0),  # day 00
        ("110105199001000015", 0, (0, 0), 0),  # month 00
        ("110105189912310015", 0, (0, 0), 0),  # year 1899, before 1900
        # --- Invalid: all digits identical ---
        ("666666666666666666", 0, (0, 0), 0),  # passes check, rejected as implausible
        ("111111111111111110", 0, (0, 0), 0),
        ("000000000000000000", 0, (0, 0), 0),
        # --- Invalid: fully sequential digit runs ---
        ("012345678901234560", 0, (0, 0), 0),  # passes check, rejected as sequential
        ("987654321098765434", 0, (0, 0), 0),
        # --- Invalid: wrong lengths ---
        ("11010519491231002", 0, (0, 0), 0),  # 17 characters
        ("11010519491231002XX", 0, (0, 0), 0),  # 19 characters
        # --- Lookalikes: same shape, but not a Resident Identity Card number ---
        ("111010519491231002X", 0, (0, 0), 0),  # a leading digit
        ("A11010519491231002X", 0, (0, 0), 0),  # a leading letter
        ("11010519491231002XA", 0, (0, 0), 0),  # a trailing letter
        ("110105 19491231 002X", 0, (0, 0), 0),  # spaced form, not matched
        ("110105-19491231-002X", 0, (0, 0), 0),  # dashed form, not matched
        # --- The old 15 digit form has no check code and is not matched ---
        ("110105491231002", 0, (0, 0), 0),
        # fmt: on
    ],
)
def test_when_resident_id_in_text_then_all_ids_found(
    text, expected_len, expected_position, expected_score, recognizer, entities
):
    """Test that the recognizer finds valid numbers and rejects invalid ones."""
    results = recognizer.analyze(text, entities)

    assert len(results) == expected_len
    if expected_len > 0:
        assert_result(
            results[0],
            entities[0],
            expected_position[0],
            expected_position[1],
            expected_score,
        )


def test_multiple_ids_positions(recognizer, entities):
    """Both Resident Identity Card numbers in one text are found."""
    results = recognizer.analyze(
        "IDs: 11010519491231002X and 34052419800101001X", entities
    )

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 23, 0.5)
    assert_result(results[1], entities[0], 28, 46, 0.5)


sequential_test_set = [
    ["01234567890123456", True],
    ["98765432109876543", True],
    ["12345678901234567", True],
    ["11010519491231002", False],
    ["34052419800101001", False],
]


@pytest.mark.parametrize("input_text, expected_output", sequential_test_set)
def test_is_sequential(input_text, expected_output):
    """Test the sequential run check used on the number digits."""
    assert CnResidentIdRecognizer._is_sequential(input_text) == expected_output


def test_check_code(recognizer):
    """The check code matches the published worked examples."""
    assert recognizer._check_code("11010519491231002") == "X"
    assert recognizer._check_code("34052419800101001") == "X"
    assert recognizer._check_code("36042619910101007") == "1"
    assert recognizer._check_code("93268219850101001") == "7"
    assert recognizer._check_code("31010120000101001") == "8"
    assert recognizer._check_code("44030519950615002") == "4"
    assert recognizer._check_code("65010119881111003") == "5"
    assert recognizer._check_code("11010520000229004") == "8"
    assert recognizer._check_code("11010519000101005") == "2"
    # every remainder maps to its check code
    assert recognizer._check_code("11010119900307773") == "1"


def test_has_valid_check_code(recognizer):
    """The MOD 11-2 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_check_code("11010519491231002X") is True
    assert recognizer._has_valid_check_code("34052419800101001X") is True
    assert recognizer._has_valid_check_code("360426199101010071") is True
    assert recognizer._has_valid_check_code("932682198501010017") is True
    assert recognizer._has_valid_check_code("310101200001010018") is True
    assert recognizer._has_valid_check_code("440305199506150024") is True
    assert recognizer._has_valid_check_code("650101198811110035") is True
    assert recognizer._has_valid_check_code("110105200002290048") is True
    # lowercase x is accepted
    assert recognizer._has_valid_check_code("11010519491231002x") is True
    assert recognizer._has_valid_check_code("110101199003077734") is False
    assert recognizer._has_valid_check_code("110105194912310021") is False
    assert recognizer._has_valid_check_code("340524198001010019") is False
    assert recognizer._has_valid_check_code("360426199101010072") is False
    assert recognizer._has_valid_check_code("932682198501010018") is False


def test_has_valid_birth_date(recognizer):
    """The birth date rule accepts real past dates and rejects the rest."""
    assert recognizer._has_valid_birth_date("11010519491231002X") is True
    assert recognizer._has_valid_birth_date("34052419800101001X") is True
    assert recognizer._has_valid_birth_date("110105200002290048") is True
    assert recognizer._has_valid_birth_date("110105190001010052") is True
    assert recognizer._has_valid_birth_date("110105199032010013") is False
    assert recognizer._has_valid_birth_date("110105199902290013") is False
    assert recognizer._has_valid_birth_date("110105190002290017") is False
    assert recognizer._has_valid_birth_date("11010519900230001X") is False
    assert recognizer._has_valid_birth_date("110105199013010018") is False
    assert recognizer._has_valid_birth_date("110105199000010019") is False
    assert recognizer._has_valid_birth_date("110105199001000015") is False
    assert recognizer._has_valid_birth_date("110105189912310015") is False


def test_future_birth_date_is_rejected(recognizer, entities):
    """A number with tomorrow as its birth date is never detected."""
    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    body = f"110105{tomorrow.year:04d}{tomorrow.month:02d}{tomorrow.day:02d}001"
    number = body + recognizer._check_code(body)
    assert recognizer.analyze(number, entities) == []


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("11010519491231002X") is False
    assert recognizer.invalidate_result("34052419800101001X") is False
    assert recognizer.invalidate_result("360426199101010071") is False
    assert recognizer.invalidate_result("932682198501010017") is False
    assert recognizer.invalidate_result("310101200001010018") is False
    assert recognizer.invalidate_result("11010519491231002x") is False
    assert recognizer.invalidate_result("110101199003077734") is True
    assert recognizer.invalidate_result("100105199001010019") is True
    assert recognizer.invalidate_result("16010519900101001X") is True
    assert recognizer.invalidate_result("200105199001010012") is True
    assert recognizer.invalidate_result("110105199001010002") is True
    assert recognizer.invalidate_result("110105199032010013") is True
    assert recognizer.invalidate_result("110105199902290013") is True
    assert recognizer.invalidate_result("110105189912310015") is True
    assert recognizer.invalidate_result("666666666666666666") is True
    assert recognizer.invalidate_result("111111111111111110") is True
    assert recognizer.invalidate_result("000000000000000000") is True
    assert recognizer.invalidate_result("012345678901234560") is True
    assert recognizer.invalidate_result("987654321098765434") is True
    assert recognizer.invalidate_result("11010519491231002") is True
    assert recognizer.invalidate_result("11010519491231002XX") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "en"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = CnResidentIdRecognizer(name="CustomCnResidentId")
    assert recognizer.name == "CustomCnResidentId"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(CnResidentIdRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(
        text="11010519491231002X", language="en", entities=["CN_RESIDENT_ID"]
    )
    with_context = analyzer.analyze(
        text="11010519491231002X",
        language="en",
        entities=["CN_RESIDENT_ID"],
        context=["resident identity card"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check code rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(CnResidentIdRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="resident identity card 110101199003077734",
        language="en",
        entities=["CN_RESIDENT_ID"],
    )
    assert results == []


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "CnResidentIdRecognizer"]
    assert len(entries) == 1, "CnResidentIdRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "cn"
    assert entry["enabled"] is False
    assert "en" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == [
        "CnResidentIdRecognizer"
    ]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "CN_RESIDENT_ID" in entities

    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)
    results = analyzer.analyze(
        text="My Resident Identity Card is 11010519491231002X",
        language="en",
        entities=["CN_RESIDENT_ID"],
    )
    assert [result.entity_type for result in results] == ["CN_RESIDENT_ID"]


def test_registered_disabled_in_subset_yamls():
    """Recognizer is listed with enabled false in the subset YAMLs."""
    analyzer_dir = Path(presidio_analyzer.__file__).parent
    repo_root = analyzer_dir.parents[1]
    yaml_paths = [
        analyzer_dir / "conf" / "slim.yaml",
        analyzer_dir / "conf" / "default_analyzer_full.yaml",
        repo_root / "e2e-tests" / "resources" / "test_ollama_enabled_recognizers.yaml",
    ]
    for yaml_path in yaml_paths:
        content = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        recognizers = content.get("recognizers")
        if recognizers is None:
            recognizers = content["recognizer_registry"]["recognizers"]
        entries = [r for r in recognizers if r.get("name") == "CnResidentIdRecognizer"]
        assert len(entries) == 1, f"CnResidentIdRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, (
            f"CnResidentIdRecognizer enabled in {yaml_path}"
        )
