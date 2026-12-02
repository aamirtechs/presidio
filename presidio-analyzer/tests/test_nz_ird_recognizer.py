"""Tests for New Zealand IRD number recognizer."""

from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.predefined_recognizers import NzIrdRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result


@pytest.fixture(scope="module")
def recognizer():
    """Create a New Zealand IRD number recognizer."""
    return NzIrdRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the New Zealand IRD number entity type."""
    return ["NZ_IRD"]


# Fixtures are synthetic numbers whose check digits were
# computed with the pinned two-stage mod 11 check, plus
# the published examples from Inland Revenue and from
# the python-stdnum docstring. No fixture is a real
# person's number.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid IRD numbers ---
        # synthetic numbers, check digits computed with the mod 11 check
        ("49091850", 1, (0, 8), 0.5),  # Inland Revenue example, check 0
        ("136410132", 1, (0, 9), 0.5),  # Inland Revenue example, check 2
        ("49098576", 1, (0, 8), 0.5),  # python-stdnum example, check 6
        ("150000009", 1, (0, 9), 0.5),  # above the old 150M cap, check 9
        ("199999990", 1, (0, 9), 0.5),  # near the 200M cap, check 0
        ("10000009", 1, (0, 8), 0.5),  # low end of the range, check 9
        ("049091850", 1, (0, 9), 0.5),  # 9 digit padded form of 49091850
        ("010000009", 1, (0, 9), 0.5),  # 9 digit padded form of 10000009
        # a number embedded in a sentence
        ("IRD number 49091850 on file", 1, (11, 19), 0.5),
        ("My IRD number is 49091850", 1, (17, 25), 0.5),
        # a sentence period after the number does not block the match
        ("IRD number 49091850.", 1, (11, 19), 0.5),
        # --- Invalid: wrong check digit ---
        ("136410133", 0, (0, 0), 0),  # correct check is 2
        ("49091851", 0, (0, 0), 0),  # correct check is 0
        ("10000008", 0, (0, 0), 0),  # correct check is 9
        ("150000008", 0, (0, 0), 0),  # correct check is 9
        ("199999991", 0, (0, 0), 0),  # correct check is 0
        ("049091851", 0, (0, 0), 0),  # correct check is 0
        # --- Invalid: outside the issued range, check digit correct ---
        ("200000005", 0, (0, 0), 0),  # just above the 200M cap, check 5
        ("213000004", 0, (0, 0), 0),  # above the cap, check 4
        ("300000002", 0, (0, 0), 0),  # above the cap, check 2
        ("001234560", 0, (0, 0), 0),  # below the 10M floor, check 0
        # --- Invalid: no valid check digit exists for this body ---
        ("138401910", 0, (0, 0), 0),  # both weight passes give 10
        # --- Invalid: all digits identical ---
        ("00000000", 0, (0, 0), 0),
        ("11111111", 0, (0, 0), 0),
        ("88888888", 0, (0, 0), 0),
        ("000000000", 0, (0, 0), 0),
        # 111111111 passes the range and the check digit, so only
        # the all same digit rule rejects it
        ("111111111", 0, (0, 0), 0),
        ("222222222", 0, (0, 0), 0),
        ("999999999", 0, (0, 0), 0),
        # --- Invalid: fully sequential digit runs ---
        ("01234567", 0, (0, 0), 0),
        ("12345678", 0, (0, 0), 0),
        ("98765432", 0, (0, 0), 0),
        # 87654321 passes the range and the check digit, so only
        # the sequential rule rejects it
        ("87654321", 0, (0, 0), 0),
        ("012345678", 0, (0, 0), 0),
        ("123456789", 0, (0, 0), 0),
        ("987654321", 0, (0, 0), 0),
        ("876543210", 0, (0, 0), 0),
        # --- Invalid: wrong lengths ---
        ("4909185", 0, (0, 0), 0),  # 7 digits
        ("4909185001", 0, (0, 0), 0),  # 10 digits
        # --- Lookalikes: same shape, but not an IRD number ---
        ("0490918500", 0, (0, 0), 0),  # a leading zero on a 9 digit number
        ("A49091850", 0, (0, 0), 0),  # a leading letter
        ("49091850A", 0, (0, 0), 0),  # a trailing letter
        ("49-091-850", 0, (0, 0), 0),  # grouped form, not matched
        ("136-410-132", 0, (0, 0), 0),  # grouped form, not matched
        ("49 091 850", 0, (0, 0), 0),  # spaced form, not matched
        # fmt: on
    ],
)
def test_when_ird_number_in_text_then_all_ids_found(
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
    """Both IRD numbers in one text are found."""
    results = recognizer.analyze("IDs: 49091850 and 136410132", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 13, 0.5)
    assert_result(results[1], entities[0], 18, 27, 0.5)


sequential_test_set = [
    ["01234567", True],
    ["98765432", True],
    ["123456789", True],
    ["49091850", False],
    ["136410132", False],
]


@pytest.mark.parametrize("input_text, expected_output", sequential_test_set)
def test_is_sequential(input_text, expected_output):
    """Test the sequential run check used on the number digits."""
    assert NzIrdRecognizer._is_sequential(input_text) == expected_output


def test_check_digit(recognizer):
    """The check digit matches the published worked examples."""
    assert recognizer._check_digit("4909185") == "0"
    assert recognizer._check_digit("13641013") == "2"
    assert recognizer._check_digit("4909857") == "6"
    assert recognizer._check_digit("15000000") == "9"
    assert recognizer._check_digit("19999999") == "0"
    assert recognizer._check_digit("1000000") == "9"
    assert recognizer._check_digit("04909185") == "0"
    assert recognizer._check_digit("08765432") == "1"
    assert recognizer._check_digit("12345678") == "5"
    assert recognizer._check_digit("20000000") == "5"
    assert recognizer._check_digit("21300000") == "4"
    assert recognizer._check_digit("30000000") == "2"
    assert recognizer._check_digit("00123456") == "0"
    assert recognizer._check_digit("11111111") == "1"
    assert recognizer._check_digit("8765432") == "1"
    assert recognizer._check_digit("13840191") is None


def test_has_valid_checksum(recognizer):
    """The mod 11 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("49091850") is True
    assert recognizer._has_valid_checksum("136410132") is True
    assert recognizer._has_valid_checksum("49098576") is True
    assert recognizer._has_valid_checksum("150000009") is True
    assert recognizer._has_valid_checksum("199999990") is True
    assert recognizer._has_valid_checksum("049091850") is True
    assert recognizer._has_valid_checksum("136410133") is False
    assert recognizer._has_valid_checksum("49091851") is False
    assert recognizer._has_valid_checksum("200000005") is True
    assert recognizer._has_valid_checksum("213000004") is True
    assert recognizer._has_valid_checksum("138401910") is False


def test_has_valid_range(recognizer):
    """The range rule accepts issued numbers and rejects the rest."""
    assert recognizer._has_valid_range("49091850") is True
    assert recognizer._has_valid_range("136410132") is True
    assert recognizer._has_valid_range("150000009") is True
    assert recognizer._has_valid_range("199999990") is True
    assert recognizer._has_valid_range("049091850") is True
    assert recognizer._has_valid_range("010000009") is True
    assert recognizer._has_valid_range("200000005") is False
    assert recognizer._has_valid_range("213000004") is False
    assert recognizer._has_valid_range("300000002") is False
    assert recognizer._has_valid_range("001234560") is False
    assert recognizer._has_valid_range("00000000") is False
    assert recognizer._has_valid_range("01234567") is False


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("49091850") is False
    assert recognizer.invalidate_result("136410132") is False
    assert recognizer.invalidate_result("49098576") is False
    assert recognizer.invalidate_result("150000009") is False
    assert recognizer.invalidate_result("199999990") is False
    assert recognizer.invalidate_result("049091850") is False
    assert recognizer.invalidate_result("010000009") is False
    assert recognizer.invalidate_result("136410133") is True
    assert recognizer.invalidate_result("49091851") is True
    assert recognizer.invalidate_result("200000005") is True
    assert recognizer.invalidate_result("213000004") is True
    assert recognizer.invalidate_result("300000002") is True
    assert recognizer.invalidate_result("001234560") is True
    assert recognizer.invalidate_result("138401910") is True
    assert recognizer.invalidate_result("00000000") is True
    assert recognizer.invalidate_result("11111111") is True
    assert recognizer.invalidate_result("111111111") is True
    assert recognizer.invalidate_result("87654321") is True
    assert recognizer.invalidate_result("01234567") is True
    assert recognizer.invalidate_result("123456789") is True
    assert recognizer.invalidate_result("4909185") is True
    assert recognizer.invalidate_result("4909185001") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "en"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = NzIrdRecognizer(name="CustomNzIrd")
    assert recognizer.name == "CustomNzIrd"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(NzIrdRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(text="49091850", language="en", entities=["NZ_IRD"])
    with_context = analyzer.analyze(
        text="49091850",
        language="en",
        entities=["NZ_IRD"],
        context=["ird number"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check digit rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(NzIrdRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="ird number 49091851",
        language="en",
        entities=["NZ_IRD"],
    )
    assert results == []


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "NzIrdRecognizer"]
    assert len(entries) == 1, "NzIrdRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "nz"
    assert entry["enabled"] is False
    assert "en" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["NzIrdRecognizer"]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "NZ_IRD" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["en"],
    )
    results = analyzer.analyze(
        text="My IRD number is 49091850",
        language="en",
        entities=["NZ_IRD"],
    )
    assert [result.entity_type for result in results] == ["NZ_IRD"]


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
        entries = [r for r in recognizers if r.get("name") == "NzIrdRecognizer"]
        assert len(entries) == 1, f"NzIrdRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, f"NzIrdRecognizer enabled in {yaml_path}"
