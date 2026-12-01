"""Tests for Belgium National Register Number recognizer."""

import datetime
from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.predefined_recognizers import BeNationalIdRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result


@pytest.fixture(scope="module")
def recognizer():
    """Create a Belgium National Register Number recognizer."""
    return BeNationalIdRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the Belgium National Register Number entity type."""
    return ["BE_NATIONAL_ID"]


# Fixtures are synthetic numbers whose check numbers were
# computed with the pinned mod 97 check, plus the
# published examples from the National Register and
# from the python-stdnum docstring.
# No fixture is a real person's number.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid National Register Numbers ---
        # synthetic numbers, check numbers computed with the mod 97 check
        ("85073003328", 1, (0, 11), 0.5),  # male 1985-07-30, 1900s check 28
        ("42012205181", 1, (0, 11), 0.5),  # male 1942-01-22, 1900s check 81
        ("99123199940", 1, (0, 11), 0.5),  # male 1999-12-31, 1900s check 40
        ("75022812344", 1, (0, 11), 0.5),  # male 1975-02-28, 1900s check 44
        ("85010100214", 1, (0, 11), 0.5),  # female 1985-01-01, 1900s check 14
        ("01011000246", 1, (0, 11), 0.5),  # female 2001-01-10, 2000s check 46
        ("17073003384", 1, (0, 11), 0.5),  # male 2017-07-30, 2000s check 84
        ("00010100105", 1, (0, 11), 0.5),  # male 2000-01-01, 2000s check 05
        # the century twin of 17073003384, valid only as 1917
        ("17073003355", 1, (0, 11), 0.5),  # male 1917-07-30, 1900s check 55
        # BIS numbers: 20 or 40 added to the month field
        ("85213003329", 1, (0, 11), 0.5),  # January, BIS +20, 1900s check 29
        ("85410103369", 1, (0, 11), 0.5),  # January, BIS +40, 1900s check 69
        ("85321203364", 1, (0, 11), 0.5),  # December, BIS +20, 1900s check 64
        # unknown date forms: day 00, and month and day 00
        ("85070003355", 1, (0, 11), 0.5),  # July 1985, day unknown, check 55
        ("85000003306", 1, (0, 11), 0.5),  # 1985, month and day unknown, check 06
        # leap day 29 February 2000, valid only in the 2000s
        ("00022900145", 1, (0, 11), 0.5),  # male 2000-02-29, 2000s check 45
        # a number embedded in a sentence
        ("ID 85073003328 on file", 1, (3, 14), 0.5),
        ("Rijksregisternummer 85073003328 on file", 1, (20, 31), 0.5),
        # a sentence period after the number does not block the match
        ("ID 85073003328.", 1, (3, 14), 0.5),
        # --- Invalid: wrong check number ---
        ("85073003327", 0, (0, 0), 0),  # correct check is 28
        ("42012205182", 0, (0, 0), 0),
        ("01011000247", 0, (0, 0), 0),
        ("17073003385", 0, (0, 0), 0),
        ("00010100106", 0, (0, 0), 0),
        # --- Invalid: sequence number 000 ---
        ("85073000061", 0, (0, 0), 0),  # correct check, only the sequence rejects it
        # --- Invalid: month field outside the allowed sets ---
        ("85133003370", 0, (0, 0), 0),  # month 13, correct check
        ("85203003322", 0, (0, 0), 0),  # month 20, correct check
        ("85533003359", 0, (0, 0), 0),  # month 53, correct check
        ("85001503341", 0, (0, 0), 0),  # month 00 with day 15, correct check
        # --- Invalid: impossible birth date ---
        ("85023003390", 0, (0, 0), 0),  # 30 Feb 1985, correct check, stdnum accepts it
        ("85073203365", 0, (0, 0), 0),  # day 32, correct check
        ("00022900116", 0, (0, 0), 0),  # 29 Feb 1900, not a leap year, correct check
        # --- Invalid: birth date in the future ---
        # 31 December 2027 with the 2000s check only: the 1900s check is 76
        ("27123103308", 0, (0, 0), 0),
        # --- Invalid: all digits identical ---
        ("00000000000", 0, (0, 0), 0),
        ("11111111111", 0, (0, 0), 0),
        ("88888888888", 0, (0, 0), 0),
        # --- Invalid: fully sequential digit runs ---
        ("01234567890", 0, (0, 0), 0),
        ("12345678901", 0, (0, 0), 0),
        ("98765432109", 0, (0, 0), 0),
        ("87654321098", 0, (0, 0), 0),
        # --- Invalid: wrong lengths ---
        ("8507300332", 0, (0, 0), 0),  # 10 digits
        ("850730033288", 0, (0, 0), 0),  # 12 digits
        # --- Lookalikes: same shape, but not a National Register Number ---
        ("185073003328", 0, (0, 0), 0),  # a leading digit
        ("A85073003328", 0, (0, 0), 0),  # a leading letter
        ("85073003328A", 0, (0, 0), 0),  # a trailing letter
        ("850730 03328", 0, (0, 0), 0),  # spaced form, not matched
        ("850730-03328", 0, (0, 0), 0),  # dashed form, not matched
        ("85.07.30-033.28", 0, (0, 0), 0),  # written form, not matched
        # fmt: on
    ],
)
def test_when_national_id_in_text_then_all_ids_found(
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
    """Both National Register Numbers in one text are found."""
    results = recognizer.analyze("IDs: 85073003328 and 42012205181", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 16, 0.5)
    assert_result(results[1], entities[0], 21, 32, 0.5)


sequential_test_set = [
    ["01234567890", True],
    ["98765432109", True],
    ["12345678901", True],
    ["85073003328", False],
    ["42012205181", False],
]


@pytest.mark.parametrize("input_text, expected_output", sequential_test_set)
def test_is_sequential(input_text, expected_output):
    """Test the sequential run check used on the number digits."""
    assert BeNationalIdRecognizer._is_sequential(input_text) == expected_output


def test_check_number(recognizer):
    """The check number matches the published worked examples."""
    assert recognizer._check_number("850730033", 1900) == "28"
    assert recognizer._check_number("420122051", 1900) == "81"
    assert recognizer._check_number("991231999", 1900) == "40"
    assert recognizer._check_number("750228123", 1900) == "44"
    assert recognizer._check_number("850101002", 1900) == "14"
    assert recognizer._check_number("010110002", 2000) == "46"
    assert recognizer._check_number("010110002", 1900) == "17"
    assert recognizer._check_number("170730033", 2000) == "84"
    assert recognizer._check_number("170730033", 1900) == "55"
    assert recognizer._check_number("000101001", 2000) == "05"
    assert recognizer._check_number("000101001", 1900) == "73"
    assert recognizer._check_number("852130033", 1900) == "29"
    assert recognizer._check_number("850000033", 1900) == "06"
    assert recognizer._check_number("000229001", 2000) == "45"
    assert recognizer._check_number("000229001", 1900) == "16"


def test_has_valid_checksum(recognizer):
    """The mod 97 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("85073003328", 1900) is True
    assert recognizer._has_valid_checksum("42012205181", 1900) is True
    assert recognizer._has_valid_checksum("01011000246", 2000) is True
    assert recognizer._has_valid_checksum("01011000246", 1900) is False
    assert recognizer._has_valid_checksum("17073003384", 2000) is True
    assert recognizer._has_valid_checksum("17073003384", 1900) is False
    assert recognizer._has_valid_checksum("17073003355", 1900) is True
    assert recognizer._has_valid_checksum("17073003355", 2000) is False
    assert recognizer._has_valid_checksum("00010100105", 2000) is True
    assert recognizer._has_valid_checksum("85073003327", 1900) is False
    assert recognizer._has_valid_checksum("85073003327", 2000) is False


def test_has_valid_birth_date(recognizer):
    """The birth date rule accepts real past dates and rejects the rest."""
    assert recognizer._has_valid_birth_date("85073003328", 1900) is True
    assert recognizer._has_valid_birth_date("85073003328", 2000) is False
    assert recognizer._has_valid_birth_date("42012205181", 1900) is True
    assert recognizer._has_valid_birth_date("00022900145", 2000) is True
    assert recognizer._has_valid_birth_date("00022900145", 1900) is False
    assert recognizer._has_valid_birth_date("85023003390", 1900) is False
    assert recognizer._has_valid_birth_date("85023003390", 2000) is False
    assert recognizer._has_valid_birth_date("85073203365", 1900) is False
    assert recognizer._has_valid_birth_date("85070003355", 1900) is True
    assert recognizer._has_valid_birth_date("85000003306", 1900) is True
    assert recognizer._has_valid_birth_date("85000003306", 2000) is True
    assert recognizer._has_valid_birth_date("27123103308", 1900) is True
    assert recognizer._has_valid_birth_date("27123103308", 2000) is False


def test_has_valid_month_field(recognizer):
    """The month field rule accepts normal, BIS and unknown forms only."""
    assert recognizer._has_valid_month_field("85073003328") is True
    assert recognizer._has_valid_month_field("85213003329") is True
    assert recognizer._has_valid_month_field("85410103369") is True
    assert recognizer._has_valid_month_field("85321203364") is True
    assert recognizer._has_valid_month_field("85000003306") is True
    assert recognizer._has_valid_month_field("85133003370") is False
    assert recognizer._has_valid_month_field("85203003322") is False
    assert recognizer._has_valid_month_field("85533003359") is False
    assert recognizer._has_valid_month_field("85001503341") is False


def test_future_birth_date_is_rejected(recognizer, entities):
    """A number with tomorrow as its birth date is never detected."""
    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    body = f"{tomorrow.year % 100:02d}{tomorrow.month:02d}{tomorrow.day:02d}001"
    number = body + recognizer._check_number(body, 2000)
    assert recognizer.analyze(number, entities) == []


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("85073003328") is False
    assert recognizer.invalidate_result("42012205181") is False
    assert recognizer.invalidate_result("01011000246") is False
    assert recognizer.invalidate_result("17073003384") is False
    assert recognizer.invalidate_result("17073003355") is False
    assert recognizer.invalidate_result("85213003329") is False
    assert recognizer.invalidate_result("85000003306") is False
    assert recognizer.invalidate_result("00022900145") is False
    assert recognizer.invalidate_result("85073003327") is True
    assert recognizer.invalidate_result("85073000061") is True
    assert recognizer.invalidate_result("85133003370") is True
    assert recognizer.invalidate_result("85001503341") is True
    assert recognizer.invalidate_result("85023003390") is True
    assert recognizer.invalidate_result("00022900116") is True
    assert recognizer.invalidate_result("27123103308") is True
    assert recognizer.invalidate_result("00000000000") is True
    assert recognizer.invalidate_result("11111111111") is True
    assert recognizer.invalidate_result("88888888888") is True
    assert recognizer.invalidate_result("01234567890") is True
    assert recognizer.invalidate_result("98765432109") is True
    assert recognizer.invalidate_result("8507300332") is True
    assert recognizer.invalidate_result("850730033288") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "nl"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = BeNationalIdRecognizer(name="CustomBeNationalId")
    assert recognizer.name == "CustomBeNationalId"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(BeNationalIdRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(
        text="85073003328", language="nl", entities=["BE_NATIONAL_ID"]
    )
    with_context = analyzer.analyze(
        text="85073003328",
        language="nl",
        entities=["BE_NATIONAL_ID"],
        context=["rijksregisternummer"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check number rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(BeNationalIdRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="rijksregisternummer 85073003327",
        language="nl",
        entities=["BE_NATIONAL_ID"],
    )
    assert results == []


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "BeNationalIdRecognizer"]
    assert len(entries) == 1, "BeNationalIdRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "be"
    assert entry["enabled"] is False
    assert "nl" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["nl"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == [
        "BeNationalIdRecognizer"
    ]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "BE_NATIONAL_ID" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["nl"],
    )
    results = analyzer.analyze(
        text="Mijn rijksregisternummer is 85073003328",
        language="nl",
        entities=["BE_NATIONAL_ID"],
    )
    assert [result.entity_type for result in results] == ["BE_NATIONAL_ID"]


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
        entries = [r for r in recognizers if r.get("name") == "BeNationalIdRecognizer"]
        assert len(entries) == 1, f"BeNationalIdRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, (
            f"BeNationalIdRecognizer enabled in {yaml_path}"
        )
