"""Tests for Azerbaijan VÖEN recognizer."""

from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import AzVoenRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result
from tests.mocks import NlpEngineMock


@pytest.fixture(scope="module")
def recognizer():
    """Create an Azerbaijan VÖEN recognizer."""
    return AzVoenRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the Azerbaijan VÖEN entity type."""
    return ["AZ_VOEN"]


# Valid fixtures are real issued numbers: 1401555071 is the
# State Treasury Agency VÖEN (the python-stdnum doctest example
# and the LookupTax real example), and the 9900 and 1700 numbers
# are SOCAR entities from a MIRA credit report. 1401555072 is
# the same Treasury body with last digit 2, so it validates as
# a natural-person VÖEN. No fixture is a real person's number.
# 1234567801 is deliberately NOT a valid recognizer fixture:
# its first 8 digits are the ascending run 12345678, so the
# sequential guard rejects it, even though its checksum is
# correct (sum 165, 165 mod 11 is 0). It is used only as a
# checksum-only unit test below.
# 1525855852 and 1325678851 are deliberately NOT valid
# fixtures: they are the OECD sheet's own illustrations, not
# issued numbers, and both fail the check digit.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid VÖENs, real issued numbers ---
        ("1401555071", 1, (0, 10), 0.5),  # State Treasury Agency, check 7
        ("9900080151", 1, (0, 10), 0.5),  # SOCAR Ecology Department, check 5
        ("1700490591", 1, (0, 10), 0.5),  # SOCAR joint venture, check 9
        ("9900028391", 1, (0, 10), 0.5),  # SOCAR Geophysics, check 9
        ("9900009151", 1, (0, 10), 0.5),  # Baku Deepwater Jacket Plant, check 5
        ("9900065021", 1, (0, 10), 0.5),  # SOCAR branch, check 2
        ("9900004251", 1, (0, 10), 0.5),  # check 5
        ("9900016611", 1, (0, 10), 0.5),  # check 1
        # --- Valid VÖEN, natural person (last digit 2) ---
        ("1401555072", 1, (0, 10), 0.5),  # same body as 1401555071, check 7
        # a number embedded in a sentence
        ("VOEN number 1401555071 on file", 1, (12, 22), 0.5),
        ("My VOEN is 1401555071", 1, (11, 21), 0.5),
        # a sentence period after the number does not block the match
        ("VOEN number 1401555071.", 1, (12, 22), 0.5),
        # --- Invalid: wrong check digit ---
        ("1401555081", 0, (0, 0), 0),  # correct check is 7
        ("9900080161", 0, (0, 0), 0),  # correct check is 5
        # --- Invalid: remainder 10, no valid check digit ---
        ("1401555171", 0, (0, 0), 0),  # sum 87, 87 mod 11 is 10
        # --- Invalid: last digit is not 1 or 2 ---
        ("1401555070", 0, (0, 0), 0),  # check digit itself is correct
        ("1401555073", 0, (0, 0), 0),
        ("1401555079", 0, (0, 0), 0),
        # --- Invalid: OECD illustrations, not issued numbers ---
        ("1525855852", 0, (0, 0), 0),  # sum 155, correct check 1, actual 5
        ("1325678851", 0, (0, 0), 0),  # sum 178, correct check 2, actual 5
        # --- Invalid: sequential body, rejected only by the guard ---
        ("1234567801", 0, (0, 0), 0),  # halpii example, checksum correct
        ("0123456781", 0, (0, 0), 0),  # ascending body, checksum correct
        ("2345678931", 0, (0, 0), 0),  # ascending body, checksum correct
        ("9876543281", 0, (0, 0), 0),  # descending body, checksum correct
        ("8765432151", 0, (0, 0), 0),  # descending body, checksum correct
        ("7654321021", 0, (0, 0), 0),  # descending body, checksum correct
        # --- Invalid: wrong lengths, no 9 digit padding ---
        ("140155507", 0, (0, 0), 0),  # 9 digits
        ("14015550711", 0, (0, 0), 0),  # 11 digits
        # --- Lookalikes: same shape, but not a VÖEN ---
        ("A1401555071", 0, (0, 0), 0),  # a leading letter
        ("1401555071x", 0, (0, 0), 0),  # a trailing letter
        ("1401-5550-71", 0, (0, 0), 0),  # hyphenated form, not matched
        ("1401 5550 71", 0, (0, 0), 0),  # spaced form, not matched
        # fmt: on
    ],
)
def test_when_voen_in_text_then_all_ids_found(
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
    """Both VÖENs in one text are found."""
    results = recognizer.analyze("IDs: 1401555071 and 9900080151", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 15, 0.5)
    assert_result(results[1], entities[0], 20, 30, 0.5)


def test_check_digit(recognizer):
    """The check digit matches the published worked examples."""
    assert recognizer._check_digit("14015550") == 7
    assert recognizer._check_digit("99000801") == 5
    assert recognizer._check_digit("17004905") == 9
    assert recognizer._check_digit("99000283") == 9
    assert recognizer._check_digit("99000091") == 5
    assert recognizer._check_digit("99000650") == 2
    assert recognizer._check_digit("99000042") == 5
    assert recognizer._check_digit("99000166") == 1
    assert recognizer._check_digit("12345678") == 0
    # a remainder of 10 means the body has no valid check digit
    assert recognizer._check_digit("14015551") == 10


def test_has_valid_checksum(recognizer):
    """The weighted sum mod 11 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("1401555071") is True
    assert recognizer._has_valid_checksum("9900080151") is True
    assert recognizer._has_valid_checksum("1700490591") is True
    assert recognizer._has_valid_checksum("9900028391") is True
    assert recognizer._has_valid_checksum("9900009151") is True
    assert recognizer._has_valid_checksum("9900065021") is True
    assert recognizer._has_valid_checksum("9900004251") is True
    assert recognizer._has_valid_checksum("9900016611") is True
    assert recognizer._has_valid_checksum("1401555072") is True
    # the halpii constructed example passes the checksum itself;
    # only the sequential guard rejects it at recognizer level
    assert recognizer._has_valid_checksum("1234567801") is True
    assert recognizer._has_valid_checksum("1401555081") is False
    assert recognizer._has_valid_checksum("9900080161") is False
    # a remainder of 10 can never equal a single digit
    assert recognizer._has_valid_checksum("1401555171") is False
    # the last digit is checked separately, so the checksum itself
    # accepts 1401555070 even though the recognizer rejects it
    assert recognizer._has_valid_checksum("1401555070") is True
    # the OECD illustrations fail the check
    assert recognizer._has_valid_checksum("1525855852") is False
    assert recognizer._has_valid_checksum("1325678851") is False
    # sequential bodies that pass the checksum are rejected
    # only by the guard, so the checksum itself accepts them
    assert recognizer._has_valid_checksum("0123456781") is True
    assert recognizer._has_valid_checksum("9876543281") is True


def test_is_sequential(recognizer):
    """Sequential runs are detected, valid numbers are not."""
    assert recognizer._is_sequential("01234567") is True
    assert recognizer._is_sequential("12345678") is True
    assert recognizer._is_sequential("23456789") is True
    assert recognizer._is_sequential("98765432") is True
    assert recognizer._is_sequential("87654321") is True
    assert recognizer._is_sequential("76543210") is True
    assert recognizer._is_sequential("14015550") is False
    assert recognizer._is_sequential("99000801") is False
    assert recognizer._is_sequential("17004905") is False


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("1401555071") is False
    assert recognizer.invalidate_result("9900080151") is False
    assert recognizer.invalidate_result("1700490591") is False
    assert recognizer.invalidate_result("9900028391") is False
    assert recognizer.invalidate_result("9900009151") is False
    assert recognizer.invalidate_result("9900065021") is False
    assert recognizer.invalidate_result("9900004251") is False
    assert recognizer.invalidate_result("9900016611") is False
    # natural persons (last digit 2) are accepted too
    assert recognizer.invalidate_result("1401555072") is False
    assert recognizer.invalidate_result("1401555081") is True
    assert recognizer.invalidate_result("9900080161") is True
    assert recognizer.invalidate_result("1401555171") is True
    assert recognizer.invalidate_result("1401555070") is True
    assert recognizer.invalidate_result("1401555073") is True
    assert recognizer.invalidate_result("1525855852") is True
    assert recognizer.invalidate_result("1325678851") is True
    assert recognizer.invalidate_result("140155507") is True
    assert recognizer.invalidate_result("14015550711") is True
    # all same digit strings are rejected by the guard
    assert recognizer.invalidate_result("1111111111") is True
    assert recognizer.invalidate_result("2222222222") is True
    # sequential bodies that pass the checksum are rejected
    # only by the guard
    assert recognizer.invalidate_result("1234567801") is True
    assert recognizer.invalidate_result("0123456781") is True
    assert recognizer.invalidate_result("2345678931") is True
    assert recognizer.invalidate_result("9876543281") is True
    assert recognizer.invalidate_result("8765432151") is True
    assert recognizer.invalidate_result("7654321021") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "en"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = AzVoenRecognizer(name="CustomAzVoen")
    assert recognizer.name == "CustomAzVoen"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(AzVoenRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(text="1401555071", language="en", entities=["AZ_VOEN"])
    with_context = analyzer.analyze(
        text="1401555071",
        language="en",
        entities=["AZ_VOEN"],
        context=["voen number"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check digit rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(AzVoenRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="voen number 1401555081",
        language="en",
        entities=["AZ_VOEN"],
    )
    assert results == []


class _ArtifactsNlpEngine(NlpEngineMock):
    """An NLP engine returning hand-built artifacts with spaCy-style lemmas.

    The shared mock engine returns empty artifacts, so in-text
    context cannot be tested through it. This engine returns
    the tokens, indices and lemmas it is built with.
    """

    def __init__(self, tokens, tokens_indices, lemmas):
        super().__init__()
        self.nlp_artifacts = NlpArtifacts(
            [], tokens, tokens_indices, lemmas, self, "en", []
        )

    def process_text(self, text, language):
        return self.nlp_artifacts


def test_bare_voen_context_word_placement():
    """Bare "voen" boosts a literal "voen" before the number, and nothing else.

    Context matching works on lemmas. "oven" does not
    contain "voen" as a substring, so a nearby "oven"
    does not boost. Context is prefix-only by default,
    so a "voen" after the number does not boost either.
    """
    registry = RecognizerRegistry()
    registry.add_recognizer(AzVoenRecognizer())

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "oven", "1401555071"], [0, 3, 8], ["my", "oven", "1401555071"]
        ),
    )
    results = analyzer.analyze(
        text="my oven 1401555071", language="en", entities=["AZ_VOEN"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "voen", "1401555071"], [0, 3, 8], ["my", "voen", "1401555071"]
        ),
    )
    results = analyzer.analyze(
        text="my voen 1401555071", language="en", entities=["AZ_VOEN"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["1401555071", "voen"], [0, 11], ["1401555071", "voen"]
        ),
    )
    results = analyzer.analyze(
        text="1401555071 voen", language="en", entities=["AZ_VOEN"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "AzVoenRecognizer"]
    assert len(entries) == 1, "AzVoenRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "az"
    assert entry["enabled"] is False
    assert "en" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["AzVoenRecognizer"]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "AZ_VOEN" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["en"],
    )
    results = analyzer.analyze(
        text="My VOEN is 1401555071",
        language="en",
        entities=["AZ_VOEN"],
    )
    assert [result.entity_type for result in results] == ["AZ_VOEN"]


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
        entries = [r for r in recognizers if r.get("name") == "AzVoenRecognizer"]
        assert len(entries) == 1, f"AzVoenRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, (
            f"AzVoenRecognizer enabled in {yaml_path}"
        )
