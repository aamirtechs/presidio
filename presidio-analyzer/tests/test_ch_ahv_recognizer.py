"""Tests for Swiss AHV number recognizer."""

from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import ChAhvRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result
from tests.mocks import NlpEngineMock


@pytest.fixture(scope="module")
def recognizer():
    """Create a Swiss AHV number recognizer."""
    return ChAhvRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the Swiss AHV number entity type."""
    return ["CH_AHV"]


# Fixtures are synthetic numbers whose check digits were
# computed with the pinned EAN-13 mod 10 check, plus the
# published OECD example and the upstream Presidio docs
# sample. No fixture is a real person's number.
# 756.1234.5678.90 is deliberately NOT a valid fixture:
# its correct check digit is 7, not 0.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid AHV numbers, dotted form ---
        ("756.1234.5678.97", 1, (0, 16), 0.5),  # OECD example, check 7
        ("756.3026.0705.92", 1, (0, 16), 0.5),  # Presidio docs sample, check 2
        ("756.7051.3218.89", 1, (0, 16), 0.5),  # check 9
        ("756.3528.5051.96", 1, (0, 16), 0.5),  # check 6
        ("756.5269.0788.61", 1, (0, 16), 0.5),  # check 1
        ("756.3094.4270.90", 1, (0, 16), 0.5),  # check 0
        ("756.3104.9936.38", 1, (0, 16), 0.5),  # check 8
        ("756.9832.0107.39", 1, (0, 16), 0.5),  # check 9
        # --- Valid AHV numbers, plain and spaced forms ---
        ("7561234567897", 1, (0, 13), 0.5),
        ("7563026070592", 1, (0, 13), 0.5),
        ("756 1234 5678 97", 1, (0, 16), 0.5),
        # a number embedded in a sentence
        ("AHV number 756.1234.5678.97 on file", 1, (11, 27), 0.5),
        ("My AHV is 7561234567897", 1, (10, 23), 0.5),
        # a sentence period after the number does not block the match
        ("AHV number 756.1234.5678.97.", 1, (11, 27), 0.5),
        # --- Invalid: wrong check digit ---
        ("756.1234.5678.90", 0, (0, 0), 0),  # correct check is 7
        ("756.1234.5678.98", 0, (0, 0), 0),  # correct check is 7
        ("7561234567890", 0, (0, 0), 0),  # correct check is 7
        # --- Invalid: wrong prefix ---
        ("755.1234.5678.97", 0, (0, 0), 0),  # prefix 755, not 756
        ("7551234567897", 0, (0, 0), 0),  # prefix 755, not 756
        # --- Invalid: wrong lengths ---
        ("756123456789", 0, (0, 0), 0),  # 12 digits
        ("75612345678977", 0, (0, 0), 0),  # 14 digits
        ("756.1234.5678.9", 0, (0, 0), 0),  # dotted form, one digit short
        ("756.1234.5678.970", 0, (0, 0), 0),  # trailing digit
        # --- Lookalikes: same shape, but not an AHV number ---
        ("A7561234567897", 0, (0, 0), 0),  # a leading letter
        ("75612345678971", 0, (0, 0), 0),  # a trailing digit
        ("756-1234-5678-97", 0, (0, 0), 0),  # hyphenated form, not matched
        ("756.1234 5678.97", 0, (0, 0), 0),  # mixed separators, not matched
        ("75612345678", 0, (0, 0), 0),  # old 11 digit format, out of scope
        # fmt: on
    ],
)
def test_when_ahv_number_in_text_then_all_ids_found(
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
    """Both AHV numbers in one text are found."""
    results = recognizer.analyze("IDs: 756.1234.5678.97 and 7563026070592", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 21, 0.5)
    assert_result(results[1], entities[0], 26, 39, 0.5)


def test_check_digit(recognizer):
    """The check digit matches the published worked examples."""
    assert recognizer._check_digit("756123456789") == 7
    assert recognizer._check_digit("756302607059") == 2
    assert recognizer._check_digit("756705132188") == 9
    assert recognizer._check_digit("756352850519") == 6
    assert recognizer._check_digit("756526907886") == 1
    assert recognizer._check_digit("756309442709") == 0
    assert recognizer._check_digit("756310499363") == 8
    assert recognizer._check_digit("756983201073") == 9
    assert recognizer._check_digit("755123456789") == 8


def test_has_valid_checksum(recognizer):
    """The EAN-13 mod 10 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("7561234567897") is True
    assert recognizer._has_valid_checksum("7563026070592") is True
    assert recognizer._has_valid_checksum("7567051321889") is True
    assert recognizer._has_valid_checksum("7563528505196") is True
    assert recognizer._has_valid_checksum("7565269078861") is True
    assert recognizer._has_valid_checksum("7563094427090") is True
    assert recognizer._has_valid_checksum("7563104993638") is True
    assert recognizer._has_valid_checksum("7569832010739") is True
    assert recognizer._has_valid_checksum("7561234567890") is False
    assert recognizer._has_valid_checksum("7561234567898") is False
    assert recognizer._has_valid_checksum("7551234567897") is False
    # all same digit strings that pass the checksum are rejected
    # only by the guard, so the checksum itself accepts them
    assert recognizer._has_valid_checksum("0000000000000") is True
    assert recognizer._has_valid_checksum("2222222222222") is True
    assert recognizer._has_valid_checksum("4444444444444") is True
    # sequential runs that pass the checksum are rejected
    # only by the guard, so the checksum itself accepts them
    assert recognizer._has_valid_checksum("0123456789012") is True
    assert recognizer._has_valid_checksum("0987654321098") is True


def test_is_sequential(recognizer):
    """Sequential runs are detected, valid numbers are not."""
    assert recognizer._is_sequential("0123456789012") is True
    assert recognizer._is_sequential("2345678901234") is True
    assert recognizer._is_sequential("0987654321098") is True
    assert recognizer._is_sequential("8765432109876") is True
    assert recognizer._is_sequential("7561234567897") is False
    assert recognizer._is_sequential("7563026070592") is False
    assert recognizer._is_sequential("7567051321889") is False


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("756.1234.5678.97") is False
    assert recognizer.invalidate_result("756.3026.0705.92") is False
    assert recognizer.invalidate_result("756.7051.3218.89") is False
    assert recognizer.invalidate_result("756.3528.5051.96") is False
    assert recognizer.invalidate_result("756.5269.0788.61") is False
    assert recognizer.invalidate_result("756.3094.4270.90") is False
    assert recognizer.invalidate_result("756.3104.9936.38") is False
    assert recognizer.invalidate_result("756.9832.0107.39") is False
    assert recognizer.invalidate_result("7561234567897") is False
    assert recognizer.invalidate_result("7563026070592") is False
    assert recognizer.invalidate_result("756 1234 5678 97") is False
    assert recognizer.invalidate_result("756.1234.5678.90") is True
    assert recognizer.invalidate_result("756.1234.5678.98") is True
    assert recognizer.invalidate_result("755.1234.5678.97") is True
    assert recognizer.invalidate_result("756123456789") is True
    assert recognizer.invalidate_result("75612345678977") is True
    # all same digit strings that pass the checksum are rejected
    # only by the guard
    assert recognizer.invalidate_result("0000000000000") is True
    assert recognizer.invalidate_result("2222222222222") is True
    assert recognizer.invalidate_result("4444444444444") is True
    assert recognizer.invalidate_result("6666666666666") is True
    assert recognizer.invalidate_result("8888888888888") is True
    # sequential runs that pass the checksum are rejected
    # only by the guard
    assert recognizer.invalidate_result("0123456789012") is True
    assert recognizer.invalidate_result("0987654321098") is True
    assert recognizer.invalidate_result("2345678901234") is True
    assert recognizer.invalidate_result("8765432109876") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "de"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = ChAhvRecognizer(name="CustomChAhv")
    assert recognizer.name == "CustomChAhv"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(ChAhvRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(
        text="756.1234.5678.97", language="de", entities=["CH_AHV"]
    )
    with_context = analyzer.analyze(
        text="756.1234.5678.97",
        language="de",
        entities=["CH_AHV"],
        context=["ahv number"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check digit rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(ChAhvRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="ahv number 756.1234.5678.90",
        language="de",
        entities=["CH_AHV"],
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
            [], tokens, tokens_indices, lemmas, self, "de", []
        )

    def process_text(self, text, language):
        return self.nlp_artifacts


def test_bare_avs_context_word_placement():
    """Bare "avs" boosts a literal "avs" before the number, and nothing else.

    Context is prefix-only by default, so an "avs"
    after the number does not boost either.
    """
    registry = RecognizerRegistry()
    registry.add_recognizer(ChAhvRecognizer())

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "avs", "756.1234.5678.97"],
            [0, 3, 7],
            ["my", "avs", "756.1234.5678.97"],
        ),
    )
    results = analyzer.analyze(
        text="my avs 756.1234.5678.97", language="de", entities=["CH_AHV"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["756.1234.5678.97", "avs"],
            [0, 17],
            ["756.1234.5678.97", "avs"],
        ),
    )
    results = analyzer.analyze(
        text="756.1234.5678.97 avs", language="de", entities=["CH_AHV"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "ChAhvRecognizer"]
    assert len(entries) == 1, "ChAhvRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "ch"
    assert entry["enabled"] is False
    assert "de" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["de"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["ChAhvRecognizer"]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "CH_AHV" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["de"],
    )
    results = analyzer.analyze(
        text="Meine AHV-Nummer ist 756.1234.5678.97",
        language="de",
        entities=["CH_AHV"],
    )
    assert [result.entity_type for result in results] == ["CH_AHV"]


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
        entries = [r for r in recognizers if r.get("name") == "ChAhvRecognizer"]
        assert len(entries) == 1, f"ChAhvRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, f"ChAhvRecognizer enabled in {yaml_path}"
