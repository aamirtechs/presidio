"""Tests for Irish PPS number recognizer."""

from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import IePpsnRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result
from tests.mocks import NlpEngineMock


@pytest.fixture(scope="module")
def recognizer():
    """Create an Irish PPS number recognizer."""
    return IePpsnRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the Irish PPS number entity type."""
    return ["IE_PPSN"]


# Fixtures are synthetic numbers whose check letters were
# computed with the pinned mod 23 check, plus the
# published examples from python-stdnum and Revenue.
# No fixture is a real person's number.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid PPS numbers ---
        # synthetic numbers, check letters computed with the mod 23 check
        ("1234567FA", 1, (0, 9), 0.5),  # check F, second letter A
        ("6433435F", 1, (0, 8), 0.5),  # python-stdnum example, check F
        ("6433435FT", 1, (0, 9), 0.5),  # python-stdnum example, check F
        ("6433435FW", 1, (0, 9), 0.5),  # python-stdnum example, check F
        ("6433435OA", 1, (0, 9), 0.5),  # python-stdnum example, check O
        ("6433435IH", 1, (0, 9), 0.5),  # python-stdnum example, check I
        ("1234567TW", 1, (0, 9), 0.5),  # check T, second letter W
        ("1234577IA", 1, (0, 9), 0.5),  # check I, second letter A
        ("8473625E", 1, (0, 8), 0.5),  # check E
        ("1234567T", 1, (0, 8), 0.5),  # Revenue TRN example, check T
        ("1234567OB", 1, (0, 9), 0.5),  # check O, second letter B
        ("1234567WH", 1, (0, 9), 0.5),  # check W, second letter H
        # lower case letters match, the check runs on the upper case form
        ("1234567fa", 1, (0, 9), 0.5),
        ("6433435f", 1, (0, 8), 0.5),
        # a number embedded in a sentence
        ("PPS number 6433435F on file", 1, (11, 19), 0.5),
        ("My PPSN is 1234567FA", 1, (11, 20), 0.5),
        # a sentence period after the number does not block the match
        ("PPS number 6433435F.", 1, (11, 19), 0.5),
        # --- Invalid: wrong check letter ---
        ("6433435E", 0, (0, 0), 0),  # correct check is F
        ("6433435VH", 0, (0, 0), 0),  # correct check is I
        ("1234567TH", 0, (0, 0), 0),  # correct check is W, H triggers the 2013 check
        ("1234567FB", 0, (0, 0), 0),  # correct check is O
        ("8473625F", 0, (0, 0), 0),  # correct check is E
        # 6433435FA is invalid as a 9 character number (correct check is O),
        # and the 8 character pattern cannot match inside it either
        ("6433435FA", 0, (0, 0), 0),
        # --- Invalid: check letter outside A to W ---
        ("1234567X", 0, (0, 0), 0),
        ("1234567Y", 0, (0, 0), 0),
        ("1234567Z", 0, (0, 0), 0),
        # --- Invalid: second letter outside A, B, H, W, T, X ---
        ("1234567FC", 0, (0, 0), 0),
        ("1234567FG", 0, (0, 0), 0),
        # --- Invalid: all digits identical ---
        ("0000000W", 0, (0, 0), 0),
        ("1111111L", 0, (0, 0), 0),
        ("2222222A", 0, (0, 0), 0),
        ("9999999P", 0, (0, 0), 0),
        # 0000000IA and 1111111UA pass the checksum, so only
        # the all same digit rule rejects them
        ("0000000IA", 0, (0, 0), 0),
        ("1111111UA", 0, (0, 0), 0),
        # --- Invalid: wrong lengths ---
        ("6433435", 0, (0, 0), 0),  # 7 characters
        ("643343", 0, (0, 0), 0),  # 6 characters
        ("6433435FAA", 0, (0, 0), 0),  # 10 characters
        # --- Lookalikes: same shape, but not a PPS number ---
        ("A6433435F", 0, (0, 0), 0),  # a leading letter
        ("6433435F1", 0, (0, 0), 0),  # a trailing digit
        ("643-3435F", 0, (0, 0), 0),  # hyphenated form, not matched
        ("6433435 F", 0, (0, 0), 0),  # spaced form, not matched
        # fmt: on
    ],
)
def test_when_pps_number_in_text_then_all_ids_found(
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
    """Both PPS numbers in one text are found."""
    results = recognizer.analyze("IDs: 6433435F and 1234567FA", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 13, 0.5)
    assert_result(results[1], entities[0], 18, 27, 0.5)


def test_check_letter(recognizer):
    """The check letter matches the published worked examples."""
    assert recognizer._check_letter("1234567", "A") == "F"
    assert recognizer._check_letter("6433435") == "F"
    assert recognizer._check_letter("6433435", "T") == "F"
    assert recognizer._check_letter("6433435", "W") == "F"
    assert recognizer._check_letter("6433435", "X") == "F"
    assert recognizer._check_letter("6433435", "A") == "O"
    assert recognizer._check_letter("6433435", "B") == "A"
    assert recognizer._check_letter("6433435", "H") == "I"
    assert recognizer._check_letter("1234567", "W") == "T"
    assert recognizer._check_letter("1234567", "T") == "T"
    assert recognizer._check_letter("1234567", "X") == "T"
    assert recognizer._check_letter("1234577", "A") == "I"
    assert recognizer._check_letter("8473625") == "E"
    assert recognizer._check_letter("1234567", "B") == "O"
    assert recognizer._check_letter("1234567", "H") == "W"
    assert recognizer._check_letter("1234567") == "T"
    assert recognizer._check_letter("0000000") == "W"
    assert recognizer._check_letter("1111111") == "L"


def test_has_valid_checksum(recognizer):
    """The mod 23 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("1234567FA") is True
    assert recognizer._has_valid_checksum("6433435F") is True
    assert recognizer._has_valid_checksum("6433435FT") is True
    assert recognizer._has_valid_checksum("6433435FW") is True
    assert recognizer._has_valid_checksum("6433435OA") is True
    assert recognizer._has_valid_checksum("6433435IH") is True
    assert recognizer._has_valid_checksum("1234567TW") is True
    assert recognizer._has_valid_checksum("1234577IA") is True
    assert recognizer._has_valid_checksum("8473625E") is True
    assert recognizer._has_valid_checksum("1234567T") is True
    assert recognizer._has_valid_checksum("1234567OB") is True
    assert recognizer._has_valid_checksum("1234567WH") is True
    assert recognizer._has_valid_checksum("6433435E") is False
    assert recognizer._has_valid_checksum("6433435VH") is False
    assert recognizer._has_valid_checksum("1234567TH") is False
    assert recognizer._has_valid_checksum("1234567FB") is False
    assert recognizer._has_valid_checksum("0000000W") is True
    assert recognizer._has_valid_checksum("1111111L") is True
    assert recognizer._has_valid_checksum("0000000IA") is True
    assert recognizer._has_valid_checksum("1111111UA") is True


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("1234567FA") is False
    assert recognizer.invalidate_result("6433435F") is False
    assert recognizer.invalidate_result("6433435FT") is False
    assert recognizer.invalidate_result("6433435FW") is False
    assert recognizer.invalidate_result("6433435OA") is False
    assert recognizer.invalidate_result("6433435IH") is False
    assert recognizer.invalidate_result("1234567TW") is False
    assert recognizer.invalidate_result("1234577IA") is False
    assert recognizer.invalidate_result("8473625E") is False
    assert recognizer.invalidate_result("1234567T") is False
    assert recognizer.invalidate_result("1234567OB") is False
    assert recognizer.invalidate_result("1234567WH") is False
    assert recognizer.invalidate_result("1234567fa") is False
    assert recognizer.invalidate_result("6433435f") is False
    assert recognizer.invalidate_result("6433435E") is True
    assert recognizer.invalidate_result("6433435VH") is True
    assert recognizer.invalidate_result("1234567TH") is True
    assert recognizer.invalidate_result("1234567X") is True
    assert recognizer.invalidate_result("1234567FC") is True
    assert recognizer.invalidate_result("0000000W") is True
    assert recognizer.invalidate_result("1111111L") is True
    assert recognizer.invalidate_result("0000000IA") is True
    assert recognizer.invalidate_result("1111111UA") is True
    assert recognizer.invalidate_result("6433435") is True
    assert recognizer.invalidate_result("6433435FAA") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "en"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = IePpsnRecognizer(name="CustomIePpsn")
    assert recognizer.name == "CustomIePpsn"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(IePpsnRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(text="6433435F", language="en", entities=["IE_PPSN"])
    with_context = analyzer.analyze(
        text="6433435F",
        language="en",
        entities=["IE_PPSN"],
        context=["pps number"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check letter rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(IePpsnRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="pps number 6433435E",
        language="en",
        entities=["IE_PPSN"],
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


def test_bare_pps_context_word_placement():
    """Bare "pps" boosts a literal "pps" before the number, and nothing else.

    Context matching works on lemmas, and "apps" lemmatizes to
    "app", which does not contain "pps", so the bare word does
    not misfire on it. Context is prefix-only by default, so a
    "pps" after the number does not boost either.
    """
    registry = RecognizerRegistry()
    registry.add_recognizer(IePpsnRecognizer())

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "apps", "1234567T"], [0, 3, 8], ["my", "app", "1234567T"]
        ),
    )
    results = analyzer.analyze(
        text="my apps 1234567T", language="en", entities=["IE_PPSN"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "pps", "1234567T"], [0, 3, 7], ["my", "pps", "1234567T"]
        ),
    )
    results = analyzer.analyze(
        text="my pps 1234567T", language="en", entities=["IE_PPSN"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["1234567T", "pps"], [0, 9], ["1234567T", "pps"]
        ),
    )
    results = analyzer.analyze(text="1234567T pps", language="en", entities=["IE_PPSN"])
    assert len(results) == 1
    assert results[0].score == 0.5


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "IePpsnRecognizer"]
    assert len(entries) == 1, "IePpsnRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "ie"
    assert entry["enabled"] is False
    assert "en" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["IePpsnRecognizer"]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "IE_PPSN" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["en"],
    )
    results = analyzer.analyze(
        text="My PPS number is 6433435F",
        language="en",
        entities=["IE_PPSN"],
    )
    assert [result.entity_type for result in results] == ["IE_PPSN"]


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
        entries = [r for r in recognizers if r.get("name") == "IePpsnRecognizer"]
        assert len(entries) == 1, f"IePpsnRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, (
            f"IePpsnRecognizer enabled in {yaml_path}"
        )
