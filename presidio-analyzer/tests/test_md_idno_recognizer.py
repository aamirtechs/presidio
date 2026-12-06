"""Tests for Moldova IDNO recognizer."""

from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import MdIdnoRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result
from tests.mocks import NlpEngineMock


@pytest.fixture(scope="module")
def recognizer():
    """Create a Moldova IDNO recognizer."""
    return MdIdnoRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the Moldova IDNO entity type."""
    return ["MD_IDNO"]


# Valid fixtures are real issued numbers of organizations, not
# individuals: 1002600048836 is the Prometiam example, 1008600038413
# is the python-stdnum doctest example, 1002600042432 is DAC-SPECTROMED
# FSP SRL, 1007600000794 is the Nicolae Testemitanu State University
# of Medicine and Pharmacy, 1014600012353 is Company Plus SRL,
# 1002600028096 is from a Moldindconbank document, and 1003600106115
# is Orange Moldova S.A. No fixture is a real person's number: the
# IDNO identifies legal units, and the personal IDNP starts with 2.
# 1000600048832, 1026600048836, 1992600048832 and 1999600048831 are
# deliberately NOT real issued numbers: they are constructed to test
# the year range boundaries (000, 026, 992, 999) with correct check
# digits. 1234567890122 and 1098765432106 are deliberately NOT valid
# recognizer fixtures: their first 12 digits are sequential runs, so
# the sequential guard rejects them, even though their checksums are
# correct (check 2 and check 6) and their years fail anyway.
# 1027600048833 and 1500600048837 are deliberately NOT valid fixtures:
# their checksums are correct (check 3 and check 7) but their years,
# 027 and 500, are outside the accepted range.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid IDNOs, real issued numbers ---
        ("1002600048836", 1, (0, 13), 0.5),  # Prometiam example, check 6
        ("1008600038413", 1, (0, 13), 0.5),  # stdnum doctest, check 3
        ("1002600042432", 1, (0, 13), 0.5),  # DAC-SPECTROMED, check 2
        ("1007600000794", 1, (0, 13), 0.5),  # USMF Testemitanu, check 4
        ("1014600012353", 1, (0, 13), 0.5),  # Company Plus SRL, check 3
        ("1002600028096", 1, (0, 13), 0.5),  # Moldindconbank doc, check 6
        ("1003600106115", 1, (0, 13), 0.5),  # Orange Moldova S.A., check 5
        # --- Valid IDNOs, year range boundaries, constructed ---
        ("1000600048832", 1, (0, 13), 0.5),  # year 000 (2000), check 2
        ("1026600048836", 1, (0, 13), 0.5),  # year 026 (2026), check 6
        ("1992600048832", 1, (0, 13), 0.5),  # year 992 (1992), check 2
        ("1999600048831", 1, (0, 13), 0.5),  # year 999 (1999), check 1
        # a number embedded in a sentence
        ("IDNO number 1002600048836 on file", 1, (12, 25), 0.5),
        ("My IDNO is 1002600048836", 1, (11, 24), 0.5),
        # a sentence period after the number does not block the match
        ("IDNO number 1002600048836.", 1, (12, 25), 0.5),
        # --- Invalid: wrong check digit ---
        ("1002600048835", 0, (0, 0), 0),  # correct check is 6
        ("1002600048837", 0, (0, 0), 0),  # correct check is 6
        # --- Invalid: personal IDNP shape, first digit 2 ---
        ("2002600048836", 0, (0, 0), 0),  # correct check is 3
        # --- Invalid: year outside the accepted range ---
        ("1027600048833", 0, (0, 0), 0),  # year 027, checksum correct
        ("1500600048837", 0, (0, 0), 0),  # year 500, checksum correct
        # --- Invalid: sequential body, rejected by the guard ---
        ("1234567890122", 0, (0, 0), 0),  # ascending body, checksum correct
        ("1098765432106", 0, (0, 0), 0),  # descending body, checksum correct
        # --- Invalid: wrong lengths ---
        ("100260004883", 0, (0, 0), 0),  # 12 digits
        ("10026000488361", 0, (0, 0), 0),  # 14 digits
        # --- Lookalikes: same shape, but not an IDNO ---
        ("A1002600048836", 0, (0, 0), 0),  # a leading letter
        ("1002600048836x", 0, (0, 0), 0),  # a trailing letter
        ("10026000-48836", 0, (0, 0), 0),  # hyphenated form, not matched
        ("1002 600048836", 0, (0, 0), 0),  # spaced form, not matched
        # fmt: on
    ],
)
def test_when_idno_in_text_then_all_ids_found(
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
    """Both IDNOs in one text are found."""
    results = recognizer.analyze("IDs: 1002600048836 and 1008600038413", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 18, 0.5)
    assert_result(results[1], entities[0], 23, 36, 0.5)


def test_check_digit(recognizer):
    """The check digit matches the published worked examples."""
    assert recognizer._check_digit("100260004883") == 6
    assert recognizer._check_digit("100860003841") == 3
    assert recognizer._check_digit("100260004243") == 2
    assert recognizer._check_digit("100760000079") == 4
    assert recognizer._check_digit("101460001235") == 3
    assert recognizer._check_digit("100260002809") == 6
    assert recognizer._check_digit("100360010611") == 5
    assert recognizer._check_digit("102760004883") == 3
    assert recognizer._check_digit("150060004883") == 7
    assert recognizer._check_digit("199260004883") == 2
    assert recognizer._check_digit("199960004883") == 1
    assert recognizer._check_digit("102660004883") == 6
    assert recognizer._check_digit("100060004883") == 2
    assert recognizer._check_digit("123456789012") == 2
    assert recognizer._check_digit("109876543210") == 6


def test_has_valid_checksum(recognizer):
    """The weighted sum mod 10 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("1002600048836") is True
    assert recognizer._has_valid_checksum("1008600038413") is True
    assert recognizer._has_valid_checksum("1002600042432") is True
    assert recognizer._has_valid_checksum("1007600000794") is True
    assert recognizer._has_valid_checksum("1014600012353") is True
    assert recognizer._has_valid_checksum("1002600028096") is True
    assert recognizer._has_valid_checksum("1003600106115") is True
    assert recognizer._has_valid_checksum("1000600048832") is True
    assert recognizer._has_valid_checksum("1026600048836") is True
    assert recognizer._has_valid_checksum("1992600048832") is True
    assert recognizer._has_valid_checksum("1999600048831") is True
    assert recognizer._has_valid_checksum("1002600048835") is False
    assert recognizer._has_valid_checksum("1002600048837") is False
    # the IDNP-shaped number fails the check as well as the first digit rule
    assert recognizer._has_valid_checksum("2002600048836") is False
    # the year is checked separately, so the checksum itself accepts
    # numbers whose year is outside the accepted range
    assert recognizer._has_valid_checksum("1027600048833") is True
    assert recognizer._has_valid_checksum("1500600048837") is True
    # sequential bodies that pass the checksum are rejected
    # only by the guard, so the checksum itself accepts them
    assert recognizer._has_valid_checksum("1234567890122") is True
    assert recognizer._has_valid_checksum("1098765432106") is True


def test_has_valid_year(recognizer):
    """The grant year range accepts 2000 to 2026 and 1992 to 1999."""
    assert recognizer._has_valid_year("1002600048836") is True
    assert recognizer._has_valid_year("1000600048832") is True
    assert recognizer._has_valid_year("1026600048836") is True
    assert recognizer._has_valid_year("1992600048832") is True
    assert recognizer._has_valid_year("1999600048831") is True
    assert recognizer._has_valid_year("1027600048833") is False
    assert recognizer._has_valid_year("1500600048837") is False


def test_is_sequential(recognizer):
    """Sequential runs are detected, valid numbers are not."""
    assert recognizer._is_sequential("123456789012") is True
    assert recognizer._is_sequential("109876543210") is True
    assert recognizer._is_sequential("012345678901") is True
    assert recognizer._is_sequential("987654321098") is True
    assert recognizer._is_sequential("100260004883") is False
    assert recognizer._is_sequential("100860003841") is False
    assert recognizer._is_sequential("101460001235") is False


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("1002600048836") is False
    assert recognizer.invalidate_result("1008600038413") is False
    assert recognizer.invalidate_result("1002600042432") is False
    assert recognizer.invalidate_result("1007600000794") is False
    assert recognizer.invalidate_result("1014600012353") is False
    assert recognizer.invalidate_result("1002600028096") is False
    assert recognizer.invalidate_result("1003600106115") is False
    # year range boundaries are accepted
    assert recognizer.invalidate_result("1000600048832") is False
    assert recognizer.invalidate_result("1026600048836") is False
    assert recognizer.invalidate_result("1992600048832") is False
    assert recognizer.invalidate_result("1999600048831") is False
    assert recognizer.invalidate_result("1002600048835") is True
    assert recognizer.invalidate_result("1002600048837") is True
    assert recognizer.invalidate_result("2002600048836") is True
    assert recognizer.invalidate_result("1027600048833") is True
    assert recognizer.invalidate_result("1500600048837") is True
    assert recognizer.invalidate_result("100260004883") is True
    assert recognizer.invalidate_result("10026000488361") is True
    # all same digit strings are rejected by the guard
    assert recognizer.invalidate_result("1111111111111") is True
    assert recognizer.invalidate_result("1000000000000") is True
    # sequential bodies that pass the checksum are rejected
    # only by the guard
    assert recognizer.invalidate_result("1234567890122") is True
    assert recognizer.invalidate_result("1098765432106") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "en"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = MdIdnoRecognizer(name="CustomMdIdno")
    assert recognizer.name == "CustomMdIdno"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(MdIdnoRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(text="1002600048836", language="en", entities=["MD_IDNO"])
    with_context = analyzer.analyze(
        text="1002600048836",
        language="en",
        entities=["MD_IDNO"],
        context=["idno number"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check digit rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(MdIdnoRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="idno number 1002600048835",
        language="en",
        entities=["MD_IDNO"],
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


def test_bare_idno_context_word_placement():
    """Bare "idno" boosts a literal "idno" before the number, and nothing else.

    Context matching works on lemmas. "code" does not
    contain "idno" as a substring, so a nearby "code"
    does not boost. Context is prefix-only by default,
    so an "idno" after the number does not boost either.
    "fiscal" is a context word on its own, so it boosts
    when it appears before the number.
    """
    registry = RecognizerRegistry()
    registry.add_recognizer(MdIdnoRecognizer())

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "code", "1002600048836"], [0, 3, 8], ["my", "code", "1002600048836"]
        ),
    )
    results = analyzer.analyze(
        text="my code 1002600048836", language="en", entities=["MD_IDNO"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "idno", "1002600048836"], [0, 3, 8], ["my", "idno", "1002600048836"]
        ),
    )
    results = analyzer.analyze(
        text="my idno 1002600048836", language="en", entities=["MD_IDNO"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "fiscal", "1002600048836"],
            [0, 3, 10],
            ["my", "fiscal", "1002600048836"],
        ),
    )
    results = analyzer.analyze(
        text="my fiscal 1002600048836", language="en", entities=["MD_IDNO"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["1002600048836", "idno"], [0, 14], ["1002600048836", "idno"]
        ),
    )
    results = analyzer.analyze(
        text="1002600048836 idno", language="en", entities=["MD_IDNO"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "MdIdnoRecognizer"]
    assert len(entries) == 1, "MdIdnoRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "md"
    assert entry["enabled"] is False
    assert "en" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["MdIdnoRecognizer"]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "MD_IDNO" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["en"],
    )
    results = analyzer.analyze(
        text="My IDNO is 1002600048836",
        language="en",
        entities=["MD_IDNO"],
    )
    assert [result.entity_type for result in results] == ["MD_IDNO"]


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
        entries = [r for r in recognizers if r.get("name") == "MdIdnoRecognizer"]
        assert len(entries) == 1, f"MdIdnoRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, (
            f"MdIdnoRecognizer enabled in {yaml_path}"
        )
