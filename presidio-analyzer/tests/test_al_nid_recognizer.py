"""Tests for Albania NID recognizer."""

from pathlib import Path

import presidio_analyzer
import pytest
import yaml
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import AlNidRecognizer
from presidio_analyzer.recognizer_registry import (
    RecognizerRegistry,
    RecognizerRegistryProvider,
)

from tests import assert_result
from tests.mocks import NlpEngineMock


@pytest.fixture(scope="module")
def recognizer():
    """Create an Albania NID recognizer."""
    return AlNidRecognizer()


@pytest.fixture(scope="module")
def entities():
    """Return the Albania NID entity type."""
    return ["AL_NID"]


# No fixture is a real person's number. J00101999W is the nidx
# documentation example (a man born 1990-01-01, sequence 999).
# J05101999J, K00229001I, J00101000R, J01201999E, J06201999O and
# M00101999C are constructed from it with correct check letters to
# test the female month rule, the leap day, the sequence 000
# boundary, the month 12 and 62 boundaries, and the 2020s decade.
# I05101999Q is the OECD TIN sheet example and J50101001A is the
# idnumbers docs example: both are deliberately NOT valid fixtures,
# they are constructed illustrations whose check letters are wrong
# (I and H respectively). J91402501L, L04820001N and M01920006F are
# real issued business NIPTs, deliberately NOT valid fixtures: their
# checksums pass, but their month fields are district codes, not
# birth months. J00229001H and A00229001V are deliberately NOT valid
# fixtures: their checksums are correct (H and V) but 1990-02-29 and
# 1900-02-29 are not real dates. J00231001R is deliberately NOT a
# valid fixture: its checksum is correct (R) but February has no
# 31st day. U00101999K and N00101999D are deliberately NOT valid
# fixtures: their checksums are correct (K and D) but their first
# characters, U and N, are outside the accepted A to M range.
# 900101999V is deliberately NOT a valid fixture: its checksum is
# correct (V) but its first character is a digit, an 1800s birth.
@pytest.mark.parametrize(
    "text, expected_len, expected_position, expected_score",
    [
        # fmt: off
        # --- Valid NIDs ---
        ("J00101999W", 1, (0, 10), 0.5),  # nidx example, 1990-01-01 male
        ("J05101999J", 1, (0, 10), 0.5),  # 1990-01-01 female, month 51
        ("K00229001I", 1, (0, 10), 0.5),  # 2000-02-29 leap day
        ("J00101000R", 1, (0, 10), 0.5),  # sequence 000
        ("J01201999E", 1, (0, 10), 0.5),  # month 12, December male
        ("J06201999O", 1, (0, 10), 0.5),  # month 62, December female
        ("M00101999C", 1, (0, 10), 0.5),  # 2020s decade, first char M
        ("j00101999w", 1, (0, 10), 0.5),  # lowercase input matches
        # a number embedded in a sentence
        ("My NID is J00101999W", 1, (10, 20), 0.5),
        ("numri personal J00101999W on file", 1, (15, 25), 0.5),
        # a sentence period after the number does not block the match
        ("NID number J00101999W.", 1, (11, 21), 0.5),
        # --- Invalid: wrong check letter ---
        ("I05101999Q", 0, (0, 0), 0),  # OECD example, correct check is I
        ("J50101001A", 0, (0, 0), 0),  # idnumbers example, correct check is H
        ("J00101999A", 0, (0, 0), 0),  # correct check is W
        # --- Invalid: business NIPT, district month, checksum valid ---
        ("J91402501L", 0, (0, 0), 0),  # month 14, real issued NIPT
        ("L04820001N", 0, (0, 0), 0),  # month 48, real issued NIPT
        ("M01920006F", 0, (0, 0), 0),  # month 19, real issued NIPT
        # --- Invalid: month field is not a birth month ---
        ("J00022999J", 0, (0, 0), 0),  # month 00, checksum correct
        ("J01301999H", 0, (0, 0), 0),  # month 13, checksum correct
        ("J06301999R", 0, (0, 0), 0),  # month 63, checksum correct
        # --- Invalid: impossible calendar date, checksum correct ---
        ("J00229001H", 0, (0, 0), 0),  # 1990-02-29, not a leap year
        ("A00229001V", 0, (0, 0), 0),  # 1900-02-29, not a leap year
        ("J00231001R", 0, (0, 0), 0),  # February 31 does not exist
        # --- Invalid: first character outside the A to M range ---
        ("U00101999K", 0, (0, 0), 0),  # U, checksum correct
        ("N00101999D", 0, (0, 0), 0),  # N, the 2030s, checksum correct
        ("900101999V", 0, (0, 0), 0),  # digit first char, checksum correct
        # --- Invalid: wrong lengths ---
        ("J00101999", 0, (0, 0), 0),  # 9 characters
        ("J00101999WW", 0, (0, 0), 0),  # 11 characters
        # --- Lookalikes: same shape, but not an NID ---
        ("XJ00101999W", 0, (0, 0), 0),  # a leading letter
        ("J00101999Wx", 0, (0, 0), 0),  # a trailing letter
        ("J00101-999W", 0, (0, 0), 0),  # hyphenated form, not matched
        ("J00101 999W", 0, (0, 0), 0),  # spaced form, not matched
        # fmt: on
    ],
)
def test_when_nid_in_text_then_all_ids_found(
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
    """Both NIDs in one text are found."""
    results = recognizer.analyze("IDs: J00101999W and J05101999J", entities)

    assert len(results) == 2
    assert_result(results[0], entities[0], 5, 15, 0.5)
    assert_result(results[1], entities[0], 20, 30, 0.5)


def test_check_letter(recognizer):
    """The check letter matches the published worked examples."""
    assert recognizer._check_letter("J00101999") == "W"
    assert recognizer._check_letter("J05101999") == "J"
    assert recognizer._check_letter("K00229001") == "I"
    assert recognizer._check_letter("J00101000") == "R"
    assert recognizer._check_letter("I05101999") == "I"
    assert recognizer._check_letter("J50101001") == "H"
    assert recognizer._check_letter("J91402501") == "L"
    assert recognizer._check_letter("L04820001") == "N"
    assert recognizer._check_letter("M01920006") == "F"
    assert recognizer._check_letter("J00101999") == "W"
    assert recognizer._check_letter("U00101999") == "K"
    assert recognizer._check_letter("N00101999") == "D"
    assert recognizer._check_letter("900101999") == "V"
    assert recognizer._check_letter("J01201999") == "E"
    assert recognizer._check_letter("J06201999") == "O"
    assert recognizer._check_letter("M00101999") == "C"
    assert recognizer._check_letter("J00229001") == "H"
    assert recognizer._check_letter("A00229001") == "V"
    assert recognizer._check_letter("J00231001") == "R"


def test_has_valid_checksum(recognizer):
    """The mod-23 check accepts valid numbers and rejects the rest."""
    assert recognizer._has_valid_checksum("J00101999W") is True
    assert recognizer._has_valid_checksum("J05101999J") is True
    assert recognizer._has_valid_checksum("K00229001I") is True
    assert recognizer._has_valid_checksum("J00101000R") is True
    assert recognizer._has_valid_checksum("J01201999E") is True
    assert recognizer._has_valid_checksum("J06201999O") is True
    assert recognizer._has_valid_checksum("M00101999C") is True
    assert recognizer._has_valid_checksum("I05101999Q") is False
    assert recognizer._has_valid_checksum("J50101001A") is False
    assert recognizer._has_valid_checksum("J00101999A") is False
    # business NIPTs pass the checksum; only the month rule rejects them
    assert recognizer._has_valid_checksum("J91402501L") is True
    assert recognizer._has_valid_checksum("L04820001N") is True
    assert recognizer._has_valid_checksum("M01920006F") is True
    # impossible dates pass the checksum; only the date rule rejects them
    assert recognizer._has_valid_checksum("J00229001H") is True
    assert recognizer._has_valid_checksum("A00229001V") is True
    assert recognizer._has_valid_checksum("J00231001R") is True
    # out-of-range first characters pass the checksum; only the guard
    # rejects them
    assert recognizer._has_valid_checksum("U00101999K") is True
    assert recognizer._has_valid_checksum("N00101999D") is True
    assert recognizer._has_valid_checksum("900101999V") is True


def test_has_valid_birth_date(recognizer):
    """The month, sex and day rules accept real dates and reject the rest."""
    assert recognizer._has_valid_birth_date("J00101999W") is True
    assert recognizer._has_valid_birth_date("J05101999J") is True
    assert recognizer._has_valid_birth_date("K00229001I") is True
    assert recognizer._has_valid_birth_date("J00101000R") is True
    assert recognizer._has_valid_birth_date("J01201999E") is True
    assert recognizer._has_valid_birth_date("J06201999O") is True
    assert recognizer._has_valid_birth_date("M00101999C") is True
    # month 00, 13, 50 and 63 are not birth months
    assert recognizer._has_valid_birth_date("J00022999J") is False
    assert recognizer._has_valid_birth_date("J01301999H") is False
    assert recognizer._has_valid_birth_date("J50101001A") is True
    assert recognizer._has_valid_birth_date("J06301999R") is False
    # business NIPT district months are not birth months
    assert recognizer._has_valid_birth_date("J91402501L") is False
    assert recognizer._has_valid_birth_date("L04820001N") is False
    assert recognizer._has_valid_birth_date("M01920006F") is False
    # February 29 only in leap years, February has no 31st day
    assert recognizer._has_valid_birth_date("J00229001H") is False
    assert recognizer._has_valid_birth_date("A00229001V") is False
    assert recognizer._has_valid_birth_date("J00231001R") is False


def test_invalidate_result_rules(recognizer):
    """Each structural rule rejects its own case directly."""
    assert recognizer.invalidate_result("J00101999W") is False
    assert recognizer.invalidate_result("J05101999J") is False
    assert recognizer.invalidate_result("K00229001I") is False
    assert recognizer.invalidate_result("J00101000R") is False
    assert recognizer.invalidate_result("J01201999E") is False
    assert recognizer.invalidate_result("J06201999O") is False
    assert recognizer.invalidate_result("M00101999C") is False
    # lowercase input is normalized before validation
    assert recognizer.invalidate_result("j00101999w") is False
    assert recognizer.invalidate_result("I05101999Q") is True
    assert recognizer.invalidate_result("J50101001A") is True
    assert recognizer.invalidate_result("J00101999A") is True
    assert recognizer.invalidate_result("J91402501L") is True
    assert recognizer.invalidate_result("L04820001N") is True
    assert recognizer.invalidate_result("M01920006F") is True
    assert recognizer.invalidate_result("J00022999J") is True
    assert recognizer.invalidate_result("J01301999H") is True
    assert recognizer.invalidate_result("J06301999R") is True
    assert recognizer.invalidate_result("J00229001H") is True
    assert recognizer.invalidate_result("A00229001V") is True
    assert recognizer.invalidate_result("J00231001R") is True
    assert recognizer.invalidate_result("U00101999K") is True
    assert recognizer.invalidate_result("N00101999D") is True
    assert recognizer.invalidate_result("900101999V") is True
    assert recognizer.invalidate_result("J00101999") is True
    assert recognizer.invalidate_result("J00101999WW") is True


def test_supported_language(recognizer):
    """Test that supported language is correctly set."""
    assert recognizer.supported_language == "en"


def test_accepts_name_kwarg():
    """Constructor must accept the ``name`` kwarg the YAML loader passes.

    Without it, loading the recognizer from a registry YAML raises
    ``TypeError``, taking down construction of the whole registry.
    """
    recognizer = AlNidRecognizer(name="CustomAlNid")
    assert recognizer.name == "CustomAlNid"


def test_context_word_boosts_score(mock_nlp_engine):
    """A context word around a number raises its pattern score."""
    registry = RecognizerRegistry()
    registry.add_recognizer(AlNidRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    plain = analyzer.analyze(text="J00101999W", language="en", entities=["AL_NID"])
    with_context = analyzer.analyze(
        text="J00101999W",
        language="en",
        entities=["AL_NID"],
        context=["numri personal"],
    )

    assert len(plain) == 1
    assert plain[0].score == 0.5
    assert len(with_context) == 1
    assert with_context[0].score > plain[0].score


def test_context_does_not_rescue_invalid_id(mock_nlp_engine):
    """A context word never rescues a number the check digit rejects."""
    registry = RecognizerRegistry()
    registry.add_recognizer(AlNidRecognizer())
    analyzer = AnalyzerEngine(registry=registry, nlp_engine=mock_nlp_engine)

    results = analyzer.analyze(
        text="numri personal I05101999Q",
        language="en",
        entities=["AL_NID"],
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


def test_bare_nid_context_word_placement():
    """Bare "nid" boosts a literal "nid" before the number, and nothing else.

    Context matching is substring matching on
    lemmas by default, so a lemma containing
    "nid", such as "unidentified", also
    boosts. That only raises the score of a
    number that already passed full
    validation. Context is prefix-only by
    default, so a "nid" after the number
    does not boost. "albania" before the
    number boosts.
    """
    registry = RecognizerRegistry()
    registry.add_recognizer(AlNidRecognizer())

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "nid", "J00101999W"], [0, 3, 7], ["my", "nid", "J00101999W"]
        ),
    )
    results = analyzer.analyze(
        text="my nid J00101999W", language="en", entities=["AL_NID"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "unidentified", "J00101999W"],
            [0, 3, 16],
            ["my", "unidentified", "J00101999W"],
        ),
    )
    results = analyzer.analyze(
        text="my unidentified J00101999W", language="en", entities=["AL_NID"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["my", "albania", "J00101999W"],
            [0, 3, 11],
            ["my", "albania", "J00101999W"],
        ),
    )
    results = analyzer.analyze(
        text="my albania J00101999W", language="en", entities=["AL_NID"]
    )
    assert len(results) == 1
    assert results[0].score > 0.5

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_ArtifactsNlpEngine(
            ["J00101999W", "nid"], [0, 11], ["J00101999W", "nid"]
        ),
    )
    results = analyzer.analyze(
        text="J00101999W nid", language="en", entities=["AL_NID"]
    )
    assert len(results) == 1
    assert results[0].score == 0.5


def test_loads_from_default_recognizers_yaml(mock_nlp_engine):
    """Recognizer is registered in the default YAML and detects once enabled."""
    conf = Path(presidio_analyzer.__file__).parent / "conf" / "default_recognizers.yaml"
    recognizers = yaml.safe_load(conf.read_text(encoding="utf-8"))["recognizers"]
    entries = [r for r in recognizers if r.get("name") == "AlNidRecognizer"]
    assert len(entries) == 1, "AlNidRecognizer missing from YAML"
    entry = entries[0]
    assert entry["country_code"] == "al"
    assert entry["enabled"] is False
    assert "en" in entry["supported_languages"]

    registry = RecognizerRegistryProvider(
        registry_configuration={
            "supported_languages": ["en"],
            "recognizers": [dict(entry, enabled=True)],
        }
    ).create_recognizer_registry()

    assert [type(r).__name__ for r in registry.recognizers] == ["AlNidRecognizer"]
    entities = {e for rec in registry.recognizers for e in rec.supported_entities}
    assert "AL_NID" in entities

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=mock_nlp_engine,
        supported_languages=["en"],
    )
    results = analyzer.analyze(
        text="My NID is J00101999W",
        language="en",
        entities=["AL_NID"],
    )
    assert [result.entity_type for result in results] == ["AL_NID"]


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
        entries = [r for r in recognizers if r.get("name") == "AlNidRecognizer"]
        assert len(entries) == 1, f"AlNidRecognizer missing from {yaml_path}"
        assert entries[0]["enabled"] is False, f"AlNidRecognizer enabled in {yaml_path}"
