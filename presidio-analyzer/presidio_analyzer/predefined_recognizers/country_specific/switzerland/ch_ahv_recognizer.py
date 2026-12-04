from typing import List, Optional, Tuple

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer


class ChAhvRecognizer(PatternRecognizer):
    """
    Recognize the Swiss AHV number (CH_AHV).

    The AHV number (AHV-Nummer, in French
    numero AVS, in Italian numero AVS, in
    English OASI number) is the identifier
    issued by the Central Compensation
    Office (ZAS/CCO) in Geneva to every
    person insured under the Swiss
    old-age and survivors insurance
    (Alters- und Hinterlassenenversicherung).
    It is the Swiss tax identification
    number reported to the OECD AEOI
    programme. The format is defined by
    the OECD Switzerland TIN sheet and by
    ETH Zurich, and the check digit follows
    the EAN-13 rule implemented by the
    python-stdnum ean module.

    The number is 13 digits, displayed
    dotted as 756.XXXX.XXXX.XX: a fixed
    3 digit country prefix 756 (the ISO
    3166-1 numeric code for Switzerland),
    9 random digits assigned by the
    Central Compensation Office, and one
    final check digit. The 9 middle digits
    encode nothing: no name, no date of
    birth, no sex. The number has been
    random since the 2008 redesign. There
    are no segment rules and no personal
    versus business ranges. The old
    pre-2008 11 digit AHV format is out
    of scope: it is no longer issued, it
    encoded birth date and sex under a
    different check, and its shape
    collides with too many other numbers.

    Check digit: multiply the first 12
    digits by the weights 1 and 3
    alternating from the left and add the
    results. The check digit is
    (10 - (sum mod 10)) mod 10, so a
    remainder of 0 gives check digit 0.
    This is the EAN-13 rule, the same rule
    as a retail barcode, which is exactly
    why Swiss product barcodes collide
    with AHV numbers (see the caveats
    below).

    Worked examples, verified by hand and
    by computation against python-stdnum
    ean: 756.1234.5678.97 (the OECD, ETH,
    Treeet and FastCalc example): 7x1 +
    5x3 + 6x1 + 1x3 + 2x1 + 3x3 + 4x1 + 5x3
    + 6x1 + 7x3 + 8x1 + 9x3 = 7 + 15 + 6 +
    3 + 2 + 9 + 4 + 15 + 6 + 21 + 8 + 27 =
    123, 123 mod 10 is 3, check is 10 - 3
    = 7; 756.3026.0705.92 (the upstream
    Presidio docs sample, redacted there
    as <AHV_NUMBER>): 7x1 + 5x3 + 6x1 + 3x3
    + 0x1 + 2x3 + 6x1 + 0x3 + 7x1 + 0x3 +
    5x1 + 9x3 = 7 + 15 + 6 + 9 + 0 + 6 + 6
    + 0 + 7 + 0 + 5 + 27 = 88, 88 mod 10 is
    8, check is 10 - 8 = 2; 756.7051.3218.89:
    sum 111, 111 mod 10 is 1, check is 9;
    756.3528.5051.96: sum 114, 114 mod 10
    is 4, check is 6; 756.5269.0788.61: sum
    129, 129 mod 10 is 9, check is 1;
    756.3094.4270.90: sum 130, 130 mod 10
    is 0, check is 0; 756.3104.9936.38: sum
    102, 102 mod 10 is 2, check is 8;
    756.9832.0107.39: sum 91, 91 mod 10 is
    1, check is 9. Invalid: 756.1234.5678.90
    (a published example on one secondary
    site): sum 123, correct check 7, actual
    0, so it is invalid and is never used
    as a valid fixture here; 756.1234.5678.98:
    sum 123, correct check 7, actual 8, so
    it is invalid; 755.1234.5678.97: wrong
    prefix 755, and the sum over the first
    12 digits is 122, correct check 8,
    actual 7, so it is invalid on both
    counts.

    Four honest caveats. First, the check
    digit alone passes about one time in
    10 for an arbitrary 13 digit token:
    19,925 in 200,000 random 13 digit
    tokens measured, about 1 in 10.0, as
    expected for a mod 10 check. Full
    validation (the 756 prefix plus the
    check digit) passes only about 1 time
    in 8,000 random 13 digit tokens
    measured (25 in 200,000), against 1
    in 10,000 expected; the 25 versus 20
    expected is ordinary sampling noise.
    The honest statement is the
    prefix-shaped rate: a token that
    already looks like an AHV number
    passes 1 time in 10, the same as any
    mod 10 check, so the recognizer keeps
    the pattern score at 0.5 and never
    promotes it. Second, the systematic
    Swiss EAN-13 barcode collision: GS1
    prefixes 760 to 769 belong to
    Switzerland, so a Swiss product
    barcode beginning 756 is a valid
    EAN-13 number by construction and
    passes the AHV checksum every time.
    A bare 13 digit 756 number in retail
    or inventory text is more likely a
    barcode than an AHV number. There is
    no structural difference between the
    two, so no exclusion by shape is
    possible; the mitigations are the 0.5
    score, shipping disabled by default,
    and the context words. Third, a
    passing check digit only shows the
    number is well formed; it cannot show
    the number was ever issued to anyone,
    and only the Central Compensation
    Office can confirm that. Fourth,
    python-stdnum 2.2 has no ch.ahv
    module (its ch package holds only
    esr, ssn, uid and vat), so the
    cross-check used stdnum.ean, which
    implements the exact EAN-13 rule the
    AHV check digit uses; stdnum.ean
    agrees with the hand arithmetic on
    every worked example above and on
    1000 of 1000 random bodies.

    The guards are kept as belt and
    braces, and both are free here: 5 of
    the 10 all-same-digit 13 digit strings
    pass the checksum (0000000000000,
    2222222222222, 4444444444444,
    6666666666666, 8888888888888) and 10
    of the 20 sequential wrap runs pass
    it (5 ascending: 0123456789012,
    2345678901234, 4567890123456,
    6789012345678, 8901234567890; 5
    descending: 0987654321098,
    2109876543210, 4321098765432,
    6543210987654, 8765432109876), but
    none of them starts with 756, so full
    validation already rejects all of
    them, and no authority example uses a
    sequential body, unlike Ireland PPSN,
    where the sequential guard had to be
    dropped because Revenue itself
    publishes 1234567T as an example.

    The recognizer validates the prefix
    and the check digit in
    invalidate_result and keeps the
    pattern score at 0.5: it does not
    promote a match to 1.0, because a
    check digit passes about one time in
    10 for an arbitrary same-shape token.
    The score follows the sibling family
    convention; the repo rulebook score
    band table suggests 0.05 to 0.1 for
    bare digit runs, and a maintainer may
    ask for a lower score, so the score
    and the measured rates are stated
    plainly here for review.

    The bare word "avs" is kept as a
    context word, after testing: context
    matching works on lemmas, and no
    common English word lemmatizes to a
    token containing "avs" the way "apps"
    lemmatizes to "app" for the Ireland
    recognizer. Tested with hand-built
    NLP artifacts, "my avs 756.1234.5678.97"
    rises above 0.5, while "avs" after the
    number does not boost, since context
    is prefix-only by default. The
    remaining risk is a rare proper noun
    whose lemma keeps "avs".

    Invalidation is based on: the value,
    after removing dots and spaces, must
    be exactly 13 digits; the first 3
    digits must be 756; the 13 digits
    must not all be the same digit; the
    13 digits must not form one fully
    sequential run; and the last digit
    must equal the check digit computed
    by the EAN-13 mod 10 rule from the
    first 12 digits. This follows the
    approach of the Pakistani CNIC, Saudi
    national ID, UAE Emirates ID, Egyptian
    national ID, Bangladesh NID, Sri
    Lanka NIC, Ghana Card, Kazakhstan
    IIN, Ukraine RNOKPP, Uzbekistan
    PINFL, Morocco CNIE, Indonesia NIK,
    Malaysia MyKad, Vietnam CCCD, Chile
    RUT, Ecuador Cedula, Iran Code Melli,
    Argentina CUIT/CUIL, Mexico CURP,
    Peru RUC, Colombia NIT, Dominican
    Republic Cedula, Paraguay RUC,
    Uruguay RUT, Iceland kennitala, Czech
    birth number, Romanian personal
    numeric code, Dutch citizen service
    number, Croatian personal
    identification number, Slovenian
    unique master citizen number,
    Bulgarian uniform civil number, Greek
    tax identification number, Serbian
    unique master citizen number,
    Lithuanian personal code, Estonian
    personal identification code, Latvian
    personal code, Slovak birth number,
    Algerian national identification
    number, North Macedonian unique
    master citizen number, Montenegrin
    unique master citizen number, Bosnia
    and Herzegovina unique master citizen
    number, China Resident Identity Card,
    New Zealand IRD number, Belgium
    National Register Number, and Ireland
    PPS number recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "ch"

    WEIGHTS = (1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3)

    PATTERNS = [
        Pattern(
            "CH_AHV (dotted)",
            r"\b756\.\d{4}\.\d{4}\.\d{2}\b",
            0.5,
        ),
        Pattern(
            "CH_AHV (spaced)",
            r"\b756 \d{4} \d{4} \d{2}\b",
            0.5,
        ),
        Pattern(
            "CH_AHV (plain)",
            r"\b756\d{10}\b",
            0.5,
        ),
    ]

    CONTEXT = [
        "ahv number",
        "ahv",
        "avs",
        "oasi number",
        "oasi",
        "sozialversicherungsnummer",
        "versichertennummer",
        "numero avs",
        "numero d'assure",
        "ahv-nummer",
        "avs number",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "de",
        supported_entity: str = "CH_AHV",
        replacement_pairs: Optional[List[Tuple[str, str]]] = None,
        name: Optional[str] = None,
    ) -> None:
        self.replacement_pairs = (
            replacement_pairs if replacement_pairs else [(".", ""), (" ", "")]
        )
        patterns = patterns if patterns else self.PATTERNS
        context = context if context else self.CONTEXT
        super().__init__(
            supported_entity=supported_entity,
            patterns=patterns,
            context=context,
            supported_language=supported_language,
            name=name,
        )

    def invalidate_result(self, pattern_text: str) -> bool:
        """
        Check if the pattern text cannot be a CH_AHV entity.

        The value, after removing dots and
        spaces, must be exactly 13 digits,
        must start with 756, must not be all
        the same digit, must not be one fully
        sequential digit run, and must carry
        the check digit from the EAN-13 mod
        10 rule over the first 12 digits.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = EntityRecognizer.sanitize_value(
            pattern_text.strip(), self.replacement_pairs
        )
        if len(text) != 13 or not text.isdigit():
            return True
        if not text.startswith("756"):
            return True
        if len(set(text)) == 1:
            # cannot be all the same digit
            return True
        if self._is_sequential(text):
            # a real issued number is never one fully sequential run
            return True
        return not self._has_valid_checksum(text)

    @staticmethod
    def _check_digit(digits: str) -> int:
        """
        Compute the check digit for the first 12 digits.

        Multiply the 12 digits by the weights
        1 and 3 alternating from the left and
        add the results. The check digit is
        (10 - (sum mod 10)) mod 10, so a
        remainder of 0 gives check digit 0.

        :param digits: The first 12 digits of the number
        :return: The check digit
        """
        total = sum(
            weight * int(digit)
            for weight, digit in zip(ChAhvRecognizer.WEIGHTS, digits)
        )
        return (10 - total % 10) % 10

    @staticmethod
    def _has_valid_checksum(text: str) -> bool:
        """
        Check the EAN-13 mod 10 check digit.

        The last digit must equal the check
        digit computed from the first 12
        digits.

        :param text: The 13 digit AHV number
        :return: True when the check digit matches
        """
        return ChAhvRecognizer._check_digit(text[:12]) == int(text[12])

    @staticmethod
    def _is_sequential(digits: str) -> bool:
        """
        Check if the digits form a sequential run, allowing 9 to wrap to 0.

        For example, 0123456789012 ascends by one
        each step, and 9876543210987 descends by
        one each step.

        :param digits: Numeric string to check
        :return: True if every digit follows the previous one sequentially
        """
        values = [int(digit) for digit in digits]
        ascending = all(
            (values[i] + 1) % 10 == values[i + 1] for i in range(len(values) - 1)
        )
        descending = all(
            (values[i] - 1) % 10 == values[i + 1] for i in range(len(values) - 1)
        )
        return ascending or descending
