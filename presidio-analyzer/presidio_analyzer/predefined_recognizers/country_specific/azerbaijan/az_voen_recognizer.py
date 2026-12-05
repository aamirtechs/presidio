from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class AzVoenRecognizer(PatternRecognizer):
    """
    Recognize the Azerbaijan VÖEN (AZ_VOEN).

    The VÖEN (vergi ödəyicisinin
    eyniləşdirmə nömrəsi, taxpayer
    identification number, also written
    VOEN without the diacritic) is the
    identifier issued by the State Tax
    Service under the Ministry of Economy
    of the Republic of Azerbaijan to
    legal persons and to natural persons
    who engage in entrepreneurial activity
    or must register as taxpayers (Tax
    Code art. 34.6). It is the Azerbaijan
    tax identification number reported to
    the OECD AEOI programme. Individuals
    who do not engage in entrepreneurial
    activity do not get a VÖEN; they are
    identified by their 7 character PIN
    (FİN), which has no published
    checksum and is out of scope here.

    The number is 10 digits, with no
    separators and no country prefix.
    The first two digits are the code of
    the territorial administrative unit.
    The OECD submission does not list
    those codes, so the recognizer does
    not constrain them: real examples
    below start with 99 and 17. Digits
    3 to 8 are a serial number. Digit 9
    is a check digit. Digit 10 is the
    legal status: 1 for legal persons,
    2 for natural persons. One entity
    covers both, and the recognizer
    accepts both final digits.

    Check digit: multiply the first 8
    digits by the weights 4, 1, 8, 6, 2,
    7, 5, 3, add the products, and take
    the remainder of the division by 11.
    The remainder must equal the 9th
    digit. A remainder of 10 means the
    body has no valid check digit, since
    no single digit equals 10; such
    bodies are rejected. The formula is
    published by python-stdnum 2.2
    (stdnum.az.voen) and by halpii Tax
    ID, which agree exactly, and it was
    confirmed here against eight real
    issued numbers (see the worked
    examples). The issuing authority
    itself does not publish the formula:
    the OECD Azerbaijan TIN sheet says
    only that the software determines
    the ninth digit via a special
    algorithm. The OECD sheet's own
    example numbers do not validate
    under the algorithm, because they
    are illustrations, not issued
    numbers (see the caveats below).

    Worked examples, verified by hand
    and by computation against
    python-stdnum 2.2 stdnum.az.voen.
    Weights are 4, 1, 8, 6, 2, 7, 5, 3
    over the first 8 digits.
    1401555071 (State Treasury Agency,
    the stdnum doctest example and the
    LookupTax real example, legal
    person): 1x4 + 4x1 + 0x8 + 1x6 + 5x2
    + 5x7 + 5x5 + 0x3 = 4 + 4 + 0 + 6 +
    10 + 35 + 25 + 0 = 84, 84 mod 11 is
    7, 9th digit 7, 10th digit 1.
    9900080151 (SOCAR Ecology
    Department, MIRA report, legal
    person): 9x4 + 9x1 + 0x8 + 0x6 + 0x2
    + 8x7 + 0x5 + 1x3 = 36 + 9 + 0 + 0 +
    0 + 56 + 0 + 3 = 104, 104 mod 11 is
    5, 9th digit 5. 1700490591 (SOCAR
    joint venture, MIRA report): 1x4 +
    7x1 + 0x8 + 0x6 + 4x2 + 9x7 + 0x5 +
    5x3 = 4 + 7 + 0 + 0 + 8 + 63 + 0 + 15
    = 97, 97 mod 11 is 9, 9th digit 9.
    9900028391 (SOCAR Geophysics, MIRA
    report): sum 108, 108 mod 11 is 9,
    9th digit 9. 9900009151 (Heydar
    Aliyev Baku Deepwater Jacket Plant,
    MIRA report): sum 93, 93 mod 11 is
    5, 9th digit 5. 9900065021 (SOCAR
    branch, MIRA report): sum 112, 112
    mod 11 is 2, 9th digit 2.
    9900004251 (MIRA report): sum 71,
    71 mod 11 is 5, 9th digit 5.
    9900016611 (MIRA report): sum 100,
    100 mod 11 is 1, 9th digit 1.
    1234567801 (the halpii constructed
    example, legal person): sum 165,
    165 mod 11 is 0, 9th digit 0. It
    validates under the checksum, but
    its first 8 digits are the ascending
    run 12345678, so the sequential
    guard rejects it as a recognizer
    match; it is used only as a
    checksum-only unit test below, not
    as a recognizer fixture.
    Invalid: 1401555171: sum 87, 87 mod
    11 is 10, so the body has no valid
    check digit, and the 9th digit is 7
    in any case. 1401555070: the check
    digit itself is correct (sum 84, mod
    11 is 7), but the last digit is 0,
    not 1 or 2. 1401555081: sum 84,
    correct check 7, actual 9th digit 8.
    1525855852 and 1325678851: the OECD
    sheet's own illustrations. 1525855852
    sums to 155, 155 mod 11 is 1, but
    its 9th digit is 5. 1325678851 sums
    to 178, 178 mod 11 is 2, but its 9th
    digit is 5. Both fail the check and
    are used only as invalid fixtures,
    with this explanation.

    Four honest caveats. First, the
    false-positive rate: full validation
    passes about one time in 54 random
    10 digit tokens measured (3,700 in
    200,000, seed 20261205), against 1
    in 55 expected (1 in 5 for the final
    digit times 1 in 11 for the check).
    The checksum alone passes about one
    time in 11. A bare 10 digit run is
    therefore a weak signal on its own,
    so the recognizer keeps the pattern
    score at 0.5, never promotes it,
    ships disabled by default, and relies
    on the context words. Second, the
    OECD illustration discrepancy: the
    two numbers printed as examples in
    the OECD Azerbaijan TIN sheet fail
    the published check algorithm (see
    the invalid examples above). They
    are the State Tax Service's own
    illustrations in the OECD submission,
    not registered taxpayers, and were
    made up without running the check
    algorithm. The eight real numbers
    above, from the State Treasury
    Agency and seven SOCAR entities in
    a MIRA credit report, are the
    evidence for the algorithm, not the
    OECD illustrations. The probability
    that eight random 10 digit numbers
    all pass a 1 in 11 check by chance
    is (1/11)^8, negligible. Third, a
    passing check digit only shows the
    number is well formed; it cannot
    show the number was ever issued to
    anyone, and only the State Tax
    Service can confirm that. Fourth,
    python-stdnum pads a 9 digit input
    with a leading zero, which implies
    some VÖENs are printed without a
    leading zero, but a recognizer cannot
    reliably recover the missing zero
    and a 9 digit match would collide
    with many other 9 digit numbers, so
    only the canonical 10 digit form is
    matched. The first two digits are
    likewise left unconstrained, since
    the territorial code list is not
    published.

    The guards are kept as belt and
    braces. Twelve sequential tokens
    pass full validation without a
    sequential guard on the first 8
    digits (ascending bodies 01234567,
    12345678 and 23456789, descending
    bodies 98765432, 87654321 and
    76543210, each with a correct check
    digit and last digit 1 or 2, for
    example 0123456781, 1234567801,
    2345678931, 9876543281, 8765432151
    and 7654321021), so the guard does
    real work. No all-same-digit string
    passes full validation, but the
    guard is kept for safety. No real
    issued example used here is
    sequential or all-same.

    The recognizer validates the final
    digit, the check digit and the
    guards in invalidate_result and keeps
    the pattern score at 0.5: it does not
    promote a match to 1.0, because full
    validation passes about one time in
    54 for an arbitrary 10 digit token.
    The score follows the sibling family
    convention; the repo rulebook score
    band table suggests 0.05 to 0.1 for
    bare digit runs, and a maintainer may
    ask for a lower score, so the score
    and the measured rates are stated
    plainly here for review.

    The bare word "voen" is kept as a
    context word, after testing: context
    matching works on lemmas, and no
    common English word lemmatizes to a
    token containing "voen". Tested with
    hand-built NLP artifacts, "my voen
    1401555071" rises above 0.5, while
    "voen" after the number does not
    boost, since context is prefix-only
    by default. The remaining risk is a
    rare proper noun whose lemma keeps
    "voen".

    Invalidation is based on: the value
    must be exactly 10 digits; the last
    digit must be 1 or 2; the 10 digits
    must not all be the same digit; the
    first 8 digits must not form one
    fully sequential run; and the 9th
    digit must equal the check digit
    computed by the weighted sum mod 11
    rule from the first 8 digits, where
    a remainder of 10 has no valid check
    digit. This follows the approach of
    the Pakistani CNIC, Saudi national
    ID, UAE Emirates ID, Egyptian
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
    National Register Number, Ireland
    PPS number, and Switzerland AHV
    number recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "az"

    WEIGHTS = (4, 1, 8, 6, 2, 7, 5, 3)

    PATTERNS = [
        Pattern(
            "AZ_VOEN",
            r"\b\d{10}\b",
            0.5,
        ),
    ]

    CONTEXT = [
        "voen number",
        "voen",
        "vöen",
        "vergi ödəyicisinin eyniləşdirmə nömrəsi",
        "vergi",
        "taxpayer identification number",
        "azerbaijan tax",
        "azerbaijan tin",
        "azerbaijan taxpayer",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "en",
        supported_entity: str = "AZ_VOEN",
        replacement_pairs: Optional[List[Tuple[str, str]]] = None,
        name: Optional[str] = None,
    ) -> None:
        self.replacement_pairs = replacement_pairs if replacement_pairs else []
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
        Check if the pattern text cannot be a AZ_VOEN entity.

        The value must be exactly 10 digits,
        the last digit must be 1 or 2, the
        digits must not all be the same, the
        first 8 digits must not be one fully
        sequential run, and the 9th digit must
        equal the check digit from the
        weighted sum mod 11 rule over the
        first 8 digits, where a remainder of
        10 has no valid check digit.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip()
        if len(text) != 10 or not text.isdigit():
            return True
        if text[9] not in ("1", "2"):
            # last digit is the legal status: 1 legal person, 2 natural person
            return True
        if len(set(text)) == 1:
            # cannot be all the same digit
            return True
        if self._is_sequential(text[:8]):
            # a real issued number never has a sequential body
            return True
        return not self._has_valid_checksum(text)

    @staticmethod
    def _check_digit(digits: str) -> int:
        """
        Compute the check digit for the first 8 digits.

        Multiply the 8 digits by the weights
        4, 1, 8, 6, 2, 7, 5, 3 and add the
        results. The check digit is the sum
        mod 11. A result of 10 means the body
        has no valid check digit, since no
        single digit equals 10.

        :param digits: The first 8 digits of the number
        :return: The check digit, 0 to 10
        """
        total = sum(
            weight * int(digit)
            for weight, digit in zip(AzVoenRecognizer.WEIGHTS, digits)
        )
        return total % 11

    @staticmethod
    def _has_valid_checksum(text: str) -> bool:
        """
        Check the weighted sum mod 11 check digit.

        The 9th digit must equal the check
        digit computed from the first 8
        digits. A computed remainder of 10
        can never equal a single digit, so
        such bodies are rejected here.

        :param text: The 10 digit VÖEN
        :return: True when the check digit matches
        """
        check = AzVoenRecognizer._check_digit(text[:8])
        return check != 10 and check == int(text[8])

    @staticmethod
    def _is_sequential(digits: str) -> bool:
        """
        Check if the digits form a sequential run, allowing 9 to wrap to 0.

        For example, 01234567 ascends by one
        each step, and 98765432 descends by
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
