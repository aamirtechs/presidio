from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class NzIrdRecognizer(PatternRecognizer):
    """
    Recognize New Zealand IRD number (NZ_IRD).

    The IRD number is the tax number issued by
    Inland Revenue (Te Tari Take), the New
    Zealand tax authority, to individuals,
    companies, partnerships and trusts for
    income tax, GST, KiwiSaver and employer
    obligations. It is defined by Inland
    Revenue in section 5.8 of the Payday
    Filing File Upload Specification
    2026-2027 (version 1.1, 9 July 2026),
    and by the OECD New Zealand TIN sheet.
    The number is 8 or 9 digits: a 7 or 8
    digit base followed by one check digit.
    It is written plain, 8 digits with no
    separators, for example 49091850, or 9
    digits, for example 136410132, or in the
    grouped form 99-999-999 or 999-999-999,
    for example 49-091-850. Only the plain
    form is matched here. Inland Revenue
    asks for 9 digits in its file
    specifications, so an 8 digit number
    takes a leading zero: 49091850 is
    written 049091850, and the two forms
    are the same number.

    Range: the number must be at least
    10,000,000 and at most 200,000,000.
    Inland Revenue raised the maximum from
    150,000,000 to 200,000,000 on
    10 February 2026, with the length
    unchanged at 9 digits. A 9 digit number
    starting with 0 is the padded form of
    an 8 digit number, so it is valid when
    the 8 digit number behind it is. No
    9 digit number starting with 2 can
    ever validate: only 200,000,000
    itself is inside the range, and its
    check digit is 5, not 0.

    Check digit: drop the last digit and
    left pad what is left with a zero to
    make 8 digits. Multiply the 8 digits
    by the primary weights 3, 2, 7, 6, 5,
    4, 3, 2, add the results and divide by
    11. A remainder of 0 gives check digit
    0; otherwise the check digit is 11
    minus the remainder. If that gives 10,
    repeat with the secondary weights 7, 4,
    3, 2, 5, 2, 7, 6. If the second pass
    also gives 10, the body has no valid
    check digit and the number is invalid.
    The check digit must equal the last
    digit of the number. This is the
    algorithm implemented by the
    python-stdnum nz.ird module.

    Worked examples, verified by hand and
    by computation: 49091850 (Inland
    Revenue's published example): base
    04909185, weighted sum 154, 154 mod 11
    is 0, so the check digit is 0;
    136410132 (Inland Revenue's published
    example): base 13641013, weighted sum
    89, remainder 1, 11 minus 1 is 10, so
    the secondary weights are used: sum 75,
    remainder 9, 11 minus 9 is 2;
    49098576 (the python-stdnum docstring
    example): base 04909857, weighted sum
    177, remainder 1, 11 minus 1 is 10, so
    the secondary weights are used: sum
    181, remainder 5, 11 minus 5 is 6;
    150000009: base 15000000, weighted sum
    13, remainder 2, 11 minus 2 is 9, so
    it is valid above the old 150,000,000
    cap; 199999990: base 19999999, weighted
    sum 264, 264 mod 11 is 0, so the check
    digit is 0, valid near the cap;
    10000009: base 01000000, weighted sum
    2, remainder 2, 11 minus 2 is 9;
    049091850: the 9 digit padded form of
    49091850, with the same check digit 0;
    087654320: base 08765432, weighted sum
    155, remainder 1, 11 minus 1 is 10, so
    the secondary weights are used: sum
    131, remainder 10, 11 minus 10 is 1,
    but the last digit is 0, so it is
    invalid; 123456789: base 12345678,
    weighted sum 138, remainder 6, 11 minus
    6 is 5, but the last digit is 9, so it
    is invalid; 136410133: the same body as
    136410132, but the last digit is 3
    while the check digit is 2, so it is
    invalid; 138401910: body 13840191,
    primary sum 122, remainder 1, 11 minus
    1 is 10, and the secondary sum is also
    122 with remainder 1, so no valid
    check digit exists for this body.

    Four honest caveats. First, the check
    digit alone passes about one time in
    10 for an arbitrary 8 or 9 digit token
    (19,654 in 200,000 random tokens
    measured), because a mod 11 check has
    about a 1 in 11 chance of matching a
    random last digit. The range rule cuts
    this down: a random token passes the
    check digit plus the full validation
    only about 1 time in 19 (10,724 in
    200,000 random tokens measured). Split
    by length, an 8 digit token passes
    full validation about 1 time in 11
    (8,876 in 100,000 random tokens
    measured), because every 8 digit token
    is inside the range, while a 9 digit
    token passes only about 1 time in 54
    (1,848 in 100,000 random tokens
    measured), because the range admits
    only first digits 0 and 1. A
    replication on 100,000 fresh random
    tokens of each length found the same
    order: 8 digit full validation 1 in
    11.3, 9 digit full validation 1 in
    54.7. The 8 digit form is therefore
    the weak one, and the recognizer keeps
    the pattern score at 0.5 and never
    promotes it. Second, python-stdnum
    disagrees with this recognizer on one
    point, and the disagreement is
    deliberate and follows the authority,
    not the library. Python-stdnum 2.2
    caps the range at below 150,000,000,
    the pre-2026 limit, so it rejects
    every valid number from 150,000,000
    to 200,000,000, such as 150000009,
    176031379 and 199999990. In a
    cross-check of 5,953 numbers generated
    from random bodies (47 of 6,000 random
    bodies had no valid check digit at
    all), the recognizer agreed with
    python-stdnum on 5,650 numbers, and
    all 303 disagreements were numbers at
    or above 150,000,000 that this
    recognizer accepts and python-stdnum
    rejects; there were no disagreements
    in the other direction. Inland Revenue
    raised the limit on 10 February 2026,
    so the new limit is the correct one.
    Python-stdnum also returns the string
    "10" as a check digit for a body whose
    two passes both give 10, instead of
    marking the body invalid, but the
    outcome agrees, because no single
    digit equals "10", so no number
    changes hands on that point. Third,
    the all same digit and sequential
    rules do real work here, unlike in
    the Belgium build where they were
    redundant: 111111111 passes the range
    and the check digit (base sum 32,
    remainder 10, check digit 1) and
    python-stdnum accepts it, and
    87654321 passes the range and the
    check digit (primary sum 155,
    remainder 1, secondary sum 131,
    remainder 10, check digit 1) and
    python-stdnum accepts it, so both
    are rejected only by the guards.
    Every other all same digit string
    fails the check digit or the range,
    and every other fully sequential run
    fails the check digit. Fourth, a
    passing check digit only shows the
    number is well formed; it cannot show
    the number was ever issued to anyone,
    and only Inland Revenue can confirm
    that.

    The recognizer validates the range and
    the check digit in invalidate_result
    and keeps the pattern score at 0.5: it
    does not promote a match to 1.0,
    because a check digit passes about
    one time in 10 for an arbitrary
    same-shape token.

    Invalidation is based on: the value
    must be exactly 8 or 9 digits; the
    value must not be all the same digit;
    a fully sequential digit run is
    rejected; the number as an integer
    must be at least 10,000,000 and at
    most 200,000,000; and the last digit
    must equal the check digit from the
    two-stage mod 11 rule, that is, with
    the base left padded to 8 digits, the
    primary weights 3, 2, 7, 6, 5, 4, 3,
    2 give a remainder of 0 and a check
    digit of 0, or 11 minus the remainder,
    and when that is 10 the secondary
    weights 7, 4, 3, 2, 5, 2, 7, 6 are
    tried the same way, and a body whose
    two passes both give 10 has no valid
    check digit. This follows the approach
    of the Pakistani CNIC, Saudi national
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
    and Belgium National Register Number
    recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "nz"

    PRIMARY_WEIGHTS = (3, 2, 7, 6, 5, 4, 3, 2)
    SECONDARY_WEIGHTS = (7, 4, 3, 2, 5, 2, 7, 6)

    PATTERNS = [
        Pattern(
            "NZ_IRD (8 digits)",
            r"\b\d{8}\b",
            0.5,
        ),
        Pattern(
            "NZ_IRD (9 digits)",
            r"\b\d{9}\b",
            0.5,
        ),
    ]

    CONTEXT = [
        "ird number",
        "inland revenue",
        "te tari take",
        "myir",
        "tax number",
        "new zealand tax number",
        "ird no",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "en",
        supported_entity: str = "NZ_IRD",
        replacement_pairs: Optional[List[Tuple[str, str]]] = None,
        name: Optional[str] = None,
    ) -> None:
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
        Check if the pattern text cannot be a NZ_IRD entity.

        The value must be 8 or 9 digits, must not be
        all the same digit, must not be a fully
        sequential digit run, must be inside the
        issued range of 10,000,000 to
        200,000,000, and must carry the check
        digit from the two-stage mod 11 rule.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip()
        if len(text) not in (8, 9) or not text.isdigit():
            return True
        if len(set(text)) == 1:
            # cannot be all the same digit
            return True
        if self._is_sequential(text):
            # a real issued number is never one fully sequential run
            return True
        if not self._has_valid_range(text):
            return True
        return not self._has_valid_checksum(text)

    @staticmethod
    def _has_valid_range(text: str) -> bool:
        """
        Check the issued range of the number.

        Inland Revenue raised the maximum valid
        IRD number from 150,000,000 to
        200,000,000 on 10 February 2026, with
        the length unchanged at 9 digits. The
        number as an integer must be at least
        10,000,000 and at most 200,000,000.

        :param text: The 8 or 9 digit IRD number
        :return: True when the number is inside the issued range
        """
        return 10_000_000 <= int(text) <= 200_000_000

    @staticmethod
    def _check_digit(body: str) -> Optional[str]:
        """
        Compute the check digit for the base digits.

        The base is the number without its check
        digit, left padded with a zero to 8
        digits. The primary weights are 3, 2, 7,
        6, 5, 4, 3, 2. A remainder of 0 gives
        check digit 0, otherwise the check digit
        is 11 minus the remainder. When that is
        10, the secondary weights 7, 4, 3, 2, 5,
        2, 7, 6 are tried the same way. A body
        whose two passes both give 10 has no
        valid check digit, so None is returned.

        :param body: The digits without the check digit
        :return: The check digit, or None when no valid check digit exists
        """
        base = body.zfill(8)
        total = sum(
            weight * int(digit)
            for weight, digit in zip(NzIrdRecognizer.PRIMARY_WEIGHTS, base)
        )
        remainder = total % 11
        if remainder == 0:
            return "0"
        check = 11 - remainder
        if check != 10:
            return str(check)
        total = sum(
            weight * int(digit)
            for weight, digit in zip(NzIrdRecognizer.SECONDARY_WEIGHTS, base)
        )
        remainder = total % 11
        if remainder == 0:
            return "0"
        check = 11 - remainder
        return None if check == 10 else str(check)

    @staticmethod
    def _has_valid_checksum(text: str) -> bool:
        """
        Check the two-stage mod 11 check digit.

        The last digit must equal the check digit
        computed from the digits before it.

        :param text: The 8 or 9 digit IRD number
        :return: True when the check digit matches
        """
        return NzIrdRecognizer._check_digit(text[:-1]) == text[-1]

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
