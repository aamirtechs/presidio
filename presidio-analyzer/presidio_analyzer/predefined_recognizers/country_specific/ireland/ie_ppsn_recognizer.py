from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class IePpsnRecognizer(PatternRecognizer):
    """
    Recognize the Irish Personal Public Service Number (IE_PPSN).

    The Personal Public Service Number (PPSN)
    is the identifier issued by Revenue, the
    Irish Revenue Commissioners, to
    individuals and to non-individuals such
    as limited companies, trusts,
    partnerships and unincorporated bodies,
    for income tax, social welfare and
    access to public services. It is also
    printed on the Public Services Card.
    The format is defined by Revenue and
    implemented by the python-stdnum
    ie.pps module.

    The number is 7 digits followed by one
    check letter, optionally followed by a
    second letter, for example 6433435F,
    6433435FT or 6433435OA. The check
    letter is A to W, never X, Y or Z.
    The second letter, when present, is A
    for individuals or B for newer numbers
    (accepted on all new PPS numbers as of
    2024) or H for non-individuals, under
    the 2013 format. Pre-2013 numbers may
    carry W (formerly used for married
    women), T or X as the second letter;
    those letters are ignored by the check.

    Check letter: multiply the 7 digits by
    the weights 8, 7, 6, 5, 4, 3, 2 and add
    the results. When a second letter is
    present and it is A, B or H, add 9
    times its value, where A is 1, B is 2
    and H is 8. When the second letter is
    W, T or X, or there is no second
    letter, add nothing. Divide the sum by
    23. A remainder of 0 gives check letter
    W, otherwise the check letter is the
    letter at that position in the alphabet
    WABCDEFGHIJKLMNOPQRSTUV, where W is 0,
    A is 1 and V is 22. This is the
    algorithm implemented by the
    python-stdnum ie.pps module, which
    delegates the check to ie.vat.

    Worked examples, verified by hand and
    by computation against python-stdnum
    ie.pps: 1234567FA: digit sum 112, plus
    9 for the second letter A, is 121,
    121 mod 23 is 6, so the check letter
    is F; 6433435F: digit sum 144, 144 mod
    23 is 6, so the check letter is F;
    6433435FT: digit sum 144, the second
    letter T is ignored, so the check
    letter is F; 6433435FW: digit sum 144,
    the second letter W is ignored, so the
    check letter is F; 6433435OA: digit sum
    144, plus 9 for the second letter A,
    is 153, 153 mod 23 is 15, so the check
    letter is O; 6433435IH: digit sum 144,
    plus 72 for the second letter H, is
    216, 216 mod 23 is 9, so the check
    letter is I; 1234567TW: digit sum 112,
    the second letter W is ignored, 112
    mod 23 is 20, so the check letter is
    T; 1234577IA: digit sum 115, plus 9
    for the second letter A, is 124, 124
    mod 23 is 9, so the check letter is I;
    8473625E: digit sum 189, 189 mod 23 is
    5, so the check letter is E; 1234567T:
    digit sum 112, 112 mod 23 is 20, so
    the check letter is T; 1234567OB:
    digit sum 112, plus 18 for the second
    letter B, is 130, 130 mod 23 is 15, so
    the check letter is O; 1234567WH:
    digit sum 112, plus 72 for the second
    letter H, is 184, 184 mod 23 is 0, so
    the check letter is W; 6433435E: digit
    sum 144, 144 mod 23 is 6, so the check
    letter is F, not E, so it is invalid;
    6433435VH: digit sum 144, plus 72 for
    the second letter H, is 216, 216 mod
    23 is 9, so the check letter is I, not
    V, so it is invalid; 1234567TH: digit
    sum 112, plus 72 for the second letter
    H, is 184, 184 mod 23 is 0, so the
    check letter is W, not T, so it is
    invalid. The last example deserves a
    note: 1234567T on its own is valid,
    because with no second letter the check
    is 112 mod 23 is 20, so T. Revenue
    publishes 1234567TH as a TRN example,
    and under the old-format reading, where
    the second letter is ignored, T is the
    correct check. Python-stdnum rejects
    1234567TH, because H triggers the
    2013-format check, which expects W.
    This recognizer follows python-stdnum.

    Three honest caveats. First, the check
    letter alone passes about one time in
    23 for an arbitrary pattern-shaped
    token: 8,585 in 200,000 random 8
    character tokens measured, about 1 in
    23.3, and 8,859 in 200,000 random 9
    character tokens measured, about 1 in
    22.6. A fully random 8 character
    alphanumeric string passes the whole
    validation only about 1 time in
    200,000 in the same measurement (1 in
    200,000 random strings), because the
    shape itself is rare: 7 digits in a
    row, then a letter from A to W. The
    recognizer therefore keeps the pattern
    score at 0.5 and never promotes it.
    Second, a passing check letter only
    shows the number is well formed; it
    cannot show the number was ever issued
    to anyone, and only Revenue can
    confirm that. Third, the all same digit
    rule does real work here: every
    all-same-digit 7 digit body passes the
    checksum with its computed check letter
    (for example 0000000W, 1111111L and
    2222222A) and python-stdnum accepts
    them, so they are rejected only by the
    guard.

    One deliberate departure from the
    sibling recognizers: there is no
    sequential-digit guard here. The
    sibling family rejects fully sequential
    digit runs, but Revenue itself
    publishes 1234567T as its example TRN,
    and five of the verified fixtures
    (1234567FA, 1234567TW, 1234567T,
    1234567OB, 1234567WH) use the body
    1234567, which is an ascending run. A
    sequential guard would reject the
    authority's own example number, so
    sequential bodies with a correct check
    letter are accepted. Only the
    all-same-digit guard is kept.

    The recognizer validates the check
    letter in invalidate_result and keeps
    the pattern score at 0.5: it does not
    promote a match to 1.0, because a check
    letter passes about one time in 23 for
    an arbitrary same-shape token. The
    score follows the sibling family
    convention; the repo rulebook score
    band table suggests 0.05 to 0.1 for
    bare digit runs, and a maintainer may
    ask for a lower score, so the score
    and the measured rates are stated
    plainly here for review.

    The bare word "pps" is kept as a
    context word, unlike the bare word
    "ird" in the New Zealand recognizer,
    which was left out because substring
    matching fires on "third" and "bird".
    Context matching works on lemmas, and
    the obvious collision, "apps",
    lemmatizes to "app", which does not
    contain "pps": tested with hand-built
    NLP artifacts, "my apps 1234567T"
    stays at 0.5 with "pps" as the context
    word, while "my pps 1234567T" rises
    to 0.85. The remaining risk is a rare
    proper noun whose lemma keeps "pps",
    such as "Topps".

    Invalidation is based on: the value
    must be exactly 8 or 9 characters; the
    first 7 characters must be digits; the
    check letter must be A to W; the second
    letter, when present, must be A, B, H,
    W, T or X; the 7 digits must not all
    be the same digit; and the check letter
    must equal the letter computed from the
    7 digits and the second letter by the
    mod 23 rule above. This follows the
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
    New Zealand IRD number, and Belgium
    National Register Number recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "ie"

    ALPHABET = "WABCDEFGHIJKLMNOPQRSTUV"
    WEIGHTS = (8, 7, 6, 5, 4, 3, 2)
    SECOND_LETTER_VALUES = {"A": 1, "B": 2, "H": 8}

    PATTERNS = [
        Pattern(
            "IE_PPSN (8 characters)",
            r"\b\d{7}[A-W]\b",
            0.5,
        ),
        Pattern(
            "IE_PPSN (9 characters)",
            r"\b\d{7}[A-W][ABHWTX]\b",
            0.5,
        ),
    ]

    CONTEXT = [
        "pps number",
        "ppsn",
        "pps",
        "personal public service number",
        "public services card",
        "revenue",
        "social welfare",
        "pps no",
        "irish tax number",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "en",
        supported_entity: str = "IE_PPSN",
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
        Check if the pattern text cannot be an IE_PPSN entity.

        The value must be 8 or 9 characters, the
        first 7 must be digits, the check letter
        must be A to W, the second letter, when
        present, must be A, B, H, W, T or X, the
        7 digits must not all be the same digit,
        and the check letter must equal the
        letter computed by the mod 23 rule.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip().upper()
        if len(text) not in (8, 9):
            return True
        if not text[:7].isdigit():
            return True
        if text[7] not in self.ALPHABET:
            return True
        if len(text) == 9 and text[8] not in "ABHWTX":
            return True
        if len(set(text[:7])) == 1:
            # cannot be all the same digit
            return True
        return not self._has_valid_checksum(text)

    @staticmethod
    def _check_letter(digits: str, second_letter: Optional[str] = None) -> str:
        """
        Compute the check letter for the 7 digits.

        Multiply the 7 digits by the weights 8,
        7, 6, 5, 4, 3, 2 and add the results.
        When the second letter is A, B or H,
        add 9 times its value, where A is 1, B
        is 2 and H is 8. A second letter of W,
        T or X, or no second letter, adds
        nothing. The remainder of the sum
        divided by 23 gives the check letter
        from the alphabet
        WABCDEFGHIJKLMNOPQRSTUV, where a
        remainder of 0 gives W.

        :param digits: The 7 digits of the number
        :param second_letter: The second letter, when present
        :return: The check letter
        """
        total = sum(
            weight * int(digit)
            for weight, digit in zip(IePpsnRecognizer.WEIGHTS, digits)
        )
        if second_letter in IePpsnRecognizer.SECOND_LETTER_VALUES:
            total += 9 * IePpsnRecognizer.SECOND_LETTER_VALUES[second_letter]
        return IePpsnRecognizer.ALPHABET[total % 23]

    @staticmethod
    def _has_valid_checksum(text: str) -> bool:
        """
        Check the mod 23 check letter.

        The check letter must equal the letter
        computed from the 7 digits and the
        second letter, when present.

        :param text: The 8 or 9 character PPS number
        :return: True when the check letter matches
        """
        second_letter = text[8] if len(text) == 9 else None
        return IePpsnRecognizer._check_letter(text[:7], second_letter) == text[7]
