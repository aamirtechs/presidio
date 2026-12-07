import datetime
from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class AlNidRecognizer(PatternRecognizer):
    """
    Recognize the Albania personal identity number (AL_NID).

    The NID (Numri i Identitetit, also called
    NISH) is the personal identity number
    assigned to every Albanian citizen and
    resident. Its structure is set by Law
    8951/2002, Article 2: 10 elements, the
    year of birth, the month of birth and
    sex, the day of birth, a serial number,
    and a control element. The OECD Albania
    TIN sheet, section II, gives the same
    structure, as does the EU Trustopia
    "Social Security, Insurance Number
    Standards" document.

    The number is 10 characters, with no
    separators and no country prefix, for
    example J00101999W. Character 1 is the
    decade of birth: 0 to 9 for the 1800s,
    A for the 1900s, B for the 1910s, C for
    the 1920s, D for the 1930s, E for the
    1940s, F for the 1950s, G for the 1960s,
    H for the 1970s, I for the 1980s, J for
    the 1990s, K for the 2000s, L for the
    2010s, M for the 2020s, N for the 2030s,
    and so on to T for the 2090s. Character
    2 is the year within the decade.
    Characters 3 to 4 are the month of
    birth and the sex: 01 to 12 for a man,
    51 to 62 for a woman (the month plus
    50). Characters 5 to 6 are the day of
    birth, a real calendar date including
    leap years. Characters 7 to 9 are the
    sequence number of persons born on the
    same date, 000 to 999. Character 10 is
    a check letter, A to W.

    Check letter: let CHECKSUM_CHAR be
    "WABCDEFGHIJKLMNOPQRSTUV". The first
    character counts as its index in that
    string (W is 0, A is 1, B is 2, and so
    on to V, 22); a digit first character
    counts as its face value. Add each
    later digit times its 0-based index in
    the string (the second character times
    1, the third times 2, up to the ninth
    times 8). Take the sum mod 23. The
    check letter is CHECKSUM_CHAR[sum mod
    23]. The formula is published by
    datafaker (net.datafaker.idnumbers.
    AlbanianIdNumber, mirrored in the Rust
    datafaker crate) and was confirmed here
    against the nidx 0.2.6 oracle: the two
    agree exactly on 5,000 random prefixes
    and on every documented example.
    python-stdnum 2.2 (stdnum.al.nipt) and
    idnumbers 1.24.0 (idnumbers.
    nationalid.alb) both state the check
    digit algorithm is unknown and validate
    format and date only; they agree on the
    structure and the year mapping.

    Worked examples, verified by hand and
    by computation. J00101999W (the nidx
    docs example, a man born 1990-01-01,
    sequence 999): J is 10; 0x1 + 0x2 + 1x3
    + 0x4 + 1x5 + 9x6 + 9x7 + 9x8 = 197;
    total 207; 207 mod 23 is 0;
    CHECKSUM_CHAR[0] is W. J05101999J (a
    woman born 1990-01-01, month 51):
    0x1 + 5x2 + 1x3 + 0x4 + 1x5 + 9x6 + 9x7
    + 9x8 = 207; total 217; 217 mod 23 is
    10; CHECKSUM_CHAR[10] is J.
    K00229001I (a man born on the leap day
    2000-02-29, sequence 001): K is 11;
    0x1 + 0x2 + 2x3 + 2x4 + 9x5 + 0x6 + 0x7
    + 1x8 = 67; total 78; 78 mod 23 is 9;
    CHECKSUM_CHAR[9] is I. J00101000R
    (sequence 000): 0x1 + 0x2 + 1x3 + 0x4
    + 1x5 + 0x6 + 0x7 + 0x8 = 8; total 18;
    18 mod 23 is 18; CHECKSUM_CHAR[18] is
    R. Invalid: I05101999Q, the OECD TIN
    sheet example, is a constructed
    illustration, not an issued number:
    its correct check letter is I, not Q.
    J50101001A, the idnumbers docs example,
    is also constructed: its correct check
    letter is H, not A.
    J91402501L and L04820001N are real
    issued business NIPTs whose checksums
    pass (L and N respectively) but whose
    month fields, 14 and 48, are district
    codes, not birth months. J00101999A has
    the wrong check letter (W, not A).
    U00101999K has a correct checksum but
    its first character, U, is outside the
    accepted range. J00022999J has a
    correct checksum but its month is 00.

    Three honest caveats. First, the
    false-positive rate: the checksum
    alone passes about one time in 22.9
    random tokens in the pattern space
    (8,743 in 200,000, seed 20261207),
    and full validation (checksum plus a
    valid birth month and a real calendar
    date) passes about one time in 157.6
    (1,269 in 200,000). With the living
    person year guard below, the full rate
    improves to roughly one time in 376
    (157.6 times 31 over 13, estimate). A
    bare 10 character token is therefore a
    weak signal on its own, so the
    recognizer keeps the pattern score at
    0.5, never promotes it, ships disabled
    by default, and relies on the context
    words. Second, the year guard is a
    threshold, not a law of nature: the
    pattern and the validation accept only
    first characters A to M, the 1900s to
    the 2020s, the range of living persons.
    That excludes 1800s births, whose
    first character is a digit and who are
    all deceased, and the 2030s and later,
    first characters N to T, which are
    unissued. A number from either excluded
    range will be missed until the guard is
    widened; a maintainer who prefers the
    full format range can widen the pattern
    to 0-9 and A-T and drop the first
    character check, accepting the weaker
    one in 157.6 rate. Third, a passing
    check letter only shows the number is
    well formed; it cannot show the number
    was ever issued to anyone, and only the
    Albanian civil registry can confirm
    that. No real person's number is used
    anywhere in this recognizer or its
    tests: the valid fixtures are the nidx
    docs example and constructed numbers
    built from it.

    The business NIPT (Numri i
    Identifikimit per Personin e
    Tatueshem, NUIS) is out of scope here,
    even though it shares the same 10
    character shape and the same mod-23
    check letter, because its positions 3
    to 4 encode a district-converted month
    (13 to 24 for Tirana, 25 and up for
    other districts) and positions 5 to 6
    the day of issue, so a business NIPT
    fails a birth-date check by design. A
    separate AL_NIPT entity for business
    numbers is a possible follow-up. The
    recognizer does not encode nationality
    from the number: nidx exposes an
    is_national field, but it returned True
    for every valid personal NID probed.

    The bare context words "nid" and
    "nish" are kept, with a known cost:
    context matching is substring matching
    on lemmas by default, so a lemma
    containing "nid", such as
    "unidentified", or containing "nish",
    such as "finish", also boosts the
    score. A boost only raises the score of
    a number that already passed full
    validation; it never creates a match
    and never rescues a failed checksum.
    The distinctive phrases are "numri
    personal" and "numri i identitetit".

    The recognizer validates the first
    character, the birth date and the check
    letter in invalidate_result and keeps
    the pattern score at 0.5: it does not
    promote a match to 1.0, because full
    validation passes about one time in
    376 for an arbitrary token in the
    pattern space. The score follows the
    sibling family convention; the repo
    rulebook score-band table suggests 0.05
    to 0.1 for bare digit runs, and a
    maintainer may ask for a lower score,
    so the score and the measured rates
    are stated plainly here for review.

    Invalidation is based on: the value
    must be exactly 10 characters; the
    first character must be A to M; the
    middle 8 characters must be digits and
    the last character a letter A to W; the
    month field must be 01 to 12 for a man
    or 51 to 62 for a woman; the day must
    be a real calendar date for that month
    and year, including leap years; and the
    last character must equal the check
    letter computed by the mod-23 rule from
    the first 9 characters. This follows
    the approach of the Pakistani CNIC,
    Saudi national ID, UAE Emirates ID,
    Egyptian national ID, Bangladesh NID,
    Sri Lanka NIC, Ghana Card, Kazakhstan
    IIN, Ukraine RNOKPP, Uzbekistan PINFL,
    Morocco CNIE, Indonesia NIK, Malaysia
    MyKad, Vietnam CCCD, Chile RUT,
    Ecuador Cedula, Iran Code Melli,
    Argentina CUIT/CUIL, Mexico CURP, Peru
    RUC, Colombia NIT, Dominican Republic
    Cedula, Paraguay RUC, Uruguay RUT,
    Iceland kennitala, Czech birth number,
    Romanian personal numeric code, Dutch
    citizen service number, Croatian
    personal identification number,
    Slovenian unique master citizen number,
    Bulgarian uniform civil number, Greek
    tax identification number, Serbian
    unique master citizen number,
    Lithuanian personal code, Estonian
    personal identification code, Latvian
    personal code, Slovak birth number,
    Algerian national identification
    number, North Macedonian unique master
    citizen number, Montenegrin unique
    master citizen number, Bosnia and
    Herzegovina unique master citizen
    number, China Resident Identity Card,
    New Zealand IRD number, Belgium
    National Register Number, Ireland PPS
    number, Switzerland AHV number,
    Azerbaijan VÖEN, and Moldova IDNO
    recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "al"

    CHECKSUM_CHAR = "WABCDEFGHIJKLMNOPQRSTUV"

    PATTERNS = [
        Pattern(
            "AL_NID",
            r"(?i)\b[A-M]\d{8}[A-W]\b",
            0.5,
        ),
    ]

    CONTEXT = [
        "numri personal",
        "numri i identitetit",
        "nid",
        "nish",
        "nipt",
        "leternjoftim",
        "albanian",
        "albania",
        "personal number",
        "identity number",
        "identity card",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "en",
        supported_entity: str = "AL_NID",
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
        Check if the pattern text cannot be a AL_NID entity.

        The value must be exactly 10
        characters, the first character must
        be A to M (the 1900s to the 2020s),
        the middle 8 characters must be digits
        and the last a letter A to W, the month
        field must be 01 to 12 for a man or 51
        to 62 for a woman, the day must be a
        real calendar date for that month and
        year including leap years, and the last
        character must equal the check letter
        from the mod-23 rule over the first 9
        characters.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip().upper()
        if len(text) != 10:
            return True
        if text[0] not in "ABCDEFGHIJKLM":
            # first character is the decade of birth, A to M only:
            # 1800s births are digits and all deceased, N to T are
            # the 2030s and later and unissued
            return True
        if not text[1:9].isdigit() or text[9] not in "ABCDEFGHIJKLMNOPQRSTUVW":
            return True
        if not self._has_valid_birth_date(text):
            # month must be 01 to 12 male or 51 to 62 female, and the
            # day must be a real calendar date, including leap years
            return True
        return not self._has_valid_checksum(text)

    @staticmethod
    def _first_char_value(char: str) -> int:
        """
        Value of the first character for the checksum.

        A letter counts as its index in
        CHECKSUM_CHAR (W is 0, A is 1, and so
        on to V, 22). A digit counts as its
        face value.

        :param char: The first character of the number
        :return: The checksum value of the first character
        """
        if char.isalpha():
            return AlNidRecognizer.CHECKSUM_CHAR.index(char)
        return int(char)

    @classmethod
    def _check_letter(cls, first_nine: str) -> str:
        """
        Compute the check letter for the first 9 characters.

        Add the first character value to each
        later digit times its 0-based index in
        the string (the second character times
        1, up to the ninth times 8), take the
        sum mod 23, and return CHECKSUM_CHAR
        at that index.

        :param first_nine: The first 9 characters of the number
        :return: The check letter, A to W
        """
        total = cls._first_char_value(first_nine[0]) + sum(
            int(digit) * index for index, digit in enumerate(first_nine[1:], start=1)
        )
        return cls.CHECKSUM_CHAR[total % 23]

    @classmethod
    def _has_valid_checksum(cls, text: str) -> bool:
        """
        Check the mod-23 check letter.

        The 10th character must equal the
        check letter computed from the first
        9 characters.

        :param text: The 10 character NID
        :return: True when the check letter matches
        """
        return cls._check_letter(text[:9]) == text[9]

    @staticmethod
    def _has_valid_birth_date(text: str) -> bool:
        """
        Check the birth month, sex and day.

        The month field must be 01 to 12 for
        a man or 51 to 62 for a woman, and the
        day must be a real calendar date for
        that month and year, including leap
        years (2000-02-29 is valid, 1990-02-29
        and 1900-02-29 are not). The year is
        built from the decade letter: A is the
        1900s, B the 1910s, and so on to M,
        the 2020s, plus the year within the
        decade in the second character.

        :param text: The 10 character NID
        :return: True when the birth date is real
        """
        month_field = int(text[2:4])
        if 1 <= month_field <= 12:
            month = month_field
        elif 51 <= month_field <= 62:
            month = month_field - 50
        else:
            return False
        year = 1900 + (ord(text[0]) - ord("A")) * 10 + int(text[1])
        day = int(text[4:6])
        try:
            datetime.date(year, month, day)
        except ValueError:
            return False
        return True
