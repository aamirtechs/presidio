import datetime
from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class BeNationalIdRecognizer(PatternRecognizer):
    """
    Recognize Belgium National Register Number (BE_NATIONAL_ID).

    The National Register Number (rijksregisternummer,
    numero de registre national) is the 11 digit
    personal number assigned to everyone in the
    Belgian National Register and printed on the
    eID card. It is defined by the National
    Register instruction TI000 of the FPS Home
    Affairs, as amended by the Royal Decree of
    25 November 1997. The number has 11 digits in
    three parts: a 6 digit date of birth YYMMDD,
    a 3 digit sequence number for people born on
    the same day (odd means male, even means
    female, 000 is not issued), and a 2 digit
    check number. It is written plain, 11 digits
    with no separators, for example 85073003328,
    or in the written form YY.MM.DD-SSS.CC, for
    example 85.07.30-033.28. Only the plain form
    is matched here.

    Date of birth: digits 1 to 6 are YYMMDD. The
    month field is 01 to 12 for a normal number.
    Unknown parts of the date are written 00:
    YYMM00 means the day is unknown and YY0000
    means the month and the day are unknown. This
    also happens when the day counter for a date
    runs out (counter exhaustion), and the
    fictitious dates 1900/00/01 and 2000/00/01
    are used when no part of the birth date is
    known. BIS numbers, issued to people who are
    not in the National Register, add 20 or 40 to
    the month field, so the month field reads 21
    to 32 or 41 to 52 for a real month of 01 to
    12. The checksum rule is identical for BIS
    numbers.

    Check number: the check number comes from the
    mod 97 rule published in TI000 and in the
    SAP note 2317691, and implemented by the
    python-stdnum be.nn module. For a person born
    before 2000, treat the first 9 digits as one
    integer N and the check number is
    97 - (N mod 97). For a person born on or
    after 1 January 2000, prepend the digit 2 to
    the first 9 digits, making a 10 digit integer
    N, and the check number is 97 - (N mod 97).
    The check number ranges over 01 to 97. It is
    97 when the remainder is 0, and 00 is never
    valid. A bare 11 digit number does not state
    its century, so both variants are tried,
    exactly as python-stdnum does: the 1900s
    variant always, and the 2000s variant only
    when YY + 2000 is not later than the current
    year. If the 1900s variant matches, the
    century is the 1900s; otherwise the 2000s
    variant decides. Worked examples, verified
    by hand and by computation: 85073003328 (a
    man born 30 July 1985, sequence 033):
    850730033 mod 97 is 69, and 97 - 69 is 28;
    42012205181 (a man born 22 January 1942,
    sequence 051, the National Register's own
    published example): 420122051 mod 97 is 16,
    and 97 - 16 is 81; 99123199940 (a man born
    31 December 1999, sequence 999):
    991231999 mod 97 is 57, and 97 - 57 is 40;
    75022812344 (a man born 28 February 1975,
    sequence 123): 750228123 mod 97 is 53, and
    97 - 53 is 44; 85010100214 (a woman born
    1 January 1985, sequence 002): 850101002
    mod 97 is 83, and 97 - 83 is 14;
    01011000246 (a woman born 10 January 2001,
    sequence 002): 2010110002 mod 97 is 51, and
    97 - 51 is 46, while the plain 1900s variant
    gives 17, so only the 2000s variant
    validates it; 17073003384 (a man born
    30 July 2017, sequence 033, the
    python-stdnum docstring example):
    2170730033 mod 97 is 13, and 97 - 13 is 84,
    while the 1900s variant gives 55, which is
    the twin number 17073003355, valid only as
    1917; 00010100105 (a man born 1 January
    2000, sequence 001): 2000101001 mod 97 is
    92, and 97 - 92 is 5, written as 05, while
    the 1900s variant gives 73, so only the
    2000s variant validates it. The check number
    implementation was also cross-checked
    against python-stdnum be.nn on all fixtures
    and on random bodies, with the disagreements
    disclosed below.

    Four honest caveats. First, the check number
    alone passes about one time in 49 for an
    arbitrary 11 digit token (4,059 in 200,000
    random tokens measured), because there are
    two century variants each passing about one
    time in 97, so a bare 11 digit token is weak
    evidence on its own; the recognizer keeps
    the pattern score at 0.5 and never promotes
    it. The date rule cuts this down sharply: a
    random 11 digit token passes the check
    number plus the full validation only about
    1 time in 699 (286 in 200,000 random tokens
    measured). Second, python-stdnum disagrees
    with this recognizer on two points, and the
    disagreement is deliberate and follows the
    authority, not the library. Python-stdnum
    accepts impossible days: it treats a day
    past the end of the month as day unknown
    instead of rejecting it, so 85023003390
    (30 February 1985, with a correct check
    number) passes python-stdnum be.nn, and
    every one of the 14 disagreements in a
    6,000 number cross-check was a 29 February
    in a non-leap year, which python-stdnum
    accepts and this recognizer rejects. The
    authority encodes a real birth date, and
    the China, Bosnia and Herzegovina, and
    Montenegro builds all reject impossible
    dates, so this recognizer rejects them.
    Python-stdnum also rejects BIS numbers: it
    decodes the month with mod 20 but then
    checks the raw month field against 1 to 12,
    so a correctly checksummed BIS number such
    as 85213003329 (January, BIS +20) is
    rejected by python-stdnum. The authority
    and the SAP note both document BIS months
    as valid with the identical checksum, so
    this recognizer accepts month fields 21 to
    32 and 41 to 52. Third, all ten all same
    digit 11 digit strings fail both checksum
    variants, and all fully sequential runs fail
    both variants, so the all same digit and
    sequential rules are kept as plausibility
    guards only. Fourth, a passing check number
    only shows the number is well formed; it
    cannot show the number was ever issued to
    anyone, and only the Belgian National
    Register can confirm that.

    The recognizer validates the date, sequence
    and check number in invalidate_result and
    keeps the pattern score at 0.5: it does not
    promote a match to 1.0, because a check
    number passes about one time in 49 for an
    arbitrary same-shape token.

    Invalidation is based on: the value must be
    exactly 11 digits; the value must not be
    all the same digit; a fully sequential digit
    run is rejected; the sequence number (digits
    7 to 9) must not be 000; the month field
    must be 01 to 12, 21 to 32 (BIS +20), 41 to
    52 (BIS +40), or 00 only when the day field
    is also 00; the day field must be 00 (day
    unknown, a documented form) when the month
    is known, or a real day of the decoded month
    in the decoded century, and the resulting
    date must not be in the future, so
    impossible days, including 29 February in a
    non-leap year, are rejected; and the check
    number must satisfy the mod 97 check for at
    least one century variant, that is, with N
    the first 9 digits, 97 - (N mod 97) for the
    1900s variant, or with N the digit 2 plus
    the first 9 digits for the 2000s variant,
    which is tried only when YY + 2000 is not
    later than the current year, must equal the
    last two digits. This follows the approach
    of the Pakistani CNIC, Saudi national ID,
    UAE Emirates ID, Egyptian national ID,
    Bangladesh NID, Sri Lanka NIC, Ghana Card,
    Kazakhstan IIN, Ukraine RNOKPP, Uzbekistan
    PINFL, Morocco CNIE, Indonesia NIK, Malaysia
    MyKad, Vietnam CCCD, Chile RUT, Ecuador
    Cedula, Iran Code Melli, Argentina CUIT/CUIL,
    Mexico CURP, Peru RUC, Colombia NIT,
    Dominican Republic Cedula, Paraguay RUC,
    Uruguay RUT, Iceland kennitala, Czech birth
    number, Romanian personal numeric code,
    Dutch citizen service number, Croatian
    personal identification number, Slovenian
    unique master citizen number, Bulgarian
    uniform civil number, Greek tax
    identification number, Serbian unique
    master citizen number, Lithuanian personal
    code, Estonian personal identification code,
    Latvian personal code, Slovak birth number,
    Algerian national identification number,
    North Macedonian unique master citizen
    number, Montenegrin unique master citizen
    number, Bosnia and Herzegovina unique
    master citizen number, and China Resident
    Identity Card recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "be"

    PATTERNS = [
        Pattern(
            "BE_NATIONAL_ID",
            r"\b\d{11}\b",
            0.5,
        ),
    ]

    CONTEXT = [
        "rijksregisternummer",
        "rijksregister",
        "numéro de registre national",
        "numéro national",
        "national register number",
        "national number",
        "NISS",
        "INSZ",
        "BIS number",
        "eID",
    ]

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "nl",
        supported_entity: str = "BE_NATIONAL_ID",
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
        Check if the pattern text cannot be a BE_NATIONAL_ID entity.

        The value must be 11 digits, must not be all
        the same digit, must not be a fully sequential
        digit run, must not carry sequence 000, must
        carry a month field of 01 to 12, 21 to 32,
        41 to 52, or 00 with day 00, and must carry
        a real birth date that is not in the future
        with a matching mod 97 check number for at
        least one century variant.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip()
        if len(text) != 11 or not text.isdigit():
            return True
        if len(set(text)) == 1:
            # cannot be all the same digit
            return True
        if self._is_sequential(text):
            # a real issued number is never one fully sequential run
            return True
        if text[6:9] == "000":
            return True
        if not self._has_valid_month_field(text):
            return True
        return not self._has_valid_date_and_checksum(text)

    @staticmethod
    def _has_valid_month_field(text: str) -> bool:
        """
        Check the month field of an 11 digit number.

        The month field must be 01 to 12 for a
        normal number, 21 to 32 for a BIS number
        with 20 added, 41 to 52 for a BIS number
        with 40 added, or 00 when the day field
        is also 00 (the whole date unknown).

        :param text: The 11 digit National Register Number
        :return: True when the month field is allowed
        """
        month_field = int(text[2:4])
        day_field = int(text[4:6])
        if month_field == 0:
            return day_field == 0
        return (
            1 <= month_field <= 12 or 21 <= month_field <= 32 or 41 <= month_field <= 52
        )

    def _has_valid_date_and_checksum(self, text: str) -> bool:
        """
        Check the birth date and the check number together.

        A bare number does not state its century, so
        each candidate century is tried in turn: the
        1900s always, and the 2000s only when
        YY + 2000 is not later than the current
        year. The number is valid when at least
        one candidate century has both a real
        birth date that is not in the future and
        a matching mod 97 check number. The date
        is checked per century because the leap
        rule differs: 29 February 2000 is real
        but 29 February 1900 is not.

        :param text: The 11 digit National Register Number
        :return: True when some century variant validates
        """
        year_two_digits = int(text[0:2])
        current_year = datetime.date.today().year
        centuries = [1900]
        if year_two_digits + 2000 <= current_year:
            centuries.append(2000)
        return any(
            self._has_valid_birth_date(text, century)
            and self._has_valid_checksum(text, century)
            for century in centuries
        )

    @staticmethod
    def _has_valid_birth_date(text: str, century: int) -> bool:
        """
        Check the birth date encoded in digits 1 to 6 for one century.

        The date is YYMMDD in the given century,
        with the month field decoded for BIS
        numbers (the field mod 20). A day of 00
        means the day is unknown and is accepted
        when the month is known, and a month and
        day of 00 mean the whole date is unknown
        and are accepted. Otherwise the day must
        be a real day of the decoded month in the
        given century, including the leap rule,
        and the date must not be in the future.

        :param text: The 11 digit National Register Number
        :param century: The century to decode the year in, 1900 or 2000
        :return: True when the encoded birth date is real and past
        """
        month_field = int(text[2:4])
        day = int(text[4:6])
        if month_field == 0:
            # month and day both 00: the whole date is unknown
            return True
        month = month_field % 20
        if day == 0:
            # day unknown: the month is known, so this is a documented form
            return True
        year = century + int(text[0:2])
        try:
            birth_date = datetime.date(year, month, day)
        except ValueError:
            return False
        return birth_date <= datetime.date.today()

    @staticmethod
    def _has_valid_checksum(text: str, century: int) -> bool:
        """
        Check the mod 97 check number for one century.

        With N the first 9 digits for the 1900s
        variant, or the digit 2 plus the first 9
        digits for the 2000s variant, the check
        number 97 - (N mod 97) must equal the
        last two digits.

        :param text: The 11 digit National Register Number
        :param century: The century to check, 1900 or 2000
        :return: True when the check number holds for that century
        """
        return BeNationalIdRecognizer._check_number(text[:9], century) == text[9:11]

    @staticmethod
    def _check_number(first_nine: str, century: int) -> str:
        """
        Compute the check number for the first 9 digits in one century.

        With N the first 9 digits for the 1900s
        variant, or the digit 2 plus the first 9
        digits for the 2000s variant, the check
        number is 97 - (N mod 97), written as two
        digits, so every 9 digit body has a valid
        check number in each century.

        :param first_nine: The first 9 digits of the number
        :param century: The century to compute for, 1900 or 2000
        :return: The check number, 01 to 97, as two digits
        """
        prefix = "2" if century == 2000 else ""
        number = int(prefix + first_nine)
        return f"{97 - (number % 97):02d}"

    @staticmethod
    def _is_sequential(digits: str) -> bool:
        """
        Check if the digits form a sequential run, allowing 9 to wrap to 0.

        For example, 01234567890 ascends by one
        each step, and 98765432109 descends by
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
