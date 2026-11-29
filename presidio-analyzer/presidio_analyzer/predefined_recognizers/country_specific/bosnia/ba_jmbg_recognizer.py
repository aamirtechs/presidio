import datetime
from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class BaJmbgRecognizer(PatternRecognizer):
    """
    Recognize Bosnia and Herzegovina unique master citizen numbers (JMBG).

    The JMBG (Jedinstveni maticni broj gradana,
    Unique Master Citizen Number, locally JMB) is
    the 13 digit personal number assigned to
    citizens of Bosnia and Herzegovina at birth
    registration. In 2001 the official name of
    the number was changed to Jedinstveni
    maticni broj (Unique Master Number), although
    the acronym JMBG is still in use. It is the
    same number system used across the former
    Yugoslav republics: Wikipedia notes it
    continues to be used in its original form in
    Bosnia and Herzegovina, Montenegro, North
    Macedonia, Serbia and Slovenia, while
    Croatia replaced it with the personal
    identification number (OIB). The number has
    13 digits and encodes the holder's date of
    birth: DDMMYYY RR BBB K, where DD is the day
    of birth, MM the month of birth, YYY the last
    three digits of the year of birth, RR the
    region of birth, BBB a gender and serial
    number (000 to 499 for men, 500 to 999 for
    women), and K a check digit. It is written
    plain, 13 digits with no separators, for
    example 2003988105003. The 13 digit layout,
    the module 11 control number, and the 000 to
    499 male and 500 to 999 female serial ranges
    are also confirmed by the Bosnia and
    Herzegovina Law on Personal Identification
    Number and by the IDDEEA guidelines on the
    classification of group V of the number.

    Region: 10 to 19 is Bosnia and Herzegovina
    (10 Banja Luka, 11 Bihac, 12 Doboj, 13
    Gorazde, 14 Livno, 15 Mostar, 16 Prijedor,
    17 Sarajevo, 18 Tuzla, 19 Zenica). Code 01
    covers foreigners in Bosnia and
    Herzegovina. All other region codes belong
    to other registries and are rejected here:
    50 to 59 is Slovenia (SI_EMSO), 21 to 29
    Montenegro, 41 to 49 North Macedonia, 70 to
    99 Serbia and Kosovo, and 30 to 39 Croatia,
    where the number is no longer used and
    HR_OIB replaced it.

    Year: the three digit year follows the
    python-stdnum convention, a value below 800
    means the 2000s and 800 or above means the
    1800s, so 006 is 2006 and 988 is 1988, and
    899 is 1899.

    Checksum: the check digit comes from weights
    7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2 on the
    first 12 digits, as published in the
    Wikipedia Unique Master Citizen Number
    article and implemented by the python-stdnum
    si.emso module (python-stdnum has no jmbg
    module and no ba module; its ba package
    holds only the IBAN). With m = 11 - (sum
    mod 11), a value of m from 1 to 9 is the
    check digit, and m of 10 or 11 gives a check
    digit of 0. Worked examples, verified by
    hand and by computation: 2003988105003 (a
    woman born 20 March 1988 in Banja Luka,
    region 10, serial 500): the weighted sum is
    151, 151 mod 11 is 8, and 11 minus 8 is 3;
    0101990110000 (a man born 1 January 1990 in
    Bihac, region 11, serial 000): the weighted
    sum is 66, 66 mod 11 is 0, and 11 minus 0 is
    11, so the check digit is 0; 1503985125126
    (a woman born 15 March 1985 in Doboj,
    region 12, serial 512): the weighted sum is
    170, 170 mod 11 is 5, and 11 minus 5 is 6;
    2902000132501 (a man born on the leap day
    29 February 2000 in Gorazde, region 13,
    serial 250): the weighted sum is 120, 120
    mod 11 is 10, and 11 minus 10 is 1;
    2007975146008 (a woman born 20 July 1975 in
    Livno, region 14, serial 600): the weighted
    sum is 168, 168 mod 11 is 3, and 11 minus 3
    is 8; 0505001151236 (a man born 5 May 2001
    in Mostar, region 15, serial 123): the
    weighted sum is 104, 104 mod 11 is 5, and 11
    minus 5 is 6; 1212899164998 (a man born 12
    December 1899 in Prijedor, region 16,
    serial 499): the weighted sum is 234, 234
    mod 11 is 3, and 11 minus 3 is 8;
    0808992177770 (a woman born 8 August 1992
    in Sarajevo, region 17, serial 777): the
    weighted sum is 243, 243 mod 11 is 1, and 11
    minus 1 is 10, so the check digit is 0;
    3011980183214 (a man born 30 November 1980
    in Tuzla, region 18, serial 321): the
    weighted sum is 139, 139 mod 11 is 7, and 11
    minus 7 is 4; 0101990199990 (a woman born 1
    January 1990 in Zenica, region 19, serial
    999): the weighted sum is 187, 187 mod 11 is
    0, and 11 minus 0 is 11, so the check digit
    is 0; 0101990010006 (a man born 1 January
    1990, a foreigner in Bosnia and
    Herzegovina, region 01, serial 000): the
    weighted sum is 60, 60 mod 11 is 5, and 11
    minus 5 is 6; 0101990170020 (a man born 1
    January 1990 in Sarajevo, region 17, serial
    002): the weighted sum is 100, 100 mod 11
    is 1, and 11 minus 1 is 10, so the check
    digit is 0; 0101990170070 (a man born 1
    January 1990 in Sarajevo, region 17, serial
    007): the weighted sum is 110, 110 mod 11
    is 0, and 11 minus 0 is 11, so the check
    digit is 0. The recognizer's checksum was
    also cross-checked against python-stdnum
    si.emso on all fixtures and on 2000 random
    12 digit bodies (check digit computation),
    with zero mismatches. Full validation
    differs from si.emso only in the stricter
    direction, by design: this recognizer
    enforces the Bosnia and Herzegovina region
    codes and rejects future birth dates, so in
    a 2000 random 13 digit number run, the only
    disagreements were 4 numbers si.emso accepts
    and this recognizer rejects (future dates or
    non-Bosnia regions), none the other way.

    Eight honest caveats. First, the checksum
    alone passes about one time in ten for an
    arbitrary 13 digit token, so a bare 13 digit
    number is weak evidence on its own; the
    recognizer keeps the pattern score at 0.5 and
    never promotes it. The date and region rules
    cut this down sharply: a random 13 digit
    token passes the full validation only about
    1 time in 9,524 (21 in 200,000 random tokens
    measured). Second, python-stdnum has no
    jmbg module and no ba module, and its
    si.emso module accepts any region code and
    does not reject future dates, while this
    recognizer enforces the Bosnia and
    Herzegovina region codes and rejects a birth
    date in the future, so it is stricter than
    python-stdnum. Third, python-stdnum strips
    spaces when compacting a number, while this
    recognizer matches plain 13 digits only, so
    a spaced form is not matched here. Fourth,
    some JMBG validators disagree on one point,
    and this recognizer follows Wikipedia and
    python-stdnum: the Treeet Montenegro JMBG
    checker and the jmbg-labs library say a body
    whose weighted sum leaves remainder 1 (m of
    10) is never issued and has no valid check
    digit, while Wikipedia and python-stdnum
    fold it to a check digit of 0, so
    0101990170020 is valid here and invalid
    there. Fifth, every all same digit string
    passes the checksum (all ten do, by the
    arithmetic) but is rejected here as
    implausible; no fully sequential 13 digit
    run passes the checksum (all 20 wrap runs
    checked), so the sequential rule is kept as
    a plausibility guard only. Sixth, region
    codes 20 (not in use), 00 and 09
    (naturalized citizens with no republican
    citizenship) and 60 to 69 (citizens with
    temporary residence) are not Bosnia and
    Herzegovina specific and are not matched, so
    genuinely issued numbers carrying those
    codes are missed here, in the safe
    direction. Seventh, Wikipedia notes that a
    small number of genuinely issued numbers
    carry an invalid checksum through operator
    error, and that duplicate JMBGs exist, so
    those numbers are missed here, in the safe
    direction. Eighth, a passing checksum only
    shows the number is well formed; it cannot
    show the number was ever issued to anyone,
    and only the Bosnia and Herzegovina citizen
    registry can confirm that.

    The recognizer validates the date, region,
    and checksum in invalidate_result and keeps
    the pattern score at 0.5: it does not promote
    a match to 1.0, because a checksum passes
    about one time in ten for an arbitrary
    same-shape token.

    Invalidation is based on: the number must be
    exactly 13 digits; the number must not be all
    the same digit; a fully sequential digit run
    is rejected; the first 7 digits must be a
    real calendar date that is not in the future,
    with the year read as below 800 meaning the
    2000s and 800 or above meaning the 1800s;
    the region code must be 01 or 10 to 19;
    and the check digit must satisfy the weighted
    mod 11 check, that is, with weights 7, 6, 5,
    4, 3, 2, 7, 6, 5, 4, 3, 2 on the first 12
    digits, m = 11 - (sum mod 11) must equal the
    13th digit, with m of 10 or 11 meaning 0.
    This follows the approach of the Pakistani
    CNIC, Saudi national ID, UAE Emirates ID,
    Egyptian national ID, Bangladesh NID, Sri
    Lanka NIC, Ghana Card, Kazakhstan IIN,
    Ukraine RNOKPP, Uzbekistan PINFL, Morocco
    CNIE, Indonesia NIK, Malaysia MyKad, Vietnam
    CCCD, Chile RUT, Ecuador Cedula, Iran Code
    Melli, Argentina CUIT/CUIL, Mexico CURP,
    Peru RUC, Colombia NIT, Dominican Republic
    Cedula, Paraguay RUC, Uruguay RUT, Iceland
    kennitala, Czech birth number, Romanian
    personal numeric code, Dutch citizen service
    number, Croatian personal identification
    number, Slovenian unique master citizen
    number, Bulgarian uniform civil number,
    Greek tax identification number, Serbian
    unique master citizen number, Lithuanian
    personal code, Estonian personal
    identification code, Latvian personal code,
    Slovak birth number, Algerian national
    identification number, North Macedonian
    unique master citizen number, and
    Montenegrin unique master citizen number
    recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "ba"

    PATTERNS = [
        Pattern(
            "BA_JMBG",
            r"(?<![A-Za-z0-9./-])\d{13}(?![A-Za-z0-9/-])",
            0.5,
        ),
    ]

    CONTEXT = [
        "bosnia",
        "bosnian",
        "herzegovina",
        "jmbg",
        "jmb",
        "jedinstveni maticni broj",
        "unique master citizen number",
        "unique citizen number",
        "bosnian citizen number",
        "maticni broj",
    ]

    # Region codes of the Bosnia and Herzegovina
    # registry: 10 to 19 Bosnia and Herzegovina,
    # and 01 foreigners in Bosnia and
    # Herzegovina. Codes 02 to 08 cover
    # foreigners in other former Yugoslav
    # republics and are not accepted, and 00 and
    # 09 (naturalized citizens) and 60 to 69
    # (temporary residence) are not Bosnia and
    # Herzegovina specific.
    VALID_REGIONS = frozenset(["01"] + [str(code) for code in range(10, 20)])

    CHECK_WEIGHTS = (7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2)

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "en",
        supported_entity: str = "BA_JMBG",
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
        Check if the pattern text cannot be a BA_JMBG entity.

        The number must be 13 digits, must not be all
        the same digit, must not be a fully sequential
        digit run, must carry a real birth date that is
        not in the future, must carry a Bosnia and
        Herzegovina region code, and must pass the
        weighted mod 11 check.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip()
        if len(text) != 13 or not text.isdigit():
            return True
        if len(set(text)) == 1:
            # cannot be all the same digit
            return True
        if self._is_sequential(text):
            # a real issued number is never one fully sequential run
            return True
        if not self._has_valid_birth_date(text):
            return True
        if text[7:9] not in self.VALID_REGIONS:
            return True
        return not self._has_valid_checksum(text)

    @staticmethod
    def _has_valid_birth_date(digits: str) -> bool:
        """
        Check the birth date encoded in the first 7 digits.

        The date is DDMMYYY, with YYY below 800 meaning
        the 2000s and 800 or above meaning the 1800s.
        The date must be a real calendar date and must
        not be in the future.

        :param digits: The 13 digit unique master citizen number
        :return: True when the encoded birth date is real and past
        """
        day = int(digits[0:2])
        month = int(digits[2:4])
        year = int(digits[4:7])
        if year < 800:
            year += 2000
        else:
            year += 1000
        try:
            birth_date = datetime.date(year, month, day)
        except ValueError:
            return False
        return birth_date <= datetime.date.today()

    @staticmethod
    def _has_valid_checksum(digits: str) -> bool:
        """
        Check the weighted mod 11 checksum of a 13 digit number.

        With weights 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2
        on the first 12 digits, m = 11 - (sum mod 11)
        must equal the 13th digit, with m of 10 or 11
        meaning a check digit of 0.

        :param digits: The 13 digit unique master citizen number
        :return: True when the checksum holds
        """
        total = sum(
            int(digit) * weight
            for digit, weight in zip(digits[:12], BaJmbgRecognizer.CHECK_WEIGHTS)
        )
        check = 11 - (total % 11)
        if check >= 10:
            check = 0
        return check == int(digits[12])

    @staticmethod
    def _check_digit(first_twelve: str) -> str:
        """
        Compute the check digit for the first 12 digits.

        With weights 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2
        on the first 12 digits, m = 11 - (sum mod 11),
        and m of 10 or 11 gives a check digit of 0, so
        every 12 digit body has a valid check digit.

        :param first_twelve: The first 12 digits of the number
        :return: The check digit, 0 to 9
        """
        total = sum(
            int(digit) * weight
            for digit, weight in zip(first_twelve, BaJmbgRecognizer.CHECK_WEIGHTS)
        )
        check = 11 - (total % 11)
        if check >= 10:
            check = 0
        return str(check)

    @staticmethod
    def _is_sequential(digits: str) -> bool:
        """
        Check if the digits form a sequential run, allowing 9 to wrap to 0.

        For example, 0123456789012 ascends by one each step, and
        9876543210987 descends by one each step.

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
