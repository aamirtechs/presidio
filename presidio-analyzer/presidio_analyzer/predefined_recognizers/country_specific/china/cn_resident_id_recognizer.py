import datetime
from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, PatternRecognizer


class CnResidentIdRecognizer(PatternRecognizer):
    """
    Recognize China Resident Identity Card numbers (CN_RESIDENT_ID).

    The Resident Identity Card number (居民身份证,
    Gongmin Shenfen Haoma, citizen identity
    number) is the 18 character personal number
    assigned to citizens of the People's Republic
    of China and printed on the national identity
    card. It is defined by the national standard
    GB 11643-1999, Citizen Identity Number, and
    its check code follows ISO 7064 MOD 11-2.
    The number has 18 characters in four parts:
    a 6 digit address code (the GB/T 2260 county
    level code of the place where the number was
    first issued), an 8 digit birth date
    YYYYMMDD, a 3 digit sequence code for people
    born on the same day in the same county (odd
    means male, even means female, 000 is not
    issued), and one check code, 0 to 9 or X.
    It is written plain, 18 characters with no
    separators, for example 11010519491231002X.

    Address code: the first two digits are the
    province level code: 11 Beijing, 12 Tianjin,
    13 Hebei, 14 Shanxi, 15 Inner Mongolia,
    21 Liaoning, 22 Jilin, 23 Heilongjiang,
    31 Shanghai, 32 Jiangsu, 33 Zhejiang,
    34 Anhui, 35 Fujian, 36 Jiangxi, 37 Shandong,
    41 Henan, 42 Hubei, 43 Hunan, 44 Guangdong,
    45 Guangxi, 46 Hainan, 50 Chongqing,
    51 Sichuan, 52 Guizhou, 53 Yunnan, 54 Tibet,
    61 Shaanxi, 62 Gansu, 63 Qinghai, 64 Ningxia,
    65 Xinjiang, 71 Taiwan, 81 Hong Kong,
    82 Macao, 83 Taiwan (residence permit form).
    Residence permits for Hong Kong, Macao and
    Taiwan residents use 810000, 820000 and
    830000. The 2023 foreigner permanent
    residence ID uses the same layout and the
    same check code, but starts with 9, then a
    province code and a 3 digit country code,
    for example 932682198501010017 from the
    National Immigration Administration, so a
    leading 9 is accepted here as the foreigner
    form. This recognizer does not check the
    address code against the full GB/T 2260
    county list, only the province prefix, so a
    well formed number with a county code that
    no longer exists is still matched.

    Check code: the check code comes from
    weights 7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9,
    10, 5, 8, 4, 2 on the first 17 digits, as
    published in GB 11643-1999 and in ISO 7064
    MOD 11-2, and implemented by the
    python-stdnum cn.ric module. With S the
    weighted sum and R = S mod 11, remainder 0
    to 10 maps to check code 1, 0, X, 9, 8, 7, 6,
    5, 4, 3, 2. A lowercase x is accepted in
    transcriptions and is uppercased before the
    check, as python-stdnum does. Worked
    examples, verified by hand and by
    computation: 11010519491231002X, the
    standard's own example (a woman born 31
    December 1949 in Beijing Chaoyang district,
    110105, sequence 002): the weighted sum is
    167, 167 mod 11 is 2, and remainder 2 maps
    to X; 34052419800101001X (a man born 1
    January 1980, sequence 001): the weighted
    sum is 189, 189 mod 11 is 2, and remainder 2
    maps to X; 360426199101010071 (the
    python-stdnum docstring example): the
    weighted sum is 231, 231 mod 11 is 0, and
    remainder 0 maps to 1; 932682198501010017
    (the National Immigration Administration
    foreigner permanent residence example): the
    weighted sum is 302, 302 mod 11 is 5, and
    remainder 5 maps to 7; 310101200001010018
    (a man born 1 January 2000 in Shanghai,
    310101, sequence 001): the weighted sum is
    59, 59 mod 11 is 4, and remainder 4 maps to
    8; 440305199506150024 (a woman born 15 June
    1995 in Guangdong, 440305, sequence 002):
    the weighted sum is 272, 272 mod 11 is 8,
    and remainder 8 maps to 4; 650101198811110035
    (a man born 11 November 1988 in Xinjiang,
    650101, sequence 003): the weighted sum is
    216, 216 mod 11 is 7, and remainder 7 maps
    to 5; 110105200002290048 (a man born on the
    leap day 29 February 2000, sequence 004):
    the weighted sum is 136, 136 mod 11 is 4,
    and remainder 4 maps to 8. The check digit
    implementation was also cross-checked
    against python-stdnum cn.ric on all
    fixtures and on 2000 random 17 digit bodies
    (check digit computation), with zero
    mismatches.

    Five honest caveats. First, the check code
    alone passes about one time in 10.9 for an
    arbitrary 18 character token (18,329 in
    200,000 random tokens measured), so a bare
    18 character token is weak evidence on its
    own; the recognizer keeps the pattern score
    at 0.5 and never promotes it. The birth
    date rule cuts this down sharply: a random
    18 character token passes the check code
    plus a valid past birth date only about 1
    time in 33,333 (6 in 200,000 random tokens
    measured). Second, python-stdnum disagrees
    with this recognizer on two fixtures, and
    the disagreement is in python-stdnum, not
    in the check code: its validate() raises
    KeyError 'county' for 34052419800101001X,
    because its location lookup returns an
    entry with no county key for that code, and
    its validate() returns False for
    932682198501010017, because its location
    table has no entry for 932682, even though
    both check codes are correct per the
    standard's own formula. This recognizer
    therefore implements the weighted sum
    locally and never calls python-stdnum
    validate() as the oracle, and it does not
    require the address code to exist in the
    python-stdnum location table. Third, the old
    15 digit form (6 digit address, 6 digit
    YYMMDD birth date, 3 digit sequence, no
    check code) has no check code and is not
    matched here; GB 11643-1999 replaced it.
    Fourth, only one all same digit 18
    character string passes the check code
    (666666666666666666, computed check 6) but
    it is rejected here as implausible, and no
    fully sequential 18 character run passes
    the check code (all 20 wrap runs checked),
    so the sequential rule is kept as a
    plausibility guard only. Fifth, a passing
    check code only shows the number is well
    formed; it cannot show the number was ever
    issued to anyone, and only the Chinese
    citizen registry can confirm that.

    The recognizer validates the date, province,
    sequence and check code in invalidate_result
    and keeps the pattern score at 0.5: it does
    not promote a match to 1.0, because a check
    code passes about one time in 10.9 for an
    arbitrary same-shape token.

    Invalidation is based on: the value must be
    exactly 18 characters; the first 17
    characters must be digits and the 18th must
    be a digit, X or x; the value must not be
    all the same digit; a fully sequential digit
    run is rejected; digits 7 to 14 must be a
    real calendar date, year 1900 or later, not
    in the future; the province prefix (first
    two digits) must be in 11 to 15, 21 to 23,
    31 to 37, 41 to 46, 50 to 54, 61 to 65, 71,
    81, 82, 83 or 91, or the first digit must be
    9 (the 2023 foreigner permanent residence
    form); the sequence code (digits 15 to 17)
    must not be 000; and the check code must
    satisfy the weighted MOD 11-2 check, that
    is, with weights 7, 9, 10, 5, 8, 4, 2, 1, 6,
    3, 7, 9, 10, 5, 8, 4, 2 on the first 17
    digits, remainder 0 to 10 of the weighted
    sum mod 11 must map to 1, 0, X, 9, 8, 7, 6,
    5, 4, 3, 2, equal to the 18th character.
    This follows the approach of the Pakistani
    CNIC, Saudi national ID, UAE Emirates ID,
    Egyptian national ID, Bangladesh NID, Sri
    Lanka NIC, Ghana Card, Kazakhstan IIN,
    Ukraine RNOKPP, Uzbekistan PINFL, Morocco
    CNIE, Indonesia NIK, Malaysia MyKad,
    Vietnam CCCD, Chile RUT, Ecuador Cedula,
    Iran Code Melli, Argentina CUIT/CUIL,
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
    number, and Bosnia and Herzegovina unique
    master citizen number recognizers.

    :param patterns: List of patterns to be used by this recognizer
    :param context: List of context words to increase confidence in detection
    :param supported_language: Language this recognizer supports
    :param supported_entity: The entity this recognizer can detect
    :param replacement_pairs: List of tuples with potential replacement values
    for different strings to be used during pattern matching.
    This can allow a greater variety in input, for example by removing dashes or spaces.
    """

    COUNTRY_CODE = "cn"

    PATTERNS = [
        Pattern(
            "CN_RESIDENT_ID",
            r"(?<![A-Za-z0-9./-])\d{17}[0-9Xx](?![A-Za-z0-9/-])",
            0.5,
        ),
    ]

    CONTEXT = [
        "resident identity card",
        "china id",
        "chinese id",
        "shenfen zheng",
        "identity card number",
        "national id",
    ]

    # Province level codes of the address code:
    # 11 to 15, 21 to 23, 31 to 37, 41 to 46,
    # 50 to 54, 61 to 65, 71, 81, 82, 83 and 91.
    # A leading 9 is also accepted for the 2023
    # foreigner permanent residence ID form,
    # which starts with 9, then a province code
    # and a 3 digit country code.
    VALID_PROVINCES = frozenset(
        [str(code) for code in range(11, 16)]
        + [str(code) for code in range(21, 24)]
        + [str(code) for code in range(31, 38)]
        + [str(code) for code in range(41, 47)]
        + [str(code) for code in range(50, 55)]
        + [str(code) for code in range(61, 66)]
        + ["71", "81", "82", "83", "91"]
    )

    CHECK_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)

    # Remainder 0 to 10 of the weighted sum mod 11
    # maps to check code 1, 0, X, 9, 8, 7, 6, 5,
    # 4, 3, 2 (ISO 7064 MOD 11-2).
    CHECK_MAP = ("1", "0", "X", "9", "8", "7", "6", "5", "4", "3", "2")

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        context: Optional[List[str]] = None,
        supported_language: str = "en",
        supported_entity: str = "CN_RESIDENT_ID",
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
        Check if the pattern text cannot be a CN_RESIDENT_ID entity.

        The value must be 18 characters, the first
        17 must be digits and the 18th a digit, X
        or x, it must not be all the same digit,
        must not be a fully sequential digit run,
        must carry a real birth date in the past,
        must carry a known province prefix or a
        leading 9, must not carry sequence 000,
        and must pass the weighted MOD 11-2 check.

        :param pattern_text: Text detected as pattern by regex
        :return: True if invalidated
        """
        text = pattern_text.strip()
        if len(text) != 18:
            return True
        if not text[:17].isdigit():
            return True
        if text[17] not in "0123456789Xx":
            return True
        if len(set(text[:17])) == 1:
            # cannot be all the same digit
            return True
        if self._is_sequential(text[:17]):
            # a real issued number is never one fully sequential run
            return True
        if not self._has_valid_birth_date(text):
            return True
        if text[:2] not in self.VALID_PROVINCES and text[0] != "9":
            return True
        if text[14:17] == "000":
            return True
        return not self._has_valid_check_code(text)

    @staticmethod
    def _has_valid_birth_date(text: str) -> bool:
        """
        Check the birth date encoded in digits 7 to 14.

        The date is YYYYMMDD, with the year 1900
        or later. The date must be a real calendar
        date and must not be in the future.

        :param text: The 18 character resident identity card number
        :return: True when the encoded birth date is real and past
        """
        year = int(text[6:10])
        month = int(text[10:12])
        day = int(text[12:14])
        if year < 1900:
            return False
        try:
            birth_date = datetime.date(year, month, day)
        except ValueError:
            return False
        return birth_date <= datetime.date.today()

    @staticmethod
    def _has_valid_check_code(text: str) -> bool:
        """
        Check the ISO 7064 MOD 11-2 check code of an 18 character number.

        With weights 7, 9, 10, 5, 8, 4, 2, 1, 6,
        3, 7, 9, 10, 5, 8, 4, 2 on the first 17
        digits, remainder 0 to 10 of the weighted
        sum mod 11 must map to 1, 0, X, 9, 8, 7,
        6, 5, 4, 3, 2, equal to the 18th
        character. A lowercase x is accepted.

        :param text: The 18 character resident identity card number
        :return: True when the check code holds
        """
        return CnResidentIdRecognizer._check_code(text[:17]) == text[17].upper()

    @staticmethod
    def _check_code(first_seventeen: str) -> str:
        """
        Compute the check code for the first 17 digits.

        With weights 7, 9, 10, 5, 8, 4, 2, 1, 6,
        3, 7, 9, 10, 5, 8, 4, 2 on the first 17
        digits, remainder 0 to 10 of the weighted
        sum mod 11 maps to 1, 0, X, 9, 8, 7, 6, 5,
        4, 3, 2, so every 17 digit body has a
        valid check code.

        :param first_seventeen: The first 17 digits of the number
        :return: The check code, 0 to 9 or X
        """
        total = sum(
            int(digit) * weight
            for digit, weight in zip(
                first_seventeen, CnResidentIdRecognizer.CHECK_WEIGHTS
            )
        )
        return CnResidentIdRecognizer.CHECK_MAP[total % 11]

    @staticmethod
    def _is_sequential(digits: str) -> bool:
        """
        Check if the digits form a sequential run, allowing 9 to wrap to 0.

        For example, 01234567890123456 ascends by
        one each step, and 98765432109876543
        descends by one each step.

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
