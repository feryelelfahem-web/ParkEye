"""Pure helpers for Tunisian license plate parsing and formatting."""

import re
import time
from collections import Counter, deque

TUNIS = "تونس"

MAX_SERIES_DIGITS = 3
MAX_SERIAL_DIGITS = 4

PLATE_PATTERN = re.compile(
    rf"^([0-9]{{1,{MAX_SERIES_DIGITS}}}) {TUNIS} ([0-9]{{1,{MAX_SERIAL_DIGITS}}})$"
)

LRM = "\u200e"

_ARABIC_INDIC_MAP = str.maketrans({
    "٠": "0",
    "١": "1",
    "٢": "2",
    "٣": "3",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
    "۰": "0",
    "۱": "1",
    "۲": "2",
    "۳": "3",
    "۴": "4",
    "۵": "5",
    "۶": "6",
    "۷": "7",
    "۸": "8",
    "۹": "9",
})

_DIGIT_RUN = re.compile(r"[0-9]+")
_ARABIC_RUN = re.compile(r"[ء-ي]+")


def normalize_digits_text(text):
    """Normalize Arabic-Indic and Eastern Arabic digits into ASCII digits."""

    if not isinstance(text, str):
        return ""
    return text.translate(_ARABIC_INDIC_MAP)


def format_plate(series, serial):
    """Build the text stored in the database (left-to-right plate order)."""

    return f"{series} {TUNIS} {serial}"


def normalize_plate_input(raw_text):
    """Normalize user or OCR plate text into '<series> تونس <serial>'."""

    if not isinstance(raw_text, str):
        return None

    cleaned = normalize_digits_text(raw_text.replace(LRM, "")).strip()
    if not cleaned:
        return None

    direct = split_plate(cleaned)
    if direct is not None:
        return format_plate(direct[0], direct[1])

    digit_groups = _DIGIT_RUN.findall(cleaned)
    if len(digit_groups) == 2:
        series, serial = digit_groups
        if 1 <= len(series) <= MAX_SERIES_DIGITS and 1 <= len(serial) <= MAX_SERIAL_DIGITS:
            return format_plate(series, serial)

    return None


def display_plate(text):
    """Format plate string as '<series> تونس <serial>' with LRM for Tkinter."""

    parts = split_plate(text)
    if parts is None:
        return text

    series, serial = parts
    return f"{LRM}{series}{LRM} {TUNIS} {LRM}{serial}{LRM}"


def split_plate(text):
    """Return (series, serial) if text matches a valid Tunisian plate, else None."""

    if not isinstance(text, str):
        return None

    cleaned = normalize_digits_text(text.replace(LRM, "")).strip()
    match = PLATE_PATTERN.match(cleaned)
    if match is None:
        return None

    return match.group(1), match.group(2)


def is_valid_plate(text):
    """Return True if text matches a valid Tunisian plate."""

    return split_plate(text) is not None


def _clean_group(digits, max_len, from_right=False):
    digits = re.sub(r"[^0-9]", "", normalize_digits_text(digits))
    if len(digits) > max_len:
        digits = digits[-max_len:] if from_right else digits[:max_len]
    return digits


def _extract_tokens(items):
    """Extract ordered (x_center, kind, value) tokens in visual left-to-right order."""

    tokens = []
    for x_left, x_right, raw_text, _confidence in items:
        text = normalize_digits_text(raw_text).strip()
        if not text:
            continue

        width = max(x_right - x_left, 1.0)
        length = max(len(text), 1)
        has_arabic = _ARABIC_RUN.search(text) is not None

        for match in _DIGIT_RUN.finditer(text):
            grp = match.group()
            if grp:
                frac = ((match.start() + match.end()) / 2.0) / length
                center = (x_right - width * frac) if has_arabic else (x_left + width * frac)
                tokens.append((center, "digits", grp))

        for match in _ARABIC_RUN.finditer(text):
            word = match.group()
            if any(ch in word for ch in ("ت", "و", "ن", "س")) or len(word) >= 2:
                frac = ((match.start() + match.end()) / 2.0) / length
                center = (x_right - width * frac) if has_arabic else (x_left + width * frac)
                tokens.append((center, "marker", word))

    tokens.sort(key=lambda item: item[0])
    return tokens


def parse_plate(items):
    """Rebuild (series, serial) from OCR fragments (x_left, x_right, text, conf)."""

    tokens = _extract_tokens(items)
    digit_tokens = [(pos, val) for pos, kind, val in tokens if kind == "digits"]
    marker_positions = [pos for pos, kind, _val in tokens if kind == "marker"]

    if len(digit_tokens) < 2:
        return None

    if marker_positions:
        marker = sum(marker_positions) / len(marker_positions)
        left = [digits for center, digits in digit_tokens if center < marker]
        right = [digits for center, digits in digit_tokens if center >= marker]
    else:
        gaps = [
            digit_tokens[i + 1][0] - digit_tokens[i][0]
            for i in range(len(digit_tokens) - 1)
        ]
        split = gaps.index(max(gaps)) + 1
        left = [digits for _, digits in digit_tokens[:split]]
        right = [digits for _, digits in digit_tokens[split:]]

    if not left or not right:
        return None

    series = _clean_group("".join(left), MAX_SERIES_DIGITS, from_right=True)
    serial = _clean_group("".join(right), MAX_SERIAL_DIGITS, from_right=False)

    if not (1 <= len(series) <= MAX_SERIES_DIGITS):
        return None
    if not (1 <= len(serial) <= MAX_SERIAL_DIGITS):
        return None

    return series, serial


def similar_plates(first, second):
    """True when two plates match or differ by at most one digit."""

    if first == second:
        return True

    plate_a = split_plate(first)
    plate_b = split_plate(second)

    if plate_a is None or plate_b is None:
        return False

    if len(plate_a[0]) != len(plate_b[0]) or len(plate_a[1]) != len(plate_b[1]):
        return False

    digits_a = plate_a[0] + plate_a[1]
    digits_b = plate_b[0] + plate_b[1]
    differences = sum(1 for x, y in zip(digits_a, digits_b) if x != y)

    return differences <= 1


class PlateVoter:
    """Confirm a plate only after consistent readings within a window."""

    def __init__(self, needed=2, window=6, max_age=12.0):
        self.needed = needed
        self.window = window
        self.max_age = max_age
        self.reads = deque()
        self.last_count = 0

    def reset(self):
        self.reads.clear()
        self.last_count = 0

    def add(self, plate, now=None):
        """Add a valid reading. Returns confirmed plate or None."""

        now = time.monotonic() if now is None else now

        while self.reads and now - self.reads[0][0] > self.max_age:
            self.reads.popleft()

        self.reads.append((now, plate))

        while len(self.reads) > self.window:
            self.reads.popleft()

        similar = [seen for _, seen in self.reads if similar_plates(seen, plate)]
        self.last_count = len(similar)

        if len(similar) < self.needed:
            return None

        best, _count = Counter(similar).most_common(1)[0]
        self.reads.clear()
        return best