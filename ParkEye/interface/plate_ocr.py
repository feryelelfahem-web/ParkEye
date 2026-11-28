"""Tunisian license plate OCR helpers powered by EasyOCR and OpenCV."""

import cv2
import easyocr
import numpy as np

from interface.plate_utils import (
    MAX_SERIAL_DIGITS,
    MAX_SERIES_DIGITS,
    TUNIS,
    format_plate,
    normalize_digits_text,
    parse_plate,
)

reader = easyocr.Reader(["ar", "en"], gpu=False)

NO_PLATE = "Plaque non détectée"
NO_TEXT = "Aucun texte détecté"

ALLOWLIST = "0123456789٠١٢٣٤٥٦٧٨٩" + TUNIS
DIGITS_ONLY = "0123456789٠١٢٣٤٥٦٧٨٩"

MIN_CONFIDENCE = 0.45
TARGET_HEIGHT = 180

last_raw_reading = ""


def _to_gray(plate_image):
    if plate_image.ndim == 3:
        return cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    return plate_image


def _resize_to_height(gray, target_height=TARGET_HEIGHT):
    scale = max(1.0, target_height / max(gray.shape[0], 1))
    if scale > 1.0:
        return cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    return gray


def _trim_outer_frame(image):
    """Trim thin outer plate borders so side noise does not pollute OCR."""

    h, w = image.shape[:2]
    margin_y = int(h * 0.05)
    margin_x = int(w * 0.025)
    if h - 2 * margin_y > 12 and w - 2 * margin_x > 20:
        return image[margin_y:h - margin_y, margin_x:w - margin_x]
    return image


def preprocess_plate(plate_image):
    """Enhance plate contrast and sharpness for reliable OCR."""

    trimmed = _trim_outer_frame(plate_image)
    gray = _resize_to_height(_to_gray(trimmed))

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.45, blurred, -0.45, 0)

    border_val = int(np.percentile(sharpened, 15))
    return cv2.copyMakeBorder(
        sharpened, 18, 18, 22, 22, cv2.BORDER_CONSTANT, value=border_val
    )


def enlarge_gray(plate_image):
    """Convert to grayscale, trim border noise, and upscale to target height."""

    trimmed = _trim_outer_frame(plate_image)
    gray = _resize_to_height(_to_gray(trimmed))
    border_val = int(np.percentile(gray, 15))
    return cv2.copyMakeBorder(
        gray, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=border_val
    )


def _run_ocr(image, allowlist=ALLOWLIST, **kwargs):
    """Run EasyOCR and normalize digits in detected fragments."""

    results = reader.readtext(
        image,
        allowlist=allowlist,
        paragraph=False,
        detail=1,
        **kwargs,
    )

    fragments = []

    for bbox, raw_text, confidence in results:
        text = normalize_digits_text(raw_text).strip()
        if not text:
            continue
        xs = [point[0] for point in bbox]
        fragments.append((min(xs), max(xs), text, float(confidence)))

    kept = [fragment for fragment in fragments if fragment[3] >= MIN_CONFIDENCE]
    return kept, fragments


def _find_tunis_split_bounds(gray_plate):
    """Find horizontal split bounds around the middle region of a Tunisian plate."""

    h, w = gray_plate.shape[:2]
    if h == 0 or (w / h) < 2.2:
        return None

    blurred = cv2.GaussianBlur(gray_plate, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary)

    tall_digits = []
    middle_blobs = []

    for label in range(1, num_labels):
        x, y, bw, bh, area = stats[label]
        if area < 15:
            continue
        if 0.35 * h <= bh <= 0.92 * h and 0.03 * h <= bw <= 0.75 * h:
            tall_digits.append((x, x + bw, y, y + bh))
        elif 0.22 * w <= x <= 0.62 * w and 0.15 * h <= bh <= 0.90 * h and bw >= 0.20 * h:
            middle_blobs.append((x, x + bw))

    tall_digits.sort(key=lambda item: item[0])

    if len(tall_digits) < 2:
        return None

    gaps = [
        (tall_digits[i + 1][0] - tall_digits[i][1], tall_digits[i][1], tall_digits[i + 1][0])
        for i in range(len(tall_digits) - 1)
    ]

    best_gap, left_end, right_start = max(gaps, key=lambda g: g[0])
    in_middle = (0.16 * w) <= left_end and right_start <= (0.84 * w)
    if best_gap >= 0.32 * h and in_middle:
        return max(1, left_end + 2), min(w - 1, right_start - 2)

    if middle_blobs:
        mid_x1 = min(b[0] for b in middle_blobs)
        mid_x2 = max(b[1] for b in middle_blobs)
        if 0.18 * w <= mid_x1 and mid_x2 <= 0.82 * w and mid_x2 > mid_x1:
            return mid_x1, mid_x2

    return None


def _read_digits_only(crop, max_digits, from_right=False):
    """Read digits from left or right half of a license plate."""

    if crop is None or crop.size == 0:
        return "", 0.0

    gray = _resize_to_height(_to_gray(crop), target_height=190)
    border_val = int(np.percentile(gray, 15))
    padded = cv2.copyMakeBorder(
        gray, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=border_val
    )

    kept, _ = _run_ocr(padded, allowlist=DIGITS_ONLY, width_ths=0.1, x_ths=0.1)
    if not kept:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        kept, _ = _run_ocr(
            clahe.apply(padded), allowlist=DIGITS_ONLY, width_ths=0.1, x_ths=0.1
        )

    if not kept:
        return "", 0.0

    kept.sort(key=lambda item: item[0])
    digits = "".join(ch for item in kept for ch in item[2] if ch.isdigit())
    if len(digits) > max_digits:
        digits = digits[-max_digits:] if from_right else digits[:max_digits]
    avg_conf = sum(item[3] for item in kept) / len(kept)
    return digits, avg_conf


def _read_split_zones(plate_image):
    """Split around the middle zone and read left series and right serial digits."""

    gray = _resize_to_height(_to_gray(_trim_outer_frame(plate_image)), target_height=190)
    bounds = _find_tunis_split_bounds(gray)
    if bounds is None:
        return None, 0.0, "zone-split : non applicable"

    left_end, right_start = bounds
    series, conf_left = _read_digits_only(
        gray[:, :left_end], MAX_SERIES_DIGITS, from_right=True
    )
    serial, conf_right = _read_digits_only(
        gray[:, right_start:], MAX_SERIAL_DIGITS, from_right=False
    )
    note = f"zone-split : '{series}' ({conf_left:.2f}) | '{serial}' ({conf_right:.2f})"

    if not (1 <= len(series) <= MAX_SERIES_DIGITS):
        return None, 0.0, note
    if not (1 <= len(serial) <= MAX_SERIAL_DIGITS):
        return None, 0.0, note

    return (series, serial), (conf_left + conf_right) / 2.0, note


def read_plate_detailed(plate_image):
    """Read a Tunisian license plate image and return (plate_text, confidence)."""

    if plate_image is None or plate_image.size == 0:
        return None, 0.0

    global last_raw_reading

    parsed = None
    log_parts = []
    direct_confidence = 0.0

    for name, prepare in (("simple", enlarge_gray), ("contraste", preprocess_plate)):
        items, fragments = _run_ocr(prepare(plate_image))
        log_parts.append(
            name + " : " + (
                ", ".join(f"{ascii(f[2])} conf={f[3]:.2f}" for f in fragments)
                or "rien lu"
            )
        )
        parsed = parse_plate(items)
        if parsed is not None:
            direct_confidence = sum(item[3] for item in items) / len(items)
            break

    if parsed is None:
        items_tight, fragments_tight = _run_ocr(
            preprocess_plate(plate_image),
            allowlist=DIGITS_ONLY,
            width_ths=0.05,
            x_ths=0.05,
        )
        log_parts.append(
            "digits-split : " + (
                ", ".join(f"{ascii(f[2])} conf={f[3]:.2f}" for f in fragments_tight)
                or "rien lu"
            )
        )
        parsed = parse_plate(items_tight)
        if parsed is not None:
            direct_confidence = sum(item[3] for item in items_tight) / len(items_tight)

    if parsed is None:
        split_parsed, split_conf, split_note = _read_split_zones(plate_image)
        log_parts.append(split_note)
        if split_parsed is not None:
            parsed = split_parsed
            direct_confidence = split_conf

    last_raw_reading = " | ".join(log_parts)

    if parsed is None:
        return None, 0.0

    series, serial = parsed
    return format_plate(series, serial), direct_confidence


def read_plate(plate_image):
    """Return formatted plate text, NO_PLATE, or NO_TEXT."""

    if plate_image is None or plate_image.size == 0:
        return NO_PLATE

    plate, _confidence = read_plate_detailed(plate_image)
    return plate if plate is not None else NO_TEXT