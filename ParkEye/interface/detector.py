"""Vehicle and Tunisian license plate detection helpers using YOLOv8 and OpenCV."""

import cv2
from ultralytics import YOLO

from interface import plate_ocr

VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Feminine BGR colors matching ParkEye Rose / Sage / Plum palette
COLOR_VEHICLE_BGR = (133, 153, 115)  # Sage Green #739985
COLOR_PLATE_BGR = (155, 139, 183)    # Dusty Rose #B78B9B


def load_models(vehicle_weights, plate_weights):
    """Load both YOLO models and return (vehicle_model, plate_model)."""

    vehicle_model = YOLO(str(vehicle_weights))
    plate_model = YOLO(str(plate_weights))
    return vehicle_model, plate_model


def plate_in_vehicle(plate_box, vehicle_boxes):
    """True if the center of the plate box lies inside any detected vehicle box."""

    x1, y1, x2, y2 = plate_box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    for vx1, vy1, vx2, vy2 in vehicle_boxes:
        if vx1 <= cx <= vx2 and vy1 <= cy <= vy2:
            return True
    return False


def pad_box(x1, y1, x2, y2, frame_shape, pad_x_ratio=0.06, pad_y_ratio=0.08):
    """Expand a bounding box slightly so outer digits are not clipped."""

    h, w = frame_shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    px = int(bw * pad_x_ratio)
    py = int(bh * pad_y_ratio)
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(w, x2 + px),
        min(h, y2 + py),
    )


def detect_vehicles(frame, vehicle_model, conf=0.25):
    """Run vehicle detection and draw clean bounding boxes."""

    results = vehicle_model(frame, classes=VEHICLE_CLASSES, conf=conf, verbose=False)
    boxes = results[0].boxes
    annotated = frame.copy()
    vehicle_boxes = []

    for box in boxes:
        vx1, vy1, vx2, vy2 = map(int, box.xyxy[0].cpu().numpy())
        vconf = float(box.conf[0])
        vehicle_boxes.append((vx1, vy1, vx2, vy2))

        cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), COLOR_VEHICLE_BGR, 2)
        label = f"Vehicule {int(vconf * 100)}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty1 = max(0, vy1 - th - 10)
        cv2.rectangle(
            annotated, (vx1, ty1), (vx1 + tw + 10, ty1 + th + 8), COLOR_VEHICLE_BGR, -1
        )
        cv2.putText(
            annotated,
            label,
            (vx1 + 5, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )

    return vehicle_boxes, annotated


def detect_plates(frame, plate_model, vehicle_boxes, require_vehicle=False, conf=0.18):
    """
    Detect license plates on a frame.
    Returns (plates_inside, raw_plate_count) where plates_inside is a list of
    dicts: {'box': (x1,y1,x2,y2), 'conf': float, 'crop': ndarray}.
    """

    results = plate_model(frame, conf=conf, verbose=False)
    found = []
    raw_count = 0

    for box in results[0].boxes:
        pconf = float(box.conf[0])
        if pconf < conf:
            continue
        raw_count += 1

        rx1, ry1, rx2, ry2 = map(int, box.xyxy[0].cpu().numpy())
        if require_vehicle and vehicle_boxes and not plate_in_vehicle((rx1, ry1, rx2, ry2), vehicle_boxes):
            continue

        x1, y1, x2, y2 = pad_box(rx1, ry1, rx2, ry2, frame.shape)
        if x2 <= x1 or y2 <= y1:
            continue

        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            continue

        found.append({"box": (x1, y1, x2, y2), "conf": pconf, "crop": crop})

    found.sort(key=lambda item: item["conf"], reverse=True)
    return found, raw_count


def draw_plate_boxes(annotated_frame, plate_boxes):
    """Draw clean rose bounding boxes around detected license plates."""

    for x1, y1, x2, y2 in plate_boxes:
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), COLOR_PLATE_BGR, 2)
        cv2.putText(
            annotated_frame,
            "LICENSE PLATE",
            (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COLOR_PLATE_BGR,
            2,
        )


def analyze_single_image(frame, vehicle_model, plate_model, require_vehicle=False):
    """
    Run full detection + OCR pipeline on a captured webcam frame.
    Returns dict with keys: annotated, vehicle_count, crop, enhanced, plate, confidence, raw_log.
    """

    vehicle_boxes, annotated = detect_vehicles(frame, vehicle_model)
    plates, _raw_count = detect_plates(
        frame, plate_model, vehicle_boxes, require_vehicle=require_vehicle, conf=0.18
    )

    draw_plate_boxes(annotated, [p["box"] for p in plates])

    crop = None
    enhanced = None
    plate_text = None
    confidence = 0.0

    if plates:
        crop = plates[0]["crop"]
        enhanced = plate_ocr.preprocess_plate(crop)
        plate_text, confidence = plate_ocr.read_plate_detailed(crop)

    return {
        "annotated": annotated,
        "vehicle_count": len(vehicle_boxes),
        "crop": crop,
        "enhanced": enhanced,
        "plate": plate_text,
        "confidence": confidence,
        "raw_log": plate_ocr.last_raw_reading,
    }