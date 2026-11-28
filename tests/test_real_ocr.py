"""End-to-end verification of vehicle detection, plate crop, and Tunisian OCR on voiture.jpg."""

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interface import plate_ocr  # noqa: E402


def main():
    image_path = ROOT / "voiture.jpg"
    image = cv2.imread(str(image_path))
    assert image is not None, f"Missing {image_path}"

    vehicle_model = YOLO(str(ROOT / "yolov8n.pt"))
    plate_model = YOLO(str(ROOT / "license_plate.pt"))

    vehicles = vehicle_model(image, classes=[2, 3, 5, 7], conf=0.4, verbose=False)
    plates = plate_model(image, conf=0.25, verbose=False)

    print("Vehicles detected:", len(vehicles[0].boxes))
    print("Plates detected:", len(plates[0].boxes))

    assert len(vehicles[0].boxes) >= 1, "No vehicle detected on voiture.jpg"
    assert len(plates[0].boxes) >= 1, "No plate detected on voiture.jpg"

    boxes = plates[0].boxes
    best = boxes.conf.argmax().item()
    x1, y1, x2, y2 = boxes.xyxy[best].int().tolist()
    pad_x = int((x2 - x1) * 0.06)
    pad_y = int((y2 - y1) * 0.08)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(image.shape[1], x2 + pad_x)
    y2 = min(image.shape[0], y2 + pad_y)

    crop = image[y1:y2, x1:x2]
    text, conf = plate_ocr.read_plate_detailed(crop)
    print(f"Detected plate: {text!r} (conf={conf:.2f})")
    print("Raw OCR log:", plate_ocr.last_raw_reading)
    assert text == "153 تونس 3217", f"Unexpected OCR output: {text!r}"
    print("END-TO-END OCR CHECK PASSED")


if __name__ == "__main__":
    main()
