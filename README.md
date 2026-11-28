# ParkEye — Smart Parking System with Tunisian License Plate Recognition

Python application (`CustomTkinter`) that detects vehicles in real time via camera (`OpenCV` + `YOLOv8`), automatically reads Tunisian license plates (`<series> تونس <number>`), and manages full entry/exit tracking, duration, and pricing.

Project completed as part of the 2nd-year BTP Informatique de Gestion program.

## Core Features
- **Live Camera Detection (`OpenCV` + `YOLOv8`):** Webcam access, instant frame capture (`Capturer`), and vehicle detection with tracking bounding boxes.
- **Tunisian License Plate Recognition (`license_plate.pt` + `OpenCV` + `EasyOCR`):**
  - Plate region localization and extraction with live preview.
  - Image enhancement (grayscale, CLAHE, sharpening, region splitting).
  - Formatted output (`153 تونس 3217`) and multi-vote reader (`PlateVoter`).
- **Automated & Manual Entry/Exit Tracking (`SQLite`):**
  - Entry: duplicate check, capacity control, and blacklist check.
  - Exit: automatic plate matching (with 1-digit error tolerance), duration calculation, and TND fee calculation.

## Additional & Advanced Features
- **Subscribers / VIP & Blacklist Management:** Automatic free access for VIP/staff vehicles and alerts/blocking for blacklisted vehicles.
- **Automated Barrier Simulation:** Animated automatic opening (5s) and configurable sound alert.
- **Automatic Photo Evidence:** Saves camera captures at each event, viewable from the entry/exit record details.
- **Parking Tickets:** Generation and export of `.txt` receipts.
- **Live Plate Overlay:** Bounding box on the vehicle, `LICENSE PLATE` box on the plate, and live recognized plate number on the video stream.
- **Pricing & Tickets:** Tariff grid, fare simulator, estimated fees for currently parked vehicles, exit ticket display, printing, and `.txt` export.
- **Reports & Charts:** Occupancy gauge, hourly traffic, revenue over the last 7 days, most frequent vehicles, and CSV (Excel) export.

## Run
```bash
python main.py
