# ParkEye — Smart Parking System with Tunisian License Plate Recognition

A Python desktop application (`CustomTkinter`) that detects vehicles in real time via camera (`OpenCV` + `YOLOv8`), automatically reads Tunisian license plates (`<series> تونس <number>`), and manages parking access and billing (Entry, Exit, Duration, Pricing).

## Authentication & Role-Based Access

The application includes a login screen (`Username` / `Password`) with role-based access control:
- **Administrator**: Full access to all application modules and settings, including **Abonnés / VIP** management, **Rapports**, **Paramètres**, and deleting pointage records.
- **Agent (`Opérateur`)**: Restricted access to operational tabs and tasks—**Tableau de bord**, **Caméras**, **Historique**, **Pointages**, and **À propos**—without administrative management, reporting, or configuration privileges.

## Key Features

- **Live Camera Detection (`OpenCV` + `YOLOv8`)**: Webcam access, instant snapshot capture (`Capturer`), image import, and vehicle detection with bounding boxes.
- **Tunisian License Plate Recognition (`license_plate.pt` + `OpenCV` + `EasyOCR`)**:
  - License plate localization and region extraction (live preview).
  - Image preprocessing (grayscale, CLAHE, sharpening, region separation).
  - Formatted plate display (`153 تونس 3217`) and multi-frame voting (`PlateVoter`).
- **Automated & Manual Access Logging (`SQLite`)**:
  - **Entry**: Duplicate prevention, capacity checks, and Blacklist verification.
  - **Exit**: Automatic plate matching (with 1-digit error tolerance), stay duration calculation, and TND fare computation.

## Additional & Advanced Features

- **Subscribers / VIP & Blacklist Management**: Automatic free access for VIPs/Staff and alert blocking for Blacklisted vehicles.
- **Simulated Automatic Barrier**: Animated 5-second barrier opening with configurable sound alerts.
- **Automatic Photo Evidence**: Saves camera snapshots on each event, accessible from the entry/exit details view.
- **Parking Tickets**: Generates and exports `.txt` receipts.
- **Live Plate Overlay**: Displays vehicle bounding boxes, a `LICENSE PLATE` box, and the recognized plate number directly on the camera feed.
- **Pricing & Tickets**: Rate schedule, fare simulator, estimated revenue for currently parked vehicles, exit ticket preview, printing, and `.txt` export.
- **Reports & Analytics**: Occupancy gauge, hourly traffic, revenue over the last 7 days, most frequent vehicles, and CSV (Excel) export.

## Getting Started

```bash
python main.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```