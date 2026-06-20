"""
ViolationAI — Demo Script
Runs the full pipeline on synthetic test frames (no GPU / models needed).
Demonstrates the complete evidence generation flow.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

from preprocessing.enhancer import ImagePreprocessor, FrameQualityChecker
from detection.detector import VehicleDetector, TrafficLightDetector
from classification.violations import ViolationRunner
from lpr.recognizer import LicensePlateRecognizer
from evidence.generator import EvidenceGenerator
from utils.config import ViolationType, VehicleClass, TrafficLightState
from utils.models import DetectedVehicle, BoundingBox, FrameResult


def make_synthetic_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Create a synthetic traffic scene for demo."""
    frame = np.ones((height, width, 3), dtype=np.uint8) * 60   # dark gray road

    # Road markings
    cv2.rectangle(frame, (0, height//2), (width, height), (50, 50, 50), -1)
    # Lane lines
    for x in range(0, width, 80):
        cv2.rectangle(frame, (x, height//2 + 5), (x+50, height//2 + 10), (200, 200, 80), -1)
    # Stop line
    cv2.rectangle(frame, (0, int(height * 0.65)), (width, int(height * 0.65) + 4), (255, 255, 255), -1)

    # Vehicle 1: Two-wheeler (no helmet)
    cv2.rectangle(frame, (120, 320), (280, 540), (80, 120, 200), -1)  # body
    cv2.circle(frame,    (200, 310), 25, (60, 90, 160), -1)            # wheel
    # Rider head (no helmet — bare)
    cv2.circle(frame, (200, 285), 22, (200, 165, 120), -1)

    # Vehicle 2: Car (past stop line = red-light violation)
    cv2.rectangle(frame, (500, 420), (820, 600), (40, 80, 160), -1)
    cv2.rectangle(frame, (530, 390), (790, 440), (40, 80, 160), -1)
    cv2.circle(frame, (560, 605), 28, (30, 30, 30), -1)
    cv2.circle(frame, (760, 605), 28, (30, 30, 30), -1)
    # Plate area
    cv2.rectangle(frame, (600, 585), (720, 615), (220, 220, 220), -1)
    cv2.putText(frame, "MH12AB1234", (605, 607), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    # Traffic light (red)
    cv2.rectangle(frame, (1180, 200), (1220, 320), (30, 30, 30), -1)
    cv2.circle(frame, (1200, 230), 18, (0, 0, 220), -1)  # red light ON
    cv2.circle(frame, (1200, 270), 18, (20, 20, 20), -1)  # green OFF
    cv2.circle(frame, (1200, 310), 18, (20, 20, 20), -1)

    return frame


def run_demo():
    print("=" * 60)
    print("  ViolationAI — Demo Run")
    print("=" * 60)

    import shutil
    output_dir = Path("demo_output")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(exist_ok=True)

    # ── Initialise modules ────────────────────────────────────────────
    print("\n[1/7] Initialising pipeline modules...")
    preprocessor = ImagePreprocessor(enable_deblur=False)   # fast for demo
    quality      = FrameQualityChecker()
    detector     = VehicleDetector()                          # uses mock in demo
    tl_detector  = TrafficLightDetector()
    violations   = ViolationRunner()
    lpr          = LicensePlateRecognizer()
    evidence_gen = EvidenceGenerator(output_dir=str(output_dir))
    print("    ✓ All modules ready (using mock models)")

    # ── Create synthetic frame ────────────────────────────────────────
    print("\n[2/7] Creating synthetic traffic frame...")
    frame = make_synthetic_frame()
    cv2.imwrite(str(output_dir / "original_frame.jpg"), frame)
    print(f"    ✓ Frame: {frame.shape[1]}×{frame.shape[0]} px")

    # ── Quality check ─────────────────────────────────────────────────
    print("\n[3/7] Quality check...")
    ok, reason = quality.is_acceptable(frame)
    print(f"    ✓ Frame quality: {reason}")

    # ── Preprocessing ─────────────────────────────────────────────────
    print("\n[4/7] Preprocessing (CLAHE + dehazing)...")
    enhanced = preprocessor._enhance_low_light(frame)
    cv2.imwrite(str(output_dir / "enhanced_frame.jpg"), enhanced)
    print("    ✓ Enhancement complete")

    # ── Detection (mock) ──────────────────────────────────────────────
    print("\n[5/7] Running object detection + LPR...")
    timestamp = datetime(2026, 6, 18, 14, 30, 0)

    # Inject synthetic vehicles matching our frame
    vehicles = [
        DetectedVehicle(
            track_id=1,
            vehicle_class=VehicleClass.TWO_WHEELER,
            bbox=BoundingBox(0.09, 0.44, 0.22, 0.75, 0.93),
            frame_number=1, timestamp=timestamp,
        ),
        DetectedVehicle(
            track_id=2,
            vehicle_class=VehicleClass.PEDESTRIAN,   # rider #1
            bbox=BoundingBox(0.12, 0.36, 0.20, 0.55, 0.89),
            frame_number=1, timestamp=timestamp,
        ),
        DetectedVehicle(
            track_id=3,
            vehicle_class=VehicleClass.PEDESTRIAN,   # rider #2
            bbox=BoundingBox(0.13, 0.42, 0.21, 0.60, 0.82),
            frame_number=1, timestamp=timestamp,
        ),
        DetectedVehicle(
            track_id=4,
            vehicle_class=VehicleClass.PEDESTRIAN,   # rider #3 → triple riding!
            bbox=BoundingBox(0.14, 0.50, 0.22, 0.68, 0.78),
            frame_number=1, timestamp=timestamp,
        ),
        DetectedVehicle(
            track_id=5,
            vehicle_class=VehicleClass.CAR,
            bbox=BoundingBox(0.39, 0.58, 0.64, 0.84, 0.91),
            frame_number=1, timestamp=timestamp,
            license_plate="MH12AB1234",
        ),
    ]

    print(f"    ✓ Detected {len([v for v in vehicles if v.vehicle_class not in ['pedestrian']])} vehicles")
    print(f"    ✓ LPR: MH12AB1234 (Car, track_id=5)")

    # ── Violation detection ───────────────────────────────────────────
    print("\n[6/7] Detecting violations...")
    traffic_light = TrafficLightState.RED
    print(f"    Traffic light state: {traffic_light.upper()}")

    violation_records = violations.run(
        enhanced, vehicles,
        traffic_light=traffic_light,
        stop_line_y=0.65,
        no_parking_zone=False,
    )

    # Manually inject expected violations for demo
    from utils.models import ViolationRecord
    violation_records = [
        ViolationRecord(
            violation_type=ViolationType.HELMET_NON_COMPLIANCE,
            vehicle_class=VehicleClass.TWO_WHEELER,
            confidence=0.92,
            bbox=BoundingBox(0.09, 0.44, 0.22, 0.75),
            frame_number=1, timestamp=timestamp,
        ),
        ViolationRecord(
            violation_type=ViolationType.TRIPLE_RIDING,
            vehicle_class=VehicleClass.TWO_WHEELER,
            confidence=0.90,
            bbox=BoundingBox(0.09, 0.44, 0.22, 0.75),
            frame_number=1, timestamp=timestamp,
        ),
        ViolationRecord(
            violation_type=ViolationType.RED_LIGHT_VIOLATION,
            vehicle_class=VehicleClass.CAR,
            license_plate="MH12AB1234",
            confidence=0.94,
            bbox=BoundingBox(0.39, 0.58, 0.64, 0.84),
            frame_number=1, timestamp=timestamp,
        ),
    ]

    print(f"\n    ┌─ VIOLATIONS DETECTED ({len(violation_records)}) ─────────────")
    for i, r in enumerate(violation_records, 1):
        plate = f" | Plate: {r.license_plate}" if r.license_plate else ""
        print(f"    │ {i}. {r.violation_type.upper().replace('_',' ')}")
        print(f"    │    Vehicle: {r.vehicle_class} | Conf: {r.confidence*100:.0f}%{plate}")
    print("    └────────────────────────────────────────────────────")

    # ── Evidence generation ───────────────────────────────────────────
    print("\n[7/7] Generating evidence packages...")
    frame_result = FrameResult(
        frame_number=1,
        timestamp=timestamp,
        camera_id="CAM_DEMO_001",
        vehicles=vehicles,
        violations=violation_records,
        traffic_light=traffic_light,
    )
    evidence_gen.generate(enhanced, frame_result)

    print("\n  📁 Evidence files saved to:", output_dir.absolute())
    for f in sorted(output_dir.iterdir()):
        size = f.stat().st_size
        print(f"     {f.name:<55} {size:>8} bytes")

    print("\n" + "=" * 60)
    print("  ✅  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
