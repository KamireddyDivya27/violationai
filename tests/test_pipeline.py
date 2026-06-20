"""
ViolationAI — Unit Tests
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from datetime import datetime

from utils.models import DetectedVehicle, BoundingBox, ViolationRecord, FrameResult
from utils.config import VehicleClass, ViolationType, TrafficLightState
from preprocessing.enhancer import ImagePreprocessor, FrameQualityChecker
from classification.violations import (
    HelmetDetector, TripleRidingDetector,
    TrafficSignalViolationDetector, IllegalParkingDetector
)
from evidence.generator import EvidenceGenerator
from lpr.recognizer import LicensePlateRecognizer


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def blank_frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)

@pytest.fixture
def bright_frame():
    return np.ones((720, 1280, 3), dtype=np.uint8) * 128

@pytest.fixture
def two_wheeler():
    return DetectedVehicle(
        track_id=1, vehicle_class=VehicleClass.TWO_WHEELER,
        bbox=BoundingBox(0.1, 0.3, 0.3, 0.7, 0.92),
        frame_number=1, timestamp=datetime(2026, 6, 18, 10, 0, 0),
    )

@pytest.fixture
def car():
    return DetectedVehicle(
        track_id=2, vehicle_class=VehicleClass.CAR,
        bbox=BoundingBox(0.4, 0.5, 0.8, 0.85, 0.88),
        frame_number=1, timestamp=datetime(2026, 6, 18, 10, 0, 0),
        license_plate="MH12AB1234",
    )

@pytest.fixture
def persons():
    ts = datetime(2026, 6, 18, 10, 0, 0)
    return [
        DetectedVehicle(track_id=10, vehicle_class=VehicleClass.PEDESTRIAN,
                        bbox=BoundingBox(0.12, 0.32, 0.20, 0.55, 0.85),
                        frame_number=1, timestamp=ts),
        DetectedVehicle(track_id=11, vehicle_class=VehicleClass.PEDESTRIAN,
                        bbox=BoundingBox(0.15, 0.36, 0.22, 0.58, 0.80),
                        frame_number=1, timestamp=ts),
        DetectedVehicle(track_id=12, vehicle_class=VehicleClass.PEDESTRIAN,
                        bbox=BoundingBox(0.17, 0.40, 0.25, 0.62, 0.78),
                        frame_number=1, timestamp=ts),
    ]


# ── Preprocessing tests ───────────────────────────────────────────────

class TestImagePreprocessor:

    def test_enhance_preserves_shape(self, bright_frame):
        preprocessor = ImagePreprocessor(enable_deblur=False)
        result = preprocessor._enhance_low_light(bright_frame)
        assert result.shape == bright_frame.shape

    def test_dehaze_preserves_shape(self, bright_frame):
        preprocessor = ImagePreprocessor(enable_deblur=False)
        result = preprocessor._dehaze(bright_frame)
        assert result.shape == bright_frame.shape

    def test_normalize_output_shape(self, bright_frame):
        preprocessor = ImagePreprocessor(target_size=640)
        result = preprocessor.normalize_for_model(bright_frame)
        assert result.shape == (640, 640, 3)
        assert result.dtype == np.float32

    def test_quality_check_rejects_black_frame(self, blank_frame):
        checker = FrameQualityChecker()
        ok, reason = checker.is_acceptable(blank_frame)
        assert not ok
        assert "dark" in reason.lower()

    def test_quality_check_accepts_bright_frame(self, bright_frame):
        checker = FrameQualityChecker()
        ok, _ = checker.is_acceptable(bright_frame)
        assert ok

    def test_quality_check_rejects_none():
        checker = FrameQualityChecker()
        ok, reason = checker.is_acceptable(None)
        assert not ok
        assert reason == "empty_frame"


# ── BoundingBox tests ─────────────────────────────────────────────────

class TestBoundingBox:

    def test_area(self):
        bbox = BoundingBox(0.0, 0.0, 0.5, 0.5)
        assert abs(bbox.area - 0.25) < 1e-6

    def test_to_pixel(self):
        bbox = BoundingBox(0.1, 0.2, 0.6, 0.8)
        x1, y1, x2, y2 = bbox.to_pixel(1000, 500)
        assert x1 == 100
        assert y1 == 100
        assert x2 == 600
        assert y2 == 400

    def test_zero_area(self):
        bbox = BoundingBox(0.5, 0.5, 0.5, 0.5)
        assert bbox.area == 0.0


# ── Triple riding detector tests ──────────────────────────────────────

class TestTripleRidingDetector:

    def test_detects_triple_riding(self, bright_frame, two_wheeler, persons):
        detector = TripleRidingDetector()
        record = detector.check(bright_frame, two_wheeler, persons)
        assert record is not None
        assert record.violation_type == ViolationType.TRIPLE_RIDING
        assert record.confidence >= 0.75

    def test_no_violation_for_single_rider(self, bright_frame, two_wheeler, persons):
        detector = TripleRidingDetector()
        record = detector.check(bright_frame, two_wheeler, persons[:1])
        assert record is None

    def test_no_violation_for_car(self, bright_frame, car, persons):
        detector = TripleRidingDetector()
        record = detector.check(bright_frame, car, persons)
        assert record is None

    def test_iou_non_overlapping(self):
        detector = TripleRidingDetector()
        a = BoundingBox(0.0, 0.0, 0.2, 0.2)
        b = BoundingBox(0.8, 0.8, 1.0, 1.0)
        assert detector._iou(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_iou_full_overlap(self):
        detector = TripleRidingDetector()
        a = BoundingBox(0.0, 0.0, 1.0, 1.0)
        assert detector._iou(a, a) == pytest.approx(1.0, abs=1e-6)


# ── Traffic signal violation tests ────────────────────────────────────

class TestTrafficSignalViolationDetector:

    def test_red_light_violation(self, bright_frame, car):
        # Car's y2=0.85 > stop_line_y=0.65 → red light violation
        detector = TrafficSignalViolationDetector()
        records = detector.check(bright_frame, car,
                                 TrafficLightState.RED, stop_line_y=0.65)
        types = [r.violation_type for r in records]
        assert ViolationType.RED_LIGHT_VIOLATION in types

    def test_no_violation_on_green(self, bright_frame, car):
        detector = TrafficSignalViolationDetector()
        records = detector.check(bright_frame, car,
                                 TrafficLightState.GREEN, stop_line_y=0.65)
        assert not any(r.violation_type == ViolationType.RED_LIGHT_VIOLATION
                       for r in records)

    def test_pedestrian_exempt(self, bright_frame):
        detector = TrafficSignalViolationDetector()
        pedestrian = DetectedVehicle(
            track_id=99, vehicle_class=VehicleClass.PEDESTRIAN,
            bbox=BoundingBox(0.3, 0.7, 0.4, 0.9, 0.9),
            frame_number=1, timestamp=datetime.utcnow(),
        )
        records = detector.check(bright_frame, pedestrian,
                                 TrafficLightState.RED, stop_line_y=0.65)
        assert len(records) == 0


# ── Illegal parking detector tests ────────────────────────────────────

class TestIllegalParkingDetector:

    def test_no_violation_immediately(self, car):
        from utils.config import pipeline_cfg
        orig = pipeline_cfg.parking_stationary_sec
        pipeline_cfg.parking_stationary_sec = 180.0

        detector = IllegalParkingDetector()
        records = detector.update([car], no_parking_zone=True)
        assert len(records) == 0   # not enough time elapsed yet

        pipeline_cfg.parking_stationary_sec = orig

    def test_no_violation_outside_zone(self, car):
        detector = IllegalParkingDetector()
        records = detector.update([car], no_parking_zone=False)
        assert len(records) == 0


# ── LPR validation tests ──────────────────────────────────────────────

class TestLPR:

    def test_valid_plate_mh(self):
        lpr = LicensePlateRecognizer()
        assert lpr._validate("MH12AB1234") is True

    def test_valid_plate_bh(self):
        lpr = LicensePlateRecognizer()
        assert lpr._validate("BH01AA0001") is True

    def test_invalid_plate(self):
        lpr = LicensePlateRecognizer()
        assert lpr._validate("INVALID") is False

    def test_clean_removes_spaces(self):
        lpr = LicensePlateRecognizer()
        assert lpr._clean("MH 12 AB 1234") == "MH12AB1234"

    def test_clean_removes_hyphens(self):
        lpr = LicensePlateRecognizer()
        assert lpr._clean("MH-12-AB-1234") == "MH12AB1234"


# ── Evidence generator tests ──────────────────────────────────────────

class TestEvidenceGenerator:

    def test_hash_generated(self, tmp_path, bright_frame):
        gen = EvidenceGenerator(output_dir=str(tmp_path))
        ts  = datetime(2026, 6, 18, 10, 0, 0)
        rec = ViolationRecord(
            violation_type=ViolationType.HELMET_NON_COMPLIANCE,
            vehicle_class=VehicleClass.TWO_WHEELER,
            confidence=0.92,
            bbox=BoundingBox(0.1, 0.3, 0.3, 0.7),
            frame_number=1, timestamp=ts,
        )
        result = FrameResult(
            frame_number=1, timestamp=ts, camera_id="TEST_CAM",
            violations=[rec],
        )
        gen.generate(bright_frame, result)
        assert rec.evidence_hash is not None
        assert len(rec.evidence_hash) == 64    # SHA-256 hex length

    def test_annotated_image_saved(self, tmp_path, bright_frame):
        gen = EvidenceGenerator(output_dir=str(tmp_path))
        ts  = datetime(2026, 6, 18, 10, 0, 0)
        rec = ViolationRecord(
            violation_type=ViolationType.RED_LIGHT_VIOLATION,
            vehicle_class=VehicleClass.CAR,
            license_plate="DL01ABC1234",
            confidence=0.94,
            bbox=BoundingBox(0.4, 0.5, 0.8, 0.85),
            frame_number=5, timestamp=ts,
        )
        result = FrameResult(
            frame_number=5, timestamp=ts, camera_id="CAM_001",
            violations=[rec],
        )
        gen.generate(bright_frame, result)
        import os
        assert rec.annotated_image_path is not None
        assert os.path.exists(rec.annotated_image_path)
