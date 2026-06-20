"""
ViolationAI — Standalone test runner (no pytest required).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np
import tempfile
from datetime import datetime

from utils.models import DetectedVehicle, BoundingBox, ViolationRecord, FrameResult
from utils.config import VehicleClass, ViolationType, TrafficLightState
from preprocessing.enhancer import ImagePreprocessor, FrameQualityChecker
from classification.violations import TripleRidingDetector, TrafficSignalViolationDetector, IllegalParkingDetector
from evidence.generator import EvidenceGenerator
from lpr.recognizer import LicensePlateRecognizer


def bright_frame():
    return np.ones((720, 1280, 3), dtype=np.uint8) * 128

def blank_frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)

def make_two_wheeler():
    return DetectedVehicle(
        track_id=1, vehicle_class=VehicleClass.TWO_WHEELER,
        bbox=BoundingBox(0.1, 0.3, 0.3, 0.7, 0.92),
        frame_number=1, timestamp=datetime(2026, 6, 18, 10, 0, 0),
    )

def make_car():
    return DetectedVehicle(
        track_id=2, vehicle_class=VehicleClass.CAR,
        bbox=BoundingBox(0.4, 0.5, 0.8, 0.85, 0.88),
        frame_number=1, timestamp=datetime(2026, 6, 18, 10, 0, 0),
        license_plate="MH12AB1234",
    )

def make_persons(n=3):
    ts = datetime(2026, 6, 18, 10, 0, 0)
    return [
        DetectedVehicle(
            track_id=10+i, vehicle_class=VehicleClass.PEDESTRIAN,
            bbox=BoundingBox(0.12+i*0.02, 0.32+i*0.04, 0.22+i*0.02, 0.60+i*0.04, 0.85),
            frame_number=1, timestamp=ts,
        ) for i in range(n)
    ]


# ── Test cases ────────────────────────────────────────────────────────

class TestBoundingBox(unittest.TestCase):

    def test_area(self):
        bbox = BoundingBox(0.0, 0.0, 0.5, 0.5)
        self.assertAlmostEqual(bbox.area, 0.25)

    def test_to_pixel(self):
        bbox = BoundingBox(0.1, 0.2, 0.6, 0.8)
        x1, y1, x2, y2 = bbox.to_pixel(1000, 500)
        self.assertEqual(x1, 100); self.assertEqual(y1, 100)
        self.assertEqual(x2, 600); self.assertEqual(y2, 400)

    def test_zero_area(self):
        bbox = BoundingBox(0.5, 0.5, 0.5, 0.5)
        self.assertEqual(bbox.area, 0.0)


class TestPreprocessor(unittest.TestCase):

    def test_enhance_preserves_shape(self):
        p = ImagePreprocessor(enable_deblur=False)
        f = bright_frame()
        r = p._enhance_low_light(f)
        self.assertEqual(r.shape, f.shape)

    def test_dehaze_preserves_shape(self):
        p = ImagePreprocessor(enable_deblur=False)
        f = bright_frame()
        r = p._dehaze(f)
        self.assertEqual(r.shape, f.shape)

    def test_normalize_shape(self):
        p = ImagePreprocessor(target_size=640)
        r = p.normalize_for_model(bright_frame())
        self.assertEqual(r.shape, (640, 640, 3))
        self.assertEqual(r.dtype, np.float32)

    def test_quality_rejects_black(self):
        q = FrameQualityChecker()
        ok, reason = q.is_acceptable(blank_frame())
        self.assertFalse(ok)   # blurry or dark — both are rejection reasons

    def test_quality_accepts_bright(self):
        # Use a textured frame so it isn't flagged as blurry
        f = np.random.randint(100, 200, (720, 1280, 3), dtype=np.uint8)
        q = FrameQualityChecker()
        ok, _ = q.is_acceptable(f)
        self.assertTrue(ok)

    def test_quality_rejects_none(self):
        q = FrameQualityChecker()
        ok, reason = q.is_acceptable(None)
        self.assertFalse(ok)
        self.assertEqual(reason, "empty_frame")


class TestTripleRiding(unittest.TestCase):

    def test_detects_3_riders(self):
        d = TripleRidingDetector()
        r = d.check(bright_frame(), make_two_wheeler(), make_persons(3))
        self.assertIsNotNone(r)
        self.assertEqual(r.violation_type, ViolationType.TRIPLE_RIDING)
        self.assertGreaterEqual(r.confidence, 0.75)

    def test_no_violation_single_rider(self):
        d = TripleRidingDetector()
        r = d.check(bright_frame(), make_two_wheeler(), make_persons(1))
        self.assertIsNone(r)

    def test_no_violation_for_car(self):
        d = TripleRidingDetector()
        r = d.check(bright_frame(), make_car(), make_persons(3))
        self.assertIsNone(r)

    def test_iou_non_overlapping(self):
        d = TripleRidingDetector()
        a = BoundingBox(0.0, 0.0, 0.2, 0.2)
        b = BoundingBox(0.8, 0.8, 1.0, 1.0)
        self.assertAlmostEqual(d._iou(a, b), 0.0)

    def test_iou_full_overlap(self):
        d = TripleRidingDetector()
        a = BoundingBox(0.0, 0.0, 1.0, 1.0)
        self.assertAlmostEqual(d._iou(a, a), 1.0, places=5)


class TestTrafficSignal(unittest.TestCase):

    def test_red_light_violation(self):
        d = TrafficSignalViolationDetector()
        # car y2=0.85 > stop_line=0.65
        records = d.check(bright_frame(), make_car(), TrafficLightState.RED, 0.65)
        types = [r.violation_type for r in records]
        self.assertIn(ViolationType.RED_LIGHT_VIOLATION, types)

    def test_no_violation_on_green(self):
        d = TrafficSignalViolationDetector()
        records = d.check(bright_frame(), make_car(), TrafficLightState.GREEN, 0.65)
        self.assertFalse(any(r.violation_type == ViolationType.RED_LIGHT_VIOLATION
                             for r in records))

    def test_pedestrian_exempt(self):
        d = TrafficSignalViolationDetector()
        ped = DetectedVehicle(
            track_id=99, vehicle_class=VehicleClass.PEDESTRIAN,
            bbox=BoundingBox(0.3, 0.7, 0.4, 0.9, 0.9),
            frame_number=1, timestamp=datetime(2026, 6, 18, 10, 0, 0),
        )
        records = d.check(bright_frame(), ped, TrafficLightState.RED, 0.65)
        self.assertEqual(len(records), 0)


class TestIllegalParking(unittest.TestCase):

    def test_no_violation_immediately(self):
        d = IllegalParkingDetector()
        records = d.update([make_car()], no_parking_zone=True)
        self.assertEqual(len(records), 0)   # not enough time elapsed

    def test_no_violation_outside_zone(self):
        d = IllegalParkingDetector()
        records = d.update([make_car()], no_parking_zone=False)
        self.assertEqual(len(records), 0)


class TestLPR(unittest.TestCase):

    def setUp(self):
        self.lpr = LicensePlateRecognizer()

    def test_valid_mh_plate(self):
        self.assertTrue(self.lpr._validate("MH12AB1234"))

    def test_valid_bh_plate(self):
        self.assertTrue(self.lpr._validate("BH01AA0001"))

    def test_invalid_plate(self):
        self.assertFalse(self.lpr._validate("INVALID"))

    def test_clean_spaces(self):
        self.assertEqual(self.lpr._clean("MH 12 AB 1234"), "MH12AB1234")

    def test_clean_hyphens(self):
        self.assertEqual(self.lpr._clean("MH-12-AB-1234"), "MH12AB1234")


class TestEvidenceGenerator(unittest.TestCase):

    def test_hash_generated(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen = EvidenceGenerator(output_dir=tmp)
            ts  = datetime(2026, 6, 18, 10, 0, 0)
            rec = ViolationRecord(
                violation_type=ViolationType.HELMET_NON_COMPLIANCE,
                vehicle_class=VehicleClass.TWO_WHEELER,
                confidence=0.92,
                bbox=BoundingBox(0.1, 0.3, 0.3, 0.7),
                frame_number=1, timestamp=ts,
            )
            result = FrameResult(frame_number=1, timestamp=ts,
                                 camera_id="TEST_CAM", violations=[rec])
            gen.generate(bright_frame(), result)
            self.assertIsNotNone(rec.evidence_hash)
            self.assertEqual(len(rec.evidence_hash), 64)

    def test_image_saved(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            gen = EvidenceGenerator(output_dir=tmp)
            ts  = datetime(2026, 6, 18, 10, 0, 0)
            rec = ViolationRecord(
                violation_type=ViolationType.RED_LIGHT_VIOLATION,
                vehicle_class=VehicleClass.CAR,
                license_plate="DL01ABC1234",
                confidence=0.94,
                bbox=BoundingBox(0.4, 0.5, 0.8, 0.85),
                frame_number=5, timestamp=ts,
            )
            result = FrameResult(frame_number=5, timestamp=ts,
                                 camera_id="CAM_001", violations=[rec])
            gen.generate(bright_frame(), result)
            self.assertIsNotNone(rec.annotated_image_path)
            self.assertTrue(os.path.exists(rec.annotated_image_path))


# ── Runner ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in [
        TestBoundingBox, TestPreprocessor, TestTripleRiding,
        TestTrafficSignal, TestIllegalParking, TestLPR, TestEvidenceGenerator
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
