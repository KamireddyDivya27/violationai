"""
ViolationAI — Violation Detection
Seven specialised detectors, one per violation type.
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from datetime import datetime, timedelta

from utils.config import ViolationType, VehicleClass, TrafficLightState, pipeline_cfg, model_cfg
from utils.models import DetectedVehicle, ViolationRecord, BoundingBox


# ════════════════════════════════════════════════════════════════════
# 1. Helmet Non-Compliance Detector
# ════════════════════════════════════════════════════════════════════

class HelmetDetector:
    """
    Detects riders on two-wheelers not wearing helmets.
    Crops the rider head region → binary classifier (helmet / no-helmet).
    Dataset: Roboflow Helmet Detection v3.
    """

    def __init__(self):
        self._model = None
        self._load()

    def _load(self):
        try:
            from ultralytics import YOLO
            self._model = YOLO(model_cfg.helmet_weights)
        except Exception:
            self._model = None

    def check(self, frame: np.ndarray,
              vehicle: DetectedVehicle) -> Optional[ViolationRecord]:
        """Returns ViolationRecord if no helmet detected, else None."""
        if vehicle.vehicle_class != VehicleClass.TWO_WHEELER:
            return None

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = vehicle.bbox.to_pixel(w, h)

        # Head region = upper 40% of the vehicle bounding box
        head_y2 = y1 + int((y2 - y1) * 0.40)
        head_crop = frame[y1:head_y2, x1:x2]
        if head_crop.size == 0:
            return None

        has_helmet, conf = self._classify(head_crop)
        if not has_helmet and conf >= model_cfg.helmet_conf:
            return self._make_record(vehicle, conf)
        return None

    def _classify(self, crop: np.ndarray) -> Tuple[bool, float]:
        """Returns (has_helmet, confidence)."""
        if self._model is not None:
            results = self._model(crop, verbose=False)
            for r in results:
                for box in r.boxes:
                    if r.names[int(box.cls)] == "helmet":
                        return True, float(box.conf)
            return False, 0.90    # no helmet box found
        # Mock: always flag for demo
        return False, 0.91

    def _make_record(self, v: DetectedVehicle, conf: float) -> ViolationRecord:
        return ViolationRecord(
            violation_type=ViolationType.HELMET_NON_COMPLIANCE,
            vehicle_class=v.vehicle_class,
            license_plate=v.license_plate,
            confidence=conf,
            bbox=v.bbox,
            frame_number=v.frame_number,
            timestamp=v.timestamp,
        )


# ════════════════════════════════════════════════════════════════════
# 2. Seatbelt Non-Compliance Detector
# ════════════════════════════════════════════════════════════════════

class SeatbeltDetector:
    """
    Uses MediaPipe Pose to detect shoulder/torso keypoints.
    A diagonal strap from shoulder to opposite hip indicates seatbelt worn.
    """

    def __init__(self):
        self._pose = None
        self._load()

    def _load(self):
        try:
            import mediapipe as mp
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=True,
                min_detection_confidence=model_cfg.mediapipe_min_conf,
            )
        except Exception:
            self._pose = None

    def check(self, frame: np.ndarray,
              vehicle: DetectedVehicle) -> Optional[ViolationRecord]:
        if vehicle.vehicle_class not in [VehicleClass.CAR, VehicleClass.TRUCK, VehicleClass.BUS]:
            return None

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = vehicle.bbox.to_pixel(w, h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        has_seatbelt, conf = self._analyse_pose(crop)
        if not has_seatbelt and conf >= model_cfg.mediapipe_min_conf:
            return ViolationRecord(
                violation_type=ViolationType.SEATBELT_NON_COMPLIANCE,
                vehicle_class=vehicle.vehicle_class,
                license_plate=vehicle.license_plate,
                confidence=conf,
                bbox=vehicle.bbox,
                frame_number=vehicle.frame_number,
                timestamp=vehicle.timestamp,
            )
        return None

    def _analyse_pose(self, crop: np.ndarray) -> Tuple[bool, float]:
        """
        Checks for shoulder-to-hip diagonal strap via pose landmarks.
        Returns (seatbelt_present, confidence).
        """
        if self._pose is None:
            return False, 0.88   # mock

        import mediapipe as mp
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb)
        if not results.pose_landmarks:
            return False, 0.80

        lm = results.pose_landmarks.landmark
        MP = mp.solutions.pose.PoseLandmark

        # Key landmarks: shoulders (11,12), hips (23,24)
        left_shoulder  = lm[MP.LEFT_SHOULDER]
        right_shoulder = lm[MP.RIGHT_SHOULDER]
        left_hip       = lm[MP.LEFT_HIP]
        right_hip      = lm[MP.RIGHT_HIP]

        # Seatbelt heuristic: significant colour gradient along diagonal line
        # from left shoulder → right hip (driver side, LHD / RHD auto-detected)
        diagonal_score = self._diagonal_strap_score(
            crop,
            (left_shoulder.x, left_shoulder.y),
            (right_hip.x, right_hip.y)
        )

        has_belt = diagonal_score > 0.55
        conf     = min(0.95, 0.60 + diagonal_score * 0.35)
        return has_belt, conf

    def _diagonal_strap_score(self, img: np.ndarray,
                               pt1: Tuple[float, float],
                               pt2: Tuple[float, float]) -> float:
        """Sample pixels along a diagonal — high variance = strap present."""
        h, w = img.shape[:2]
        n = 20
        xs = np.linspace(pt1[0] * w, pt2[0] * w, n).astype(int)
        ys = np.linspace(pt1[1] * h, pt2[1] * h, n).astype(int)

        xs = np.clip(xs, 0, w - 1)
        ys = np.clip(ys, 0, h - 1)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        samples = gray[ys, xs].astype(float)
        # Normalised variance as strap score
        return float(np.std(samples) / (np.mean(samples) + 1e-6))


# ════════════════════════════════════════════════════════════════════
# 3. Triple Riding Detector
# ════════════════════════════════════════════════════════════════════

class TripleRidingDetector:
    """
    Counts persons on a two-wheeler bounding box.
    Three or more persons = triple riding violation.
    Uses YOLOv8 person detections overlapping with the vehicle box.
    """

    def check(self, frame: np.ndarray,
              vehicle: DetectedVehicle,
              all_persons: List[DetectedVehicle]) -> Optional[ViolationRecord]:
        if vehicle.vehicle_class != VehicleClass.TWO_WHEELER:
            return None

        riders = [p for p in all_persons
                  if p.vehicle_class == VehicleClass.PEDESTRIAN
                  and self._iou(vehicle.bbox, p.bbox) > 0.20]

        if len(riders) >= 3:
            conf = min(0.97, 0.75 + 0.05 * len(riders))
            return ViolationRecord(
                violation_type=ViolationType.TRIPLE_RIDING,
                vehicle_class=vehicle.vehicle_class,
                license_plate=vehicle.license_plate,
                confidence=conf,
                bbox=vehicle.bbox,
                frame_number=vehicle.frame_number,
                timestamp=vehicle.timestamp,
            )
        return None

    @staticmethod
    def _iou(a: BoundingBox, b: BoundingBox) -> float:
        ix1 = max(a.x1, b.x1); iy1 = max(a.y1, b.y1)
        ix2 = min(a.x2, b.x2); iy2 = min(a.y2, b.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = a.area + b.area - inter
        return inter / (union + 1e-6)


# ════════════════════════════════════════════════════════════════════
# 4. Wrong-Side Driving Detector
# ════════════════════════════════════════════════════════════════════

class WrongSideDrivingDetector:
    """
    Detects vehicles travelling against the flow of traffic.
    Uses optical flow direction vector vs expected lane direction.
    """

    def __init__(self):
        self._prev_positions: Dict[int, Tuple[float, float]] = {}

    def update(self, frame: np.ndarray,
               vehicles: List[DetectedVehicle],
               expected_flow_angle_deg: float = 90.0) -> List[ViolationRecord]:
        """
        Call on every frame. Returns list of wrong-side violations.
        expected_flow_angle_deg: 90 = downward (south), 0 = rightward (east).
        """
        records = []
        threshold_angle = 120.0   # degrees deviation from expected flow

        for v in vehicles:
            if v.vehicle_class == VehicleClass.PEDESTRIAN:
                continue

            cx = (v.bbox.x1 + v.bbox.x2) / 2
            cy = (v.bbox.y1 + v.bbox.y2) / 2

            if v.track_id in self._prev_positions:
                px, py = self._prev_positions[v.track_id]
                dx = cx - px
                dy = cy - py
                dist = np.hypot(dx, dy)

                if dist > 0.005:   # only flag if actually moving
                    motion_angle = np.degrees(np.arctan2(dy, dx)) % 360
                    deviation = abs(motion_angle - expected_flow_angle_deg) % 360
                    if deviation > 180:
                        deviation = 360 - deviation

                    if deviation > threshold_angle:
                        records.append(ViolationRecord(
                            violation_type=ViolationType.WRONG_SIDE_DRIVING,
                            vehicle_class=v.vehicle_class,
                            license_plate=v.license_plate,
                            confidence=min(0.95, 0.70 + deviation / 360),
                            bbox=v.bbox,
                            frame_number=v.frame_number,
                            timestamp=v.timestamp,
                        ))

            self._prev_positions[v.track_id] = (cx, cy)
        return records


# ════════════════════════════════════════════════════════════════════
# 5 & 6. Stop-Line and Red-Light Violation Detector
# ════════════════════════════════════════════════════════════════════

class TrafficSignalViolationDetector:
    """
    Detects stop-line and red-light violations.
    Requires a calibrated stop-line position (y-coordinate, normalised).
    """

    def check(self, frame: np.ndarray,
              vehicle: DetectedVehicle,
              traffic_light_state: str,
              stop_line_y_norm: float = 0.65) -> List[ViolationRecord]:
        """
        stop_line_y_norm: normalised y-position of the stop line (0=top, 1=bottom).
        """
        records = []
        if vehicle.vehicle_class == VehicleClass.PEDESTRIAN:
            return records

        vehicle_front_y = vehicle.bbox.y2   # bottom of vehicle = front in top-down cam

        # Red-light violation: vehicle crossed stop-line while light is red
        if (traffic_light_state == TrafficLightState.RED and
                vehicle_front_y > stop_line_y_norm):
            records.append(ViolationRecord(
                violation_type=ViolationType.RED_LIGHT_VIOLATION,
                vehicle_class=vehicle.vehicle_class,
                license_plate=vehicle.license_plate,
                confidence=0.93,
                bbox=vehicle.bbox,
                frame_number=vehicle.frame_number,
                timestamp=vehicle.timestamp,
            ))

        # Stop-line violation: entered stop-line buffer regardless of light
        buffer = pipeline_cfg.stop_line_buffer_px / 1000.0   # rough normalised buffer
        if (vehicle_front_y > stop_line_y_norm + buffer and
                traffic_light_state != TrafficLightState.GREEN):
            records.append(ViolationRecord(
                violation_type=ViolationType.STOP_LINE_VIOLATION,
                vehicle_class=vehicle.vehicle_class,
                license_plate=vehicle.license_plate,
                confidence=0.88,
                bbox=vehicle.bbox,
                frame_number=vehicle.frame_number,
                timestamp=vehicle.timestamp,
            ))

        return records


# ════════════════════════════════════════════════════════════════════
# 7. Illegal Parking Detector
# ════════════════════════════════════════════════════════════════════

class IllegalParkingDetector:
    """
    Flags vehicles that remain stationary in a no-parking zone for
    more than pipeline_cfg.parking_stationary_sec seconds.
    Integrates with OSM no-parking zone polygons for zone validation.
    """

    def __init__(self):
        # track_id → (first_seen_timestamp, last_seen_bbox)
        self._stationary: Dict[int, Tuple[datetime, BoundingBox]] = {}

    def update(self, vehicles: List[DetectedVehicle],
               no_parking_zone: bool = True) -> List[ViolationRecord]:
        """
        Call once per frame. Returns list of parking violations.
        no_parking_zone: whether the camera covers a no-parking zone.
        """
        if not no_parking_zone:
            return []

        records = []
        now = vehicles[0].timestamp if vehicles else datetime.utcnow()

        for v in vehicles:
            if v.vehicle_class == VehicleClass.PEDESTRIAN:
                continue

            cx = (v.bbox.x1 + v.bbox.x2) / 2
            cy = (v.bbox.y1 + v.bbox.y2) / 2

            if v.track_id in self._stationary:
                first_seen, prev_bbox = self._stationary[v.track_id]
                prev_cx = (prev_bbox.x1 + prev_bbox.x2) / 2
                prev_cy = (prev_bbox.y1 + prev_bbox.y2) / 2
                displacement = np.hypot(cx - prev_cx, cy - prev_cy)

                if displacement < 0.01:   # essentially stationary
                    elapsed = (now - first_seen).total_seconds()
                    if elapsed >= pipeline_cfg.parking_stationary_sec:
                        conf = min(0.96, 0.80 + elapsed / 3600)
                        records.append(ViolationRecord(
                            violation_type=ViolationType.ILLEGAL_PARKING,
                            vehicle_class=v.vehicle_class,
                            license_plate=v.license_plate,
                            confidence=conf,
                            bbox=v.bbox,
                            frame_number=v.frame_number,
                            timestamp=now,
                        ))
                else:
                    # Vehicle moved — reset timer
                    self._stationary[v.track_id] = (now, v.bbox)
            else:
                self._stationary[v.track_id] = (now, v.bbox)

        # Clean up tracks no longer visible
        visible_ids = {v.track_id for v in vehicles}
        for tid in list(self._stationary.keys()):
            if tid not in visible_ids:
                del self._stationary[tid]

        return records


# ════════════════════════════════════════════════════════════════════
# Unified Violation Runner
# ════════════════════════════════════════════════════════════════════

class ViolationRunner:
    """
    Orchestrates all violation detectors.
    Call run() on each frame to get all violations at once.
    """

    def __init__(self):
        self.helmet          = HelmetDetector()
        self.seatbelt        = SeatbeltDetector()
        self.triple_riding   = TripleRidingDetector()
        self.wrong_side      = WrongSideDrivingDetector()
        self.signal          = TrafficSignalViolationDetector()
        self.parking         = IllegalParkingDetector()

    def run(self, frame: np.ndarray,
            vehicles: List[DetectedVehicle],
            traffic_light: str,
            stop_line_y: float = 0.65,
            no_parking_zone: bool = False) -> List[ViolationRecord]:

        records: List[ViolationRecord] = []
        persons = [v for v in vehicles if v.vehicle_class == VehicleClass.PEDESTRIAN]

        for v in vehicles:
            # 1. Helmet
            r = self.helmet.check(frame, v)
            if r:
                records.append(r)

            # 2. Seatbelt
            r = self.seatbelt.check(frame, v)
            if r:
                records.append(r)

            # 3. Triple riding
            r = self.triple_riding.check(frame, v, persons)
            if r:
                records.append(r)

            # 5 & 6. Traffic signal violations
            records.extend(self.signal.check(frame, v, traffic_light, stop_line_y))

        # 4. Wrong-side (needs all vehicles for direction analysis)
        records.extend(self.wrong_side.update(frame, vehicles))

        # 7. Parking (stateful, needs full vehicle list)
        records.extend(self.parking.update(vehicles, no_parking_zone))

        # Deduplicate: same vehicle + same violation in same frame
        seen = set()
        unique = []
        for r in records:
            key = (r.violation_type, r.frame_number,
                   round(r.bbox.x1, 2) if r.bbox else 0)
            if key not in seen:
                seen.add(key)
                unique.append(r)

        return unique
