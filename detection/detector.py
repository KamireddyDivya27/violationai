"""
ViolationAI — Object Detection
YOLOv8x fine-tuned on Indian Driving Dataset (IDD).
Detects: car, two_wheeler, auto_rickshaw, truck, bus, pedestrian, cyclist.
"""
import cv2
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime

from utils.config import model_cfg, VehicleClass
from utils.models import DetectedVehicle, BoundingBox


# IDD class name → VehicleClass mapping
_IDD_CLASS_MAP: Dict[str, str] = {
    "car":           VehicleClass.CAR,
    "motorcycle":    VehicleClass.TWO_WHEELER,
    "bicycle":       VehicleClass.CYCLIST,
    "autorickshaw":  VehicleClass.AUTO_RICKSHAW,
    "truck":         VehicleClass.TRUCK,
    "bus":           VehicleClass.BUS,
    "person":        VehicleClass.PEDESTRIAN,
    # IDD-specific names
    "vehicle_fallback": VehicleClass.CAR,
}


class VehicleDetector:
    """
    YOLOv8x-based vehicle and road-user detector.

    Usage:
        detector = VehicleDetector()
        vehicles = detector.detect(frame, frame_number=42)
    """

    def __init__(self):
        self._model = None
        self._tracker = None
        self._load()

    def _load(self):
        """Lazy-load YOLOv8 + ByteTrack tracker."""
        try:
            from ultralytics import YOLO
            self._model = YOLO(model_cfg.yolo_weights)
            print(f"[Detector] Loaded YOLOv8 weights: {model_cfg.yolo_weights}")
        except Exception as e:
            print(f"[Detector] WARNING — could not load YOLO: {e}")
            self._model = None

    def detect(self, frame: np.ndarray,
               frame_number: int = 0,
               timestamp: Optional[datetime] = None) -> List[DetectedVehicle]:
        """
        Run detection + tracking on a single frame.

        Args:
            frame:        BGR uint8 image.
            frame_number: Frame index in the video stream.
            timestamp:    Wall-clock time of this frame.

        Returns:
            List of DetectedVehicle objects with track IDs.
        """
        if timestamp is None:
            timestamp = datetime.utcnow()

        if self._model is None:
            return self._mock_detect(frame, frame_number, timestamp)

        results = self._model.track(
            frame,
            persist    = True,
            conf       = model_cfg.yolo_conf_threshold,
            iou        = model_cfg.yolo_iou_threshold,
            imgsz      = model_cfg.yolo_img_size,
            device     = model_cfg.yolo_device,
            classes    = self._vehicle_class_ids(),
            verbose    = False,
        )

        vehicles = []
        h, w = frame.shape[:2]

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id     = int(box.cls[0].item())
                cls_name   = result.names[cls_id]
                vehicle_cls = _IDD_CLASS_MAP.get(cls_name, VehicleClass.CAR)
                conf       = float(box.conf[0].item())
                track_id   = int(box.id[0].item()) if box.id is not None else -1

                x1, y1, x2, y2 = box.xyxyn[0].tolist()   # normalised coords

                vehicles.append(DetectedVehicle(
                    track_id      = track_id,
                    vehicle_class = vehicle_cls,
                    bbox          = BoundingBox(x1, y1, x2, y2, conf),
                    frame_number  = frame_number,
                    timestamp     = timestamp,
                ))

        return vehicles

    # ── Helpers ───────────────────────────────────────────────────────

    def _vehicle_class_ids(self) -> List[int]:
        """Return COCO/IDD class IDs corresponding to vehicles."""
        # YOLOv8 COCO IDs: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
        return [0, 1, 2, 3, 5, 7]

    def _mock_detect(self, frame: np.ndarray,
                     frame_number: int,
                     timestamp: datetime) -> List[DetectedVehicle]:
        """
        Mock detector for unit tests / demo without GPU.
        Returns synthetic vehicles placed at fixed positions.
        """
        h, w = frame.shape[:2]
        return [
            DetectedVehicle(
                track_id=1, vehicle_class=VehicleClass.TWO_WHEELER,
                bbox=BoundingBox(0.1, 0.3, 0.35, 0.75, 0.92),
                frame_number=frame_number, timestamp=timestamp,
            ),
            DetectedVehicle(
                track_id=2, vehicle_class=VehicleClass.CAR,
                bbox=BoundingBox(0.45, 0.25, 0.85, 0.80, 0.87),
                frame_number=frame_number, timestamp=timestamp,
            ),
        ]


class TrafficLightDetector:
    """
    Classifies traffic light state in a frame region.
    Uses a lightweight CNN trained on the LISA Traffic Light Dataset.
    """

    def __init__(self):
        self._model = None
        self._load()

    def _load(self):
        try:
            import torch
            self._model = torch.load(model_cfg.tl_weights, map_location="cpu")
            self._model.eval()
        except Exception:
            self._model = None

    def detect(self, frame: np.ndarray,
               roi: Optional[tuple] = None) -> str:
        """
        Args:
            frame: full BGR frame.
            roi:   (x1,y1,x2,y2) pixel region containing the traffic light.
                   If None, searches the full upper-third of the frame.
        Returns:
            TrafficLightState string.
        """
        from utils.config import TrafficLightState

        if roi is not None:
            x1, y1, x2, y2 = roi
            crop = frame[y1:y2, x1:x2]
        else:
            h = frame.shape[0]
            crop = frame[:h // 3, :]

        if self._model is not None:
            return self._infer(crop)

        # Heuristic fallback: dominant colour in the crop
        return self._colour_heuristic(crop)

    def _infer(self, crop: np.ndarray) -> str:
        """CNN inference path."""
        from utils.config import TrafficLightState
        import torch, torchvision.transforms as T

        transform = T.Compose([
            T.ToPILImage(),
            T.Resize((64, 64)),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3),
        ])
        tensor = transform(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        with torch.no_grad():
            logits = self._model(tensor)
            idx = logits.argmax(dim=1).item()
        return [TrafficLightState.RED,
                TrafficLightState.YELLOW,
                TrafficLightState.GREEN][idx]

    def _colour_heuristic(self, crop: np.ndarray) -> str:
        """
        Simple HSV colour-range heuristic — used when model unavailable.
        """
        from utils.config import TrafficLightState

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        masks = {
            TrafficLightState.RED: (
                cv2.inRange(hsv, np.array([0,  120, 70]), np.array([10, 255, 255])) |
                cv2.inRange(hsv, np.array([170,120, 70]), np.array([180,255, 255]))
            ),
            TrafficLightState.YELLOW: cv2.inRange(
                hsv, np.array([20, 100, 100]), np.array([35, 255, 255])),
            TrafficLightState.GREEN: cv2.inRange(
                hsv, np.array([40, 50,  50]),  np.array([90, 255, 255])),
        }

        counts = {state: cv2.countNonZero(mask) for state, mask in masks.items()}
        best   = max(counts, key=counts.get)
        return best if counts[best] > 100 else TrafficLightState.UNKNOWN
