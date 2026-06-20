"""
ViolationAI — Core data models
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from datetime import datetime
import uuid


@dataclass
class BoundingBox:
    """Normalised [0,1] bounding box."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def to_pixel(self, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
        return (
            int(self.x1 * img_w), int(self.y1 * img_h),
            int(self.x2 * img_w), int(self.y2 * img_h),
        )


@dataclass
class DetectedVehicle:
    """A vehicle or road user detected in a frame."""
    track_id:      int
    vehicle_class: str                     # VehicleClass.*
    bbox:          BoundingBox
    frame_number:  int
    timestamp:     datetime = field(default_factory=datetime.utcnow)

    # Populated downstream
    license_plate: Optional[str] = None
    violations:    List[str]     = field(default_factory=list)   # ViolationType.*
    confidences:   Dict[str, float] = field(default_factory=dict)


@dataclass
class ViolationRecord:
    """A confirmed violation ready for evidence generation."""
    record_id:      str = field(default_factory=lambda: str(uuid.uuid4()))
    violation_type: str = ""
    vehicle_class:  str = ""
    license_plate:  Optional[str] = None
    confidence:     float = 0.0
    bbox:           Optional[BoundingBox] = None

    # Frame metadata
    frame_number:   int = 0
    timestamp:      datetime = field(default_factory=datetime.utcnow)
    camera_id:      str = ""
    gps_lat:        Optional[float] = None
    gps_lon:        Optional[float] = None

    # Evidence
    annotated_image_path: Optional[str] = None
    evidence_hash:        Optional[str] = None   # SHA-256


@dataclass
class FrameResult:
    """All detections and violations found in one frame."""
    frame_number:  int
    timestamp:     datetime
    camera_id:     str
    vehicles:      List[DetectedVehicle] = field(default_factory=list)
    violations:    List[ViolationRecord] = field(default_factory=list)
    traffic_light: str = "unknown"        # TrafficLightState.*
    processing_ms: float = 0.0
