"""
ViolationAI — Central configuration
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple
from dotenv import load_dotenv

load_dotenv()


# ── Violation class IDs ──────────────────────────────────────────────
class ViolationType:
    HELMET_NON_COMPLIANCE    = "helmet_non_compliance"
    SEATBELT_NON_COMPLIANCE  = "seatbelt_non_compliance"
    TRIPLE_RIDING            = "triple_riding"
    WRONG_SIDE_DRIVING       = "wrong_side_driving"
    STOP_LINE_VIOLATION      = "stop_line_violation"
    RED_LIGHT_VIOLATION      = "red_light_violation"
    ILLEGAL_PARKING          = "illegal_parking"

    ALL = [
        HELMET_NON_COMPLIANCE,
        SEATBELT_NON_COMPLIANCE,
        TRIPLE_RIDING,
        WRONG_SIDE_DRIVING,
        STOP_LINE_VIOLATION,
        RED_LIGHT_VIOLATION,
        ILLEGAL_PARKING,
    ]


# ── Vehicle class IDs (YOLOv8 / IDD) ────────────────────────────────
class VehicleClass:
    CAR             = "car"
    TWO_WHEELER     = "two_wheeler"
    AUTO_RICKSHAW   = "auto_rickshaw"
    TRUCK           = "truck"
    BUS             = "bus"
    PEDESTRIAN      = "pedestrian"
    CYCLIST         = "cyclist"

    MOTORIZED = [CAR, TWO_WHEELER, AUTO_RICKSHAW, TRUCK, BUS]


# ── Traffic light states ─────────────────────────────────────────────
class TrafficLightState:
    RED    = "red"
    YELLOW = "yellow"
    GREEN  = "green"
    UNKNOWN = "unknown"


@dataclass
class ModelConfig:
    # Object detection
    yolo_weights:         str   = os.getenv("YOLO_WEIGHTS", "models/yolov8x_idd.pt")
    yolo_conf_threshold:  float = 0.45
    yolo_iou_threshold:   float = 0.45
    yolo_img_size:        int   = 640
    yolo_device:          str   = os.getenv("DEVICE", "cpu")   # "cuda:0" in prod

    # Helmet classifier
    helmet_weights:       str   = "models/helmet_classifier.pt"
    helmet_conf:          float = 0.75

    # Seatbelt / Pose
    mediapipe_min_conf:   float = 0.60

    # Lane segmentation
    lane_weights:         str   = "models/lane_segmentation.pt"

    # LPR
    wpod_weights:         str   = "models/wpod_net.h5"
    ocr_languages:        List[str] = field(default_factory=lambda: ["en"])
    lpr_conf:             float = 0.70

    # Multi-label classifier
    classifier_weights:   str   = "models/violation_classifier.pt"
    classifier_conf:      float = 0.75

    # Traffic light
    tl_weights:           str   = "models/traffic_light.pt"


@dataclass
class PipelineConfig:
    # Frame sampling
    process_every_n_frames: int   = 1        # 1 = every frame
    max_fps:                float = 30.0

    # Parking detection
    parking_stationary_sec:  float = 180.0   # 3 minutes

    # Stop-line
    stop_line_buffer_px:     int   = 20      # pixels past the line = violation

    # Evidence
    evidence_output_dir:     str   = "results/evidence"
    confidence_threshold:    float = 0.75    # min score to flag violation

    # Database
    db_url:   str = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost/violationai")
    redis_url: str = os.getenv("REDIS_URL",   "redis://localhost:6379/0")


@dataclass
class AnnotationConfig:
    # Bounding box colors per violation (BGR)
    colors = {
        ViolationType.HELMET_NON_COMPLIANCE:   (0,   0,   255),   # Red
        ViolationType.SEATBELT_NON_COMPLIANCE: (0,   165, 255),   # Orange
        ViolationType.TRIPLE_RIDING:           (0,   255, 255),   # Yellow
        ViolationType.WRONG_SIDE_DRIVING:      (255, 0,   255),   # Magenta
        ViolationType.STOP_LINE_VIOLATION:     (255, 128, 0  ),   # Blue-orange
        ViolationType.RED_LIGHT_VIOLATION:     (0,   0,   200),   # Dark red
        ViolationType.ILLEGAL_PARKING:         (128, 0,   128),   # Purple
    }
    font_scale:  float = 0.6
    thickness:   int   = 2
    overlay_alpha: float = 0.35


# ── Singleton instances ──────────────────────────────────────────────
model_cfg      = ModelConfig()
pipeline_cfg   = PipelineConfig()
annotation_cfg = AnnotationConfig()
