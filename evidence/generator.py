"""
ViolationAI — Evidence Generation
Produces annotated images, metadata JSON, SHA-256 hash bundles.
"""
import cv2
import json
import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

from utils.config import annotation_cfg, pipeline_cfg, ViolationType
from utils.models import ViolationRecord, FrameResult


# Violation display labels
_LABELS = {
    ViolationType.HELMET_NON_COMPLIANCE:    "NO HELMET",
    ViolationType.SEATBELT_NON_COMPLIANCE:  "NO SEATBELT",
    ViolationType.TRIPLE_RIDING:            "TRIPLE RIDING",
    ViolationType.WRONG_SIDE_DRIVING:       "WRONG SIDE",
    ViolationType.STOP_LINE_VIOLATION:      "STOP LINE",
    ViolationType.RED_LIGHT_VIOLATION:      "RED LIGHT",
    ViolationType.ILLEGAL_PARKING:          "ILLEGAL PARKING",
}


class EvidenceGenerator:
    """
    For each confirmed violation:
      1. Annotate the frame with bounding boxes, labels, metadata overlay.
      2. Save to disk.
      3. Generate metadata JSON.
      4. Compute SHA-256 hash over image + metadata for chain-of-custody.
    """

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir or pipeline_cfg.evidence_output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────

    def generate(self, frame: np.ndarray,
                 result: FrameResult) -> List[ViolationRecord]:
        """
        Generate evidence for all violations in a FrameResult.
        Updates each ViolationRecord with annotated_image_path and evidence_hash.
        Returns the updated records.
        """
        if not result.violations:
            return []

        # One annotated frame for all violations in this frame
        annotated = self._annotate(frame.copy(), result)

        for record in result.violations:
            record.camera_id = result.camera_id

            # Save annotated image
            img_filename = (
                f"{record.camera_id}_{record.frame_number:07d}"
                f"_{record.violation_type}_{record.record_id[:8]}.jpg"
            )
            img_path = self.output_dir / img_filename
            cv2.imwrite(str(img_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
            record.annotated_image_path = str(img_path)

            # Save metadata JSON
            metadata = self._build_metadata(record, result)
            meta_path = img_path.with_suffix(".json")
            meta_path.write_text(json.dumps(metadata, indent=2, default=str))

            # SHA-256 hash of image bytes + metadata string
            record.evidence_hash = self._compute_hash(img_path, meta_path)

        return result.violations

    def get_evidence_summary(self, record: ViolationRecord) -> dict:
        """Return a human-readable evidence summary dict."""
        return {
            "record_id":       record.record_id,
            "violation":       _LABELS.get(record.violation_type, record.violation_type),
            "plate":           record.license_plate or "Not detected",
            "confidence":      f"{record.confidence * 100:.1f}%",
            "timestamp":       record.timestamp.isoformat(),
            "camera_id":       record.camera_id,
            "image_path":      record.annotated_image_path,
            "sha256":          record.evidence_hash,
        }

    # ── Annotation ────────────────────────────────────────────────────

    def _annotate(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw all violation annotations on a copy of the frame."""
        h, w = frame.shape[:2]

        # Semi-transparent overlay for each violated vehicle
        overlay = frame.copy()

        for record in result.violations:
            color = annotation_cfg.colors.get(record.violation_type, (0, 0, 255))

            if record.bbox is not None:
                x1, y1, x2, y2 = record.bbox.to_pixel(w, h)

                # Fill rectangle (semi-transparent)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

                # Blend overlay
                cv2.addWeighted(overlay, annotation_cfg.overlay_alpha,
                                frame, 1 - annotation_cfg.overlay_alpha, 0, frame)

                # Solid border
                cv2.rectangle(frame, (x1, y1), (x2, y2), color,
                              annotation_cfg.thickness)

                # Violation label background
                label_text = _LABELS.get(record.violation_type, record.violation_type)
                conf_text  = f"{record.confidence * 100:.0f}%"
                full_label = f"{label_text} [{conf_text}]"

                (tw, th), _ = cv2.getTextSize(
                    full_label, cv2.FONT_HERSHEY_SIMPLEX,
                    annotation_cfg.font_scale, annotation_cfg.thickness
                )
                label_y = max(y1 - 4, th + 4)
                cv2.rectangle(frame,
                              (x1, label_y - th - 4),
                              (x1 + tw + 4, label_y + 4),
                              color, -1)
                cv2.putText(frame, full_label,
                            (x1 + 2, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            annotation_cfg.font_scale,
                            (255, 255, 255),
                            annotation_cfg.thickness)

                # License plate below bbox
                if record.license_plate:
                    plate_label = f"PLATE: {record.license_plate}"
                    cv2.putText(frame, plate_label,
                                (x1, y2 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                color, 1)

        # ── Header bar ──
        self._draw_header(frame, result)

        return frame

    def _draw_header(self, frame: np.ndarray, result: FrameResult):
        """Draw timestamp + camera ID + violation count header."""
        h, w = frame.shape[:2]
        bar_h = 36
        cv2.rectangle(frame, (0, 0), (w, bar_h), (15, 15, 15), -1)

        ts_str  = result.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
        cam_str = f"CAM: {result.camera_id}"
        vio_str = f"VIOLATIONS: {len(result.violations)}"
        fps_str = f"{1000/max(result.processing_ms,1):.1f} FPS"

        cv2.putText(frame, ts_str,  (8,  24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
        cv2.putText(frame, cam_str, (280,24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
        cv2.putText(frame, vio_str, (w//2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,220,80), 1)
        cv2.putText(frame, fps_str, (w-100, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

        # ViolationAI watermark
        cv2.putText(frame, "ViolationAI",
                    (w - 100, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)

    # ── Metadata & hashing ────────────────────────────────────────────

    def _build_metadata(self, record: ViolationRecord,
                        result: FrameResult) -> dict:
        return {
            "schema_version":   "1.0",
            "record_id":        record.record_id,
            "violation_type":   record.violation_type,
            "violation_label":  _LABELS.get(record.violation_type),
            "vehicle_class":    record.vehicle_class,
            "license_plate":    record.license_plate,
            "confidence":       record.confidence,
            "frame_number":     record.frame_number,
            "timestamp_utc":    record.timestamp.isoformat(),
            "camera_id":        result.camera_id,
            "gps_lat":          record.gps_lat,
            "gps_lon":          record.gps_lon,
            "traffic_light":    result.traffic_light,
            "bbox": {
                "x1": record.bbox.x1, "y1": record.bbox.y1,
                "x2": record.bbox.x2, "y2": record.bbox.y2,
            } if record.bbox else None,
            "generated_by":     "ViolationAI v1.0",
        }

    @staticmethod
    def _compute_hash(img_path: Path, meta_path: Path) -> str:
        """SHA-256 over image bytes + metadata bytes."""
        sha = hashlib.sha256()
        sha.update(img_path.read_bytes())
        sha.update(meta_path.read_bytes())
        return sha.hexdigest()
