"""
ViolationAI — Main End-to-End Pipeline
Orchestrates: Preprocessing → Detection → Violations → LPR → Evidence
"""
import cv2
import time
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from preprocessing.enhancer import ImagePreprocessor, FrameQualityChecker
from detection.detector import VehicleDetector, TrafficLightDetector
from classification.violations import ViolationRunner
from lpr.recognizer import LicensePlateRecognizer
from evidence.generator import EvidenceGenerator
from utils.config import pipeline_cfg, ViolationType
from utils.models import FrameResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
log = logging.getLogger("violationai.pipeline")


class ViolationAIPipeline:
    """
    End-to-end pipeline: video source → violation evidence files.

    Usage:
        pipeline = ViolationAIPipeline(camera_id="CAM_001")
        pipeline.run(source="traffic.mp4", output_dir="results/")
    """

    def __init__(self,
                 camera_id:         str   = "CAM_001",
                 stop_line_y:       float = 0.65,
                 no_parking_zone:   bool  = False,
                 expected_flow_deg: float = 90.0):

        self.camera_id       = camera_id
        self.stop_line_y     = stop_line_y
        self.no_parking_zone = no_parking_zone
        self.expected_flow   = expected_flow_deg

        log.info("Initialising ViolationAI pipeline…")
        self.preprocessor = ImagePreprocessor()
        self.quality      = FrameQualityChecker()
        self.detector     = VehicleDetector()
        self.tl_detector  = TrafficLightDetector()
        self.violations   = ViolationRunner()
        self.lpr          = LicensePlateRecognizer()
        self.evidence     = EvidenceGenerator()

        self._frame_count    = 0
        self._total_violations = 0
        log.info("Pipeline ready.")

    # ── Main entry point ──────────────────────────────────────────────

    def run(self, source: str, output_dir: Optional[str] = None,
            show_preview: bool = False, max_frames: Optional[int] = None):
        """
        Process a video file or RTSP stream.

        Args:
            source:       File path, RTSP URL, or integer webcam index.
            output_dir:   Where to save evidence files.
            show_preview: Display annotated frames in a window.
            max_frames:   Stop after N frames (for testing).
        """
        if output_dir:
            self.evidence.output_dir = Path(output_dir)
            self.evidence.output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

        fps_source = cap.get(cv2.CAP_PROP_FPS) or 25.0
        log.info(f"Source: {source} | FPS: {fps_source:.1f}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                self._frame_count += 1

                # Skip frames for performance
                if self._frame_count % pipeline_cfg.process_every_n_frames != 0:
                    continue

                if max_frames and self._frame_count > max_frames:
                    break

                result = self.process_frame(frame)
                self._total_violations += len(result.violations)

                if result.violations:
                    log.info(
                        f"Frame {self._frame_count}: "
                        f"{len(result.violations)} violation(s) — "
                        + ", ".join(v.violation_type for v in result.violations)
                    )

                if show_preview:
                    self._show(frame, result)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()
            log.info(
                f"Done. Frames processed: {self._frame_count} | "
                f"Total violations: {self._total_violations}"
            )

    def process_frame(self, frame, timestamp: Optional[datetime] = None) -> FrameResult:
        """
        Process a single frame through the full pipeline.
        Returns a FrameResult with all detections and violation records.
        """
        t0 = time.perf_counter()
        if timestamp is None:
            timestamp = datetime.utcnow()

        result = FrameResult(
            frame_number = self._frame_count,
            timestamp    = timestamp,
            camera_id    = self.camera_id,
        )

        # ── Stage 1: Quality check ────────────────────────────────────
        ok, reason = self.quality.is_acceptable(frame)
        if not ok:
            log.debug(f"Frame {self._frame_count} skipped: {reason}")
            return result

        # ── Stage 2: Preprocessing ────────────────────────────────────
        enhanced = self.preprocessor.process(frame)

        # ── Stage 3: Traffic light detection ─────────────────────────
        result.traffic_light = self.tl_detector.detect(enhanced)

        # ── Stage 4: Object detection ─────────────────────────────────
        result.vehicles = self.detector.detect(
            enhanced, frame_number=self._frame_count, timestamp=timestamp
        )

        # ── Stage 5: LPR on each vehicle ──────────────────────────────
        h, w = frame.shape[:2]
        for vehicle in result.vehicles:
            px_bbox = vehicle.bbox.to_pixel(w, h)
            plate, lpr_conf = self.lpr.recognize(enhanced, px_bbox)
            if plate:
                vehicle.license_plate = plate

        # ── Stage 6: Violation detection ──────────────────────────────
        violations = self.violations.run(
            enhanced, result.vehicles,
            result.traffic_light,
            self.stop_line_y,
            self.no_parking_zone,
        )

        # Propagate LPR to violation records
        plate_map = {v.track_id: v.license_plate for v in result.vehicles}
        for rec in violations:
            if rec.license_plate is None:
                # Match by bbox overlap
                for v in result.vehicles:
                    if rec.bbox == v.bbox or (rec.bbox and v.license_plate):
                        rec.license_plate = v.license_plate
                        break

        result.violations = violations

        # ── Stage 7: Evidence generation ──────────────────────────────
        if violations:
            self.evidence.generate(frame, result)

        result.processing_ms = (time.perf_counter() - t0) * 1000
        return result

    def _show(self, frame, result: FrameResult):
        """Display annotated preview (development only)."""
        preview = frame.copy()
        h, w = preview.shape[:2]

        info = [
            f"Frame: {self._frame_count}",
            f"Vehicles: {len(result.vehicles)}",
            f"Violations: {len(result.violations)}",
            f"Traffic Light: {result.traffic_light}",
            f"Proc: {result.processing_ms:.1f}ms",
        ]
        for i, txt in enumerate(info):
            cv2.putText(preview, txt, (10, 50 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("ViolationAI Preview", preview)


# ── CLI entry point ───────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ViolationAI — Traffic Violation Detection")
    parser.add_argument("--source",      required=True,
                        help="Video file / RTSP URL / webcam index")
    parser.add_argument("--output",      default="results/evidence",
                        help="Output directory for evidence files")
    parser.add_argument("--camera-id",   default="CAM_001",
                        help="Camera identifier for metadata")
    parser.add_argument("--stop-line-y", type=float, default=0.65,
                        help="Normalised Y position of stop line (0=top, 1=bottom)")
    parser.add_argument("--no-parking",  action="store_true",
                        help="Enable illegal parking detection")
    parser.add_argument("--preview",     action="store_true",
                        help="Show live preview window")
    parser.add_argument("--max-frames",  type=int, default=None,
                        help="Stop after N frames")
    args = parser.parse_args()

    pipeline = ViolationAIPipeline(
        camera_id       = args.camera_id,
        stop_line_y     = args.stop_line_y,
        no_parking_zone = args.no_parking,
    )
    pipeline.run(
        source      = args.source,
        output_dir  = args.output,
        show_preview = args.preview,
        max_frames  = args.max_frames,
    )


if __name__ == "__main__":
    main()
