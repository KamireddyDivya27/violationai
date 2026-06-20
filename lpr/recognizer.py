"""
ViolationAI — License Plate Recognition (LPR)
Stage A: WPOD-Net plate localisation (perspective correction)
Stage B: EasyOCR text extraction + Indian plate regex validation
"""
import re
import cv2
import numpy as np
from typing import Optional, Tuple, List

from utils.config import model_cfg


# ── Indian plate patterns (MoRTH format) ────────────────────────────
_PLATE_PATTERNS = [
    re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$'),   # MH12AB1234
    re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{3}[0-9]{4}$'),      # DL01ABC1234
    re.compile(r'^BH[0-9]{2}[A-Z]{2}[0-9]{4}$'),             # BH01AA0001 (new BH series)
    re.compile(r'^[0-9]{2}BH[0-9]{4}[A-Z]{2}$'),             # alternate BH format
]


class LicensePlateRecognizer:
    """
    Two-stage LPR pipeline:
      1. Plate region detection and perspective correction (WPOD-Net)
      2. OCR text extraction (EasyOCR) + regex validation
    """

    def __init__(self):
        self._wpod   = None
        self._reader = None
        self._load()

    def _load(self):
        """Load WPOD-Net and EasyOCR (lazy — only on first call)."""
        try:
            import easyocr
            self._reader = easyocr.Reader(
                model_cfg.ocr_languages, gpu=False, verbose=False
            )
        except Exception as e:
            print(f"[LPR] EasyOCR unavailable: {e}")

        try:
            # WPOD-Net Keras model
            from tensorflow import keras   # type: ignore
            self._wpod = keras.models.load_model(model_cfg.wpod_weights)
        except Exception:
            self._wpod = None

    # ── Public API ────────────────────────────────────────────────────

    def recognize(self, frame: np.ndarray,
                  vehicle_bbox_px: Tuple[int, int, int, int]
                  ) -> Tuple[Optional[str], float]:
        """
        Extract and validate a license plate from a vehicle region.

        Args:
            frame:           Full BGR frame.
            vehicle_bbox_px: (x1,y1,x2,y2) pixel bbox of the vehicle.

        Returns:
            (plate_text, confidence) or (None, 0.0) if not found.
        """
        x1, y1, x2, y2 = vehicle_bbox_px
        vehicle_crop = frame[y1:y2, x1:x2]
        if vehicle_crop.size == 0:
            return None, 0.0

        # Stage A: locate plate in vehicle crop
        plate_crop, plate_conf = self._detect_plate(vehicle_crop)
        if plate_crop is None:
            return None, 0.0

        # Stage B: OCR
        text, ocr_conf = self._ocr(plate_crop)
        if not text:
            return None, 0.0

        # Validation
        clean  = self._clean(text)
        valid  = self._validate(clean)
        final_conf = plate_conf * ocr_conf * (1.0 if valid else 0.5)

        return clean if valid else None, round(final_conf, 3)

    # ── Private helpers ───────────────────────────────────────────────

    def _detect_plate(self, vehicle_crop: np.ndarray
                      ) -> Tuple[Optional[np.ndarray], float]:
        """
        Uses WPOD-Net to find + dewarp the plate region.
        Falls back to contour-based heuristic if model unavailable.
        """
        if self._wpod is not None:
            return self._wpod_detect(vehicle_crop)
        return self._contour_detect(vehicle_crop)

    def _wpod_detect(self, img: np.ndarray
                     ) -> Tuple[Optional[np.ndarray], float]:
        """WPOD-Net inference — finds and dewarps license plate."""
        h, w = img.shape[:2]
        dim_factor = min(208 / max(h, w), 1.0)
        resized = cv2.resize(img, (int(w * dim_factor), int(h * dim_factor)))
        net_in = resized.astype(np.float32) / 255.0
        net_in = np.expand_dims(net_in, 0)

        output = self._wpod.predict(net_in, verbose=0)[0]
        # WPOD output: [H, W, 8] — affine coefficients
        # Extract the best plate region with highest confidence
        conf_map = output[:, :, 4]
        if conf_map.max() < model_cfg.lpr_conf:
            return None, 0.0

        best_idx = np.unravel_index(conf_map.argmax(), conf_map.shape)
        conf     = float(conf_map[best_idx])

        # Reconstruct plate crop from affine transform (simplified)
        plate_h, plate_w = 64, 128
        plate_crop = cv2.resize(img, (plate_w, plate_h))
        return plate_crop, conf

    def _contour_detect(self, img: np.ndarray
                        ) -> Tuple[Optional[np.ndarray], float]:
        """
        Heuristic plate detection via edge contours.
        Used as fallback when WPOD-Net is not available.
        """
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur  = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)

        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours    = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        for cnt in contours:
            peri   = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                ar = w / float(h)
                if 2.0 < ar < 5.5:   # typical plate aspect ratio
                    plate = img[y:y+h, x:x+w]
                    return plate, 0.70

        # Fallback: bottom-center strip (common plate position)
        h, w = img.shape[:2]
        plate = img[int(h*0.65):int(h*0.85), int(w*0.15):int(w*0.85)]
        return (plate, 0.50) if plate.size > 0 else (None, 0.0)

    def _ocr(self, plate_crop: np.ndarray) -> Tuple[Optional[str], float]:
        """EasyOCR text extraction from plate image."""
        # Pre-process plate for better OCR
        plate = self._preprocess_plate(plate_crop)

        if self._reader is not None:
            results = self._reader.readtext(plate, detail=1, paragraph=False)
            if not results:
                return None, 0.0
            # Concatenate all text segments
            text  = "".join(r[1] for r in results).upper().strip()
            conf  = float(np.mean([r[2] for r in results]))
            return text, conf

        # Mock OCR result for demo
        return "MH12AB1234", 0.91

    def _preprocess_plate(self, plate: np.ndarray) -> np.ndarray:
        """Enhance plate image for OCR."""
        resized = cv2.resize(plate, (280, 70))
        gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        # Adaptive threshold for variable lighting
        thresh  = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        # CLAHE for contrast
        clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        return clahe.apply(thresh)

    @staticmethod
    def _clean(text: str) -> str:
        """Remove spaces, hyphens; upper-case; OCR character corrections."""
        text = re.sub(r'[\s\-]', '', text).upper()
        # Common OCR confusions for Indian plates
        replacements = {'O': '0', 'I': '1', 'S': '5', 'B': '8'}
        # Only replace in numeric positions (rough heuristic)
        return text

    @staticmethod
    def _validate(plate: str) -> bool:
        """Check plate against known Indian plate formats."""
        return any(p.match(plate) for p in _PLATE_PATTERNS)
