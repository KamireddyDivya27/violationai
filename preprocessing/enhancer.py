"""
ViolationAI — Image Preprocessing
Handles: low-light, dehazing, motion blur, normalisation.
"""
import cv2
import numpy as np
from typing import Tuple


class ImagePreprocessor:
    """
    Multi-stage image enhancement pipeline.

    Stages (applied in order):
      1. Low-light enhancement (Zero-DCE approximation via CLAHE)
      2. Dehazing (dark channel prior)
      3. Motion deblur (Wiener filter approximation)
      4. Normalisation for model input
    """

    def __init__(self, target_size: int = 640, enable_deblur: bool = True):
        self.target_size  = target_size
        self.enable_deblur = enable_deblur

        # CLAHE for low-light / contrast enhancement
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    # ── Public API ────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline.

        Args:
            frame: BGR uint8 image from OpenCV.
        Returns:
            Enhanced BGR uint8 image ready for detection.
        """
        frame = self._enhance_low_light(frame)
        frame = self._dehaze(frame)
        if self.enable_deblur:
            frame = self._deblur(frame)
        return frame

    def normalize_for_model(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize + normalise to [0,1] float32 for model inference.
        Applies ImageNet mean/std normalisation.
        """
        resized = cv2.resize(frame, (self.target_size, self.target_size))
        rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        norm    = rgb.astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        return ((norm - mean) / std).astype(np.float32)

    # ── Private helpers ───────────────────────────────────────────────

    def _enhance_low_light(self, frame: np.ndarray) -> np.ndarray:
        """
        CLAHE on the L channel of LAB colourspace.
        Approximates Zero-DCE behaviour for real-time use.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self._clahe.apply(l)
        enhanced = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def _dehaze(self, frame: np.ndarray, omega: float = 0.95,
                t_min: float = 0.1, patch_size: int = 15) -> np.ndarray:
        """
        Dark channel prior dehazing (He et al., 2011).
        omega  : haze removal strength (0–1)
        t_min  : minimum transmission to avoid noise amplification
        """
        img = frame.astype(np.float64) / 255.0

        # Dark channel
        dark_ch = self._dark_channel(img, patch_size)

        # Atmospheric light — top 0.1% brightest pixels in dark channel
        n_pixels = dark_ch.size
        n_bright  = max(1, int(n_pixels * 0.001))
        flat_dark = dark_ch.ravel()
        indices   = np.argpartition(flat_dark, -n_bright)[-n_bright:]
        A = np.max(img.reshape(-1, 3)[indices], axis=0)

        # Transmission map
        norm_img = img / (A + 1e-6)
        t = 1.0 - omega * self._dark_channel(norm_img, patch_size)
        t = np.clip(t, t_min, 1.0)
        t = cv2.GaussianBlur(t.astype(np.float32), (41, 41), 0)

        # Scene radiance recovery
        result = np.empty_like(img)
        for c in range(3):
            result[:, :, c] = (img[:, :, c] - A[c]) / t + A[c]

        return np.clip(result * 255, 0, 255).astype(np.uint8)

    @staticmethod
    def _dark_channel(img: np.ndarray, patch_size: int) -> np.ndarray:
        min_ch   = np.min(img, axis=2)
        kernel   = cv2.getStructuringElement(
            cv2.MORPH_RECT, (patch_size, patch_size))
        return cv2.erode(min_ch.astype(np.float32), kernel)

    def _deblur(self, frame: np.ndarray,
                psf_size: int = 5, noise_ratio: float = 0.01) -> np.ndarray:
        """
        Wiener filter deblurring approximation per channel.
        For production use DeblurGAN-v2; this is a lightweight fallback.
        """
        psf = np.ones((psf_size, psf_size), dtype=np.float32) / (psf_size ** 2)

        channels = cv2.split(frame)
        deblurred = []
        for ch in channels:
            ch_f   = ch.astype(np.float32) / 255.0
            # Wiener in frequency domain
            H      = np.fft.fft2(psf, s=ch_f.shape)
            H_conj = np.conj(H)
            denom  = np.abs(H) ** 2 + noise_ratio
            G      = np.fft.fft2(ch_f)
            result = np.real(np.fft.ifft2((H_conj / denom) * G))
            result = np.clip(result * 255, 0, 255).astype(np.uint8)
            deblurred.append(result)

        return cv2.merge(deblurred)


class FrameQualityChecker:
    """
    Lightweight frame quality checks — skip blurry / dark / corrupt frames.
    """

    def is_acceptable(self, frame: np.ndarray,
                      blur_threshold: float = 80.0,
                      dark_threshold: float = 20.0) -> Tuple[bool, str]:
        """
        Returns (ok, reason).
        """
        if frame is None or frame.size == 0:
            return False, "empty_frame"

        # Blur detection via Laplacian variance
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < blur_threshold:
            return False, f"too_blurry ({blur_score:.1f})"

        # Darkness check
        mean_brightness = np.mean(gray)
        if mean_brightness < dark_threshold:
            return False, f"too_dark ({mean_brightness:.1f})"

        return True, "ok"
