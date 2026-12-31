"""Real-time FPV lane centerline detector supporting both dark-mat and white-board tracks."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class LaneDetectionResult:
    """Detected centerline geometry for a single video frame."""
    track_mode: str  # "dark_mat" or "white_board"
    center_points: List[Tuple[int, int]]  # (x, y) in full-frame pixels from bottom to top
    lookahead_x: float
    lookahead_y: float
    lateral_error: float  # normalized [-1.0, 1.0], positive = lane is to the right
    curve_slope: float    # dx/dy normalized, positive = road curves right ahead
    confidence: float     # 0.0 to 1.0


class LaneDetector:
    """Adaptive centerline detector with temporal smoothing for FPV RC car feeds."""

    def __init__(self, mode: str = "auto", smooth_alpha: float = 0.35):
        """
        Args:
            mode: "auto", "dark_mat" (white lines on dark road), or "white_board" (black lines on white road).
            smooth_alpha: Exponential moving average factor (0 < alpha <= 1).
        """
        self.mode = mode
        self.smooth_alpha = smooth_alpha
        self._prev_poly: Optional[np.ndarray] = None
        self._prev_bottom_x: Optional[float] = None

    def reset(self) -> None:
        self._prev_poly = None
        self._prev_bottom_x = None

    def _detect_track_mode(self, roi_bgr: np.ndarray) -> str:
        if self.mode in ("dark_mat", "white_board"):
            return self.mode
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        center_patch = gray[int(h * 0.25):int(h * 0.9), int(w * 0.15):int(w * 0.85)]
        median_lum = float(np.median(center_patch))
        return "white_board" if median_lum > 135.0 else "dark_mat"

    def _extract_line_mask(self, roi_bgr: np.ndarray, track_mode: str) -> np.ndarray:
        blur = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
        if track_mode == "white_board":
            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            # Combine adaptive threshold with global dark threshold so shadows don't break detection
            adap = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14
            )
            _, dark = cv2.threshold(gray, 95, 255, cv2.THRESH_BINARY_INV)
            mask = cv2.bitwise_and(adap, dark)
        else:
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            # White lines: low saturation, high value
            mask = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 75, 255]))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    @staticmethod
    def _find_band_segments(band_mask: np.ndarray, min_width: int = 3, max_width_frac: float = 0.22) -> List[Tuple[float, int]]:
        """Return list of (center_x, width) for line segments in a horizontal slice."""
        w = band_mask.shape[1]
        col_activity = (band_mask > 0).mean(axis=0) > 0.18
        segments: List[Tuple[float, int]] = []
        in_seg = False
        start = 0
        for x in range(w):
            if col_activity[x] and not in_seg:
                in_seg = True
                start = x
            elif not col_activity[x] and in_seg:
                in_seg = False
                seg_w = x - start
                if min_width <= seg_w <= int(w * max_width_frac):
                    segments.append(((start + x - 1) / 2.0, seg_w))
        if in_seg:
            seg_w = w - start
            if min_width <= seg_w <= int(w * max_width_frac):
                segments.append(((start + w - 1) / 2.0, seg_w))
        return segments

    def detect(self, frame_bgr: np.ndarray) -> LaneDetectionResult:
        h, w = frame_bgr.shape[:2]
        roi_top = int(h * 0.50)
        roi_bottom = int(h * 0.96)
        roi = frame_bgr[roi_top:roi_bottom, :]
        roi_h = roi.shape[0]

        track_mode = self._detect_track_mode(roi)
        mask = self._extract_line_mask(roi, track_mode)

        num_bands = 12
        band_h = max(4, roi_h // num_bands)
        ref_x = self._prev_bottom_x if self._prev_bottom_x is not None else w * 0.5

        pts_x: List[float] = []
        pts_y: List[float] = []

        # Scan from bottom (closest to car) to top (farther ahead)
        for i in range(num_bands - 1, -1, -1):
            y0 = i * band_h
            y1 = min(roi_h, (i + 1) * band_h)
            band = mask[y0:y1, :]
            segs = self._find_band_segments(band)
            cy = roi_top + (y0 + y1) / 2.0

            chosen_x: Optional[float] = None
            if len(segs) >= 3:
                # Outermost segments are left/right boundaries; interior segment closest to their midpoint is the centerline
                xs = [s[0] for s in segs]
                mid_outer = 0.5 * (xs[0] + xs[-1])
                interior = xs[1:-1]
                chosen_x = min(interior, key=lambda x: abs(x - mid_outer))
            elif len(segs) == 2:
                x_left, x_right = segs[0][0], segs[1][0]
                span = x_right - x_left
                if span > w * 0.18:
                    # Gap between centerline dashes: midpoint of left & right lane edges is the centerline
                    chosen_x = 0.5 * (x_left + x_right)
                else:
                    chosen_x = min([x_left, x_right], key=lambda x: abs(x - ref_x))
            elif len(segs) == 1:
                cand = segs[0][0]
                # Only trust a single segment if it is reasonably near the previous centerline
                if abs(cand - ref_x) < w * 0.18:
                    chosen_x = cand

            if chosen_x is not None:
                pts_x.append(chosen_x)
                pts_y.append(cy)
                ref_x = 0.65 * chosen_x + 0.35 * ref_x

        confidence = min(1.0, len(pts_x) / float(num_bands))

        if len(pts_x) >= 3:
            deg = 2 if len(pts_x) >= 4 else 1
            poly = np.polyfit(pts_y, pts_x, deg)
            if deg == 1:
                poly = np.array([0.0, poly[0], poly[1]])
            if self._prev_poly is not None:
                poly = self.smooth_alpha * poly + (1.0 - self.smooth_alpha) * self._prev_poly
            self._prev_poly = poly
        elif self._prev_poly is not None:
            poly = self._prev_poly
            confidence *= 0.4
        else:
            poly = np.array([0.0, 0.0, w * 0.5])
            confidence = 0.0

        # Generate smooth curve points in full-frame coordinates
        sample_ys = np.linspace(roi_bottom - 4, roi_top + 6, 20)
        center_points: List[Tuple[int, int]] = []
        for y in sample_ys:
            x = float(np.polyval(poly, y))
            x_clamped = int(np.clip(x, 0, w - 1))
            center_points.append((x_clamped, int(y)))

        self._prev_bottom_x = float(np.clip(np.polyval(poly, roi_bottom - 10), w * 0.1, w * 0.9))

        lookahead_y = float(roi_top + roi_h * 0.42)
        lookahead_x = float(np.clip(np.polyval(poly, lookahead_y), 0.0, float(w)))
        lateral_error = float(np.clip((lookahead_x - (w * 0.5)) / (w * 0.5), -1.0, 1.0))

        # Slope dx/dy at lookahead: negative dx/dy means as y decreases (further ahead), x increases (curves right)
        dx_dy = 2.0 * poly[0] * lookahead_y + poly[1]
        curve_slope = float(np.clip(-dx_dy * (roi_h / float(w)), -1.0, 1.0))

        return LaneDetectionResult(
            track_mode=track_mode,
            center_points=center_points,
            lookahead_x=lookahead_x,
            lookahead_y=lookahead_y,
            lateral_error=lateral_error,
            curve_slope=curve_slope,
            confidence=confidence,
        )
