"""Image processing filters for the real-time gesture-controlled camera app."""

from __future__ import annotations

import cv2
import numpy as np

# Sepia transformation matrix in BGR channel order (for use with cv2.transform)
_SEPIA_KERNEL_BGR = np.array(
    [
        [0.131, 0.534, 0.272],
        [0.168, 0.686, 0.349],
        [0.189, 0.769, 0.393],
    ],
    dtype=np.float32,
)

FILTER_NAMES: dict[int, str] = {
    1: "Normal",
    2: "Grayscale",
    3: "Sepia",
    4: "Cartoonify",
    5: "Canny Edge",
}


def get_filter_name(filter_id: int) -> str:
    """Return the human-readable name for a filter ID."""
    return FILTER_NAMES.get(filter_id, "Normal")


def filter_normal(frame: np.ndarray) -> np.ndarray:
    """Return an unfiltered copy of the BGR frame."""
    return frame.copy()


def filter_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert the BGR frame to grayscale while preserving 3-channel BGR format."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def filter_sepia(frame: np.ndarray) -> np.ndarray:
    """Apply a warm sepia tone using a BGR color transformation matrix."""
    return cv2.transform(frame, _SEPIA_KERNEL_BGR)


def filter_cartoonify(frame: np.ndarray) -> np.ndarray:
    """Apply a cartoonify effect using bilateral smoothing and adaptive edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blurred = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_blurred,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=9,
        C=9,
    )
    smoothed = cv2.bilateralFilter(frame, d=9, sigmaColor=250, sigmaSpace=250)
    return cv2.bitwise_and(smoothed, smoothed, mask=edges)


def filter_canny(frame: np.ndarray) -> np.ndarray:
    """Apply Canny edge detection and return a 3-channel BGR visualization."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150, L2gradient=True)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


_FILTER_FUNCTIONS = {
    1: filter_normal,
    2: filter_grayscale,
    3: filter_sepia,
    4: filter_cartoonify,
    5: filter_canny,
}


def apply_filter(frame: np.ndarray, filter_id: int) -> np.ndarray:
    """Apply the selected filter (1-5) to a BGR frame and return the result."""
    filter_fn = _FILTER_FUNCTIONS.get(filter_id, filter_normal)
    return filter_fn(frame)
