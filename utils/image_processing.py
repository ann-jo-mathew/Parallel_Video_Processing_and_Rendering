"""Reusable image-processing operations shared by sequential and parallel processors.

Owner: Ann Jo Mathew (coordinated with Maria Jose for parallel reuse).
"""

from __future__ import annotations

from typing import Dict
import cv2
import numpy as np

SUPPORTED_OPERATIONS: Dict[str, str] = {
    "grayscale": "Grayscale",
    "blur": "Gaussian Blur",
    "edge": "Canny Edge Detection",
}

_OPERATION_ALIASES: Dict[str, str] = {
    "grayscale": "grayscale",
    "gray": "grayscale",
    "gaussian blur": "blur",
    "gaussian_blur": "blur",
    "blur": "blur",
    "canny edge detection": "edge",
    "canny": "edge",
    "edge detection": "edge",
    "edge_detection": "edge",
    "edge": "edge",
}


def normalize_operation(operation: str) -> str:
    """Normalize a user-facing operation label or key to a canonical key.

    Raises:
        ValueError: If the operation is empty or unsupported.
    """
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("Operation must be a non-empty string.")
    key = _OPERATION_ALIASES.get(operation.strip().lower())
    if key is None:
        valid = ", ".join(f"{k} ({v})" for k, v in SUPPORTED_OPERATIONS.items())
        raise ValueError(f"Unsupported operation '{operation}'. Supported operations: {valid}.")
    return key


def process_frame(frame: np.ndarray, operation: str) -> np.ndarray:
    """Apply the selected OpenCV image-processing operation to a single BGR frame.

    Both sequential and parallel modules must call this exact function so
    computational work per frame is identical across comparisons.

    Args:
        frame: Input image array in BGR format (H x W x 3).
        operation: Operation name ('grayscale', 'blur', 'edge', or display label).

    Returns:
        Processed NumPy image array (2D for grayscale/edge, 3D BGR for blur).
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a non-empty NumPy array.")

    op_key = normalize_operation(operation)

    if op_key == "grayscale":
        if frame.ndim == 2:
            return frame.copy()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if op_key == "blur":
        return cv2.GaussianBlur(frame, (5, 5), 0)

    # op_key == "edge"
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, 100, 200)


def ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert a 2D single-channel frame to 3-channel BGR for consistent video rendering."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame
