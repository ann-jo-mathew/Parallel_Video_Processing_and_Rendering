"""Shared video validation, metadata inspection, frame extraction, and rendering helpers."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.image_processing import ensure_bgr

SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov")


class VideoReadError(RuntimeError):
    """Raised when an input video cannot be opened or contains no readable frames."""


class VideoWriteError(RuntimeError):
    """Raised when an output video cannot be initialized or written."""


def validate_video_path(video_path: str | Path) -> Path:
    """Validate that a video path exists, is a file, and uses a supported extension."""
    if not video_path:
        raise ValueError("Video path cannot be empty.")

    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(ext.upper().lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Unsupported video format '{path.suffix or 'unknown'}'. Supported formats: {allowed}."
        )

    if path.stat().st_size == 0:
        raise VideoReadError(f"Video file is empty (0 bytes): {path}")

    return path


def format_file_size(num_bytes: int) -> str:
    """Format byte counts into a clean human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def format_duration(seconds: float) -> str:
    """Format seconds into mm:ss.s or hh:mm:ss."""
    seconds = max(0.0, float(seconds))
    mins, secs = divmod(seconds, 60.0)
    hours, mins = divmod(int(mins), 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:04.1f}"
    return f"{mins:02d}:{secs:04.1f}"


def get_video_metadata(video_path: str | Path) -> Dict[str, Any]:
    """Read real video metadata using OpenCV VideoCapture."""
    path = validate_video_path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoReadError(f"OpenCV could not open video file: {path.name}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Fallback to manual count only if container metadata omits frame count.
        frame_count = reported_count
        if frame_count <= 0 or width <= 0 or height <= 0:
            counted = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if counted == 0 and frame is not None:
                    height, width = frame.shape[:2]
                counted += 1
            frame_count = counted

        if frame_count <= 0:
            raise VideoReadError(f"Video contains no decodable frames: {path.name}")

        effective_fps = fps if fps > 0 and np.isfinite(fps) else 30.0
        duration_sec = frame_count / effective_fps if effective_fps > 0 else 0.0
        file_size_bytes = path.stat().st_size

        return {
            "filename": path.name,
            "file_path": str(path),
            "extension": path.suffix.lower(),
            "file_size_bytes": file_size_bytes,
            "file_size_label": format_file_size(file_size_bytes),
            "width": width,
            "height": height,
            "resolution": f"{width} × {height}",
            "fps": round(effective_fps, 2),
            "raw_fps": effective_fps,
            "frame_count": frame_count,
            "duration_sec": duration_sec,
            "duration_label": format_duration(duration_sec),
        }
    finally:
        cap.release()


def extract_simulation_frames(
    video_path: str | Path, max_frames: int = 12
) -> Tuple[List[Tuple[int, np.ndarray]], Dict[str, Any]]:
    """Extract real frames from the uploaded video for architecture simulation.

    If the video has <= max_frames, all frames are extracted in sequence.
    Otherwise, evenly spaced frames across the full video are extracted along
    with their true 0-based frame indices.
    """
    metadata = get_video_metadata(video_path)
    total_frames = metadata["frame_count"]
    target_count = max(1, min(int(max_frames), total_frames))

    if total_frames <= target_count:
        target_indices = list(range(total_frames))
    else:
        target_indices = sorted(
            set(int(x) for x in np.linspace(0, total_frames - 1, num=target_count, dtype=int))
        )

    target_set = set(target_indices)
    extracted: List[Tuple[int, np.ndarray]] = []

    cap = cv2.VideoCapture(str(metadata["file_path"]))
    if not cap.isOpened():
        raise VideoReadError(f"Could not open video for simulation extraction: {metadata['filename']}")

    try:
        idx = 0
        max_target = target_indices[-1]
        while idx <= max_target:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx in target_set:
                extracted.append((idx, frame))
            idx += 1
    finally:
        cap.release()

    if not extracted:
        raise VideoReadError("No frames could be extracted from the uploaded video.")

    return extracted, metadata


def frame_to_base64_jpeg(frame: np.ndarray, max_width: int = 220, quality: int = 80) -> str:
    """Encode an OpenCV frame as a compact base64 JPEG data URI for UI display."""
    bgr = ensure_bgr(frame)
    h, w = bgr.shape[:2]
    if w > max_width and w > 0:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode frame preview as JPEG.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_frames_to_video(
    frames: List[np.ndarray],
    output_path: str | Path,
    fps: float,
    width: int,
    height: int,
    preferred_codecs: Optional[Tuple[str, ...]] = None,
) -> Tuple[Path, str]:
    """Write ordered frames to a video file using OpenCV VideoWriter.

    Tries browser-friendly H.264/avc1 codecs first for MP4 so Streamlit st.video()
    can play the rendered video directly, falling back to mp4v or MJPG/XVID if needed.
    """
    if not frames:
        raise VideoWriteError("Cannot render video: processed frame list is empty.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = float(fps) if fps and fps > 0 and np.isfinite(fps) else 30.0

    ext = out_path.suffix.lower()
    if preferred_codecs is None:
        if ext == ".avi":
            codecs = ("XVID", "MJPG", "DIVX")
        else:
            # Try H.264 variants first for native browser playback in Streamlit, then mp4v
            codecs = ("avc1", "H264", "mp4v", "XVID")
    else:
        codecs = preferred_codecs

    writer: Optional[cv2.VideoWriter] = None
    chosen_codec = ""

    for codec in codecs:
        candidate_path = out_path
        if codec in ("XVID", "MJPG", "DIVX") and out_path.suffix.lower() != ".avi":
            # Keep .mp4 only if codec opens; otherwise fallback to .avi container for XVID/MJPG
            candidate_path = out_path.with_suffix(".avi")
        fourcc = cv2.VideoWriter_fourcc(*codec)
        test_writer = cv2.VideoWriter(str(candidate_path), fourcc, safe_fps, (int(width), int(height)), True)
        if test_writer.isOpened():
            writer = test_writer
            chosen_codec = codec
            out_path = candidate_path
            break
        test_writer.release()

    if writer is None:
        raise VideoWriteError(
            f"Unable to initialize OpenCV VideoWriter for '{out_path.name}' with codecs {codecs}."
        )

    try:
        for frame in frames:
            bgr_frame = ensure_bgr(frame)
            if bgr_frame.shape[1] != width or bgr_frame.shape[0] != height:
                bgr_frame = cv2.resize(bgr_frame, (int(width), int(height)), interpolation=cv2.INTER_AREA)
            writer.write(bgr_frame)
    finally:
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise VideoWriteError(f"Rendered video file is missing or empty: {out_path}")

    return out_path, chosen_codec
