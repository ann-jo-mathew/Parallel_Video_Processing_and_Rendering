"""Sequential Video Processing Module.

Owner: Ann Jo Mathew
Validator: Devna J

Implements genuine single-flow sequential video processing using OpenCV.
No multiprocessing, threading, or artificial delays are used.
Decoding, frame processing, and video rendering are timed separately with
``time.perf_counter()`` so performance can be compared fairly against the
parallel multiprocessing module.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.image_processing import normalize_operation, process_frame
from utils.video_utils import (
    VideoReadError,
    render_frames_to_video,
    validate_video_path,
)


def decode_video_sequential(
    video_path: str | Path,
) -> Tuple[List[Tuple[int, np.ndarray]], Dict[str, Any], float]:
    """Decode all frames from a video sequentially using OpenCV VideoCapture.

    Returns:
        (indexed_frames, metadata_dict, decoding_time_sec)
    """
    path = validate_video_path(video_path)
    decode_start = time.perf_counter()

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoReadError(f"Failed to open video file with OpenCV: {path}")

    indexed_frames: List[Tuple[int, np.ndarray]] = []
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if raw_fps > 0 and np.isfinite(raw_fps) else 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_index == 0 and (width <= 0 or height <= 0):
                height, width = frame.shape[:2]
            indexed_frames.append((frame_index, frame))
            frame_index += 1
    finally:
        cap.release()

    decode_end = time.perf_counter()

    if not indexed_frames:
        raise VideoReadError(f"No readable frames found in video: {path.name}")

    metadata = {
        "input_path": str(path),
        "filename": path.name,
        "fps": fps,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "frame_count": len(indexed_frames),
    }
    return indexed_frames, metadata, decode_end - decode_start


def process_frames_sequential(
    indexed_frames: List[Tuple[int, np.ndarray]],
    operation: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[Tuple[int, np.ndarray]], float]:
    """Process frames strictly one after another in a single sequential loop.

    Args:
        indexed_frames: Sequence of (frame_index, frame_bgr) pairs.
        operation: Canonical or display operation name ('grayscale', 'blur', 'edge').
        progress_callback: Optional callback receiving (completed_count, total_count).

    Returns:
        (processed_indexed_frames, processing_time_sec)
    """
    if not indexed_frames:
        raise ValueError("Cannot process an empty frame list.")

    op_key = normalize_operation(operation)
    total = len(indexed_frames)
    processed: List[Tuple[int, np.ndarray]] = []

    proc_start = time.perf_counter()
    for step, (frame_index, frame) in enumerate(indexed_frames, start=1):
        out_frame = process_frame(frame, op_key)
        processed.append((frame_index, out_frame))
        if progress_callback is not None:
            progress_callback(step, total)
    proc_end = time.perf_counter()

    return processed, proc_end - proc_start


def run_sequential_processing(
    video_path: str | Path,
    operation: str,
    output_dir: str | Path = "outputs",
    output_filename: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Execute the full sequential pipeline: decode -> process -> render.

    Args:
        video_path: Path to the uploaded MP4, AVI, or MOV video.
        operation: Image-processing operation ('grayscale', 'blur', 'edge').
        output_dir: Directory where the rendered sequential video will be saved.
        output_filename: Optional explicit filename for the output video.
        progress_callback: Optional callback invoked per processed frame.

    Returns:
        Structured dictionary with output metadata and separate stage timings.
    """
    op_key = normalize_operation(operation)
    input_path = validate_video_path(video_path)

    # Stage 1: Decode frames sequentially
    indexed_frames, meta, decoding_time = decode_video_sequential(input_path)

    # Stage 2: Process frames one by one using shared reusable operation
    processed_indexed, processing_time = process_frames_sequential(
        indexed_frames=indexed_frames,
        operation=op_key,
        progress_callback=progress_callback,
    )

    # Preserve original frame order explicitly by frame index
    processed_indexed.sort(key=lambda item: item[0])
    ordered_frames = [frame for _, frame in processed_indexed]

    # Stage 3: Render output video with original FPS and resolution
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if output_filename:
        target_name = output_filename
    else:
        target_name = f"{input_path.stem}_sequential_{op_key}.mp4"
    target_path = out_dir / target_name

    render_start = time.perf_counter()
    saved_path, codec_used = render_frames_to_video(
        frames=ordered_frames,
        output_path=target_path,
        fps=meta["fps"],
        width=meta["width"],
        height=meta["height"],
    )
    render_end = time.perf_counter()
    rendering_time = render_end - render_start

    total_time = decoding_time + processing_time + rendering_time

    return {
        "mode": "sequential",
        "status": "completed",
        "input_path": str(input_path),
        "output_path": str(saved_path),
        "operation": op_key,
        "frame_count": len(ordered_frames),
        "input_frame_count": meta["frame_count"],
        "fps": round(float(meta["fps"]), 2),
        "width": int(meta["width"]),
        "height": int(meta["height"]),
        "resolution": f"{meta['width']} × {meta['height']}",
        "worker_count": 1,
        "decoding_time": float(decoding_time),
        "processing_time": float(processing_time),
        "rendering_time": float(rendering_time),
        "total_time": float(total_time),
        "codec_used": codec_used,
        "output_size_bytes": saved_path.stat().st_size,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python sequential_processor.py <video_path> [grayscale|blur|edge]")
        sys.exit(1)

    vid = sys.argv[1]
    op = sys.argv[2] if len(sys.argv) > 2 else "grayscale"
    res = run_sequential_processing(vid, op)
    print(res)
