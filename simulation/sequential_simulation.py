"""Sequential execution simulation using real extracted video frames.

Owner: Jees Thomas Cleetus

Demonstrates how a single worker processes extracted frames strictly one by one
in their original sequence. Uses real OpenCV frame transformations without any
artificial delays, random assignments, or fabricated benchmark timings.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from utils.image_processing import normalize_operation, process_frame
from utils.video_utils import frame_to_base64_jpeg


def build_sequential_simulation(
    sample_frames: List[Tuple[int, np.ndarray]],
    total_video_frames: int,
    operation: str,
) -> Dict[str, Any]:
    """Build deterministic step-by-step waves for single-worker sequential execution.

    Args:
        sample_frames: Real (frame_index, frame_bgr) pairs extracted from the video.
        total_video_frames: Total number of frames in the full uploaded video.
        operation: Selected operation ('grayscale', 'blur', 'edge').

    Returns:
        Dictionary containing prepared thumbnails and deterministic wave states.
    """
    if not sample_frames:
        raise ValueError("At least one sample frame is required to build the simulation.")

    op_key = normalize_operation(operation)
    prepared_frames: List[Dict[str, Any]] = []

    for seq_pos, (frame_idx, frame_bgr) in enumerate(sample_frames):
        processed_arr = process_frame(frame_bgr, op_key)
        prepared_frames.append(
            {
                "seq_pos": seq_pos,
                "frame_idx": int(frame_idx),
                "worker_id": 0,
                "original_uri": frame_to_base64_jpeg(frame_bgr, max_width=180),
                "processed_uri": frame_to_base64_jpeg(processed_arr, max_width=180),
            }
        )

    total_sample = len(prepared_frames)
    # Wave 0 = all pending; Waves 1..K = frame (w-1) processing; Wave K+1 = all completed
    waves: List[Dict[str, Any]] = []
    for wave_idx in range(total_sample + 2):
        frame_states: List[Dict[str, Any]] = []
        completed_count = 0
        active_frame_idx = None

        for pos, item in enumerate(prepared_frames):
            if wave_idx == 0:
                state = "pending"
            elif pos < wave_idx - 1:
                state = "completed"
                completed_count += 1
            elif pos == wave_idx - 1:
                state = "processing"
                active_frame_idx = item["frame_idx"]
            else:
                state = "pending"

            frame_states.append(
                {
                    "frame_idx": item["frame_idx"],
                    "worker_id": 0,
                    "state": state,
                    "image_uri": item["processed_uri"]
                    if state == "completed"
                    else item["original_uri"],
                }
            )

        progress_pct = round((completed_count / total_sample) * 100.0, 1)
        waves.append(
            {
                "wave": wave_idx,
                "worker_status": "completed"
                if completed_count == total_sample
                else ("processing" if active_frame_idx is not None else "idle"),
                "active_frame_idx": active_frame_idx,
                "completed_count": completed_count,
                "total_sample": total_sample,
                "progress_pct": progress_pct,
                "frames": frame_states,
            }
        )

    return {
        "mode": "sequential",
        "operation": op_key,
        "worker_count": 1,
        "total_video_frames": int(total_video_frames),
        "sample_count": total_sample,
        "full_range_label": f"Frames 0 – {max(0, total_video_frames - 1)}",
        "total_waves": len(waves) - 1,
        "waves": waves,
    }
