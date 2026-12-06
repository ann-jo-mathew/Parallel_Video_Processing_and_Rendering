"""Parallel execution simulation using real extracted video frames.

Owner: Jees Thomas Cleetus

Demonstrates how video frames are partitioned into deterministic batches,
distributed across multiple worker processes, processed concurrently, collected
with their frame indices, and restored to original playback order.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from utils.image_processing import normalize_operation, process_frame
from utils.video_utils import frame_to_base64_jpeg


def compute_batch_assignments(
    total_video_frames: int,
    worker_count: int,
    batch_size: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically partition all video frames into batches assigned to workers.

    Returns:
        (batches_list, per_worker_summary_list)
    """
    total_frames = max(1, int(total_video_frames))
    workers = max(1, int(worker_count))
    b_size = max(1, int(batch_size))

    batches: List[Dict[str, Any]] = []
    worker_batches: Dict[int, List[Dict[str, Any]]] = {w: [] for w in range(workers)}

    batch_id = 0
    for start in range(0, total_frames, b_size):
        end = min(total_frames - 1, start + b_size - 1)
        worker_id = batch_id % workers
        batch_info = {
            "batch_id": batch_id,
            "worker_id": worker_id,
            "start_frame": start,
            "end_frame": end,
            "frame_count": (end - start + 1),
            "range_label": f"{start}–{end}" if start != end else f"{start}",
        }
        batches.append(batch_info)
        worker_batches[worker_id].append(batch_info)
        batch_id += 1

    worker_summaries: List[Dict[str, Any]] = []
    for w in range(workers):
        assigned = worker_batches[w]
        total_w_frames = sum(b["frame_count"] for b in assigned)
        ranges_str = ", ".join(b["range_label"] for b in assigned) if assigned else "None"
        worker_summaries.append(
            {
                "worker_id": w,
                "worker_label": f"Worker {w}",
                "batch_count": len(assigned),
                "total_frames": total_w_frames,
                "ranges_label": ranges_str,
            }
        )

    return batches, worker_summaries


def assign_frame_to_worker(frame_idx: int, worker_count: int, batch_size: int) -> Tuple[int, int]:
    """Return (batch_id, worker_id) for any frame index using deterministic round-robin batches."""
    batch_id = int(frame_idx) // max(1, int(batch_size))
    worker_id = batch_id % max(1, int(worker_count))
    return batch_id, worker_id


def build_parallel_simulation(
    sample_frames: List[Tuple[int, np.ndarray]],
    total_video_frames: int,
    worker_count: int,
    batch_size: int,
    operation: str,
) -> Dict[str, Any]:
    """Build deterministic concurrent execution waves and order-restoration trace.

    Args:
        sample_frames: Real (frame_index, frame_bgr) pairs extracted from the video.
        total_video_frames: Total frames in the uploaded video.
        worker_count: Number of worker processes selected in the UI.
        batch_size: Configured batch size for frame partitioning.
        operation: Selected operation ('grayscale', 'blur', 'edge').
    """
    if not sample_frames:
        raise ValueError("At least one sample frame is required to build the simulation.")

    op_key = normalize_operation(operation)
    workers = max(1, int(worker_count))
    b_size = max(1, int(batch_size))

    batches, worker_summaries = compute_batch_assignments(
        total_video_frames=total_video_frames,
        worker_count=workers,
        batch_size=b_size,
    )

    prepared_by_worker: Dict[int, List[Dict[str, Any]]] = {w: [] for w in range(workers)}
    all_prepared: List[Dict[str, Any]] = []

    for frame_idx, frame_bgr in sample_frames:
        batch_id, worker_id = assign_frame_to_worker(frame_idx, workers, b_size)
        processed_arr = process_frame(frame_bgr, op_key)
        entry = {
            "frame_idx": int(frame_idx),
            "batch_id": batch_id,
            "worker_id": worker_id,
            "original_uri": frame_to_base64_jpeg(frame_bgr, max_width=160),
            "processed_uri": frame_to_base64_jpeg(processed_arr, max_width=160),
        }
        prepared_by_worker[worker_id].append(entry)
        all_prepared.append(entry)

    max_worker_queue = max((len(q) for q in prepared_by_worker.values()), default=0)
    total_sample = len(all_prepared)

    # Wave 0 = all pending
    # Waves 1..max_worker_queue = each worker processes its (wave-1)-th assigned frame concurrently
    # Wave max_worker_queue + 1 = all workers completed and results restored in original order
    waves: List[Dict[str, Any]] = []
    for wave_idx in range(max_worker_queue + 2):
        worker_views: List[Dict[str, Any]] = []
        collected_buffer: List[Dict[str, Any]] = []
        total_completed = 0

        # Track completion order deterministically across workers wave-by-wave
        for prev_step in range(wave_idx - 1):
            for w in range(workers):
                q = prepared_by_worker[w]
                if prev_step < len(q):
                    item = q[prev_step]
                    collected_buffer.append(
                        {
                            "frame_idx": item["frame_idx"],
                            "worker_id": w,
                            "batch_id": item["batch_id"],
                            "image_uri": item["processed_uri"],
                        }
                    )

        for w in range(workers):
            q = prepared_by_worker[w]
            w_frames: List[Dict[str, Any]] = []
            w_completed = 0
            w_active_idx = None

            for pos, item in enumerate(q):
                if wave_idx == 0:
                    state = "pending"
                elif pos < wave_idx - 1:
                    state = "completed"
                    w_completed += 1
                elif pos == wave_idx - 1:
                    state = "processing"
                    w_active_idx = item["frame_idx"]
                else:
                    state = "pending"

                w_frames.append(
                    {
                        "frame_idx": item["frame_idx"],
                        "batch_id": item["batch_id"],
                        "worker_id": w,
                        "state": state,
                        "image_uri": item["processed_uri"]
                        if state == "completed"
                        else item["original_uri"],
                    }
                )

            total_completed += w_completed
            if not q:
                w_status = "unassigned"
            elif w_completed == len(q):
                w_status = "completed"
            elif w_active_idx is not None:
                w_status = "processing"
            else:
                w_status = "idle"

            worker_views.append(
                {
                    "worker_id": w,
                    "worker_label": f"Worker {w}",
                    "status": w_status,
                    "active_frame_idx": w_active_idx,
                    "completed_count": w_completed,
                    "assigned_sample_count": len(q),
                    "progress_pct": round((w_completed / len(q)) * 100.0, 1) if q else 100.0,
                    "ranges_label": worker_summaries[w]["ranges_label"],
                    "total_full_frames": worker_summaries[w]["total_frames"],
                    "frames": w_frames,
                }
            )

        restored_order = sorted(collected_buffer, key=lambda x: x["frame_idx"])
        waves.append(
            {
                "wave": wave_idx,
                "completed_count": total_completed,
                "total_sample": total_sample,
                "progress_pct": round((total_completed / total_sample) * 100.0, 1),
                "workers": worker_views,
                "collected_buffer": collected_buffer,
                "restored_order": restored_order,
            }
        )

    return {
        "mode": "parallel",
        "operation": op_key,
        "worker_count": workers,
        "batch_size": b_size,
        "total_video_frames": int(total_video_frames),
        "sample_count": total_sample,
        "total_batches": len(batches),
        "batches": batches,
        "worker_summaries": worker_summaries,
        "total_waves": len(waves) - 1,
        "waves": waves,
    }
