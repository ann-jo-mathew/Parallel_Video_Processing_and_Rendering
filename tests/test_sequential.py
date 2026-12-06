"""Unit and integration tests for Ann's sequential processor and Jees's simulation modules."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from sequential_processor import (
    decode_video_sequential,
    process_frames_sequential,
    run_sequential_processing,
)
from simulation.parallel_simulation import (
    assign_frame_to_worker,
    build_parallel_simulation,
    compute_batch_assignments,
)
from simulation.sequential_simulation import build_sequential_simulation
from utils.image_processing import normalize_operation, process_frame
from utils.video_utils import (
    VideoReadError,
    extract_simulation_frames,
    get_video_metadata,
)


def _create_sample_video(path: Path, frame_count: int = 12, width: int = 160, height: int = 120, fps: float = 24.0) -> Path:
    """Create a real deterministic synthetic video with distinct numbered frames."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height), True)
    assert writer.isOpened(), "Failed to create test AVI video with MJPG"
    try:
        for i in range(frame_count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 20) % 255
            frame[:, :, 1] = 80
            frame[:, :, 2] = 200 - (i * 15) % 200
            cv2.putText(frame, f"F{i}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_normalize_and_process_frame_operations():
    frame = np.full((64, 80, 3), 128, dtype=np.uint8)
    assert normalize_operation("Grayscale") == "grayscale"
    assert normalize_operation("Gaussian Blur") == "blur"
    assert normalize_operation("Canny Edge Detection") == "edge"

    gray = process_frame(frame, "grayscale")
    assert gray.shape == (64, 80)

    blur = process_frame(frame, "blur")
    assert blur.shape == (64, 80, 3)

    edge = process_frame(frame, "edge")
    assert edge.shape == (64, 80)

    with pytest.raises(ValueError):
        normalize_operation("sepia")


@pytest.mark.parametrize("operation", ["grayscale", "blur", "edge"])
def test_run_sequential_processing_preserves_frames_and_timings(tmp_path: Path, operation: str):
    input_vid = _create_sample_video(tmp_path / "sample.avi", frame_count=10, width=160, height=120, fps=20.0)
    out_dir = tmp_path / "outputs"

    result = run_sequential_processing(input_vid, operation=operation, output_dir=out_dir)

    assert result["mode"] == "sequential"
    assert result["status"] == "completed"
    assert result["operation"] == operation
    assert result["frame_count"] == 10
    assert result["input_frame_count"] == 10
    assert result["worker_count"] == 1
    assert result["width"] == 160
    assert result["height"] == 120
    assert result["fps"] == 20.0
    assert result["decoding_time"] >= 0.0
    assert result["processing_time"] > 0.0
    assert result["rendering_time"] >= 0.0
    assert result["total_time"] == pytest.approx(
        result["decoding_time"] + result["processing_time"] + result["rendering_time"],
        rel=1e-6,
    )

    out_path = Path(result["output_path"])
    assert out_path.exists()
    out_meta = get_video_metadata(out_path)
    assert out_meta["frame_count"] == 10
    assert out_meta["width"] == 160
    assert out_meta["height"] == 120


def test_sequential_frame_order_and_invalid_inputs(tmp_path: Path):
    input_vid = _create_sample_video(tmp_path / "order.avi", frame_count=6)
    indexed, meta, decode_t = decode_video_sequential(input_vid)
    assert [idx for idx, _ in indexed] == [0, 1, 2, 3, 4, 5]
    assert meta["frame_count"] == 6
    assert decode_t >= 0.0

    processed, proc_t = process_frames_sequential(indexed, "grayscale")
    assert [idx for idx, _ in processed] == [0, 1, 2, 3, 4, 5]
    assert proc_t > 0.0

    with pytest.raises(FileNotFoundError):
        run_sequential_processing(tmp_path / "missing.mp4", "grayscale")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a video")
    with pytest.raises(ValueError):
        run_sequential_processing(bad_ext, "grayscale")

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"corrupted bytes")
    with pytest.raises(VideoReadError):
        run_sequential_processing(corrupt_mp4, "grayscale")


def test_simulation_plans_use_real_frames_and_restore_order(tmp_path: Path):
    input_vid = _create_sample_video(tmp_path / "sim.avi", frame_count=12)
    sample_frames, meta = extract_simulation_frames(input_vid, max_frames=8)
    assert len(sample_frames) == 8
    assert meta["frame_count"] == 12

    seq_sim = build_sequential_simulation(sample_frames, total_video_frames=12, operation="grayscale")
    assert seq_sim["worker_count"] == 1
    assert seq_sim["waves"][0]["completed_count"] == 0
    assert seq_sim["waves"][-1]["completed_count"] == 8

    batches, summaries = compute_batch_assignments(total_video_frames=12, worker_count=3, batch_size=4)
    assert len(batches) == 3
    assert [s["total_frames"] for s in summaries] == [4, 4, 4]
    assert assign_frame_to_worker(0, 3, 4) == (0, 0)
    assert assign_frame_to_worker(4, 3, 4) == (1, 1)
    assert assign_frame_to_worker(8, 3, 4) == (2, 2)

    par_sim = build_parallel_simulation(
        sample_frames=sample_frames,
        total_video_frames=12,
        worker_count=3,
        batch_size=4,
        operation="edge",
    )
    final_wave = par_sim["waves"][-1]
    assert final_wave["completed_count"] == 8
    restored_indices = [item["frame_idx"] for item in final_wave["restored_order"]]
    assert restored_indices == sorted(idx for idx, _ in sample_frames)
