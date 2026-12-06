"""Integration Contracts for Parallel Video Processing & Rendering Optimization System.

This document defines the exact module names, function signatures, and return
dictionaries shared across all 6 team members so every module plugs cleanly into
`app.py` without modifying each other's core logic.
"""

# ---------------------------------------------------------------------------
# 1. Shared Image Processing — `utils/image_processing.py` (Ann + Maria)
# ---------------------------------------------------------------------------
# process_frame(frame: np.ndarray, operation: str) -> np.ndarray
#   Supported operation keys: "grayscale", "blur", "edge"
#   (Also accepts display labels: "Grayscale", "Gaussian Blur", "Canny Edge Detection")

# ---------------------------------------------------------------------------
# 2. Sequential Processor — `sequential_processor.py` (Ann, validated by Devna)
# ---------------------------------------------------------------------------
# run_sequential_processing(
#     video_path: str | Path,
#     operation: str,
#     output_dir: str | Path = "outputs",
#     output_filename: str | None = None,
#     progress_callback: Callable[[int, int], None] | None = None,
# ) -> dict
#
# Expected return keys:
# {
#     "mode": "sequential",
#     "status": "completed",
#     "input_path": str,
#     "output_path": str,
#     "operation": str,              # "grayscale" | "blur" | "edge"
#     "frame_count": int,
#     "input_frame_count": int,
#     "fps": float,
#     "width": int,
#     "height": int,
#     "resolution": str,
#     "worker_count": 1,
#     "decoding_time": float,        # seconds (time.perf_counter)
#     "processing_time": float,      # seconds (time.perf_counter)
#     "rendering_time": float,       # seconds (time.perf_counter)
#     "total_time": float,           # seconds
#     "codec_used": str,
#     "output_size_bytes": int,
# }

# ---------------------------------------------------------------------------
# 3. Parallel Processor — `parallel_processor.py` (Maria + Sharvin)
# ---------------------------------------------------------------------------
# run_parallel_processing(
#     video_path: str | Path,
#     operation: str,
#     worker_count: int = 4,
#     batch_size: int = 10,
#     output_dir: str | Path = "outputs",
#     output_filename: str | None = None,
# ) -> dict
#
# Expected return keys: same schema as sequential_processor.py, plus:
#     "mode": "parallel",
#     "worker_count": int,
#     "batch_size": int,
#     "worker_stats": list[dict],    # optional per-worker breakdown from Sharvin

# ---------------------------------------------------------------------------
# 4. Performance Metrics — `performance_metrics.py` (Abhinav)
# ---------------------------------------------------------------------------
# compute_performance_metrics(
#     sequential_result: dict,
#     parallel_result: dict,
# ) -> dict
#
# Expected return keys:
# {
#     "sequential_processing_time": float,
#     "parallel_processing_time": float,
#     "sequential_total_time": float,
#     "parallel_total_time": float,
#     "worker_count": int,
#     "processing_speedup": float,
#     "end_to_end_speedup": float,
#     "parallel_efficiency_pct": float,
#     "processing_improvement_pct": float,
#     "end_to_end_improvement_pct": float,
# }
