# Parallel Video Processing and Rendering Optimization System

A desktop-style Python application using **Streamlit**, **OpenCV**, and **Python multiprocessing** to demonstrate, simulate, execute, and benchmark sequential versus parallel video processing.

## Installed Libraries & Environment
Verified on Python **3.13.2** (Windows):

| Library / Package | Installed Version | Purpose |
| :--- | :--- | :--- |
| `streamlit` | `1.61.1` | Interactive web application framework and UI |
| `opencv-python` | `5.1.0.95` (`cv2 5.1.0`) | Video decoding, frame extraction, image processing, and video rendering |
| `numpy` | `2.5.1` | Frame array manipulation and numerical indexing |
| `pandas` | `3.0.5` | Tabular batch allocation and experiment result summaries |
| `matplotlib` | `3.11.1` | Execution-time, speedup, and efficiency comparison charts |
| `pytest` | `8.0.0` | Automated unit and integration testing |

Standard library modules used: `multiprocessing`, `time` (`perf_counter`), `pathlib`, `base64`, `importlib`, `os`.

## Project Structure
- `app.py` — Redesigned desktop-style UI with top navigation bar, workflow views, and Dark/Light theme toggle (Jees)
- `sequential_processor.py` — Genuine single-flow sequential video processor (Ann)
- `utils/image_processing.py` — Reusable OpenCV frame operations: Grayscale, Gaussian Blur, Canny Edge Detection (Ann & Maria)
- `utils/video_utils.py` — Video validation, metadata inspection, frame extraction, and rendering helpers
- `simulation/` — Deterministic sequential & parallel architecture simulation using real extracted frames (Jees)
- `INTEGRATION_INTERFACES.py` — Shared function contracts for team integration
- `tests/test_sequential.py` — Automated test suite for sequential processing and simulation

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to Run Tests
```bash
python -m pytest -v
```
