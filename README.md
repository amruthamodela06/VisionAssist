# VisionAssist

An AI-powered real-time scene understanding and voice assistance system for visually impaired individuals.

> **Current Stage:** Phase 2 — Object Detection (YOLO11n) & OCR (PaddleOCR) on CPU. Depth estimation, context fusion, VLM scene description, and the Flutter Android app will be implemented in subsequent phases.

---

## Project Structure

```text
VisionAssist/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes.py
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── config.py
│   │   │   └── exceptions.py
│   │   ├── modules/
│   │   │   ├── __init__.py
│   │   │   ├── object_detection.py   # Phase 2: YOLO11n (CPU)
│   │   │   ├── ocr.py                # Phase 2: PaddleOCR 3.x (CPU)
│   │   │   ├── depth_estimation.py   # Phase 3 placeholder
│   │   │   ├── context_fusion.py     # Phase 4 placeholder
│   │   │   └── vlm.py                # Phase 5 placeholder
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   └── analysis_service.py
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── response.py
│   ├── tests/
│   │   ├── test_health.py
│   │   ├── test_analyze.py
│   │   ├── test_object_detection.py
│   │   └── test_ocr.py
│   ├── outputs/
│   │   └── .gitkeep
│   ├── .env.example
│   ├── .gitignore
│   └── requirements.txt
├── frontend/
│   └── vision_assist_app/
├── datasets/
│   ├── sample_images/
│   └── evaluation/
├── models/
│   └── .gitkeep
├── docs/
│   ├── architecture.md
│   └── api_contract.md
├── README.md
└── .gitignore
```

---

## Windows PowerShell Setup (CPU-Only)

This project is configured strictly for **CPU-only inference** on Windows (no NVIDIA GPU or CUDA required).

1. Navigate to the backend directory and create/activate a Python 3.11 virtual environment:

   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install **CPU-only PyTorch and TorchVision** first so `ultralytics` does not pull CUDA builds:

   ```powershell
   python -m pip install --upgrade pip
   pip install "torch>=2.5.0,<3.0.0" "torchvision>=0.20.0,<1.0.0" --index-url https://download.pytorch.org/whl/cpu
   ```

3. Install the remaining Phase 2 dependencies (`fastapi`, `ultralytics`, `paddlepaddle` CPU, `paddleocr`, `opencv-contrib-python`, etc.):

   ```powershell
   pip install -r requirements.txt
   ```

4. Create a local `.env` file from the template:

   ```powershell
   Copy-Item .env.example .env
   ```

---

## Environment Configuration

Key settings in `backend/.env.example`:

- `YOLO_MODEL_PATH=yolo11n.pt` (bare filenames resolve to `VisionAssist/models/yolo11n.pt`)
- `YOLO_CONFIDENCE_THRESHOLD=0.25`
- `YOLO_DEVICE=cpu` (enforced CPU-only)
- `OCR_LANGUAGE=en`
- `OCR_DEVICE=cpu` (enforced CPU-only)
- `OCR_ENABLE_MKLDNN=false` (recommended `false` on Windows CPU with PaddlePaddle 3.3.x to avoid PIR oneDNN `ConvertPirAttribute2RuntimeAttribute` errors)
- `OCR_USE_DOC_ORIENTATION_CLASSIFY=false`
- `OCR_USE_DOC_UNWARPING=false`
- `OCR_USE_TEXTLINE_ORIENTATION=false`
- `EAGER_LOAD_MODELS=false` (`false` loads models lazily on first `/analyze` call and reuses them across requests; `true` preloads at startup)

---

## Model Download & First-Run Behavior

Model weights are **not** committed to Git (`.gitignore` excludes `models/*` and `*.pt`).

- **YOLO11n:** On first initialization, Ultralytics automatically downloads `yolo11n.pt` (~5.4 MB) to `VisionAssist/models/yolo11n.pt`.
- **PaddleOCR (3.8.0 / PaddleX 3.8.0):** On first initialization, PaddleOCR downloads the detection (`PP-OCRv6_medium_det`) and recognition (`PP-OCRv6_medium_rec`) models into `%USERPROFILE%\.paddlex\official_models\`.
- Both models are initialized once per application instance and reused across all subsequent `/analyze` requests.

---

## Starting the Backend

From `VisionAssist\backend` with `.venv` activated:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

---

## API Endpoints & Example Requests

See [docs/api_contract.md](docs/api_contract.md) for full schemas and [docs/architecture.md](docs/architecture.md) for backend layer details.

- `GET /health` — Service health status and version (`0.1.0`).
- `POST /analyze` — Accepts `multipart/form-data` (`file`: JPEG, JPG, PNG, or WebP up to 10 MB), validates the image in memory, runs YOLO11n and PaddleOCR sequentially on CPU, and returns detections, recognized text, per-module status, and measured `timings_ms`.

```powershell
# Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# Analyze an image
curl.exe -X POST "http://127.0.0.1:8000/analyze" -F "file=@..\datasets\sample_images\test.jpg"
```

---

## Testing

### Run Full Automated Test Suite (Mocked CV/OCR, No Network Required)

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Test Object Detection Independently

Unit tests (mocked):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_object_detection.py -v
```

Live CPU verification (downloads/uses `models/yolo11n.pt`):

```powershell
.\.venv\Scripts\python.exe -c "import cv2; from app.core.config import Settings; from app.modules.object_detection import ObjectDetector; d = ObjectDetector(Settings.from_env()); print(d.detect(cv2.imread('path/to/image.jpg')))"
```

### Test OCR Independently

Unit tests (mocked):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ocr.py -v
```

Live CPU verification (downloads/uses PaddleOCR models):

```powershell
.\.venv\Scripts\python.exe -c "import cv2; from app.core.config import Settings; from app.modules.ocr import TextRecognizer; r = TextRecognizer(Settings.from_env()); print(r.recognize(cv2.imread('path/to/image.jpg')))"
```

---

## Known CPU Performance Limitations

- Inference runs sequentially on CPU; this phase benchmarks single-image processing and **does not** provide real-time video streaming.
- Measured warm CPU latencies on Windows (Python 3.11.8):
  - **YOLO11n:** ~75–125 ms per image (640×480 to 810×1080).
  - **PaddleOCR (`PP-OCRv6_medium` with `enable_mkldnn=False`):** ~6.6 s on a 640×480 sign image (2 text regions) and ~17.9 s on an 810×1080 street scene (7 text regions).
- First request with `EAGER_LOAD_MODELS=false` incurs one-time model initialization overhead before subsequent requests reuse the loaded instances.
