# VisionAssist

An AI-powered real-time scene understanding and voice assistance system for visually impaired individuals.

> **Current Stage:** Phase 4 — Deterministic Context Fusion (`ContextFusion`) integrated alongside YOLO11n, PaddleOCR, and Depth Anything V2 Small on CPU. Hosted VLM scene description and the Flutter Android app will be implemented in subsequent phases.

---

## Project Structure

```text
VisionAssist/
├── backend/
│   ├── Dockerfile
│   ├── .dockerignore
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
│   │   │   ├── depth_estimation.py   # Phase 3: Depth Anything V2 Small (CPU)
│   │   │   ├── context_fusion.py     # Phase 4: Deterministic Context Fusion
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
│   │   ├── test_ocr.py
│   │   ├── test_depth_estimation.py
│   │   └── test_context_fusion.py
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
├── docker-compose.yml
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
- `DEPTH_MODEL_NAME=depth-anything/Depth-Anything-V2-Small-hf`
- `DEPTH_DEVICE=cpu` (enforced CPU-only)
- `DEPTH_INPUT_SIZE=518`
- `DEPTH_CACHE_DIR=` (optional Hugging Face cache override; defaults to `%USERPROFILE%\.cache\huggingface` locally or `/root/.cache/huggingface` in Docker)
- `DEPTH_NORM_LOW_PERCENTILE=2.0`, `DEPTH_NORM_HIGH_PERCENTILE=98.0`
- `DEPTH_NEAR_THRESHOLD=0.65`, `DEPTH_MIDDLE_THRESHOLD=0.35`
- `DEPTH_BOX_CENTRAL_FRACTION=0.6` (central box crop for object-depth median)
- `DEPTH_DEBUG_VISUALIZATION=false` (never saves depth images unless explicitly enabled)
- `FUSION_OCR_CONTAINMENT_THRESHOLD=0.5`, `FUSION_OCR_IOU_THRESHOLD=0.15` (OCR-to-object geometric association thresholds)
- `FUSION_SPATIAL_GAP_RATIO=0.05`, `FUSION_DEPTH_DIFF_THRESHOLD=0.1` (pairwise spatial and relative-depth relationship thresholds)

---

## Model Download & First-Run Behavior

Model weights are **not** committed to Git (`.gitignore` excludes `models/*` and `*.pt`).

- **YOLO11n:** On first initialization, Ultralytics automatically downloads `yolo11n.pt` (~5.4 MB) to `VisionAssist/models/yolo11n.pt`.
- **PaddleOCR (3.8.0 / PaddleX 3.8.0):** On first initialization, PaddleOCR downloads `PP-OCRv6_medium_det` and `PP-OCRv6_medium_rec` into `%USERPROFILE%\.paddlex\official_models\`.
- **Depth Anything V2 Small:** On first initialization, `transformers` downloads `depth-anything/Depth-Anything-V2-Small-hf` into `%USERPROFILE%\.cache\huggingface\`.
- All three models are initialized once per application instance and reused across all subsequent `/analyze` requests.

---

## Relative Depth Disclaimer & Limitations

- `depth-anything/Depth-Anything-V2-Small-hf` outputs **relative depth** (normalized to `[0.0, 1.0]` where `1.0` = nearest and `0.0` = farthest within that single image), **not** calibrated physical distances in metres or centimetres.
- Relative scores are not directly comparable as physical measurements across unrelated images and can be affected by lighting, motion blur, reflections, occlusion, and scene composition.
- VisionAssist is an environmental-awareness aid, not a certified navigation or obstacle-avoidance system.

---

## Running with Docker (Windows Docker Desktop, CPU-Only)

VisionAssist includes a CPU-only Linux container setup (`python:3.11-slim-bookworm`) via [backend/Dockerfile](backend/Dockerfile) and [docker-compose.yml](docker-compose.yml). No NVIDIA GPU or CUDA runtime is required.

### Docker Prerequisites

- [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/) installed and running with the **WSL 2 Linux container** backend enabled (`wsl --install` if WSL is not yet installed on Windows).
- Port `8000` available on `127.0.0.1`.
- Internet access on the first `/analyze` request so YOLO11n and PaddleOCR can download their pretrained CPU weights into the persistent Docker volumes.

### Docker Commands (Windows PowerShell)

From the repository root (`VisionAssist\`):

1. **Build the image:**

   ```powershell
   docker compose build
   ```

2. **Start the container (detached):**

   ```powershell
   docker compose up -d
   ```

   *(Optional: if you created `backend\.env` from `backend\.env.example`, pass `--env-file backend\.env`:)*

   ```powershell
   docker compose --env-file backend\.env up -d --build
   ```

3. **View container status and logs:**

   ```powershell
   docker compose ps
   docker compose logs -f backend
   ```

4. **Check `/health`:**

   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get
   ```

5. **Upload an image to `/analyze`:**

   ```powershell
   curl.exe -X POST "http://127.0.0.1:8000/analyze" -F "file=@datasets\sample_images\test.jpg"
   ```

6. **Run the automated unit/integration test suite inside the container:**

   ```powershell
   docker compose exec backend python -m pytest -v
   ```

7. **Stop the container (keeps persistent model volumes):**

   ```powershell
   docker compose down
   ```

### Model Cache Persistence in Docker

Model weights are **not** baked into the Docker image (`backend\.dockerignore` excludes `*.pt` and `.env`). Instead, `docker-compose.yml` mounts two named Docker volumes:

- `yolo_models` → `/models`: stores `yolo11n.pt` (~5.4 MB).
- `paddle_cache` → `/root/.paddlex`: stores PaddleOCR/PaddleX models (`official_models/PP-OCRv6_medium_det` and `PP-OCRv6_medium_rec`).
- `hf_cache` → `/root/.cache/huggingface`: stores Hugging Face `depth-anything/Depth-Anything-V2-Small-hf` weights.

Because these are named volumes, downloaded weights survive `docker compose restart`, `docker compose down`, and `docker compose up --build`. (Only `docker compose down -v` deletes the cached model volumes.)

### Docker Troubleshooting

- **`docker` command not found / WSL not installed:** Install WSL 2 (`wsl --install`) and Docker Desktop for Windows, then restart your terminal.
- **First `/analyze` request takes longer or times out on client:** With `EAGER_LOAD_MODELS=false`, the first `/analyze` request downloads `yolo11n.pt` and PaddleOCR models into the volumes before running inference. Subsequent requests and restarts reuse the cached weights.
- **Port `8000` already in use:** Stop any local `uvicorn` process or override the host port in `docker-compose.yml`.
- **Environment overrides not picked up:** Ensure `backend\.env` exists and pass `--env-file backend\.env` to `docker compose`.

---

## Starting the Backend (Local Python)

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

### Test Depth Estimation Independently

Unit tests (mocked):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_depth_estimation.py -v
```

Live CPU verification (downloads/uses `depth-anything/Depth-Anything-V2-Small-hf`):

```powershell
.\.venv\Scripts\python.exe -c "import cv2; from app.core.config import Settings; from app.modules.depth_estimation import DepthEstimator; d = DepthEstimator(Settings.from_env()); res = d.estimate(cv2.imread('path/to/image.jpg')); print(res.width, res.height, res.summary)"
```

---

## Known CPU Performance Limitations

- Inference runs sequentially on CPU; this phase benchmarks single-image processing and **does not** provide real-time video streaming.
- Measured warm CPU latencies on Windows (Python 3.11.8):
  - **YOLO11n:** ~75–125 ms per image (640×480 to 810×1080).
  - **PaddleOCR (`PP-OCRv6_medium` with `enable_mkldnn=False`):** ~6.6 s on a 640×480 sign image (2 text regions) and ~17.9 s on an 810×1080 street scene (7 text regions).
- First request with `EAGER_LOAD_MODELS=false` incurs one-time model initialization overhead before subsequent requests reuse the loaded instances.
