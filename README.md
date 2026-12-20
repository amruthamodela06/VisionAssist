# VisionAssist

An AI-powered real-time scene understanding and voice assistance system for visually impaired individuals.

> **Current Stage:** Backend Phases 1–5 are complete: YOLO11n object detection, PaddleOCR, Depth Anything V2 Small relative depth, deterministic Context Fusion, and an `Ollama` (`moondream:latest`) Vision-Language Model, behind short-lived Bearer-token authentication. The Flutter Android app (Phase 6, [`frontend/vision_assist_app`](frontend/vision_assist_app/README.md)) is implemented through milestones M1–M5: camera capture and gallery analysis with spoken results, periodic Live Assistance, onboarding, local analysis history, and settings (speech, theme, backend pairing credential).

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
│   │   │   ├── auth.py               # HMAC-SHA256 session tokens + /auth/session rate limiter
│   │   │   ├── concurrency.py        # Per-worker /analyze concurrency limiter
│   │   │   ├── config.py
│   │   │   └── exceptions.py
│   │   ├── modules/
│   │   │   ├── __init__.py
│   │   │   ├── object_detection.py   # Phase 2: YOLO11n (CPU)
│   │   │   ├── ocr.py                # Phase 2: PaddleOCR 3.x (CPU)
│   │   │   ├── depth_estimation.py   # Phase 3: Depth Anything V2 Small (CPU)
│   │   │   ├── context_fusion.py     # Phase 4: Deterministic Context Fusion
│   │   │   └── vlm.py                # Phase 5: Provider-independent VLM + Ollama client
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── analysis_service.py
│   │   │   └── vlm_service.py        # Phase 5: Context serialization & grounded prompt service
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── response.py
│   ├── tests/
│   │   ├── test_health.py
│   │   ├── test_analyze.py
│   │   ├── test_auth.py
│   │   ├── test_object_detection.py
│   │   ├── test_ocr.py
│   │   ├── test_depth_estimation.py
│   │   ├── test_context_fusion.py
│   │   └── test_vlm.py
│   ├── outputs/
│   │   └── .gitkeep
│   ├── .env.example
│   ├── .gitignore
│   └── requirements.txt
├── frontend/
│   └── vision_assist_app/            # Flutter Android client (see its README)
│       ├── lib/
│       │   ├── app/                  # App widget, GoRouter routes, providers
│       │   ├── core/                 # API config, Dio client, errors, theme
│       │   ├── features/             # analysis, auth, history, home, image_acquisition,
│       │   │                         # live_assistance, onboarding, settings
│       │   └── shared/               # API models and reusable widgets
│       └── test/
├── datasets/
│   ├── sample_images/
│   └── evaluation/
├── models/
│   └── .gitkeep
├── docs/
│   ├── analyze_timeouts.md
│   ├── architecture.md
│   ├── api_contract.md
│   └── live_assistance_performance.md
├── .github/
│   └── pull_request_template.md
├── docker-compose.yml
├── CONTRIBUTING.md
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

3. Install the remaining backend dependencies (`fastapi`, `ultralytics`, `paddlepaddle` CPU, `paddleocr`, `opencv-contrib-python`, etc.):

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
- `OCR_MIN_CONFIDENCE=0.0` (drop recognized text below this confidence, `0.0`–`1.0`)
- `EAGER_LOAD_MODELS=false` (`false` loads models lazily on first `/analyze` call and reuses them across requests; `true` preloads at startup)
- `MAX_CONCURRENT_ANALYSES=1`, `ANALYSIS_QUEUE_TIMEOUT_SECONDS=5.0` (per-worker `/analyze` concurrency; extra requests wait up to the timeout, then get `503 service_busy`)
- `MAX_UPLOAD_SIZE_MB=10`, `MAX_IMAGE_WIDTH=8192`, `MAX_IMAGE_HEIGHT=8192`, `MAX_IMAGE_PIXELS=25000000` (upload and decoded-image limits)
- `DEPTH_MODEL_NAME=depth-anything/Depth-Anything-V2-Small-hf`
- `DEPTH_DEVICE=cpu` (enforced CPU-only)
- `DEPTH_INPUT_SIZE=518`
- `DEPTH_CACHE_DIR=` (optional Hugging Face cache override; defaults to `%USERPROFILE%\.cache\huggingface` locally or `/home/appuser/.cache/huggingface` in Docker)
- `DEPTH_NORM_LOW_PERCENTILE=2.0`, `DEPTH_NORM_HIGH_PERCENTILE=98.0`
- `DEPTH_NEAR_THRESHOLD=0.65`, `DEPTH_MIDDLE_THRESHOLD=0.35`
- `DEPTH_BOX_CENTRAL_FRACTION=0.6` (central box crop for object-depth median)
- `DEPTH_DEBUG_VISUALIZATION=false` (never saves depth images unless explicitly enabled)
- `FUSION_OCR_CONTAINMENT_THRESHOLD=0.5`, `FUSION_OCR_IOU_THRESHOLD=0.15` (OCR-to-object geometric association thresholds)
- `FUSION_SPATIAL_GAP_RATIO=0.05`, `FUSION_DEPTH_DIFF_THRESHOLD=0.1` (pairwise spatial and relative-depth relationship thresholds)
- `VLM_ENABLED=true` (`false` disables VLM and sets `module_status.vlm.status = "disabled"`)
- `VLM_PROVIDER=ollama`, `VLM_MODEL=moondream:latest`
- `VLM_BASE_URL=http://localhost:11434` (local Windows) or `http://host.docker.internal:11434` (Docker → Windows host)
- `VLM_ALLOW_INSECURE_HTTP=false` (remote `http://` VLM URLs are rejected unless set to `true`; `localhost`, loopback IPs, and `host.docker.internal` are always allowed)
- `VLM_TIMEOUT_SECONDS=180`, `VLM_MAX_TOKENS=160`, `VLM_TEMPERATURE=0.1`, `VLM_CONTEXT_WINDOW=2048`
- `ENVIRONMENT=development` (`development`, `staging`, or `production`)
- `API_AUTH_ENABLED=true`, `API_DEV_BYPASS_AUTH=false` (set `API_DEV_BYPASS_AUTH=true` only for explicit local development without tokens; `staging`/`production` fail closed if enabled or if secrets are missing/placeholder)
- `API_PAIRING_SECRET=`, `API_TOKEN_SIGNING_SECRET=` (independent high-entropy secrets `>= 32` characters, never committed or embedded in APK; generate with `.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"`)
- `API_TOKEN_TTL_SECONDS=900` (15-minute short-lived HMAC-SHA256 Bearer tokens)
- `AUTH_SESSION_RATE_LIMIT_MAX_ATTEMPTS=10`, `AUTH_SESSION_RATE_LIMIT_WINDOW_SECONDS=60`, `TRUST_PROXY_HEADERS=false`
- `BIND_HOST=127.0.0.1` (Docker Compose host interface binding)
- `CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:8080` (comma-separated; `*` is rejected outside local environments)

### Generating Backend Auth Secrets

```powershell
# Generate two independent secrets (32+ bytes entropy) for backend/.env
.\.venv\Scripts\python.exe -c "import secrets; print('API_PAIRING_SECRET=' + secrets.token_urlsafe(32)); print('API_TOKEN_SIGNING_SECRET=' + secrets.token_urlsafe(32))"
```

### Android Emulator & Physical Device Connectivity

- **Android Emulator:** Connects to `http://10.0.2.2:8000` in debug builds (permitted only in `android/app/src/debug/res/xml/network_security_config.xml`). Keep `BIND_HOST=127.0.0.1` on host Docker/Uvicorn; emulator host loopback (`10.0.2.2`) routes cleanly to host `127.0.0.1:8000` without exposing port `8000` to the LAN.
- **Physical Android Device / Non-Local Deployment:** Terminate TLS with HTTPS (`https://...`) via a reverse proxy (Caddy/Nginx/Cloudflare Tunnel) before forwarding to `127.0.0.1:8000`. Configure the custom HTTPS URL in the Flutter app and enter the backend pairing credential at runtime in **Settings -> Backend Authentication** (stored in Android Keystore, never bundled inside the APK).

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

## Running with Ollama VLM (Phase 5)

VisionAssist uses a provider-independent `VLMService` (`backend/app/services/vlm_service.py`) backed by `OllamaVLMProvider` (`backend/app/modules/vlm.py`).

### Ollama Prerequisites (Windows PowerShell)

1. Install [Ollama for Windows](https://ollama.com/download/windows) and pull the default model:

   ```powershell
   ollama pull moondream:latest
   ```

2. Ensure Ollama is running (`http://127.0.0.1:11434/api/tags` responds):

   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get
   ```

3. **Docker-to-Host Connectivity:** In `docker-compose.yml`, `VLM_BASE_URL` defaults to `http://host.docker.internal:11434`. If Ollama is bound only to `127.0.0.1`, set `OLLAMA_HOST=0.0.0.0:11434` in Windows environment variables and restart Ollama so the Linux container can reach it.
4. **Switching Models or Remote GPU Machines:** Change `VLM_MODEL` (e.g., `llava:latest`) or `VLM_BASE_URL` (e.g., a private LAN or VPN URL) in `.env` without modifying application code.
5. **Disabling VLM:** Set `VLM_ENABLED=false` in `.env` (or pass `$env:VLM_ENABLED="false"` to `docker compose up -d`).
6. **Security:** Never expose an unauthenticated Ollama instance to the public internet, and never embed private endpoints or API keys in the Flutter client.

### VLM Troubleshooting

- **Connection refused (`VLM service is unavailable.`):** Verify `ollama serve` is running, and for Docker verify `OLLAMA_HOST=0.0.0.0:11434` on the host.
- **Model not found (`Configured VLM model is unavailable.`):** Run `ollama pull moondream:latest` (or match `VLM_MODEL` to `ollama list`).
- **Timeout (`VLM scene description request timed out.`):** Increase `VLM_TIMEOUT_SECONDS` (default `180`) for CPU inference.

---

## Running with Docker (Windows Docker Desktop, CPU-Only)

VisionAssist includes a CPU-only Linux container setup (`python:3.11-slim-bookworm`) via [backend/Dockerfile](backend/Dockerfile) and [docker-compose.yml](docker-compose.yml). No NVIDIA GPU or CUDA runtime is required.

### Docker Prerequisites

- [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/) installed and running with the **WSL 2 Linux container** backend enabled (`wsl --install` if WSL is not yet installed on Windows).
- Port `8000` available on `127.0.0.1`. Inside the container Uvicorn listens on `0.0.0.0:8000`, but Compose publishes it only on the host interface `BIND_HOST` (default `127.0.0.1`), so the API is not exposed to your LAN unless you explicitly set `BIND_HOST=0.0.0.0`.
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

4. **Check `/health` (unauthenticated health probe):**

   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get
   ```

5. **Exchange pairing credential for a short-lived session token & upload an image to `/analyze`:**

   ```powershell
   $session = Invoke-RestMethod -Uri "http://127.0.0.1:8000/auth/session" -Method Post -ContentType "application/json" -Body '{"pairing_credential":"<YOUR_API_PAIRING_SECRET>"}'
   curl.exe -X POST "http://127.0.0.1:8000/analyze" -H "Authorization: Bearer $($session.access_token)" -F "file=@datasets\sample_images\test.jpg"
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

Model weights are **not** baked into the Docker image (`backend\.dockerignore` excludes `*.pt` and `.env`). Instead, `docker-compose.yml` mounts three named Docker volumes:

- `yolo_models` → `/models`: stores `yolo11n.pt` (~5.4 MB).
- `paddle_cache` → `/home/appuser/.paddlex`: stores PaddleOCR/PaddleX models (`official_models/PP-OCRv6_medium_det` and `PP-OCRv6_medium_rec`).
- `hf_cache` → `/home/appuser/.cache/huggingface`: stores Hugging Face `depth-anything/Depth-Anything-V2-Small-hf` weights.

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

- `GET /health` — Unauthenticated service health status and version (`0.1.0`). Returns minimal status fields only (no secrets or internal configuration).
- `POST /auth/session` — Exchanges the configured runtime pairing credential (`API_PAIRING_SECRET`) for a short-lived (`15m`) HMAC-SHA256 Bearer token. Rate-limited per client IP.
- `POST /analyze` — Requires `Authorization: Bearer <token>` (unless explicit local `API_DEV_BYPASS_AUTH=true`). Accepts `multipart/form-data` (`file`: JPEG, JPG, PNG, or WebP up to 10 MB), validates the image in memory, then runs YOLO11n object detection, PaddleOCR, Depth Anything V2 Small relative depth, Context Fusion, and the VLM (if `VLM_ENABLED=true`) sequentially on CPU. Returns detections with relative depth, recognized text, the depth summary, fused scene context, an optional `scene_description`, per-module status, and measured `timings_ms`. Partial module failures still return `200 OK` with `status: "partial_success"`.

```powershell
# Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# Mint a short-lived Bearer token and analyze an image
$session = Invoke-RestMethod -Uri "http://127.0.0.1:8000/auth/session" -Method Post -ContentType "application/json" -Body '{"pairing_credential":"<YOUR_API_PAIRING_SECRET>"}'
curl.exe -X POST "http://127.0.0.1:8000/analyze" -H "Authorization: Bearer $($session.access_token)" -F "file=@..\datasets\sample_images\test.jpg"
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

- Inference runs sequentially on CPU, one image at a time. There is **no** continuous video streaming: Live Assistance in the Flutter app samples a camera frame periodically (default every `15s`) and sends each frame to `/analyze`.
- Measured warm CPU latencies on Windows (Python 3.11.8):
  - **YOLO11n:** ~75–125 ms per image (640×480 to 810×1080).
  - **PaddleOCR (`PP-OCRv6_medium` with `enable_mkldnn=False`):** ~6.6 s on a 640×480 sign image (2 text regions) and ~17.9 s on an 810×1080 street scene (7 text regions).
- First request with `EAGER_LOAD_MODELS=false` incurs one-time model initialization overhead before subsequent requests reuse the loaded instances.
- End-to-end `/analyze` timings with the VLM enabled, and how they relate to the client timeout, are in [docs/analyze_timeouts.md](docs/analyze_timeouts.md).
- Live Assistance end-to-end stage benchmarks, `ResolutionPreset.medium` / `15s` sampling tuning, resource-cleanup guarantees, and CPU/safety limitations are documented in [docs/live_assistance_performance.md](docs/live_assistance_performance.md).
