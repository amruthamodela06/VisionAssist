# VisionAssist

An AI-powered real-time scene understanding and voice assistance system for visually impaired individuals.

> **Current Stage:** Phase 1 — Project Foundation (FastAPI backend, image validation, schemas, tests, and documentation). AI model integration (YOLO, PaddleOCR, Depth Anything V2, Context Fusion, VLM) and the Flutter Android app will be implemented in subsequent phases.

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
│   │   │   ├── object_detection.py
│   │   │   ├── ocr.py
│   │   │   ├── depth_estimation.py
│   │   │   ├── context_fusion.py
│   │   │   └── vlm.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   └── analysis_service.py
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── response.py
│   ├── tests/
│   │   ├── test_health.py
│   │   └── test_analyze.py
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

## Windows PowerShell Setup

1. Navigate to the backend directory and create a Python 3.11 virtual environment:

   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Upgrade `pip` and install Phase 1 dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Create a local environment file from the template:

   ```powershell
   Copy-Item .env.example .env
   ```

---

## Starting the Backend

From `VisionAssist\backend` with `.venv` activated:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

---

## API Endpoints

See [docs/api_contract.md](docs/api_contract.md) for full request/response schemas and [docs/architecture.md](docs/architecture.md) for backend layer details.

- `GET /health` — Returns service health status and version (`0.1.0`).
- `POST /analyze` — Accepts `multipart/form-data` with field `file` (JPEG, JPG, PNG, or WebP up to 10 MB), validates both content type and decoded image bytes, and returns actual image metadata with a Phase 1 placeholder `analysis` object.

### Example Requests (PowerShell)

```powershell
# Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# Analyze an image (requires curl.exe on Windows PowerShell)
curl.exe -X POST "http://127.0.0.1:8000/analyze" -F "file=@..\datasets\sample_images\test.jpg"
```

---

## Running Tests

From `VisionAssist\backend` with `.venv` activated:

```powershell
python -m pytest -v
```
