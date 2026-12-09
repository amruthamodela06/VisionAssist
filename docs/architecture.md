# VisionAssist Backend Architecture

This document describes the modular backend architecture established in **Phase 1**.

## Design Principles

- **Separation of Concerns:** HTTP routing, request orchestration, configuration, schemas, and AI modules live in distinct packages.
- **No Premature AI Coupling:** AI modules (`object_detection.py`, `ocr.py`, `depth_estimation.py`, `context_fusion.py`, `vlm.py`) are documented placeholders in Phase 1 so each can be implemented and tested independently in Phases 2–5.
- **Fail-Safe & Stateless:** Uploaded images are validated in memory, never written permanently to disk, and never trusted by filename.

## Backend Layers

```
HTTP Request
   │
   ▼
app/main.py            (App factory, CORS, request-ID middleware, structured logging, exception handlers)
   │
   ▼
app/api/routes.py      (FastAPI endpoints: GET /health, POST /analyze; bounded upload reading)
   │
   ▼
app/services/analysis_service.py  (Validation & orchestration pipeline)
   │
   ├──► app/core/config.py        (Environment-backed Settings via python-dotenv & Pydantic)
   ├──► app/core/exceptions.py    (Domain exceptions & standardized JSON error responses)
   ├──► app/schemas/response.py   (Pydantic response contracts)
   └──► app/modules/              (Future AI pipeline components)
          ├── object_detection.py (Phase 2: Ultralytics YOLO11n)
          ├── ocr.py              (Phase 2: PaddleOCR)
          ├── depth_estimation.py (Phase 3: Depth Anything V2 Small)
          ├── context_fusion.py   (Phase 4: Spatial & text association)
          └── vlm.py              (Phase 5: Hosted Vision-Language Model)
```

## Module Responsibilities

| Path | Responsibility |
| :--- | :--- |
| `app/main.py` | Creates the FastAPI app, configures structured JSON logging, attaches `X-Request-ID`, configures CORS from settings, and registers exception handlers. |
| `app/api/routes.py` | Defines HTTP routes (`GET /health`, `POST /analyze`), performs bounded chunked reading of multipart uploads, and delegates processing to `AnalysisService`. |
| `app/services/analysis_service.py` | Validates content type, payload size, and decoded image integrity (Pillow + OpenCV), extracts actual image metadata, and returns the Phase 1 response. |
| `app/core/config.py` | Loads `.env` settings (`APP_NAME`, `APP_VERSION`, `CORS_ORIGINS`, `MAX_UPLOAD_SIZE_MB`, etc.) with typed defaults. |
| `app/core/exceptions.py` | Defines `VisionAssistError` subclasses (`EmptyFileError`, `UnsupportedMediaTypeError`, `PayloadTooLargeError`, `InvalidImageError`) and maps them to clean JSON responses. |
| `app/schemas/response.py` | Defines `HealthResponse`, `ImageMetadata`, `AnalysisResult`, `AnalyzeResponse`, and `ErrorResponse`. |
| `app/modules/*` | Documented placeholder interfaces for Phases 2–5. |
