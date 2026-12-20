# VisionAssist Backend Architecture

This document describes the modular backend architecture across **Phase 1** (foundation), **Phase 2** (CPU object detection and OCR), **Phase 3** (CPU monocular depth estimation and object-depth association), **Phase 4** (deterministic context fusion), and **Phase 5** (provider-independent VLM scene description), plus a short overview of the **Phase 6** Flutter Android client (milestones M1–M5) at the end.

## Design Principles

- **Separation of Concerns:** HTTP routing, request orchestration, configuration, schemas, and AI modules live in distinct packages.
- **Modular AI Pipeline:** Each computer vision capability lives behind its own class and interface so modules can be developed, swapped, and unit-tested independently.
- **Reusable CPU Models:** `ObjectDetector`, `TextRecognizer`, and `DepthEstimator` are instantiated once per application (`create_app`), initialized once (lazily on first use or eagerly via `lifespan` when `EAGER_LOAD_MODELS=true`), and reused across all requests.
- **Graceful Degradation:** If any module fails during inference or initialization, the failure is logged internally with `request_id` and isolated via `module_status`, without crashing the request or leaking internal paths/tracebacks.
- **Fail-Safe & Stateless:** Uploaded images are decoded and analyzed in memory, never written permanently to disk (unless `DEPTH_DEBUG_VISUALIZATION=true` is explicitly enabled), and never trusted by filename.

## Backend Layers

```text
HTTP Request
   │
   ▼
app/main.py            (App factory, lifespan security/preload, CORS, X-Request-ID, Bearer auth gate, JSON logging, exception handlers)
   │
   ▼
app/api/routes.py      (FastAPI endpoints: GET /health, POST /auth/session, POST /analyze; bounded chunked upload reading)
   │
   ▼
app/services/analysis_service.py  (Validation + sequential CPU pipeline + object-depth association + timings)
   │
   ├──► app/core/config.py        (Environment-backed Settings; CPU-only & fail-closed security validation)
   ├──► app/core/auth.py          (HMAC-SHA256 session tokens, constant-time pairing verification, rate limiter)
   ├──► app/core/concurrency.py   (Per-worker /analyze concurrency limiter → 503 service_busy)
   ├──► app/core/exceptions.py    (Domain exceptions & standardized JSON error responses)
   ├──► app/schemas/response.py   (Pydantic response contracts, module_status, timings_ms)
   └──► app/modules/              (AI pipeline components)
          ├── object_detection.py (Phase 2: Ultralytics YOLO11n on CPU)
          ├── ocr.py              (Phase 2: PaddleOCR 3.x on CPU)
          ├── depth_estimation.py (Phase 3: Depth Anything V2 Small on CPU + normalization + box association)
          ├── context_fusion.py   (Phase 4: Deterministic object positioning, OCR association, spatial relations & scene facts)
          └── vlm.py              (Phase 5: BaseVLMProvider abstraction + OllamaVLMProvider)
app/services/vlm_service.py     (Phase 5: Context serialization, accessibility prompt, output validation)
```

## Module Responsibilities

| Path | Responsibility |
| :--- | :--- |
| `app/main.py` | Creates the FastAPI app (`create_app`), enforces fail-closed startup security checks and preloads when configured, gates `POST /analyze` via HTTP Bearer middleware before multipart buffering, configures structured JSON logging (never logging tokens/secrets), `X-Request-ID`, CORS, and exception handlers. |
| `app/api/routes.py` | Defines `GET /health`, `POST /auth/session` (rate-limited credential exchange), and `POST /analyze` (bounded 1 MiB chunked reading + `AnalysisConcurrencyLimiter` + `run_in_threadpool`). |
| `app/core/auth.py` | Issues and verifies short-lived HMAC-SHA256 Bearer session tokens (`exp`, `iss`, `aud`, `jti`, constant-time signature checks) and enforces per-IP sliding-window rate limiting on `/auth/session`. |
| `app/core/concurrency.py` | Implements `AnalysisConcurrencyLimiter` (`asyncio.Semaphore` + configurable wait timeout) to bound per-worker CPU/RAM usage. |
| `app/services/analysis_service.py` | Validates MIME type, payload size, image dimensions/pixel limits (pre-decode), and decoded integrity (Pillow + OpenCV), runs `ObjectDetector`, `TextRecognizer`, `DepthEstimator`, `ContextFusion`, and `VLMService` sequentially, handles per-module failures gracefully with sanitized messages, and measures `timings_ms` via `time.perf_counter()`. |
| `app/modules/object_detection.py` | Implements `ObjectDetector` using Ultralytics YOLO11n (`yolo11n.pt`) on CPU (`device="cpu"`), with thread-safe one-time loading, configurable confidence threshold, and pixel-clamped bounding boxes. |
| `app/modules/ocr.py` | Implements `TextRecognizer` using PaddleOCR 3.x (`PaddleOCR.predict`) on CPU (`device="cpu"`, `enable_mkldnn=False`), with thread-safe one-time initialization and normalized text/confidence/bounding-box output. |
| `app/modules/depth_estimation.py` | Implements `DepthEstimator` using `depth-anything/Depth-Anything-V2-Small-hf` on CPU (`eval()`, `torch.no_grad()`), bicubic interpolation to original image dimensions, percentile-based `[0.0, 1.0]` normalization (`1.0` = nearest, `0.0` = farthest), region summaries, and `associate_objects_with_depth()` using central bounding-box medians. |
| `app/modules/context_fusion.py` | Implements `ContextFusion` to deterministically combine detections, OCR text regions, and relative depth into image-frame positions, geometrically supported OCR-to-object associations, canonical pairwise spatial/depth relationships, and evidence-grounded scene facts. |
| `app/modules/vlm.py` | Defines `BaseVLMProvider` and `OllamaVLMProvider` (reusable `httpx.Client`, Base64 image encoding, `/api/chat` transport, timeout and error mapping). |
| `app/services/vlm_service.py` | Implements `VLMService` to serialize Phase 4 context compactly, build grounded TTS-ready accessibility prompts, and validate/clean generated descriptions. |
| `app/core/config.py` | Loads `.env` settings via `python-dotenv`, validates CPU-only constraints (`yolo_device`, `ocr_device`, `depth_device == "cpu"`), and configures upload/dimension limits and process-local concurrency. |
| `app/core/exceptions.py` | Defines HTTP validation/capacity errors (`ImageDimensionsExceededError`, `ServiceBusyError`, etc.) and module exceptions (`ObjectDetectionError`, `OCRError`, `DepthEstimationError`, `ContextFusionError`, `VLMError`). |
| `app/schemas/response.py` | Defines `HealthResponse`, `AuthSessionRequest`, `AuthSessionResponse`, `ImageMetadata`, `BoundingBox`, `RelativeDepthEstimate`, `DetectedObject`, `RecognizedText`, `DepthAnalysis`, Phase 4 context models (`ImagePosition`, `FusedRelativeDepth`, `AssociatedTextItem`, `FusedObject`, `FusedRecognizedText`, `SpatialRelationship`, `ContextFusionResult`), `AnalysisResult`, `ModuleStatusSummary`, `TimingsMetadata`, `AnalyzeResponse`, and `ErrorResponse`. |

## Flutter Android Client (Phase 6)

The client lives in [`frontend/vision_assist_app`](../frontend/vision_assist_app/README.md) (Flutter, Riverpod, GoRouter, Dio) and talks to the backend only through `GET /health`, `POST /auth/session`, and `POST /analyze` as specified in [api_contract.md](api_contract.md).

| Path | Responsibility |
| :--- | :--- |
| `lib/app/` | Root widget, GoRouter routes (`/`, `/onboarding`, `/camera`, `/gallery`, `/live-assistance`, `/analysis`, `/history`, `/settings`), and app-wide providers. |
| `lib/core/` | Backend URL configuration, Dio client, typed API exceptions, theme, routes, and spacing constants. |
| `lib/features/auth/` | Exchanges the runtime pairing credential for short-lived Bearer tokens; the credential is stored with the Android Keystore (never bundled in the APK). |
| `lib/features/image_acquisition/` | Camera capture and gallery picking with permission handling, image validation, and user-cancellable uploads. |
| `lib/features/analysis/` | `AnalysisRepository` (Dio), results screen, scene summary, and text-to-speech playback. |
| `lib/features/live_assistance/` | Periodic camera-frame sampling (default every `15s`), live analysis, and spoken updates (see [live_assistance_performance.md](live_assistance_performance.md)). |
| `lib/features/history/` | Bounded local analysis history with persisted images. |
| `lib/features/onboarding/`, `lib/features/settings/` | First-run guide; speech, theme, live-capture, and backend pairing settings. |
| `lib/shared/` | Dart models mirroring the API contract and reusable accessible widgets. |
