# VisionAssist API Contract

Base URL (local development): `http://127.0.0.1:8000`

Every response includes an `X-Request-ID` HTTP header for request tracing.

---

## 1. `GET /health`

Unauthenticated readiness/liveness endpoint to verify that the backend service is running. Returns only non-sensitive service metadata.

### Response (`200 OK`)

```json
{
  "status": "healthy",
  "service": "VisionAssist Backend",
  "version": "0.1.0"
}
```

---

## 2. `POST /auth/session`

Exchanges a backend pairing credential (`API_PAIRING_SECRET`) for a short-lived HMAC-SHA256 Bearer session token (`15 minutes` default). Rate-limited per client IP; responses include `Cache-Control: no-store`.

### Request (`application/json`)

```json
{
  "pairing_credential": "<runtime-pairing-credential>",
  "device_id": "optional-device-label"
}
```

### Response (`200 OK`)

```json
{
  "access_token": "<base64url-header>.<base64url-payload>.<base64url-signature>",
  "token_type": "bearer",
  "expires_in": 900
}
```

---

## 3. `POST /analyze`

Requires `Authorization: Bearer <access_token>` (checked before upload buffering or AI inference) unless explicit local `API_DEV_BYPASS_AUTH=true` is configured in `development`.

Upload an image for validation, YOLO11n object detection, PaddleOCR text recognition, Depth Anything V2 Small relative depth estimation, Phase 4 deterministic context fusion (`analysis.context`), and Phase 5 VLM scene description (`analysis.scene_description`).

> **Important:** `relative_depth` values are normalized relative scores in `[0.0, 1.0]` (`1.0` = nearest, `0.0` = farthest within that single image), **not** physical distances in metres or centimetres.

### Request

- **Content-Type:** `multipart/form-data`
- **Form field:** `file` (required)
- **Allowed MIME types:** `image/jpeg`, `image/jpg`, `image/png`, `image/webp`
- **Allowed decoded formats:** `JPEG`, `PNG`, `WEBP`
- **Maximum size:** `10 MB` (configurable via `MAX_UPLOAD_SIZE_MB`)
- **Maximum dimensions & pixels:** `8192x8192` and `25,000,000` total pixels (configurable via `MAX_IMAGE_WIDTH`, `MAX_IMAGE_HEIGHT`, `MAX_IMAGE_PIXELS`)
- **Process concurrency limit:** `1` concurrent analysis per Uvicorn worker process by default with `5.0s` wait timeout (configurable via `MAX_CONCURRENT_ANALYSES`, `ANALYSIS_QUEUE_TIMEOUT_SECONDS`)

### Success Response (`200 OK`, `status: "success"`)

```json
{
  "request_id": "ce807be118c247c290a1e680f3b031d8",
  "status": "success",
  "message": "Image analyzed successfully.",
  "image": {
    "format": "JPEG",
    "width": 810,
    "height": 1080
  },
  "analysis": {
    "objects": [
      {
        "label": "bus",
        "confidence": 0.9402,
        "bounding_box": {
          "x1": 4,
          "y1": 229,
          "x2": 796,
          "y2": 728
        },
        "relative_depth": {
          "value": 0.3614,
          "category": "middle"
        }
      },
      {
        "label": "person",
        "confidence": 0.6219,
        "bounding_box": {
          "x1": 0,
          "y1": 556,
          "x2": 69,
          "y2": 872
        },
        "relative_depth": {
          "value": 0.6765,
          "category": "near"
        }
      }
    ],
    "recognized_text": [
      {
        "text": "EMT",
        "confidence": 0.9999,
        "bounding_box": {
          "x1": 453,
          "y1": 327,
          "x2": 476,
          "y2": 338
        }
      }
    ],
    "depth": {
      "status": "success",
      "width": 810,
      "height": 1080,
      "relative_depth_range": {
        "minimum": 0.0,
        "maximum": 1.0
      },
      "summary": {
        "near_region_ratio": 0.1835,
        "middle_region_ratio": 0.3563,
        "far_region_ratio": 0.4602
      }
    },
    "context": {
      "status": "success",
      "objects": [
        {
          "object_id": "object_1",
          "label": "bus",
          "confidence": 0.9402,
          "bounding_box": { "x1": 4, "y1": 229, "x2": 796, "y2": 728 },
          "image_position": { "horizontal": "center", "vertical": "middle" },
          "relative_depth": { "score": 0.3614, "category": "middle" },
          "associated_text": [
            {
              "text": "EMT",
              "confidence": 0.9999,
              "bounding_box": { "x1": 453, "y1": 327, "x2": 476, "y2": 338 },
              "association_method": "containment",
              "association_confidence": 1.0
            }
          ]
        },
        {
          "object_id": "object_2",
          "label": "person",
          "confidence": 0.6219,
          "bounding_box": { "x1": 0, "y1": 556, "x2": 69, "y2": 872 },
          "image_position": { "horizontal": "left", "vertical": "middle" },
          "relative_depth": { "score": 0.6765, "category": "near" },
          "associated_text": []
        }
      ],
      "recognized_text": [
        {
          "text": "EMT",
          "confidence": 0.9999,
          "bounding_box": { "x1": 453, "y1": 327, "x2": 476, "y2": 338 },
          "associated_object_id": "object_1",
          "association_method": "containment",
          "association_confidence": 1.0
        }
      ],
      "relationships": [
        { "subject_id": "object_1", "relation": "overlapping", "object_id": "object_2", "evidence": { "iou": 0.0275 } },
        { "subject_id": "object_2", "relation": "left_of", "object_id": "object_1", "evidence": { "horizontal_center_delta": 0.4512 } },
        { "subject_id": "object_1", "relation": "above", "object_id": "object_2", "evidence": { "vertical_center_delta": 0.2181 } },
        { "subject_id": "object_2", "relation": "closer_than", "object_id": "object_1", "evidence": { "relative_depth_delta": 0.3151 } }
      ],
      "scene_facts": [
        "1 bus detection is present.",
        "1 person detection is present.",
        "object_1 (bus) is located in the middle center of the image frame.",
        "object_1 (bus) has a relative depth category of middle (score 0.3614).",
        "object_2 (person) is located in the middle left of the image frame.",
        "object_2 (person) has a relative depth category of near (score 0.6765).",
        "Recognized text 'EMT' is associated with object_1 (bus) via containment.",
        "Relative depth summary: 18.4% near, 35.6% middle, 46.0% far."
      ]
    },
    "scene_description": "A bus with EMT written on its side is in the center of the street, and a person is standing close by on the left."
  },
  "module_status": {
    "object_detection": {
      "status": "success",
      "error": null
    },
    "ocr": {
      "status": "success",
      "error": null
    },
    "depth_estimation": {
      "status": "success",
      "error": null
    },
    "context_fusion": {
      "status": "success",
      "error": null
    },
    "vlm": {
      "status": "success",
      "error": null
    }
  },
  "timings_ms": {
    "object_detection_ms": 153.25,
    "ocr_ms": 9769.17,
    "depth_estimation_ms": 1480.67,
    "depth_postprocess_ms": 19.59,
    "object_depth_association_ms": 2.62,
    "context_fusion_ms": 0.45,
    "vlm_ms": 6735.76,
    "total_analysis_ms": 18162.5
  }
}
```

### Nullable Response Fields

Clients (such as Flutter) must handle these nullable fields in `AnalyzeResponse`:
- `analysis.objects[].relative_depth`: `RelativeDepthEstimate | null` (`null` when depth estimation fails or the bounding box yields no valid depth pixels)
- `analysis.depth`: `DepthAnalysis | null` (`null` when `depth_estimation` fails)
- `analysis.context`: `ContextFusionResult | null` (`null` when `context_fusion` fails)
- `analysis.context.objects[].image_position`: `ImagePosition | null` (`null` if an object bounding box is invalid/outside frame)
- `analysis.context.objects[].relative_depth`: `FusedRelativeDepth | null`
- `analysis.context.recognized_text[].associated_object_id`, `association_method`, `association_confidence`: `null` when text is unassociated
- `analysis.scene_description`: `string | null` (`null` when `vlm` is disabled or fails)
- `module_status.<module>.error`: `string | null` (sanitized message on `"error"`, otherwise `null`)
- `timings_ms.*_ms`: `float | null` (`null` when the corresponding stage did not run or failed before producing timing; `total_analysis_ms` is always non-null)
- `ErrorResponse.request_id`: `string | null`

### Overall Status & Partial / Complete Failure Behavior (`200 OK`)

`POST /analyze` always returns HTTP `200 OK` once an uploaded image passes input validation (`AnalyzeResponse`), tracking five modules in `module_status`:
`object_detection`, `ocr`, `depth_estimation`, `context_fusion`, and `vlm`.

Each module reports `status: "success" | "disabled" | "error"`. Disabled modules (such as `vlm` when `VLM_ENABLED=false`) are excluded when computing the overall `status`:
- **`status: "success"` (`200 OK`):** Every active (non-disabled) module succeeded.
- **`status: "partial_success"` (`200 OK`):** At least one active module succeeded and at least one active module failed. Surviving upstream results are preserved and failed modules report a sanitized error in `module_status.<module>.error`. For example:
  - If `object_detection` fails: `analysis.objects` is `[]`, while `recognized_text`, `depth`, `context`, and `scene_description` still run.
  - If `depth_estimation` fails: `analysis.depth` is `null` and each detected object's `relative_depth` is `null`, while `objects` and `recognized_text` are preserved.
  - If `context_fusion` fails: `analysis.context` is `null`, while `objects`, `recognized_text`, `depth`, and `vlm` (with unavailable context) are still processed.
  - If `vlm` fails or times out: `analysis.scene_description` is `null`, while all upstream CV, OCR, depth, and context outputs are preserved.
- **`status: "error"` (`200 OK`):** All active modules (`object_detection`, `ocr`, `depth_estimation`, `context_fusion`, and `vlm` if enabled) failed. The endpoint does not crash or falsely report `"success"`; every active entry in `module_status` is marked `"error"`.

### Input Validation & Capacity Error Responses (`4xx` / `5xx`)

All handled input-validation and capacity errors return a standardized `ErrorResponse` JSON payload without exposing internal filesystem paths or secrets:

```json
{
  "request_id": "a1b2c3d4e5f6...",
  "status": "error",
  "error_code": "invalid_image",
  "message": "Uploaded file is corrupted or not a valid image."
}
```

| HTTP Status | `error_code` | Condition |
| :--- | :--- | :--- |
| `400 Bad Request` | `empty_file` | Uploaded file is 0 bytes. |
| `400 Bad Request` | `invalid_image` | Uploaded bytes cannot be decoded as a valid image. |
| `400 Bad Request` | `image_dimensions_exceeded` | Image width, height, or pixel count exceeds `MAX_IMAGE_WIDTH`, `MAX_IMAGE_HEIGHT`, or `MAX_IMAGE_PIXELS`. |
| `401 Unauthorized` | `unauthorized` | Missing, malformed, invalid, or expired Bearer token (`POST /analyze`) or invalid pairing credential (`POST /auth/session`). Includes `WWW-Authenticate: Bearer`. |
| `413 Content Too Large` | `payload_too_large` | Upload exceeds `MAX_UPLOAD_SIZE_MB`. |
| `415 Unsupported Media Type` | `unsupported_media_type` | Declared content type or decoded image format is not JPEG/PNG/WebP. |
| `422 Unprocessable Content` | `validation_error` | Request body or form fields fail validation (for example, `POST /analyze` without a `file` field, or `POST /auth/session` without `pairing_credential`). |
| `429 Too Many Requests` | `rate_limit_exceeded` | Rate limit exceeded on `POST /auth/session`. Includes `Retry-After` header. |
| `500 Internal Server Error` | `internal_server_error` | Unhandled server error. |
| `503 Service Unavailable` | `service_busy` | Process-local concurrent analysis capacity (`MAX_CONCURRENT_ANALYSES`) is busy beyond `ANALYSIS_QUEUE_TIMEOUT_SECONDS`. |
