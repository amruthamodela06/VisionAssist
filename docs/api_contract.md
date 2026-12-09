# VisionAssist API Contract (Phase 2)

Base URL (local development): `http://127.0.0.1:8000`

Every response includes an `X-Request-ID` HTTP header for request tracing.

---

## 1. `GET /health`

Verify that the backend service is running.

### Response (`200 OK`)

```json
{
  "status": "healthy",
  "service": "VisionAssist Backend",
  "version": "0.1.0"
}
```

---

## 2. `POST /analyze`

Upload an image for validation, YOLO11n object detection, and PaddleOCR text recognition on CPU. `depth` and `scene_description` remain `null` until Phases 3–5.

### Request

- **Content-Type:** `multipart/form-data`
- **Form field:** `file` (required)
- **Allowed MIME types:** `image/jpeg`, `image/jpg`, `image/png`, `image/webp`
- **Allowed decoded formats:** `JPEG`, `PNG`, `WEBP`
- **Maximum size:** `10 MB` (configurable via `MAX_UPLOAD_SIZE_MB`)

### Success Response (`200 OK`, `status: "success"`)

```json
{
  "request_id": "210d20dcf6484874a430434e7fb297c4",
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
    "depth": null,
    "scene_description": null
  },
  "module_status": {
    "object_detection": {
      "status": "success",
      "error": null
    },
    "ocr": {
      "status": "success",
      "error": null
    }
  },
  "timings_ms": {
    "object_detection_ms": 75.79,
    "ocr_ms": 17936.54,
    "total_analysis_ms": 18024.86
  }
}
```

### Partial Failure Response (`200 OK`, `status: "partial_success"`)

If one AI module fails while the other succeeds, the surviving module's results are returned alongside a sanitized error in `module_status`:

```json
{
  "request_id": "a1b2c3d4e5f6...",
  "status": "partial_success",
  "message": "Image analyzed with partial results; one AI module failed.",
  "image": {
    "format": "JPEG",
    "width": 320,
    "height": 240
  },
  "analysis": {
    "objects": [],
    "recognized_text": [
      {
        "text": "OPEN",
        "confidence": 0.95,
        "bounding_box": {
          "x1": 20,
          "y1": 30,
          "x2": 120,
          "y2": 70
        }
      }
    ],
    "depth": null,
    "scene_description": null
  },
  "module_status": {
    "object_detection": {
      "status": "error",
      "error": "Object detection module failed during processing."
    },
    "ocr": {
      "status": "success",
      "error": null
    }
  },
  "timings_ms": {
    "object_detection_ms": 4.12,
    "ocr_ms": 6200.5,
    "total_analysis_ms": 6210.3
  }
}
```

### Complete Module Failure Response (`200 OK`, `status: "error"`)

If both AI modules fail, the endpoint does not crash or report `"success"`; it returns `status: "error"` with both `module_status` entries marked `"error"`.

### Input Validation & Server Error Responses (`4xx` / `5xx`)

All handled input-validation errors return a standardized JSON payload without exposing internal filesystem paths or secrets:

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
| `413 Content Too Large` | `payload_too_large` | Upload exceeds `MAX_UPLOAD_SIZE_MB`. |
| `415 Unsupported Media Type` | `unsupported_media_type` | Declared content type or decoded image format is not JPEG/PNG/WebP. |
| `500 Internal Server Error` | `internal_server_error` | Unhandled server error. |
