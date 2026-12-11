# VisionAssist API Contract (Phase 5)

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

Upload an image for validation, YOLO11n object detection, PaddleOCR text recognition, Depth Anything V2 Small relative depth estimation, Phase 4 deterministic context fusion (`analysis.context`), and Phase 5 VLM scene description (`analysis.scene_description`).

> **Important:** `relative_depth` values are normalized relative scores in `[0.0, 1.0]` (`1.0` = nearest, `0.0` = farthest within that single image), **not** physical distances in metres or centimetres.

### Request

- **Content-Type:** `multipart/form-data`
- **Form field:** `file` (required)
- **Allowed MIME types:** `image/jpeg`, `image/jpg`, `image/png`, `image/webp`
- **Allowed decoded formats:** `JPEG`, `PNG`, `WEBP`
- **Maximum size:** `10 MB` (configurable via `MAX_UPLOAD_SIZE_MB`)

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
          "associated_text": []
        }
      ],
      "recognized_text": [],
      "relationships": [],
      "scene_facts": [
        "1 bus detection is present.",
        "object_1 (bus) is located in the middle center of the image frame."
      ]
    },
    "scene_description": "An electric transit bus is parked in the center of the street with EMT MADRID visible on its side, and four people are nearby.",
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

### Partial Failure Response (`200 OK`, `status: "partial_success"`)

If one or two AI modules fail, surviving module results are preserved and failed modules report a sanitized error in `module_status`:
- If `object_detection` fails: `analysis.objects` is `[]`, while `recognized_text` and `depth` are still returned.
- If `depth_estimation` fails: `analysis.depth` is `null` and each detected object's `relative_depth` is `null`, while `objects` and `recognized_text` are preserved.

### Complete Module Failure Response (`200 OK`, `status: "error"`)

If all three AI modules fail, the endpoint does not crash or report `"success"`; it returns `status: "error"` with all three `module_status` entries marked `"error"`.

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
