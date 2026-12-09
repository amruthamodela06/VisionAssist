# VisionAssist API Contract (Phase 1)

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

Upload an image for validation and scene analysis. In Phase 1, the backend validates the image, extracts actual image metadata, and returns a placeholder `analysis` object.

### Request

- **Content-Type:** `multipart/form-data`
- **Form field:** `file` (required)
- **Allowed MIME types:** `image/jpeg`, `image/jpg`, `image/png`, `image/webp`
- **Allowed decoded formats:** `JPEG`, `PNG`, `WEBP`
- **Maximum size:** `10 MB` (configurable via `MAX_UPLOAD_SIZE_MB`)

### Success Response (`200 OK`)

```json
{
  "request_id": "a1b2c3d4e5f6...",
  "status": "success",
  "message": "Image received successfully. AI processing will be added in subsequent phases.",
  "image": {
    "format": "JPEG",
    "width": 1280,
    "height": 720
  },
  "analysis": {
    "objects": [],
    "recognized_text": [],
    "depth": null,
    "scene_description": null
  }
}
```

### Error Responses

All handled errors return a standardized JSON payload without exposing internal filesystem paths or secrets:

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
