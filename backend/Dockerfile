# CPU-only Python 3.11 runtime for VisionAssist backend (Phase 2)
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    PADDLE_PDX_CACHE_HOME=/root/.paddlex \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

# Minimal Linux system libraries for OpenCV, PyTorch CPU, and PaddlePaddle CPU.
# libgl1/libglib2.0-0: required by the non-headless OpenCV wheels that ultralytics
#   (opencv-python) and paddleocr -> paddlex (pinned opencv-contrib-python) depend on.
# libgomp1: OpenMP runtime for PyTorch/PaddlePaddle CPU.
# The X11 libs libsm6/libxext6/libxrender1 are not needed by current OpenCV wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch and TorchVision first so Ultralytics does not pull CUDA wheels
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir \
        "torch>=2.5.0,<3.0.0" \
        "torchvision>=0.20.0,<1.0.0" \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy backend source code only (weights, .env files, tests and dev tooling are
# excluded; run pytest locally with requirements-dev.txt)
COPY app ./app
COPY .env.example ./.env.example
COPY outputs/.gitkeep ./outputs/.gitkeep

# Runtime cache paths for the unprivileged application user.
ENV HOME=/home/appuser \
    PADDLE_PDX_CACHE_HOME=/home/appuser/.paddlex \
    HF_HOME=/home/appuser/.cache/huggingface

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --create-home \
        --shell /usr/sbin/nologin appuser \
    && mkdir -p /models "$PADDLE_PDX_CACHE_HOME" "$HF_HOME" \
        /tmp/ultralytics /app/outputs \
    && chown -R appuser:appuser /models /home/appuser \
        /tmp/ultralytics /app/outputs

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
