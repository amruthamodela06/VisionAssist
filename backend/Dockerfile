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

# Minimal Linux system libraries for OpenCV, PyTorch CPU, and PaddlePaddle CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install the exact versions in requirements.lock (see scripts/update_requirements_lock.sh).
# The lock pins CPU-only torch/torchvision (+cpu builds), which exist only on the
# PyTorch CPU index, so Ultralytics can never pull CUDA wheels.
COPY requirements.lock ./requirements.lock
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.lock \
        --extra-index-url https://download.pytorch.org/whl/cpu \
    && pip check

# Copy backend source code (weights and .env are excluded via .dockerignore)
COPY app ./app
COPY tests ./tests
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

# Exactly one worker: each worker would load its own copy of every model and
# apply MAX_CONCURRENT_ANALYSES independently. The explicit flag also overrides
# any WEB_CONCURRENCY value passed to the container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
