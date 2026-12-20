FROM python:3.11-slim

# false = image ringan (mode API), true = ikut pasang Whisper lokal
ARG INSTALL_LOCAL_STT=false
# true = ikut pasang library CUDA 12 (cuBLAS + cuDNN 9) agar Whisper bisa jalan di GPU NVIDIA
ARG INSTALL_GPU=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

WORKDIR /app

# ffmpeg untuk membaca & mengompres berbagai format audio/video
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-local.txt requirements-gpu.txt ./
RUN pip install -r requirements.txt \
    && if [ "$INSTALL_LOCAL_STT" = "true" ]; then pip install -r requirements-local.txt; fi \
    && if [ "$INSTALL_GPU" = "true" ]; then pip install -r requirements-gpu.txt; fi

COPY . .

RUN useradd -m appuser && mkdir -p /models && chown -R appuser /app /models
USER appuser

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
