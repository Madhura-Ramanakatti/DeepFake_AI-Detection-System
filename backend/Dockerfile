FROM python:3.13-slim

WORKDIR /app

# OpenCV runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch + lightweight serving dependencies
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 \
    torchvision==0.21.0 \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.30.0" \
    pydantic>=2.9.0 \
    python-multipart>=0.0.12 \
    pillow>=11.0.0 \
    opencv-python-headless>=4.10.0 \
    numpy>=2.0.0

COPY backend /app/backend
# Place/mount your local checkpoints at runtime or copy before image build:
#   models/checkpoints/convnext_handwriting.pt
#   models/experiments/signature_v2/best_signature_v2.pt
RUN mkdir -p /app/models/checkpoints /app/models/experiments/signature_v2

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
