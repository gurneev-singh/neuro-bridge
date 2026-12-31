FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# OpenMP runtime needed by PyTorch / ONNX Runtime CPU wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the image compact, then neuro-bridge deps
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY neuro_bridge ./neuro_bridge

RUN pip install --no-deps -e . && \
    pip install "numpy>=1.26,<2.3" "scipy>=1.12" "mne>=1.7" "scikit-learn>=1.4" \
                "pyriemann>=0.6" "onnx>=1.16" "onnxruntime>=1.17" \
                "fastapi>=0.111" "uvicorn[standard]>=0.30" "websockets>=12.0" "pydantic>=2.7"

EXPOSE 8080 9000/udp

CMD ["python", "-m", "neuro_bridge.server", "--host", "0.0.0.0", "--port", "8080"]
