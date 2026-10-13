# syntax=docker/dockerfile:1
# =============================================================================
# Stage 1: Base image with Python dependencies
# =============================================================================
FROM python:3.11-slim AS base

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy dataset, training script, ONNX model, and source packages
COPY train_model.py .
COPY model_meta.json .
COPY apcp_model.onnx .
COPY apcp_rdma_synthetic_dataset.csv .
COPY app/ ./app/
COPY frontend/ ./frontend/
COPY tests/ ./tests/

# =============================================================================
# Stage 2: FastAPI Backend
# =============================================================================
FROM base AS backend

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/readyz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# =============================================================================
# Stage 3: Streamlit Frontend
# =============================================================================
FROM base AS frontend

ENV PYTHONUNBUFFERED=1
ENV BACKEND_URL=http://apcp-service:8000
EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
