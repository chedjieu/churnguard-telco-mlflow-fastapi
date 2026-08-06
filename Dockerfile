# ChurnGuard inference API
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts

# Production model bundle (exported via scripts/export_model.py --from-bundled or registry)
COPY src/serving/model/production /app/model

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MODEL_URI=/app/model \
    PREDICTION_THRESHOLD=0.35 \
    OTEL_SERVICE_NAME=churnguard-inference-api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live')" || exit 1

CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
