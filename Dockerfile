# Dockerfile
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System deps (LightGBM & friends need libgomp1; build-essential helps with wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc g++ libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy app code (will be overridden by bind mount in compose)
COPY . .

EXPOSE 8501

# Default command (compose can override)
CMD ["/bin/sh","-lc","exec streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.fileWatcherType none --browser.gatherUsageStats false"]