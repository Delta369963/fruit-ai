# Docker support for Fruit AI
# ─── Build stage ──────────────────────────────────────────────
FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# Create required directories
RUN mkdir -p uploads static

# Expose port
EXPOSE 8000

# ─── Runtime ─────────────────────────────────────────────────
CMD ["python", "main.py", "--host", "0.0.0.0", "--port", "8000"]
