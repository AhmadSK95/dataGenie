FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for PDF processing and Arrow
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libmagic1 \
    poppler-utils \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency files
COPY pyproject.toml .

# Install Python dependencies
RUN uv pip install --system -e ".[dev]"

# Copy source code
COPY . .

# Create data directories
RUN mkdir -p data/datasets data/sessions data/exports

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
