# ── Base image ─────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ── Set working directory ──────────────────────────────────────────────────
WORKDIR /app

# ── Install system dependencies ────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Install Python dependencies ────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ─────────────────────────────────────────────────────
COPY api/     ./api/
COPY models/  ./models/
COPY scripts/ ./scripts/

# ── Expose port ────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Start the API ──────────────────────────────────────────────────────────
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]