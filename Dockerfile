FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY core ./core
COPY tools ./tools
COPY api ./api

# Run as a non-root user; output/ is where the agent may write files.
RUN useradd -m app && mkdir -p output && chown -R app /app
USER app

EXPOSE 8000
# Render sets $PORT; default to 8000 locally.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]