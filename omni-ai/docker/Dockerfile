# One image for both services (backend + frontend); docker-compose picks the command.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# libs needed by onnxruntime / OCR image handling
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY documents ./documents
COPY evaluation ./evaluation
COPY .streamlit ./.streamlit

# run as a non-root user (security best practice)
RUN useradd -m omni && mkdir -p /app/data && chown -R omni /app
USER omni

EXPOSE 8000 8501
WORKDIR /app/backend
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
