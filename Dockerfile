FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY mocks ./mocks
COPY web ./web
COPY config ./config
COPY scripts ./scripts
COPY data/seeds ./data/seeds

ENV MODE=demo \
    DOCUMENT_ORIGINALS=off \
    DATA_DIR=/app/data \
    LOG_DIR=/app/logs

EXPOSE 8000

CMD ["sh", "-c", "python -m scripts.import_v6 && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
