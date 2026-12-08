FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY data ./data

EXPOSE 8000

CMD ["uvicorn", "logpulse.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
