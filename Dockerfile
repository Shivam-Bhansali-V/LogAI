FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LLM_PROVIDER=none

COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY tests ./tests
COPY data/raw/loghub_2k ./data/raw/loghub_2k
COPY data/raw/bgl/BGL_2k.log ./data/raw/bgl/BGL_2k.log
COPY data/raw/hdfs/HDFS_2k.log ./data/raw/hdfs/HDFS_2k.log
COPY docker/entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh && mkdir -p /data/input /data/output data/processed data/cache

EXPOSE 8000 8501
ENTRYPOINT ["/entrypoint.sh"]
CMD ["serve"]
