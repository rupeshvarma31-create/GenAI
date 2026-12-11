FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir celery[redis] redis minio pydantic numpy nibabel \
    scipy scikit-learn xgboost pyradiomics SimpleITK httpx
COPY . .
CMD ["celery", "-A", "agents.celery_app.app", "worker", "--loglevel=info", "--concurrency=4"]
