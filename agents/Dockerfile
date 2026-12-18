FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy scipy
RUN pip install --no-cache-dir celery[redis] redis minio pydantic nibabel \
    scikit-learn xgboost pyradiomics SimpleITK httpx
RUN pip install --no-cache-dir langgraph anthropic
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers langchain-text-splitters pyyaml psycopg[binary]
RUN pip install --no-cache-dir pytest pytest-asyncio pydantic-settings
ENV PYTHONPATH=/app
COPY . .
CMD ["celery", "-A", "agents.celery_app.app", "worker", "--loglevel=info", "--concurrency=4"]
