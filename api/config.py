# api/config.py
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://cancerapp:changeme@localhost:5432/cancerdb"
    redis_url: str = "redis://localhost:6379/0"
    minio_endpoint: str = "localhost:9000"
    minio_root_user: str = "minioadmin"
    minio_root_password: str = "minioadmin123"
    minio_secure: bool = False
    minio_bucket_raw: str = "raw-dicoms"
    minio_bucket_preprocessed: str = "preprocessed"
    minio_bucket_masks: str = "segmentation-masks"
    minio_bucket_reports: str = "reports"
    jwt_algorithm: str = "RS256"
    jwt_access_expire_minutes: int = 15
    jwt_refresh_expire_days: int = 7
    anthropic_api_key: str = ""
    mlflow_tracking_uri: str = "http://localhost:5000"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # psycopg (sync) DSN for rag module — derived from the async database_url
    rag_db_dsn: str = "postgresql://cancerapp:changeme@db:5432/cancerdb"

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
