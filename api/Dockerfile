FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install --no-cache-dir fastapi uvicorn[standard] sqlalchemy[asyncio] asyncpg \
    alembic "pydantic[email]" pydantic-settings python-jose[cryptography] passlib[bcrypt] \
    celery[redis] redis minio slowapi pydicom SimpleITK python-multipart httpx email-validator
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers langchain langgraph psycopg[binary] pytest pytest-asyncio aiosqlite
RUN pip install --no-cache-dir anthropic
COPY . .
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
