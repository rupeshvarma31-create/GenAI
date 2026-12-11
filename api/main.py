# api/main.py
from fastapi import FastAPI
from api.auth.router import router as auth_router


def create_app() -> FastAPI:
    app = FastAPI(title="Cancer Detection AI API", version="0.1.0")
    app.include_router(auth_router)
    return app


app = create_app()
