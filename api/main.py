# api/main.py
from fastapi import FastAPI
from api.auth.router import router as auth_router
from api.scans.router import router as scans_router


def create_app() -> FastAPI:
    app = FastAPI(title="Cancer Detection AI API", version="0.1.0")
    app.include_router(auth_router)
    app.include_router(scans_router)
    return app


app = create_app()
