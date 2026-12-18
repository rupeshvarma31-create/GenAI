from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from api.auth.router import router as auth_router
from api.scans.router import router as scans_router
from api.rag.router import router as rag_router
from api.middleware.rate_limit import limiter


def create_app() -> FastAPI:
    app = FastAPI(title="Cancer Detection AI API", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.include_router(auth_router)
    app.include_router(scans_router)
    app.include_router(rag_router)
    return app


app = create_app()
