"""FastAPI entry point for the local DocIntel service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api import auth, documents, exports
from app.api.dependencies import DbSession, jwt_secret
from app.api.limits import UploadLimitMiddleware
from app.core.config import get_settings
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    """Create the API and configure middleware and route handlers."""
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        jwt_secret(settings)
        yield

    api = FastAPI(title="DocIntel", version="0.1.0", lifespan=lifespan)
    # Reserve room for multipart metadata beyond the allowed file payload.
    api.add_middleware(
        UploadLimitMiddleware, max_body_bytes=settings.max_batch_bytes + 1024 * 1024
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition"],
    )
    api.include_router(auth.router)
    api.include_router(documents.router)
    api.include_router(exports.router)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Report invalid input without echoing values such as passwords."""
        errors = [
            {key: error[key] for key in ("type", "loc", "msg")}
            for error in exc.errors()
        ]
        return JSONResponse({"detail": errors}, status_code=422)

    @api.get("/health", tags=["system"])
    def health(session: DbSession) -> dict[str, str]:
        """Verify that the API can connect to its database."""
        session.execute(text("SELECT 1"))
        return {"status": "ok"}

    return api


app = create_app()
