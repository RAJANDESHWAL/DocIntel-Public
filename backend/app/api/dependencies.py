"""Shared request dependencies for settings, database sessions and user identity."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import token_subject
from app.db.models import User
from app.db.session import get_session_factory

_bearer = HTTPBearer(auto_error=False)


def open_session() -> Iterator[Session]:
    """Open and close a database session for the request."""
    with get_session_factory()() as session:
        yield session


DbSession = Annotated[Session, Depends(open_session)]
AppSettings = Annotated[Settings, Depends(get_settings)]


def jwt_secret(settings: Settings) -> str:
    """Read the required signing secret from local configuration."""
    secret = settings.jwt_secret
    if secret is None or len(secret.get_secret_value().encode()) < 32:
        raise RuntimeError("Set DOCINTEL_JWT_SECRET to at least 32 bytes")
    return secret.get_secret_value()


def current_user(
    token: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    session: DbSession,
    settings: AppSettings,
) -> User:
    """Authenticate a bearer token and retrieve its user."""
    error = HTTPException(
        401, "Invalid or expired credentials", headers={"WWW-Authenticate": "Bearer"}
    )
    if token is None:
        raise error
    try:
        user_id = token_subject(token.credentials, jwt_secret(settings))
    except (InvalidTokenError, ValueError) as exc:
        raise error from exc
    user = session.get(User, user_id)
    if user is None:
        raise error
    return user


CurrentUser = Annotated[User, Depends(current_user)]
