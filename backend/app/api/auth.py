"""Local user registration and JWT token issuance."""

from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr, StringConstraints
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import AppSettings, DbSession, jwt_secret
from app.core.security import hash_password, issue_token, verify_password
from app.db.models import User

router = APIRouter(prefix="/auth", tags=["auth"])


class Credentials(BaseModel):
    """Credentials used to register or sign in."""

    email: EmailStr
    password: Annotated[str, StringConstraints(min_length=10, max_length=256)]


class AccessToken(BaseModel):
    """Bearer credentials returned to the client."""

    access_token: str
    token_type: str = "bearer"


def _token(user: User, settings: AppSettings) -> AccessToken:
    return AccessToken(
        access_token=issue_token(user.id, jwt_secret(settings), settings.jwt_minutes)
    )


@router.post("/register", status_code=201)
def register(
    payload: Credentials, session: DbSession, settings: AppSettings
) -> AccessToken:
    """Create a local account with an Argon2 password hash."""
    user = User(
        email=payload.email.casefold(), password_hash=hash_password(payload.password)
    )
    session.add(user)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(409, "An account with this email already exists") from exc
    return _token(user, settings)


@router.post("/token")
def login(
    payload: Credentials, session: DbSession, settings: AppSettings
) -> AccessToken:
    """Sign in to a local account."""
    user = session.scalar(select(User).where(User.email == payload.email.casefold()))
    if (
        not verify_password(payload.password, user.password_hash if user else None)
        or user is None
    ):
        raise HTTPException(401, "Invalid email or password")
    return _token(user, settings)
