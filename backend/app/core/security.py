"""Password hashes and signed access tokens."""

from datetime import UTC, datetime, timedelta
from functools import lru_cache
from uuid import UUID

import jwt
from pwdlib import PasswordHash

ISSUER = "docintel"
ALGORITHM = "HS256"
passwords = PasswordHash.recommended()


@lru_cache
def _dummy_hash() -> str:
    return passwords.hash("docintel-unused-password")


def hash_password(password: str) -> str:
    """Create an Argon2 password hash."""
    return passwords.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    """Verify a password, doing equivalent work for an unknown account."""
    valid = passwords.verify(password, password_hash or _dummy_hash())
    return password_hash is not None and valid


def issue_token(user_id: UUID, secret: str, lifetime_minutes: int) -> str:
    """Issue a short-lived bearer token for a user."""
    now = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": str(user_id),
            "iss": ISSUER,
            "iat": now,
            "exp": now + timedelta(minutes=lifetime_minutes),
        },
        secret,
        algorithm=ALGORITHM,
    )


def token_subject(token: str, secret: str) -> UUID:
    """Verify the signature, issuer and expiry before reading the subject."""
    claims = jwt.decode(
        token,
        secret,
        algorithms=[ALGORITHM],
        issuer=ISSUER,
        options={"require": ["sub", "iss", "iat", "exp"]},
    )
    return UUID(claims["sub"])
