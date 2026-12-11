"""Lazy, process-local SQLAlchemy connections and sessions."""

from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """Return the engine for the configured PostgreSQL database."""
    return create_engine(get_settings().database_url, pool_pre_ping=True)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """Return a factory for independent database sessions."""
    return sessionmaker(bind=get_engine(), expire_on_commit=False)
