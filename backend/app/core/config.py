"""Environment-backed application configuration."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """Configuration for local development and container deployments."""

    model_config = SettingsConfigDict(
        env_prefix="DOCINTEL_",
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    db_host: str = "localhost"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = Field(default="docintel", validation_alias="POSTGRES_DB")
    db_user: str = Field(default="docintel", validation_alias="POSTGRES_USER")
    db_password: SecretStr | None = Field(
        default=None, validation_alias="POSTGRES_PASSWORD"
    )
    redis_url: str = "redis://localhost:6379/0"
    storage_dir: Path = Path("data/storage")
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    review_confidence_threshold: Decimal = Field(default=Decimal("0.80"), ge=0, le=1)
    max_batch_bytes: int = Field(default=100 * 1024 * 1024, gt=0)
    max_batch_files: int = Field(default=20, ge=1, le=100)
    jwt_secret: SecretStr | None = None
    jwt_minutes: int = Field(default=60, ge=5, le=1440)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_local_only: bool = False
    classifier_model_path: Path | None = None
    receipt_model_path: Path | None = None
    ocr_profile: Literal[
        "auto", "baseline", "color", "tiles", "server-rec", "server-det", "server"
    ] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @property
    def database_url(self) -> URL:
        """Build the connection URL without interpolating database credentials."""
        password = (
            self.db_password.get_secret_value()
            if self.db_password is not None
            else None
        )
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
