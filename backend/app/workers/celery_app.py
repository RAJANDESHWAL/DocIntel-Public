"""Celery configuration for the Redis-backed processing worker."""

from celery import Celery
from celery.signals import setup_logging

from app.core.config import get_settings
from app.core.logging import configure_logging

settings = get_settings()
celery = Celery("docintel", broker=settings.redis_url, include=["app.workers.tasks"])
celery.conf.update(
    task_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    task_soft_time_limit=1500,
    task_time_limit=1800,
    beat_schedule={
        "poll-document-jobs": {
            "task": "docintel.process_pending",
            "schedule": 4.0,
            "options": {"expires": 12},
        }
    },
)


@setup_logging.connect
def setup_worker_logging(**_kwargs: object) -> None:
    """Use the same structured logging format as the API."""
    configure_logging(settings.log_level)
