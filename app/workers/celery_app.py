"""Celery wiring (RabbitMQ broker, Redis result backend)."""

from __future__ import annotations

from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "retrieval",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_acks_late=True,               # re-deliver if a worker dies mid-task
    worker_prefetch_multiplier=1,      # fair dispatch for long ingestion jobs
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_time_limit=600,
    task_soft_time_limit=540,
)
