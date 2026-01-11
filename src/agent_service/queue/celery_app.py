from celery import Celery

from agent_service.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "agent_service",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.autodiscover_tasks(["agent_service.queue"])

celery_app.conf.update(
    task_default_queue=settings.celery_task_queue,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_soft_time_limit=settings.task_soft_time_limit,
    task_time_limit=settings.task_hard_time_limit,
)

celery_app.conf.task_routes = {
    "agent_service.queue.tasks.*": {"queue": settings.celery_task_queue}
}
