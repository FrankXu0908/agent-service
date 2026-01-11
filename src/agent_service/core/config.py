import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


class Settings(BaseModel):
    api_title: str = "Agentic MAS API"
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    celery_broker_url: str = os.getenv("CELERY_BROKER_URL", redis_url)
    celery_result_backend: str = os.getenv("CELERY_RESULT_BACKEND", redis_url)
    celery_task_queue: str = os.getenv("CELERY_TASK_QUEUE", "agent_tasks")
    task_soft_time_limit: int = int(os.getenv("TASK_SOFT_TIME_LIMIT", "60"))
    task_hard_time_limit: int = int(os.getenv("TASK_HARD_TIME_LIMIT", "90"))
    request_timeout_seconds: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
    max_workers: int = int(os.getenv("MAX_WORKERS", "4"))
    log_level: str = os.getenv("LOG_LEVEL", "info")


@lru_cache()
def get_settings() -> Settings:
    return Settings()
