from typing import Any, Dict

from celery.utils.log import get_task_logger

from agent_service.mas.graph import build_initial_state, graph
from agent_service.queue.celery_app import celery_app

logger = get_task_logger(__name__)


@celery_app.task(
    name="agent_service.queue.tasks.run_workflow",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=2,
)
def run_workflow(self, user_input: str) -> Dict[str, Any]:
    """
    Execute the MAS workflow in a worker process.
    Returns a JSON-serializable dict so Celery backends can persist it.
    """
    initial_state = build_initial_state(user_input)
    final_state = graph.invoke(initial_state)
    summary = final_state.get("summary", "") if isinstance(final_state, dict) else ""
    logger.info("Completed workflow for request %s", self.request.id)
    return {
        "status": "completed",
        "summary": summary,
    }
