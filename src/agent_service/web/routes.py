from celery.result import AsyncResult
from fastapi import APIRouter, HTTPException

from agent_service.mas.graph import mode_selector
from agent_service.queue.celery_app import celery_app
from agent_service.queue.tasks import run_workflow
from agent_service.web.schemas import ChatRequest, ChatResponse, StatusResponse

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    decision = mode_selector(req.message)

    if decision["mode"] == "chat":
        return ChatResponse(mode="chat", response=decision["response"])

    if decision["mode"] == "clarify":
        return ChatResponse(mode="clarify", response=decision["response"])

    task = run_workflow.delay(req.message)
    return ChatResponse(mode="task", request_id=task.id, status=task.status)


@router.get("/status/{request_id}", response_model=StatusResponse)
async def status(request_id: str) -> StatusResponse:
    result = AsyncResult(request_id, app=celery_app)
    status_value = result.status.lower()

    summary: str | None = None
    if result.successful():
        data = result.result or {}
        if isinstance(data, dict):
            summary = data.get("summary")
        else:
            summary = str(data)

    if status_value == "pending":
        # Pending tasks should still be discoverable; only raise for unknown ids
        if result.id is None:
            raise HTTPException(status_code=404, detail="request_id not found")

    return StatusResponse(request_id=request_id, status=status_value, summary=summary)
