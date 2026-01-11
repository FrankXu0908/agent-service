from typing import Literal

from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    mode: Literal["chat", "clarify", "task", "error"]
    response: str | None = None
    summary: str | None = None
    request_id: str | None = None
    status: str | None = None


class StatusResponse(BaseModel):
    request_id: str
    status: str
    summary: str | None = None
