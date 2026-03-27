from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=0)
    customer_id: str = Field(default="anonymous")


class ChatResponse(BaseModel):
    reply: str
    resolution_status: Optional[str] = None
    agent_path: List[str] = []
    system_metrics: Optional[Dict[str, Any]] = None
    trace_id: Optional[str] = None


class AsyncRequest(BaseModel):
    message: str = Field(..., min_length=0)
    customer_id: str = Field(default="anonymous")


class AsyncResponse(BaseModel):
    task_id: str
    status: Literal["queued", "running"] = "queued"


class TaskStatusResponse(BaseModel):
    task_id: str
    status: Literal["queued", "running", "completed", "failed"]
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None