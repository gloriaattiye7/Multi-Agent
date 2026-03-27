"""
Sync API with complete metrics integration.
"""
import time
import uuid
from datetime import datetime

from fastapi import FastAPI, Depends
from fastapi.responses import JSONResponse

from src.api.schemas import ChatRequest, ChatResponse
from src.api.auth import require_api_key
from src.orchestration.graph_builder import MultiAgentWorkflowBuilder
from src.monitoring.tracer import metrics

app = FastAPI(
    title="Multi-Agent Customer Support API",
    version="1.0",
    description="Production-ready multi-agent system with complete monitoring",
    docs_url="/docs",
    redoc_url="/redoc"
)


def _normalize_agent_history(final_state: dict) -> list[str]:
    """Extract agent names from history."""
    return [step.get("agent") for step in final_state.get("agent_history", [])]


def _resolution_value(final_state: dict) -> str | None:
    """Normalize resolution_status (handle Enum)."""
    resolution = final_state.get("resolution_status")
    if resolution is None:
        return None
    return resolution.value if hasattr(resolution, "value") else str(resolution)


def _final_reply_from_state(final_state: dict) -> str:
    """Extract final message from state."""
    msg = final_state.get("final_message")
    if msg:
        return msg

    return (
            final_state.get("kb_answer")
            or final_state.get("resolution_summary")
            or "Your issue has been received. We will follow up shortly."
    )


def _run_workflow(message: str, customer_id: str) -> dict:
    """Execute the multi-agent workflow with metrics."""
    builder = MultiAgentWorkflowBuilder(enable_checkpoints=False)
    init_state, workflow = builder.create_conversation(message, customer_id=customer_id)

    t0 = time.time()
    final_state = workflow.invoke(init_state)
    duration_ms = int((time.time() - t0) * 1000)

    final_state["total_duration_ms"] = duration_ms

    _update_workflow_metrics(final_state)

    return final_state


def _update_workflow_metrics(final_state: dict) -> None:
    resolution = _resolution_value(final_state)
    if resolution:
        metrics.record_resolution(resolution)

    agent_history = final_state.get("agent_history", [])
    if agent_history:
        metrics.record_agent_sequence(agent_history)

    metrics.increment_conversations()

    logger.info("workflow_metrics_updated",
                conversation_id=final_state.get("conversation_id"),
                resolution=resolution,
                duration_ms=final_state.get("total_duration_ms"))


@app.post("/support/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
def chat(req: ChatRequest):
    """
    Main endpoint: Process customer support request.
    Returns complete response with agent path and metrics.
    """
    trace_id = f"trace_{uuid.uuid4().hex[:10]}"

    try:
        logger.info("chat_request_received",
                    message_length=len(req.message),
                    customer_id=req.customer_id,
                    trace_id=trace_id)

        final_state = _run_workflow(req.message, req.customer_id)

        if final_state.get("error_message"):
            payload = {
                "trace_id": trace_id,
                "error_code": "AGENT_EXECUTION_ERROR",
                "failed_step": final_state.get("last_error_node", "unknown"),
                "message": final_state["error_message"],
            }
            logger.error("workflow_error", **payload)
            return JSONResponse(status_code=500, content=payload)

        response = ChatResponse(
            reply=_final_reply_from_state(final_state),
            resolution_status=_resolution_value(final_state),
            agent_path=_normalize_agent_history(final_state),
            system_metrics=metrics.get_metrics_summary(),
            trace_id=trace_id,
        )

        logger.info("chat_request_completed",
                    trace_id=trace_id,
                    resolution=response.resolution_status,
                    agent_path_length=len(response.agent_path))

        return response

    except Exception as e:
        payload = {
            "trace_id": trace_id,
            "error_code": "WORKFLOW_EXECUTION_FAILED",
            "failed_step": "workflow.invoke",
            "message": str(e),
        }
        logger.error("chat_request_failed", **payload, exc_info=True)
        return JSONResponse(status_code=500, content=payload)


@app.get("/metrics")
def get_metrics():
    summary = metrics.get_metrics_summary()


    prometheus_lines = [
        "# HELP multi_agent_conversations_total Total conversations processed",
        f'multi_agent_conversations_total {summary["conversations_total"]}',
        "# HELP multi_agent_error_rate Current error rate",
        f'multi_agent_error_rate {summary["error_rate"]}',
    ]

    for agent_name, perf in summary.get("agent_performance", {}).items():
        prometheus_lines.extend([
            f'# HELP agent_{agent_name}_invocations_total Total invocations for {agent_name}',
            f'agent_{agent_name}_invocations_total{{agent="{agent_name}"}} {perf["invocations"]}',
            f'# HELP agent_{agent_name}_success_rate Success rate for {agent_name}',
            f'agent_{agent_name}_success_rate{{agent="{agent_name}"}} {perf["success_rate"]}',
        ])

    return {
        "json": summary,
        "prometheus": "\n".join(prometheus_lines),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
def health_check():
    """
    Health check endpoint.
    Used by Docker, load balancers, etc.
    """
    try:
        summary = metrics.get_metrics_summary()
        return {
            "status": "healthy",
            "timestamp": summary["timestamp"],
            "conversations_total": summary["conversations_total"],
            "error_rate": summary.get("error_rate", 0.0),
            "uptime_seconds": (datetime.now() - datetime.fromisoformat(summary["timestamp"][:19])).total_seconds(),
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


@app.get("/")
def root():
    """Root endpoint with API info."""
    return {
        "service": "Multi-Agent Customer Support API",
        "version": "1.0",
        "documentation": {
            "docs": "/docs",
            "redoc": "/redoc"
        },
        "endpoints": {
            "chat": {"method": "POST", "path": "/support/chat", "desc": "Process support request"},
            "metrics": {"method": "GET", "path": "/metrics", "desc": "System metrics"},
            "health": {"method": "GET", "path": "/health", "desc": "Health check"}
        },
        "timestamp": datetime.now().isoformat()
    }

from src.monitoring.tracer import logger