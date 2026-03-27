"""
 error handling utilities for multi-agent systems.
"""

import logging
import time
import traceback
from typing import Dict, Any, Callable, TypeVar, Optional
from functools import wraps
from contextlib import contextmanager

from src.orchestration.state import ConversationState
from src.utils.config import settings
from src.utils.error_response import (
    ERROR_RESPONSE_FACTORIES,
    create_generic_error_response,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
AgentFunc = Callable[..., Dict[str, Any]]


class AgentError(Exception):
    """Structured error for agent failures with severity and recovery options."""

    def __init__(
        self,
        message: str,
        agent_name: str,
        severity: str = "medium",
        recoverable: bool = True,
        retry_count: int = 0,
        original_error: Optional[Exception] = None,
    ):
        self.message = message
        self.agent_name = agent_name
        self.severity = severity
        self.recoverable = recoverable
        self.retry_count = retry_count
        self.original_error = original_error
        self.timestamp = time.time()
        super().__init__(f"{agent_name}: {message}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert error to a structured dictionary for logging/state."""
        return {
            "error_type": self.__class__.__name__,
            "agent": self.agent_name,
            "error_message": self.message,
            "severity": self.severity,
            "recoverable": self.recoverable,
            "retry_count": self.retry_count,
            "timestamp": self.timestamp,
            "original_error": str(self.original_error) if self.original_error else None,
            "traceback": (
                traceback.format_exc()
                if settings.ENVIRONMENT != "production"
                else None
            ),
        }


def with_agent_error_handling(
    max_retries: int = 1,
    default_return: Optional[Dict[str, Any]] = None,
    log_level: str = "ERROR",
) -> Callable[[AgentFunc], AgentFunc]:
    """
    Decorator for agent execute methods that provides retries,
    structured logging, and typed fallback responses.
    """

    def decorator(func: AgentFunc) -> AgentFunc:
        @wraps(func)
        def wrapper(
            agent_instance, state: ConversationState, *args, **kwargs
        ) -> Dict[str, Any]:
            agent_name = getattr(agent_instance, "agent_name", func.__name__)
            last_error: Optional[AgentError] = None

            for retry in range(max_retries + 1):
                try:
                    result = func(agent_instance, state, *args, **kwargs)

                    if retry > 0:
                        logger.info(
                            "Agent succeeded after retry",
                            extra={
                                "agent": agent_name,
                                "retry_count": retry,
                            },
                        )

                    return result

                except AgentError as e:
                    last_error = e
                    logger.log(
                        getattr(logging, log_level),
                        "Agent failed with structured error",
                        extra=e.to_dict(),
                    )

                    if not e.recoverable:
                        break

                except Exception as e:
                    severity = "high" if retry == max_retries else "medium"

                    last_error = AgentError(
                        message=str(e),
                        agent_name=agent_name,
                        severity=severity,
                        recoverable=retry < max_retries,
                        retry_count=retry,
                        original_error=e,
                    )

                    logger.log(
                        getattr(logging, log_level),
                        "Agent failed with unexpected error",
                        extra=last_error.to_dict(),
                    )

                if retry < max_retries:
                    backoff_time = (2**retry) * 0.5
                    logger.warning(
                        "Retrying agent",
                        extra={
                            "agent": agent_name,
                            "retry_count": retry + 1,
                            "backoff_seconds": backoff_time,
                        },
                    )
                    time.sleep(backoff_time)

            error_dict = (
                last_error.to_dict()
                if last_error
                else {
                    "error_type": "UnknownError",
                    "agent": agent_name,
                    "error_message": "Maximum retries exceeded",
                    "severity": "high",
                }
            )

            if default_return:
                return {**default_return, "error": error_dict}

            factory = ERROR_RESPONSE_FACTORIES.get(agent_name)
            if factory:
                error_response = factory(
                    agent_name, error_dict.get("error_message", "")
                )
                if "error" not in error_response:
                    error_response["error"] = error_dict
                return error_response

            return create_generic_error_response(
                agent_name, error_dict.get("error_message", "")
            )

        return wrapper

    return decorator


@contextmanager
def workflow_error_boundary(
    node_name: str,
    state: ConversationState,
    escalate_to_human: bool = True,
):
    """
    Context manager for workflow node error handling.
    Captures errors, updates state, and decides escalation.
    """
    try:
        yield
    except Exception as e:
        logger.error(
            "Workflow node failed",
            extra={
                "node": node_name,
                "conversation_id": state.get("conversation_id"),
                "error_message": str(e),
                "traceback": (
                    traceback.format_exc()
                    if settings.ENVIRONMENT != "production"
                    else "REDACTED"
                ),
            },
        )

        state["error_message"] = f"{node_name}: {str(e)}"
        state["last_error_node"] = node_name
        state["error_severity"] = "high"

        if escalate_to_human:
            state["next_agent"] = "human"
            state["escalation_reason"] = f"Node failure: {node_name}"

        raise


