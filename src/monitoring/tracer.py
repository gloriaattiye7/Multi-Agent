import time
import threading
from datetime import datetime
from typing import Dict, Any, Optional, Callable, List, TypedDict, Literal
from functools import wraps

import structlog
from src.utils.config import settings

logger = structlog.get_logger(__name__)

class AgentInvocationStats(TypedDict):
    """Type for agent invocation statistics."""
    total: int
    success: int
    error: int


class AgentPerformanceMetrics(TypedDict):
    """Type for agent performance metrics."""
    invocations: int
    success_rate: float
    avg_duration_ms: float
    p95_duration_ms: float


class ResolutionMetrics(TypedDict):
    """Type for resolution tracking."""
    resolved: int
    mitigated: int
    escalated: int
    failed: int
    pending: int


class MetricsData(TypedDict):
    """Main metrics data structure."""
    agent_invocations: Dict[str, AgentInvocationStats]
    agent_durations_ms: Dict[str, List[int]]
    llm_tokens_total: int
    total_cost_usd: float
    conversations_total: int
    resolutions: ResolutionMetrics
    agent_sequences: Dict[str, int]
    llm_calls: Dict[str, int]


class AgentMetricsCollector:
    """
    FIXED VERSION: Thread-safe metrics collector with all features.
    Now actually records data when decorator is called.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.metrics: MetricsData = {
            "agent_invocations": {},
            "agent_durations_ms": {},
            "llm_tokens_total": 0,
            "total_cost_usd": 0.0,
            "conversations_total": 0,
            "resolutions": {
                "resolved": 0,
                "mitigated": 0,
                "escalated": 0,
                "failed": 0,
                "pending": 0
            },

            "agent_sequences": {},
            "llm_calls": {}
        }

    def record_agent_invocation(self, agent_name: str, duration_ms: int, success: bool = True) -> None:
        """ Thread-safe agent invocation recording."""
        with self._lock:
            if agent_name not in self.metrics["agent_invocations"]:
                self.metrics["agent_invocations"][agent_name] = {"total": 0, "success": 0, "error": 0}

            self.metrics["agent_invocations"][agent_name]["total"] += 1
            if success:
                self.metrics["agent_invocations"][agent_name]["success"] += 1
            else:
                self.metrics["agent_invocations"][agent_name]["error"] += 1

            # Store duration (keep last 1000 samples)
            if agent_name not in self.metrics["agent_durations_ms"]:
                self.metrics["agent_durations_ms"][agent_name] = []

            self.metrics["agent_durations_ms"][agent_name].append(duration_ms)
            # Keep only last 1000 samples to prevent memory issues
            self.metrics["agent_durations_ms"][agent_name] = self.metrics["agent_durations_ms"][agent_name][-1000:]

            logger.debug("agent_invocation_recorded",
                         agent=agent_name,
                         duration_ms=duration_ms,
                         success=success)

    def record_agent_sequence(self, agent_history: List[Dict[str, Any]]) -> None:
        """ Track which agent sequences (paths) are used."""
        with self._lock:
            if not agent_history:
                return

            # Extract sequence from agent_history
            sequence = " → ".join([step.get("agent", "unknown") for step in agent_history])

            if not sequence:
                return

            if sequence not in self.metrics["agent_sequences"]:
                self.metrics["agent_sequences"][sequence] = 0

            self.metrics["agent_sequences"][sequence] += 1
            logger.debug("agent_sequence_recorded", sequence=sequence)

    def record_llm_call(self, agent_name: str, model: str) -> None:
        """ Track LLM calls (since we can't get token counts)."""
        with self._lock:
            key = f"{agent_name}::{model}"
            self.metrics["llm_calls"][key] = self.metrics["llm_calls"].get(key, 0) + 1
            logger.debug("llm_call_recorded", agent=agent_name, model=model)

    def record_resolution(self, resolution_status: Literal[
        "resolved", "mitigated", "escalated", "failed", "pending"]) -> None:
        """Record a resolution status."""
        with self._lock:
            self.metrics["resolutions"][resolution_status] += 1
            logger.debug("resolution_recorded", status=resolution_status)

    def increment_conversations(self) -> None:
        """Increment total conversation count."""
        with self._lock:
            self.metrics["conversations_total"] += 1

    def get_metrics_summary(self) -> Dict[str, Any]:
        """ Returns same structure your UI expects."""
        with self._lock:
            summary: Dict[str, Any] = {
                "timestamp": datetime.now().isoformat(),
                "conversations_total": self.metrics["conversations_total"],
                "llm_tokens_total": self.metrics["llm_tokens_total"],
                "total_cost_usd": round(self.metrics["total_cost_usd"], 6),
                "resolutions": self.metrics["resolutions"],
                "agent_performance": {},
                "agent_sequences": self.metrics["agent_sequences"],
                "llm_calls": self.metrics["llm_calls"],
            }

            total_requests = sum(inv["total"] for inv in self.metrics["agent_invocations"].values())
            total_errors = sum(inv["error"] for inv in self.metrics["agent_invocations"].values())
            summary["error_rate"] = (total_errors / total_requests) if total_requests > 0 else 0.0

            # Agent performance details
            for agent_name, inv in self.metrics["agent_invocations"].items():
                durations = self.metrics["agent_durations_ms"].get(agent_name, [])

                # Calculate average duration
                avg = (sum(durations) / len(durations)) if durations else 0.0

                # Calculate 95th percentile
                p95 = 0.0
                if durations:
                    sorted_durations = sorted(durations)
                    idx = int(len(sorted_durations) * 0.95) if len(sorted_durations) > 1 else 0
                    p95 = sorted_durations[idx]

                summary["agent_performance"][agent_name] = AgentPerformanceMetrics(
                    invocations=inv["total"],
                    success_rate=(inv["success"] / inv["total"]) if inv["total"] else 0.0,
                    avg_duration_ms=round(avg, 2),
                    p95_duration_ms=round(p95, 2),
                )

            return summary

    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self.__init__()


# Global singleton instance
metrics = AgentMetricsCollector()


# ========== FIXED DECORATOR ==========
def monitor_agent_execution(agent_name: Optional[str] = None):
    """
    Now actually records metrics!
    Usage: @monitor_agent_execution("triage") or @monitor_agent_execution()
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Determine agent name
            name = agent_name
            if name is None:
                # Try to get from self.agent_name if it exists
                if len(args) > 0 and hasattr(args[0], 'agent_name'):
                    name = args[0].agent_name
                else:
                    name = func.__name__

            start_time = time.perf_counter()

            # Try to extract state for logging
            state = None
            if len(args) > 1 and isinstance(args[1], dict):
                state = args[1]

            conversation_id = state.get("conversation_id", "unknown") if state else "unknown"

            logger.info("agent_execution_started",
                        agent=name,
                        conversation_id=conversation_id)

            try:
                result = func(*args, **kwargs)
                duration_ms = (time.perf_counter() - start_time) * 1000

                # ACTUALLY RECORD THE METRIC
                metrics.record_agent_invocation(name, int(duration_ms), success=True)

                # Record LLM call if this agent uses LLM
                if name in ["triage", "kb", "specialist", "followup"]:
                    metrics.record_llm_call(name, settings.CHAT_MODEL)

                logger.info("agent_execution_completed",
                            agent=name,
                            duration_ms=int(duration_ms),
                            success=True)

                return result

            except Exception as e:
                duration_ms = (time.perf_counter() - start_time) * 1000

                # ACTUALLY RECORD THE FAILURE
                metrics.record_agent_invocation(name, int(duration_ms), success=False)

                logger.error("agent_execution_failed",
                             agent=name,
                             duration_ms=int(duration_ms),
                             error=str(e),
                             error_type=type(e).__name__)

                raise

        return wrapper

    return decorator

def setup_structured_logging(environment: str = "development") -> None:
    """Keep your existing logging setup."""
    pass


setup_structured_logging(settings.ENVIRONMENT)
 