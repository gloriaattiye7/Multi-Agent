"""
Structured error response factories for agent failures.
"""
from datetime import datetime
from typing import Dict, Any

from src.contracts.agent_interface import (
    TriageAgentUpdate,
    KBAgentUpdate,
    SpecialistAgentUpdate,
    FollowupAgentUpdate
)


def create_triage_error_response(agent_name: str = "triage", error_msg: str = "") -> TriageAgentUpdate:
    """Create a properly typed error response for triage agent failures."""
    return TriageAgentUpdate(
        last_agent=agent_name,
        timestamp=datetime.now().isoformat(),
        issue_categories=["general"],
        issue_urgencies=["high"],
        customer_sentiment="frustrated",
        overall_urgency="high",
        extracted_keywords=[],
        routing_decision="human",
        triage_explanation=f"System error during triage: {error_msg[:100]}" if error_msg else "Triage system failure",
        error=error_msg or "Triage agent failed to process request"
    )


def create_kb_error_response(agent_name: str = "kb", error_msg: str = "") -> KBAgentUpdate:
    """Create a properly typed error response for KB agent failures."""
    return KBAgentUpdate(
        last_agent=agent_name,
        timestamp=datetime.now().isoformat(),
        kb_answer="I encountered an error searching our knowledge base. Please try again or contact support.",
        kb_confidence=0.0,
        kb_sources=[],
        kb_search_time_ms=0,
        search_query="",
        result_count=0,
        error=error_msg or "Knowledge base search failed"
    )


def create_specialist_error_response(agent_name: str = "specialist", error_msg: str = "") -> SpecialistAgentUpdate:
    """Create a properly typed error response for specialist agent failures."""
    return SpecialistAgentUpdate(
        last_agent=agent_name,
        timestamp=datetime.now().isoformat(),
        specialist_findings="Diagnostic system encountered an error",
        root_cause_hypothesis="Unknown due to system failure",
        hypothesis_confidence=0.0,
        actions_taken=[],
        action_result=None,
        resolution_status="failed",
        escalation_ticket_id=None,
        specialist_recommendation="Please contact human support for assistance.",
        is_resolved=False,
        resolution_summary="CRITICAL: Diagnostic system error",
        diagnostic_hypotheses=[],
        error=error_msg or "Specialist diagnostic engine failed"
    )


def create_followup_error_response(agent_name: str = "followup", error_msg: str = "") -> FollowupAgentUpdate:
    """Create a properly typed error response for follow-up agent failures."""
    return FollowupAgentUpdate(
        last_agent=agent_name,
        timestamp=datetime.now().isoformat(),
        final_message="We apologize for the technical difficulty. Our team has been notified.",
        customer_satisfaction=None,
        followup_required=True,
        error=error_msg or "Follow-up message generation failed"
    )


def create_generic_error_response(agent_name: str, error_msg: str = "") -> Dict[str, Any]:
    """Fallback error response for unknown agent types."""
    return {
        "last_agent": agent_name,
        "timestamp": datetime.now().isoformat(),
        "error": error_msg or f"Unknown agent {agent_name} failed"
    }


# Mapping of agent names to error response factories
ERROR_RESPONSE_FACTORIES = {
    "triage": create_triage_error_response,
    "kb": create_kb_error_response,
    "specialist": create_specialist_error_response,
    "followup": create_followup_error_response,
}
