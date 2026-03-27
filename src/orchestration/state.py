"""
Complete ConversationState schema - with enums and monitoring fields.
"""
from typing import TypedDict, Optional, List, Dict, Any, Literal


class ConversationState(TypedDict, total=False):  # FIX: Changed to total=False for optional fields
    """Production conversation state with complete monitoring and control fields."""

    customer_id: str
    customer_query: str
    conversation_id: str
    start_time: str
    session_id: str  # For grouping related conversations

    issue_categories: List[str]
    issue_urgencies: List[str]
    customer_sentiment: str
    overall_urgency: str
    extracted_keywords: List[str]
    triage_explanation: str
    routing_decision: Literal["kb", "specialist", "human"]

    environment: Optional[str]
    error_details: Optional[str]
    recent_changes: Optional[str]
    what_already_tried: List[str]
    constraints: Optional[str]

    kb_answer: Optional[str]
    kb_confidence: float
    kb_sources: List[str]
    kb_search_time_ms: Optional[int]
    search_query: Optional[str]
    result_count: Optional[int]

    specialist_findings: Optional[str]
    root_cause_hypothesis: Optional[str]
    hypothesis_confidence: float
    actions_taken: List[str]
    action_result: Optional[str]
    diagnostic_hypotheses: List[Dict[str, Any]]
    resolution_summary: str
    specialist_recommendation: Optional[str]
    is_resolved: bool

    final_message: Optional[str]
    customer_satisfaction: Optional[int]
    followup_required: bool
    followup_date: Optional[str]

    current_agent: str
    next_agent: Optional[str]
    resolution_status: str
    escalation_ticket_id: Optional[str]
    escalation_reason: Optional[str]
    end_time: Optional[str]

    agent_history: List[Dict[str, Any]]
    error_message: Optional[str]
    error_severity: str
    last_error_node: Optional[str]
    iteration_count: int
    total_tokens_used: int
    total_cost_usd: float
    langsmith_trace_id: Optional[str]

    agent_durations_ms: Dict[str, int]
    total_duration_ms: Optional[int]
    waiting_for_human: bool
    human_response_time_ms: Optional[int]


def create_initial_state(
        customer_query: str,
        customer_id: str = "anonymous",
        session_id: Optional[str] = None
) -> ConversationState:
    """Factory function for creating properly initialized conversation states."""
    import uuid
    from datetime import datetime

    if not session_id:
        session_id = f"sess_{str(uuid.uuid4())[:8]}"

    return ConversationState(
        customer_id=customer_id,
        customer_query=customer_query,
        conversation_id=f"conv_{str(uuid.uuid4())[:8]}",
        session_id=session_id,
        start_time=datetime.now().isoformat(),

        issue_categories=[],
        issue_urgencies=[],
        customer_sentiment="neutral",
        overall_urgency="medium",
        extracted_keywords=[],
        triage_explanation="",
        routing_decision="kb",

        environment=None,
        error_details=None,
        recent_changes=None,
        what_already_tried=[],
        constraints=None,

        kb_answer=None,
        kb_confidence=0.0,
        kb_sources=[],
        kb_search_time_ms=None,
        search_query=None,
        result_count=None,

        specialist_findings=None,
        root_cause_hypothesis=None,
        hypothesis_confidence=0.0,
        actions_taken=[],
        action_result=None,
        diagnostic_hypotheses=[],
        resolution_summary="",
        specialist_recommendation=None,
        is_resolved=False,

        final_message=None,
        customer_satisfaction=None,
        followup_required=False,
        followup_date=None,

        current_agent="triage",
        next_agent=None,
        resolution_status="pending",
        escalation_ticket_id=None,
        escalation_reason=None,
        end_time=None,

        agent_history=[],
        error_message=None,
        error_severity="none",
        last_error_node=None,
        iteration_count=0,
        total_tokens_used=0,
        total_cost_usd=0.0,
        langsmith_trace_id=None,

        agent_durations_ms={},
        total_duration_ms=None,
        waiting_for_human=False,
        human_response_time_ms=None,
    )
