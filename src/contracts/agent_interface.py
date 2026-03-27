"""
Strict type definitions for what each agent contributes to the state.
Single source of truth for agent outputs.
"""

from typing import TypedDict, Optional, List, Dict, Any, Literal


class BaseAgentUpdate(TypedDict, total=False):
    """Fields ANY agent can contribute."""
    last_agent: str
    timestamp: str
    error: Optional[str]


class TriageAgentUpdate(BaseAgentUpdate):
    """Output contract for the Triage Agent."""
    issue_categories: List[str]  # ["billing", "technical", "account", "general"]
    issue_urgencies: List[str]   # ["low", "medium", "high"]
    customer_sentiment: str      # angry|frustrated|confused|neutral|positive
    overall_urgency: str         # low|medium|high
    extracted_keywords: List[str]
    routing_decision: Literal["kb", "specialist", "human"]
    triage_explanation: str


class KBAgentUpdate(BaseAgentUpdate):
    """Output contract for the Knowledge Base Agent."""
    kb_answer: str
    kb_confidence: float  # 0.0 to 1.0
    kb_search_time_ms: Optional[int]
    kb_sources: List[str]
    search_query: Optional[str]
    result_count: Optional[int]


class SpecialistAgentUpdate(BaseAgentUpdate):
    """Output contract for the Specialist Agent."""
    specialist_findings: str
    root_cause_hypothesis: str
    hypothesis_confidence: float
    actions_taken: List[str]
    action_result: Optional[str]
    resolution_status: str  # resolved|mitigated|escalated|failed
    escalation_ticket_id: Optional[str]
    specialist_recommendation: str
    is_resolved: bool
    resolution_summary: str
    diagnostic_hypotheses: List[Dict[str, Any]]


class FollowupAgentUpdate(BaseAgentUpdate):
    """Output contract for the Follow-up Agent."""
    final_message: str
    customer_satisfaction: Optional[int]  # 1-5
    followup_required: bool
