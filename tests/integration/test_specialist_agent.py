import os
import pytest

from src.agents.specialist_agent import SpecialistAgent
from src.orchestration.state import ConversationState

pytestmark = pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY not set"
)

def test_specialist_mitigates_issue_with_confidence():
    agent = SpecialistAgent()

    state = ConversationState(
        customer_query="Login fails with invalid session token error",
        environment="Production",
        what_already_tried=["Restarted app", "Cleared cache"],
        overall_urgency="medium",
        customer_id="cust_123",

        kb_answer="Try clearing your browser cache and logging in again.",
        kb_confidence=0.45,
        kb_sources=["auth.txt"]
    )

    update = agent.execute(state)

    assert update["last_agent"] == "specialist"
    assert update["hypothesis_confidence"] > 0.0
    assert update["resolution_status"] in {"mitigated", "escalated"}
    assert len(update["diagnostic_hypotheses"]) > 0
    assert update["specialist_recommendation"] is not None


def test_specialist_auto_escalates_security_issue():
    agent = SpecialistAgent()

    state = ConversationState(
        customer_query="We confirmed a data breach with unauthorized access",
        environment="Production",
        overall_urgency="high",
        customer_id="cust_999",
        kb_answer="Possible security issue detected.",
        kb_confidence=0.6
    )

    update = agent.execute(state)

    assert update["resolution_status"] == "escalated"
    assert update["escalation_ticket_id"] is not None
    assert update["is_resolved"] is False