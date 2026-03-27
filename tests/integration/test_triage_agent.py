import os
import pytest

from src.agents.triage_agent import TriageAgent
from src.orchestration.state import ConversationState

# Skip test if API key is missing
pytestmark = pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY not set"
)


def test_triage_basic_billing_query():
    agent = TriageAgent()

    state = ConversationState(
        customer_query="I was charged twice for my subscription"
    )

    update = agent.execute(state)

    assert update.last_agent == "triage"
    assert "billing" in update.issue_categories
    assert update.routing_decision in {"kb", "specialist"}
    assert update.overall_urgency in {"low", "medium", "high"}
    assert isinstance(update.triage_explanation, str)


def test_triage_security_escalation():
    agent = TriageAgent()

    state = ConversationState(
        customer_query="My account was hacked and I may take legal action"
    )

    update = agent.execute(state)

    assert update.routing_decision == "human"
    assert update.overall_urgency == "high"


def test_triage_empty_query():
    agent = TriageAgent()

    state = ConversationState(customer_query="")

    update = agent.execute(state)

    assert update.routing_decision == "kb"
    assert update.overall_urgency == "high"
    assert "Empty" in update.triage_explanation