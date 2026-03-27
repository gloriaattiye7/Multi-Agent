from unittest.mock import MagicMock

from src.agents.specialist_agent import (
    SpecialistAgent,
    Hypothesis,
    RESOLUTION_ESCALATED,
    RESOLUTION_MITIGATED
)
from src.orchestration.state import ConversationState


class FakeLLM:
    """Deterministic fake LLM."""
    def __init__(self, response: str = "OK"):
        self.response = response

    def invoke(self, prompt: str):
        return type("LLMResponse", (), {"content": self.response})


def test_specialist_mitigates_with_high_confidence():
    agent = SpecialistAgent(llm=FakeLLM())

    agent._generate_hypotheses = MagicMock(return_value=[
        Hypothesis(
            id="A",
            description="Misconfigured authentication token",
            confidence=0.7,
            test_actions=[]
        )
    ])

    state = ConversationState(
        customer_query="Login fails with invalid token",
        kb_answer="Check authentication settings",
        kb_confidence=0.4,
        overall_urgency="medium"
    )

    update = agent.execute(state)

    assert update["resolution_status"] == RESOLUTION_MITIGATED
    assert update["is_resolved"] is True
    assert "Misconfigured authentication token" in update["root_cause_hypothesis"]
    assert update["hypothesis_confidence"] >= 0.5


def test_specialist_escalates_on_low_confidence():
    agent = SpecialistAgent(llm=FakeLLM())

    agent._generate_hypotheses = MagicMock(return_value=[
        Hypothesis(
            id="B",
            description="Unknown backend failure",
            confidence=0.2,
            test_actions=[]
        )
    ])

    state = ConversationState(
        customer_query="System randomly fails",
        kb_answer=None,
        kb_confidence=0.0,
        overall_urgency="high"
    )

    update = agent.execute(state)

    assert update["resolution_status"] == RESOLUTION_ESCALATED
    assert update["is_resolved"] is False
    assert update["escalation_ticket_id"] is not None


def test_specialist_auto_escalates_on_security_keyword():
    agent = SpecialistAgent(llm=FakeLLM())

    agent._generate_hypotheses = MagicMock(return_value=[
        Hypothesis(
            id="C",
            description="Confirmed data breach",
            confidence=0.9,
            test_actions=[]
        )
    ])

    state = ConversationState(
        customer_query="We detected a data breach",
        overall_urgency="high"
    )

    update = agent.execute(state)

    assert update["resolution_status"] == RESOLUTION_ESCALATED
    assert update["escalation_ticket_id"] is not None
    assert (
        "security" in update["resolution_summary"].lower()
        or "breach" in update["resolution_summary"].lower()
    )


def test_specialist_handles_exception_gracefully():
    agent = SpecialistAgent(llm=FakeLLM())

    agent._generate_hypotheses = MagicMock(side_effect=Exception("Boom"))

    state = ConversationState(
        customer_query="Something broke badly"
    )

    update = agent.execute(state)

    assert update["resolution_status"] == "failed"
    assert update["is_resolved"] is False
    assert "error" in update["resolution_summary"].lower()