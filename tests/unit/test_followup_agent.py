from unittest.mock import MagicMock

from src.agents.followup_agent import FollowupAgent
from src.orchestration.state import ConversationState


class FakeLLM:
    """Deterministic fake LLM for unit tests."""
    def __init__(self, response: str):
        self.response = response

    def invoke(self, prompt: str):
        return type("LLMResponse", (), {"content": self.response})


def test_followup_kb_answer():
    agent = FollowupAgent(
        llm=FakeLLM("You can reset your password via the login page.")
    )

    state = ConversationState(
        customer_query="How do I reset my password?",
        customer_sentiment="neutral",
        resolution_status="resolved",
        kb_answer="Reset password via login page."
    )

    update = agent.execute(state)

    assert update["last_agent"] == "followup"
    assert "reset your password" in update["final_message"].lower()
    assert update["followup_required"] is False


def test_followup_specialist_resolution():
    agent = FollowupAgent(
        llm=FakeLLM("We identified the issue and provided a fix.")
    )

    state = ConversationState(
        customer_query="App crashes",
        customer_sentiment="frustrated",
        resolution_status="mitigated",
        resolution_summary="Issue caused by cache corruption."
    )

    update = agent.execute(state)

    assert update["final_message"]
    assert update["followup_required"] is False


def test_followup_escalated_case():
    agent = FollowupAgent(
        llm=FakeLLM("This issue has been escalated to our support team.")
    )

    state = ConversationState(
        customer_query="Account hacked",
        customer_sentiment="angry",
        resolution_status="escalated",
        resolution_summary="Security investigation required."
    )

    update = agent.execute(state)

    assert update["final_message"]
    assert update["followup_required"] is True


def test_followup_llm_failure_fallback():
    failing_llm = MagicMock()
    failing_llm.invoke.side_effect = Exception("LLM failure")

    agent = FollowupAgent(llm=failing_llm)

    state = ConversationState(
        customer_query="Hello",
        resolution_status="pending"
    )

    update = agent.execute(state)

    assert "thanks for your patience" in update["final_message"].lower()
    assert update["followup_required"] is True