import os
import pytest
from unittest.mock import MagicMock

from src.agents.followup_agent import FollowupAgent
from src.orchestration.state import ConversationState

# Skip if Gemini key is missing
pytestmark = pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY not set"
)


class FakeLLM:
    def __init__(self, response: str):
        self.response = response

    def invoke(self, prompt: str):
        return type("LLMResponse", (), {"content": self.response})


def test_followup_from_kb_answer():
    agent = FollowupAgent(
        llm=FakeLLM("Reset your password using the Forgot Password link.")
    )

    state = ConversationState(
        customer_query="How do I reset my password?",
        customer_sentiment="neutral",
        resolution_status="resolved",
        kb_answer="Reset password via login page."
    )

    update = agent.execute(state)

    assert update["last_agent"] == "followup"
    assert update["final_message"]
    assert len(update["final_message"].split(".")) <= 6
    assert update["followup_required"] is False


def test_followup_from_specialist_resolution():
    agent = FollowupAgent(
        llm=FakeLLM("We identified a cache issue and provided a fix.")
    )

    state = ConversationState(
        customer_query="App crashes on login",
        customer_sentiment="frustrated",
        resolution_status="mitigated",
        resolution_summary="Cache corruption caused the issue."
    )

    update = agent.execute(state)

    assert update["final_message"]
    assert any(
        word in update["final_message"].lower()
        for word in ["cache", "issue", "fix"]
    )
    assert update["followup_required"] is False


def test_followup_for_escalated_case():
    agent = FollowupAgent(
        llm=FakeLLM("This issue has been escalated to our support team.")
    )

    state = ConversationState(
        customer_query="My account was compromised",
        customer_sentiment="angry",
        resolution_status="escalated",
        resolution_summary="Security investigation required."
    )

    update = agent.execute(state)

    assert update["final_message"]
    assert update["followup_required"] is True
    assert any(
        keyword in update["final_message"].lower()
        for keyword in ["contact", "follow", "investigation", "support"]
    )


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