from unittest.mock import MagicMock

from src.agents.knowledge_based_agent import KBAgent, SearchResult
from src.orchestration.state import ConversationState


class FakeLLM:
    """Deterministic fake LLM for unit tests."""
    def __init__(self, response: str):
        self.response = response

    def invoke(self, prompt: str):
        return type("LLMResponse", (), {"content": self.response})


class FakeKB:
    """Fake knowledge base manager."""
    def __init__(self, results):
        self._results = results

    def search(self, query: str, k: int = 10, return_k: int = 5):
        return self._results


def test_kb_agent_successful_answer():
    kb_results = [
        SearchResult(
            content="To reset your password, go to the login page.",
            metadata={"source": "password_reset.txt"},
            score=0.9,
            source="password_reset.txt"
        )
    ]

    agent = KBAgent(
        kb_manager=FakeKB(kb_results),
        llm=FakeLLM("You can reset your password via the login page.")
    )

    state = ConversationState(customer_query="How do I reset my password?")
    update = agent.execute(state)

    assert update["last_agent"] == "kb"
    assert "reset your password" in update["kb_answer"].lower()
    assert update["kb_confidence"] > 0.0
    assert update["result_count"] == 1
    assert "password_reset.txt" in update["kb_sources"]


def test_kb_agent_no_results():
    agent = KBAgent(
        kb_manager=FakeKB([]),
        llm=FakeLLM("irrelevant")
    )

    state = ConversationState(customer_query="Something totally unknown")
    update = agent.execute(state)

    assert update["kb_answer"] == "No relevant documentation found."
    assert update["kb_confidence"] == 0.0
    assert update["result_count"] == 0


def test_kb_agent_empty_query():
    agent = KBAgent(
        kb_manager=FakeKB([]),
        llm=FakeLLM("irrelevant")
    )

    state = ConversationState(customer_query="")
    update = agent.execute(state)

    assert update["kb_answer"] == ""
    assert update["kb_confidence"] == 0.0
    assert update["result_count"] == 0


def test_kb_agent_llm_failure_fallback():
    kb_results = [
        SearchResult(
            content="Restart the app to fix common issues.",
            metadata={"source": "troubleshooting.txt"},
            score=0.8,
            source="troubleshooting.txt"
        )
    ]

    failing_llm = MagicMock()
    failing_llm.invoke.side_effect = Exception("LLM failed")

    agent = KBAgent(
        kb_manager=FakeKB(kb_results),
        llm=failing_llm
    )

    state = ConversationState(customer_query="App not working")
    update = agent.execute(state)

    assert "documentation snippet" in update["kb_answer"].lower()
    assert update["kb_confidence"] >= 0.0
    assert update["result_count"] == 1