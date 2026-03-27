import os
import pytest

from src.agents.knowledge_based_agent import KBAgent, KnowledgeBaseManager
from src.orchestration.state import ConversationState

# Skip if API key is missing (paid LLM + embeddings)
pytestmark = pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY not set"
)


@pytest.fixture(scope="session")
def kb_manager(tmp_path_factory):
    """
    Build a temporary KB store for testing.
    """
    tmp_dir = tmp_path_factory.mktemp("kb_store")

    kb_dir = tmp_dir / "knowledge_base"
    kb_dir.mkdir()

    (kb_dir / "refunds.txt").write_text(
        "Refunds are processed within 5 business days after approval.",
        encoding="utf-8"
    )

    (kb_dir / "account.txt").write_text(
        "You can reset your password using the Forgot Password link.",
        encoding="utf-8"
    )

    manager = KnowledgeBaseManager(
        persist_dir=str(tmp_dir / "chroma"),
        rebuild=True
    )
    manager.kb_dir = kb_dir
    manager.store = manager._build_store()

    return manager

def test_kb_empty_query(kb_manager):
    agent = KBAgent(kb_manager=kb_manager)

    state = ConversationState(customer_query="")

    update = agent.execute(state)

    assert update["kb_answer"] == ""
    assert update["kb_confidence"] == 0.0
    assert update["result_count"] == 0