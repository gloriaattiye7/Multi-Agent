from src.agents.triage_agent import TriageAgent
from src.orchestration.state import ConversationState


class FakeLLM:
    """Deterministic fake LLM for unit testing."""
    def __init__(self, response: str):
        self.response = response

    def invoke(self, prompt: str):
        return type("LLMResponse", (), {"content": self.response})


def test_triage_routes_to_kb_for_simple_question():
    llm_response = """
    {
      "categories": ["general"],
      "urgencies": ["low"],
      "sentiment": "neutral",
      "overall_urgency": "low",
      "keywords": ["password"],
      "routing": "kb",
      "explanation": "Simple how-to question"
    }
    """

    agent = TriageAgent(llm=FakeLLM(llm_response))
    state = ConversationState(customer_query="How do I reset my password?")

    update = agent.execute(state)

    assert update["routing_decision"] == "kb"
    assert update["customer_sentiment"] == "neutral"
    assert update["overall_urgency"] == "low"
    assert "password" in update["extracted_keywords"]


def test_triage_routes_to_specialist_for_technical_issue():
    llm_response = """
    {
      "categories": ["technical"],
      "urgencies": ["high"],
      "sentiment": "frustrated",
      "overall_urgency": "high",
      "keywords": ["crash", "login"],
      "routing": "specialist",
      "explanation": "Complex technical issue"
    }
    """

    agent = TriageAgent(llm=FakeLLM(llm_response))
    state = ConversationState(customer_query="The app crashes every time I try to log in")

    update = agent.execute(state)

    assert update["routing_decision"] == "specialist"
    assert update["customer_sentiment"] == "frustrated"
    assert update["overall_urgency"] == "high"
    assert "crash" in update["extracted_keywords"]


def test_triage_forces_human_on_security_keywords():
    llm_response = """
    {
      "categories": ["account"],
      "urgencies": ["high"],
      "sentiment": "angry",
      "overall_urgency": "high",
      "keywords": ["account"],
      "routing": "kb",
      "explanation": "Initial routing"
    }
    """

    agent = TriageAgent(llm=FakeLLM(llm_response))
    state = ConversationState(
        customer_query="My account was hacked and there is a security breach"
    )

    update = agent.execute(state)

    # Guardrail override
    assert update["routing_decision"] == "human"
    assert update["overall_urgency"] == "high"


def test_triage_handles_empty_query():
    agent = TriageAgent(llm=FakeLLM("{}"))
    state = ConversationState(customer_query="")

    update = agent.execute(state)

    assert update["routing_decision"] == "kb"
    assert update["customer_sentiment"] == "confused"
    assert update["overall_urgency"] == "high"
    assert update["issue_categories"] == ["general"]


def test_triage_fallback_on_invalid_json():
    agent = TriageAgent(llm=FakeLLM("this is not json"))
    state = ConversationState(customer_query="Something broke")

    update = agent.execute(state)

    assert update["routing_decision"] == "human"
    assert update["customer_sentiment"] == "frustrated"
    assert update["overall_urgency"] == "high"
    assert "triage error" in update["triage_explanation"].lower()