"""Triage Agent - Classifies queries and routes to appropriate agent."""
import logging
from datetime import datetime
import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents.base import SupportAgent
from src.contracts.agent_interface import TriageAgentUpdate
from src.monitoring.tracer import monitor_agent_execution
from src.orchestration.state import ConversationState
from src.utils.config import settings
from src.utils.error_handling import with_agent_error_handling

logger = logging.getLogger(__name__)

VALID_CATEGORIES = {"billing", "technical", "account", "general"}
VALID_URGENCIES = {"low", "medium", "high"}
VALID_ROUTING = {"kb", "specialist", "human"}
VALID_SENTIMENTS = {"angry", "frustrated", "confused", "neutral", "positive"}

SECURITY_KEYWORDS = {
    "legal", "lawsuit", "sue", "attorney",
    "hacked", "breach", "security", "compromised"
}


class TriageAgent(SupportAgent):
    """Classifies customer queries and makes routing decisions."""
    agent_name = "triage"

    def __init__(self, llm=None):
        self.llm = llm or ChatGoogleGenerativeAI(
            model=settings.CHAT_MODEL,
            temperature=0.1
        )

    @monitor_agent_execution("triage")
    @with_agent_error_handling(max_retries=2)
    def execute(self, state: ConversationState) -> TriageAgentUpdate:
        customer_query = state.get("customer_query", "").strip()

        if not customer_query:
            logger.warning("Empty customer query received")
            return TriageAgentUpdate(
                last_agent=self.agent_name,
                timestamp=datetime.now().isoformat(),
                issue_categories=["general"],
                issue_urgencies=["high"],
                customer_sentiment="confused",
                overall_urgency="high",
                extracted_keywords=[],
                routing_decision="kb",
                triage_explanation="Empty message - needs clarification."
            )

        prompt = f"""Analyze this customer support message and return ONLY valid JSON.

Message: "{customer_query}"

Return this exact structure:
{{
  "categories": ["billing" | "technical" | "account" | "general"],
  "urgencies": ["low" | "medium" | "high"],
  "sentiment": "angry" | "frustrated" | "confused" | "neutral" | "positive",
  "overall_urgency": "low" | "medium" | "high",
  "keywords": ["word1", "word2"],
  "routing": "kb" | "specialist" | "human",
  "explanation": "brief explanation"
}}

Rules:
- categories: can be multiple from [billing, technical, account, general]
- urgencies: same length as categories
- routing: "kb" for most queries, "specialist" for complex technical, "human" for legal/security
- Return ONLY the JSON, no other text"""

        try:
            response = self.llm.invoke(prompt)
            data = self._parse_json(response.content)

            categories = [c for c in data.get("categories", []) if c in VALID_CATEGORIES]
            urgencies = [u for u in data.get("urgencies", []) if u in VALID_URGENCIES]

            sentiment = data.get("sentiment", "neutral")
            if sentiment not in VALID_SENTIMENTS:
                sentiment = "neutral"

            overall_urgency = data.get("overall_urgency", "medium")
            if overall_urgency not in VALID_URGENCIES:
                overall_urgency = "medium"

            routing = data.get("routing", "kb")
            if routing not in VALID_ROUTING:
                routing = "kb"

            query_lower = customer_query.lower()
            if any(kw in query_lower for kw in SECURITY_KEYWORDS):
                routing = "human"

            return TriageAgentUpdate(
                last_agent=self.agent_name,
                timestamp=datetime.now().isoformat(),
                issue_categories=categories or ["general"],
                issue_urgencies=urgencies or ["medium"],
                customer_sentiment=sentiment,
                overall_urgency=overall_urgency,
                extracted_keywords=data.get("keywords", [])[:8],
                routing_decision=routing, # type: ignore
                triage_explanation=data.get("explanation", "Triage completed.")
            )

        except Exception as e:
            logger.exception("Triage failed")
            return TriageAgentUpdate(
                last_agent=self.agent_name,
                timestamp=datetime.now().isoformat(),
                issue_categories=["general"],
                issue_urgencies=["high"],
                customer_sentiment="frustrated",
                overall_urgency="high",
                extracted_keywords=[],
                routing_decision="human",
                triage_explanation="Triage error - escalated to human."
            )

    @staticmethod
    def _parse_json(raw: str) -> dict:
        """Extract and parse JSON from LLM response."""
        cleaned = re.sub(r'^```(?:json)?\s*', '', raw.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*```$', '', cleaned)

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("No JSON object found in response")

        return json.loads(cleaned[start:end + 1])