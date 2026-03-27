"""
Hybrid Routing Logic - Combines rule-based and LLM-based routing decisions.
"""
import logging
import re

from langchain_google_genai import ChatGoogleGenerativeAI
from src.orchestration.state import ConversationState
from src.utils.config import settings

logger = logging.getLogger(__name__)


class HybridRouter:
    """Makes routing decisions using rules + LLM intelligence."""

    KB_LOW_CONFIDENCE_THRESHOLD = 0.4
    KB_SUFFICIENT_CONFIDENCE_THRESHOLD = 0.5

    HUMAN_ESCALATION_KEYWORDS = {
        "legal", "lawsuit", "sue", "attorney",
        "breach", "hacked", "hack",
        "stolen", "fraud", "security"
    }

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.CHAT_MODEL,
            temperature=0.1
        )
        logger.info(f"Initialized HybridRouter with {settings.CHAT_MODEL}")

    # AFTER TRIAGE
    def after_triage(self, state: ConversationState) -> str:
        # HARD STOP — triage already escalated
        if state.get("resolution_status") == "escalated":
            logger.info("Triage already escalated — stopping routing")
            return "human"

        # Empty query → human
        if not state.get("customer_query", "").strip():
            logger.info("Rule: Empty query -> human escalation")
            return "human"

        # Critical error
        error_msg = state.get("error_message", "")
        if error_msg and "critical" in error_msg.lower():
            logger.warning("Rule: Critical error -> human escalation")
            return "human"

        # Honor triage routing decision
        triage_routing = state.get("routing_decision")

        if triage_routing:
            if triage_routing in {"kb", "specialist"}:
                logger.info(f"Honoring triage routing_decision: {triage_routing}")
                return triage_routing

            if triage_routing == "human":
                query_lower = state.get("customer_query", "").lower()
                if any(k in query_lower for k in self.HUMAN_ESCALATION_KEYWORDS):
                    logger.info("Validated triage human escalation")
                    return "human"

                logger.warning(
                    "Triage suggested human without security/legal keywords → overriding to specialist"
                )
                return "specialist"

        categories = state.get("issue_categories", [])
        urgencies = state.get("issue_urgencies", [])
        sentiment = state.get("customer_sentiment", "neutral")

        if "high" in urgencies and sentiment in {"angry", "frustrated"}:
            query_lower = state.get("customer_query", "").lower()
            if any(k in query_lower for k in self.HUMAN_ESCALATION_KEYWORDS):
                return "human"

        if "technical" in categories and "high" in urgencies:
            return "specialist"

        if ("billing" in categories or "general" in categories) and "low" in urgencies:
            return "kb"

        return self._llm_routing_decision(state, "after_triage")

    # AFTER KB
    def after_kb(self, state: ConversationState) -> str:
        kb_confidence = state.get("kb_confidence", 0.0)
        kb_answer = state.get("kb_answer")
        query = state.get("customer_query", "").lower()
        categories = state.get("issue_categories", [])

        if "billing" in categories and "charged twice" in query:
            return "specialist"

        if not kb_answer:
            return "specialist"

        if kb_confidence < self.KB_LOW_CONFIDENCE_THRESHOLD:
            return "specialist"

        if kb_confidence >= self.KB_SUFFICIENT_CONFIDENCE_THRESHOLD:
            return "followup"

        return "specialist"

    # AFTER SPECIALIST
    def after_specialist(self, state: ConversationState) -> str:
        resolution_status = state.get("resolution_status", "pending")

        if resolution_status in {"resolved", "mitigated"}:
            return "followup"

        if resolution_status in {"escalated", "failed"}:
            return "human"

        if state.get("iteration_count", 0) > 5:
            return "human"

        return self._llm_routing_decision(state, "after_specialist")

    # LLM ROUTING
    def _llm_routing_decision(self, state: ConversationState, decision_point: str) -> str:
        try:
            prompt = self._build_routing_prompt(state, decision_point)
            response = self.llm.invoke(prompt)
            decision = self._parse_llm_decision(response.content)

            valid = {
                "after_triage": {"kb", "specialist", "human"},
                "after_kb": {"specialist", "followup", "human"},
                "after_specialist": {"followup", "specialist", "human"},
            }

            if decision not in valid[decision_point]:
                return self._rule_based_fallback(decision_point)

            if decision_point == "after_triage" and decision == "human":
                query = state.get("customer_query", "").lower()
                if not any(k in query for k in self.HUMAN_ESCALATION_KEYWORDS):
                    return "specialist"

            return decision

        except Exception:
            return self._rule_based_fallback(decision_point)

    # PARSING
    def _parse_llm_decision(self, raw_response: str) -> str:
        cleaned = raw_response.strip().lower()
        cleaned = re.sub(r'["\'.!?,;:\-]', '', cleaned)
        cleaned = re.sub(r'^(i recommend|i suggest|the answer is|route to|go to)\s*', '', cleaned)
        first = cleaned.split()[0] if cleaned else ""

        return {
            "kb": "kb",
            "knowledge": "kb",
            "specialist": "specialist",
            "human": "human",
            "escalate": "human",
            "followup": "followup",
            "done": "followup",
        }.get(first, first)

    # PROMPTS
    def _build_routing_prompt(self, state: ConversationState, decision_point: str) -> str:
        base = f"""
Query: {state.get('customer_query')}
Categories: {state.get('issue_categories')}
Urgency: {state.get('overall_urgency')}
Sentiment: {state.get('customer_sentiment')}
"""
        if decision_point == "after_triage":
            return f"{base}\nChoose: kb, specialist, or human"

        if decision_point == "after_kb":
            return f"{base}\nKB confidence: {state.get('kb_confidence')}\nChoose: specialist, followup, or human"

        return f"{base}\nResolution: {state.get('resolution_status')}\nChoose: followup, specialist, or human"

    # FALLBACK
    @staticmethod
    def _rule_based_fallback(decision_point: str) -> str:
        return {
            "after_triage": "kb",
            "after_kb": "specialist",
            "after_specialist": "human"
        }.get(decision_point, "human")