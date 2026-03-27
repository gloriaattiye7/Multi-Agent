"""
Follow-up Agent - Produces concise, customer-facing final responses.
Optimized for clarity, brevity, and professional tone.
"""
import logging
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents.base import SupportAgent
from src.contracts.agent_interface import FollowupAgentUpdate
from src.monitoring.tracer import monitor_agent_execution
from src.orchestration.state import ConversationState
from src.utils.config import settings
from src.utils.error_handling import with_agent_error_handling

logger = logging.getLogger(__name__)


class FollowupAgent(SupportAgent):
    """Produces final customer-facing message."""
    agent_name = "followup"

    def __init__(self, llm=None):
        self.llm = llm or ChatGoogleGenerativeAI(
            model=settings.CHAT_MODEL,
            temperature=0.2  # lower = tighter, less verbose
        )

    @monitor_agent_execution("followup")
    @with_agent_error_handling(max_retries=2)
    def execute(self, state: ConversationState) -> FollowupAgentUpdate:
        sentiment = state.get("customer_sentiment", "neutral")
        resolution = state.get("resolution_status", "pending")

        kb_answer = state.get("kb_answer")
        specialist_summary = state.get("resolution_summary")
        specialist_recommendation = state.get("specialist_recommendation")

        solution_text = (
            specialist_summary
            or specialist_recommendation
            or kb_answer
            or "Your issue has been reviewed."
        )

        prompt = f"""
        You are a professional customer support representative.

        Customer sentiment: {sentiment}
        Resolution status: {resolution}

        Write a SHORT, clear reply for the customer.

        Guidelines:
        - Maximum 4–5 short sentences
        - Be clear and actionable
        - Do NOT mention internal systems or agents
        - No generic filler phrases

        Behavior rules:
        - If this is a common how-to question (e.g. password reset), give clear step-by-step instructions
        - If this was a technical issue, briefly explain what was fixed
        - If escalated, acknowledge escalation and explain next steps

        Context:
        \"\"\"{solution_text}\"\"\"

        Output ONLY the final customer message.
        """

        try:
            response = self.llm.invoke(prompt)
            final_message = response.content.strip()

        except Exception:
            logger.exception("Follow-up agent failed")
            final_message = (
                "Thanks for your patience. "
                "Your issue has been reviewed, and our team will follow up shortly."
            )

        followup_required = resolution not in ["resolved", "mitigated"]

        return FollowupAgentUpdate(
            last_agent=self.agent_name,
            timestamp=datetime.now().isoformat(),
            final_message=final_message,
            customer_satisfaction=None,
            followup_required=followup_required
        )