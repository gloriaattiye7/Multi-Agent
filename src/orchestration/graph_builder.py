"""
LangGraph Workflow Builder - WITHOUT CHECKPOINTS

- State mutations happen only in nodes
- Deterministic escalation for empty queries
- KB confidence threshold aligned with router
"""
import logging
from datetime import datetime

from langgraph.graph import StateGraph, END

from src.orchestration.state import ConversationState, create_initial_state
from src.agents.triage_agent import TriageAgent
from src.agents.knowledge_based_agent import KBAgent
from src.agents.specialist_agent import SpecialistAgent
from src.agents.followup_agent import FollowupAgent
from src.orchestration.routing import HybridRouter

logger = logging.getLogger(__name__)


class MultiAgentWorkflowBuilder:
    """Builds and manages the complete agent workflow."""

    KB_RESOLUTION_THRESHOLD = 0.5

    def __init__(self, enable_checkpoints: bool = True):
        self.enable_checkpoints = enable_checkpoints
        self.agents = {
            "triage": TriageAgent(),
            "kb": KBAgent(),
            "specialist": SpecialistAgent(),
            "followup": FollowupAgent(),
        }

    def _create_initial_state(self, customer_query: str, customer_id: str) -> ConversationState:
        return create_initial_state(
            customer_query=customer_query,
            customer_id=customer_id
        )

    # NODES
    def _triage_node(self, state: ConversationState) -> ConversationState:
        logger.info("[TRIAGE NODE]")
        state["current_agent"] = "triage"
        state["iteration_count"] += 1

        update = self.agents["triage"].execute(state)
        state.update(update)

        state["agent_history"].append({
            "agent": "triage",
            "timestamp": datetime.now().isoformat(),
            "routing_decision": update.get("routing_decision"),
            "categories": update.get("issue_categories"),
            "urgency": update.get("overall_urgency"),
        })

        #  HARD RULE — EMPTY QUERY → ESCALATE
        if not state.get("customer_query", "").strip():
            logger.warning("Empty customer query detected — forcing human escalation")

            state["resolution_status"] = "escalated"
            state["waiting_for_human"] = True
            state["escalation_reason"] = "Empty customer query — insufficient information"
            state["routing_decision"] = "human"

        return state

    def _kb_node(self, state: ConversationState) -> ConversationState:
        logger.info("[KB NODE]")
        state["current_agent"] = "kb"
        state["iteration_count"] += 1

        update = self.agents["kb"].execute(state)
        state.update(update)

        kb_confidence = state.get("kb_confidence", 0.0)
        kb_answer = state.get("kb_answer")

        if kb_confidence >= self.KB_RESOLUTION_THRESHOLD and kb_answer:
            state["resolution_status"] = "resolved"

        state["agent_history"].append({
            "agent": "kb",
            "timestamp": datetime.now().isoformat(),
            "confidence": kb_confidence,
            "result_count": update.get("result_count"),
            "resolution_status": state.get("resolution_status"),
        })
        return state

    def _specialist_node(self, state: ConversationState) -> ConversationState:
        logger.info("[SPECIALIST NODE]")
        state["current_agent"] = "specialist"
        state["iteration_count"] += 1

        update = self.agents["specialist"].execute(state)
        state.update(update)

        if update.get("resolution_status"):
            state["resolution_status"] = update["resolution_status"]

        state["agent_history"].append({
            "agent": "specialist",
            "timestamp": datetime.now().isoformat(),
            "resolved": update.get("is_resolved"),
            "resolution_status": update.get("resolution_status"),
            "hypothesis_confidence": update.get("hypothesis_confidence"),
        })
        return state

    def _followup_node(self, state: ConversationState) -> ConversationState:
        logger.info("[FOLLOWUP NODE]")
        state["current_agent"] = "followup"
        state["iteration_count"] += 1

        if state.get("resolution_status") == "pending":
            state["resolution_status"] = "resolved"

        update = self.agents["followup"].execute(state)
        state.update(update)

        state["end_time"] = datetime.now().isoformat()

        state["agent_history"].append({
            "agent": "followup",
            "timestamp": state["end_time"],
            "followup_required": update.get("followup_required"),
            "final_resolution_status": state.get("resolution_status"),
        })
        return state

    def _human_node(self, state: ConversationState) -> ConversationState:
        logger.warning("[HUMAN ESCALATION]")
        state["current_agent"] = "human"
        state["resolution_status"] = "escalated"
        state["waiting_for_human"] = True
        state["end_time"] = datetime.now().isoformat()

        if not state.get("escalation_reason"):
            state["escalation_reason"] = "Manual escalation or complex issue"

        state["agent_history"].append({
            "agent": "human",
            "timestamp": state["end_time"],
            "reason": state["escalation_reason"],
        })
        return state

    # GRAPH
    def build_workflow(self):
        workflow = StateGraph(state_schema=ConversationState)
        router = HybridRouter()

        workflow.add_node("triage", self._triage_node)
        workflow.add_node("kb", self._kb_node)
        workflow.add_node("specialist", self._specialist_node)
        workflow.add_node("followup", self._followup_node)
        workflow.add_node("human", self._human_node)

        workflow.set_entry_point("triage")

        workflow.add_conditional_edges(
            "triage",
            router.after_triage,
            {"kb": "kb", "specialist": "specialist", "human": "human"},
        )

        workflow.add_conditional_edges(
            "kb",
            router.after_kb,
            {"specialist": "specialist", "followup": "followup", "human": "human"},
        )

        workflow.add_conditional_edges(
            "specialist",
            router.after_specialist,
            {"followup": "followup", "specialist": "specialist", "human": "human"},
        )

        workflow.add_edge("followup", END)
        workflow.add_edge("human", END)

        return workflow.compile()

    def create_conversation(self, customer_query: str, customer_id: str):
        return self._create_initial_state(customer_query, customer_id), self.build_workflow()