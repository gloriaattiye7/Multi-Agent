"""
Specialist Agent
"""
import logging
import uuid
from typing import List, Dict, Any, Tuple
from datetime import datetime

from src.agents.base import SupportAgent
from src.contracts.agent_interface import SpecialistAgentUpdate
from src.monitoring.tracer import monitor_agent_execution
from src.orchestration.state import ConversationState
from src.utils.config import settings
from langchain_google_genai import ChatGoogleGenerativeAI
from src.utils.error_handling import with_agent_error_handling

logger = logging.getLogger(__name__)

RESOLUTION_RESOLVED = "resolved"
RESOLUTION_MITIGATED = "mitigated"
RESOLUTION_ESCALATED = "escalated"
RESOLUTION_FAILED = "failed"


class Hypothesis:
    """Structured hypothesis for diagnostic reasoning."""

    def __init__(self, id: str, description: str, confidence: float = 0.3, test_actions: List[str] = None):
        self.id = id
        self.description = description
        self.confidence = confidence
        self.test_actions = test_actions or []
        self.evidence = []
        self.ruled_out = False

    def add_evidence(self, evidence: str, confidence_impact: float):
        """Add evidence and adjust confidence."""
        self.evidence.append(evidence)
        self.confidence += confidence_impact
        self.confidence = max(0.0, min(1.0, self.confidence))

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "description": self.description,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "ruled_out": self.ruled_out
        }


class SpecialistAgent(SupportAgent):
    """
    Production Specialist Agent with KB context awareness.

    PHASE 3 FIX: Now checks what KB Agent already attempted and builds on it.
    Works as part of a team, not in isolation.
    """
    agent_name = "specialist"

    def __init__(self, llm=None):
        self.llm = llm or ChatGoogleGenerativeAI(
            model=settings.CHAT_MODEL,
            temperature=0.1,
        )
        self.diagnostic_history = []
        logger.info(f"Initialized {self.agent_name} with KB context awareness")

        self.guardrails = {
            "max_diagnostic_steps": 3,
            "auto_escalate_keywords": [
                "data breach", "unauthorized access confirmed",
                "credentials compromised", "sql injection",
                "malware detected", "payment fraud"
            ],
        }

    # ========== DIAGNOSTIC TOOLS (LLM-BASED) ==========

    def _tool_analyze_error_pattern(self, error_description: str) -> Tuple[str, float]:
        """Tool: Analyze error patterns using LLM reasoning."""
        prompt = f"""Analyze this error pattern and provide diagnostic insights:

Error: {error_description}

Provide:
1. Likely category (auth, network, data, permissions, etc.)
2. Common causes
3. Typical resolution approach

Be concise (3-4 sentences)."""

        try:
            response = self.llm.invoke(prompt)
            analysis = response.content.strip()
            confidence_boost = 0.2
            return f"Error analysis: {analysis}", confidence_boost
        except Exception as e:
            logger.error(f"Error analysis failed: {e}")
            return "Error analysis unavailable", 0.0

    def _tool_search_similar_cases(self, issue_description: str) -> Tuple[str, float]:
        """Tool: Search for similar resolved cases (placeholder for now)."""
        return (
            "Similar case search: This feature requires integration with case history database. "
            "Manual review of similar cases recommended.",
            0.05
        )

    def _tool_validate_configuration(self, config_description: str) -> Tuple[str, float]:
        """Tool: Use LLM to validate configuration logic."""
        prompt = f"""Review this configuration and identify potential issues:

Configuration: {config_description}

Look for:
- Common misconfigurations
- Security concerns
- Compatibility issues

Provide brief assessment (2-3 points)."""

        try:
            response = self.llm.invoke(prompt)
            validation = response.content.strip()
            return f"Config validation: {validation}", 0.15
        except Exception as e:
            logger.error(f"Config validation failed: {e}")
            return "Configuration validation unavailable", 0.0

    def _tool_provide_workaround(self, issue_type: str) -> Tuple[str, float]:
        """Tool: Suggest workaround using LLM."""
        prompt = f"""Suggest a temporary workaround for this issue:

Issue: {issue_type}

Provide:
1. Workaround steps (if applicable)
2. Limitations of workaround
3. When to use vs. escalate

Be practical and clear (3-5 steps max)."""

        try:
            response = self.llm.invoke(prompt)
            workaround = response.content.strip()
            return f"Suggested workaround: {workaround}", 0.25
        except Exception as e:
            logger.error(f"Workaround generation failed: {e}")
            return "Unable to generate workaround suggestion", 0.0

    def _tool_create_ticket(self, severity: str, summary: str) -> Tuple[str, float]:
        """Tool: Create escalation ticket."""
        ticket_id = f"TKT-{severity.upper()}-{str(uuid.uuid4())[:8]}"
        logger.info(f"Created escalation ticket: {ticket_id}")
        return f"Created ticket {ticket_id}: {summary}", 0.0


    def _generate_hypotheses(self, case_summary: Dict) -> List[Hypothesis]:
        """
        Generate diagnostic hypotheses using LLM.

        PHASE 3 FIX: Now considers KB's previous attempt.
        """
        # PHASE 3: Build KB context if KB already tried
        kb_context = ""
        if case_summary.get("kb_attempted"):
            kb_conf = case_summary.get("kb_confidence", 0.0)
            kb_ans = case_summary.get("kb_answer", "")[:300]  # Truncate long answers

            kb_context = f"""
IMPORTANT CONTEXT - Knowledge Base Already Attempted:
- KB Answer: "{kb_ans}"
- KB Confidence: {kb_conf:.2f}

The KB provided an answer but confidence was insufficient or customer needs more help.
Your hypotheses should:
1. Build on what KB found (don't contradict it unless clearly wrong)
2. Add technical depth or verification
3. Address why KB's answer might not fully solve the issue

For example:
- If KB gave general troubleshooting, provide specific diagnostic steps
- If KB gave policy info, verify customer's specific situation
- If KB gave how-to steps, diagnose why those steps didn't work
"""

        prompt = f"""You are a technical support specialist. Generate 2-3 diagnostic hypotheses.

Symptoms: {case_summary['symptoms']}
Environment: {case_summary['environment']}
Already tried: {case_summary['already_tried']}

{kb_context}

Available diagnostic tools:
- analyze_error_pattern: Use LLM to analyze error messages
- search_similar_cases: Search for similar resolved cases
- validate_configuration: Check configuration for issues

For each hypothesis, provide:
ID: [A-C]
DESCRIPTION: [technical root cause hypothesis]
TEST_ACTIONS: [diagnostic tools to use]

Focus on ROOT CAUSES we can diagnose, not actions we can't perform.

Example:
ID: A
DESCRIPTION: Session cache corruption causing authentication failures
TEST_ACTIONS: analyze_error_pattern,validate_configuration

Provide 2-3 hypotheses:"""

        try:
            response = self.llm.invoke(prompt)
            lines = response.content.strip().split('\n')

            hypotheses = []
            current_hyp = None

            for line in lines:
                if line.startswith('ID:'):
                    if current_hyp:
                        hypotheses.append(current_hyp)
                    hyp_id = line.split(':')[1].strip()
                    current_hyp = Hypothesis(id=hyp_id, description="", confidence=0.3)
                elif line.startswith('DESCRIPTION:'):
                    if current_hyp:
                        current_hyp.description = line.split(':', 1)[1].strip()
                elif line.startswith('TEST_ACTIONS:'):
                    if current_hyp:
                        actions = [a.strip() for a in line.split(':', 1)[1].split(',')]
                        current_hyp.test_actions = actions

            if current_hyp:
                hypotheses.append(current_hyp)

            if not hypotheses:
                # Fallback hypotheses
                hypotheses = [
                    Hypothesis("A", "Configuration or setup issue", 0.3, ["analyze_error_pattern"]),
                    Hypothesis("B", "Authentication or permissions problem", 0.3, ["validate_configuration"])
                ]

            return hypotheses[:3]

        except Exception as e:
            logger.error(f"Hypothesis generation failed: {e}")
            return [
                Hypothesis("A", "Technical issue requiring diagnosis", 0.3, ["analyze_error_pattern"])
            ]

    def _investigate_hypothesis(self, hypothesis: Hypothesis, case_summary: Dict) -> Hypothesis:
        """Run diagnostic tools to gather evidence."""
        for tool_name in hypothesis.test_actions:
            tool_func_name = f"_tool_{tool_name}"

            if hasattr(self, tool_func_name):
                try:
                    tool_func = getattr(self, tool_func_name)

                    if tool_name == "analyze_error_pattern":
                        result, impact = tool_func(case_summary.get("symptoms", ""))
                    elif tool_name == "validate_configuration":
                        env_info = case_summary.get("environment", "")
                        result, impact = tool_func(env_info)
                    elif tool_name == "search_similar_cases":
                        result, impact = tool_func(case_summary.get("symptoms", ""))
                    else:
                        result, impact = tool_func("generic")

                    hypothesis.add_evidence(result, impact)
                    logger.debug(f"Tool {tool_name}: confidence now {hypothesis.confidence:.2f}")

                except Exception as e:
                    logger.error(f"Tool {tool_name} failed: {e}")
                    hypothesis.add_evidence(f"Tool error: {str(e)}", -0.05)

        return hypothesis

    def _determine_resolution(self, best_hypothesis: Hypothesis, case_summary: Dict) -> Tuple[str, str, str]:
        """
        Determine resolution approach.

        PHASE 3: Context-aware - considers KB's previous attempt.
        """
        confidence = best_hypothesis.confidence
        kb_attempted = case_summary.get("kb_attempted", False)

        logger.info(f"_determine_resolution: confidence={confidence:.2f}, kb_attempted={kb_attempted}")

        text_to_check = f"{best_hypothesis.description} {case_summary.get('symptoms', '')}".lower()
        for keyword in self.guardrails["auto_escalate_keywords"]:
            if keyword in text_to_check:
                logger.info(f"Auto-escalating due to: {keyword}")
                return "create_ticket", RESOLUTION_ESCALATED, f"Security/critical issue: {keyword}"

        if confidence >= 0.5:
            action = "provide_workaround"
            resolution = RESOLUTION_MITIGATED

            if kb_attempted:
                details = f"Building on KB's answer: {best_hypothesis.description}"
            else:
                details = f"Diagnosed: {best_hypothesis.description}"
        else:
            action = "create_ticket"
            resolution = RESOLUTION_ESCALATED
            details = f"Insufficient diagnostic confidence ({confidence:.2f}). Requires expert review."

        logger.info(f"Resolution: {action} -> {resolution}")
        return action, resolution, details


    @monitor_agent_execution("specialist")
    @with_agent_error_handling(max_retries=2)
    def execute(self, state: ConversationState) -> SpecialistAgentUpdate:
        """
        Execute diagnostic procedure.

        PHASE 3 FIX: Now reads and considers KB Agent's previous attempt.
        """
        logger.info(f"{self.agent_name} starting diagnostic procedure")

        try:
            kb_answer = state.get("kb_answer")
            kb_confidence = state.get("kb_confidence", 0.0)
            kb_sources = state.get("kb_sources", [])

            if kb_answer:
                logger.info(f"KB already attempted: confidence={kb_confidence:.2f}, "
                            f"answer_length={len(kb_answer)}, sources={len(kb_sources)}")
            else:
                logger.info("KB did not attempt or was skipped")

            case_summary = {
                "symptoms": state.get("customer_query", ""),
                "environment": state.get("environment", "unknown"),
                "already_tried": state.get("what_already_tried", []),
                "urgency": state.get("overall_urgency", "medium"),
                "customer_id": state.get("customer_id", "unknown"),
                "kb_attempted": kb_answer is not None,
                "kb_answer": kb_answer,
                "kb_confidence": kb_confidence,
                "kb_sources": kb_sources
            }

            logger.info(f"Case: {case_summary['symptoms'][:100]}...")
            if case_summary["kb_attempted"]:
                logger.info(f"Building on KB's answer (confidence: {kb_confidence:.2f})")

            # Generate hypotheses (now KB-aware)
            hypotheses = self._generate_hypotheses(case_summary)
            logger.info(f"Generated {len(hypotheses)} hypotheses")

            # Investigate each hypothesis
            investigated = []
            for hyp in hypotheses:
                logger.info(f"Investigating: {hyp.description[:50]}...")
                inv_hyp = self._investigate_hypothesis(hyp, case_summary)
                investigated.append(inv_hyp)
                logger.info(f"  Confidence: {inv_hyp.confidence:.2f}")

            # Select best hypothesis
            best = max(investigated, key=lambda h: h.confidence)
            logger.info(f"Best hypothesis: {best.description} (confidence: {best.confidence:.2f})")

            # Determine resolution
            action, resolution, details = self._determine_resolution(best, case_summary)

            # Execute action
            result = None
            if hasattr(self, f"_tool_{action}"):
                tool_func = getattr(self, f"_tool_{action}")
                if action == "create_ticket":
                    result, _ = tool_func(
                        severity=case_summary["urgency"],
                        summary=f"{best.description}: {details}"
                    )
                elif action == "provide_workaround":
                    result, _ = tool_func(best.description)
                else:
                    result, _ = tool_func("generic")

            # Build escalation ticket if needed
            escalation_ticket = None
            if resolution == RESOLUTION_ESCALATED:
                escalation_ticket = f"TKT-{str(uuid.uuid4())[:8]}"

            # PHASE 3: Generate KB-aware recommendation
            recommendation = self._generate_recommendation(
                best,
                resolution,
                kb_answer=kb_answer
            )

            return SpecialistAgentUpdate(
                last_agent=self.agent_name,
                timestamp=datetime.now().isoformat(),
                specialist_findings=best.description,
                root_cause_hypothesis=best.description,
                hypothesis_confidence=best.confidence,
                actions_taken=[f"{action}: {details}"],
                action_result=result,
                resolution_status=resolution,
                escalation_ticket_id=escalation_ticket,
                specialist_recommendation=recommendation,
                is_resolved=resolution == RESOLUTION_MITIGATED,
                resolution_summary=f"{resolution.upper()}: {details}",
                diagnostic_hypotheses=[h.to_dict() for h in investigated]
            )

        except Exception as e:
            logger.error(f"Specialist diagnostic failed: {e}", exc_info=True)
            return SpecialistAgentUpdate(
                last_agent=self.agent_name,
                timestamp=datetime.now().isoformat(),
                error=f"Diagnostic error: {str(e)}",
                specialist_findings="Diagnostic system error",
                root_cause_hypothesis="Unknown - system error",
                hypothesis_confidence=0.0,
                actions_taken=[],
                action_result=None,
                resolution_status=RESOLUTION_FAILED,
                escalation_ticket_id=f"TKT-ERR-{str(uuid.uuid4())[:8]}",
                specialist_recommendation="Please contact support directly.",
                is_resolved=False,
                resolution_summary="SYSTEM ERROR - escalating to human support",
                diagnostic_hypotheses=[]
            )

    def _generate_recommendation(self, hypothesis: Hypothesis, resolution: str, kb_answer: str = None) -> str:
        """
        Generate customer-facing recommendation.

        PHASE 3 FIX: Acknowledges KB's contribution when applicable.
        """
        kb_credit = ""
        if kb_answer and len(kb_answer) > 20:
            kb_credit = "As mentioned in our knowledge base, "

        if resolution == RESOLUTION_ESCALATED:
            return (
                "Our analysis indicates this requires specialized attention. "
                "A support ticket has been created and our team will contact you within 24 hours."
            )
        elif resolution == RESOLUTION_MITIGATED:
            return (
                f"{kb_credit}based on our diagnosis ({hypothesis.description}), "
                "I've provided recommended steps above. Please try these and let us know if the issue persists."
            )
        else:
            return "Please contact our support team for further assistance."