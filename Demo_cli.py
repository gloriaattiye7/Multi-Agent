"""
demo_cli.py - Interactive CLI Demo for Multi-Agent Customer Support System

This provides a user-friendly interface to demonstrate the system for your assignment.
Shows agent handoffs, conversation flow, and resolution metrics in real-time.

Usage:
    python demo_cli.py              # Interactive mode
    python demo_cli.py --auto       # Auto-run all demo scenarios
    python demo_cli.py --metrics    # Run and show metrics only
"""
import sys
import os
import time
import argparse
from datetime import datetime
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress ChromaDB telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

# Suppress most logging for clean demo output
import logging

logging.basicConfig(level=logging.ERROR)

from src.orchestration.graph_builder import MultiAgentWorkflowBuilder


# ANSI color codes for pretty output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'


def print_banner():
    """Print welcome banner."""
    print(f"""
{Colors.CYAN}╔══════════════════════════════════════════════════════════════════╗
║                                                                    ║
║   {Colors.BOLD}🤖 MULTI-AGENT CUSTOMER SUPPORT SYSTEM{Colors.END}{Colors.CYAN}                          ║
║                                                                    ║
║   Agents:                                                          ║
║   • Triage Agent     - Categorizes & routes inquiries              ║
║   • Knowledge Base   - Searches FAQs & documentation               ║
║   • Specialist       - Handles complex technical issues            ║
║   • Follow-up        - Ensures resolution & satisfaction           ║
║                                                                    ║
╚══════════════════════════════════════════════════════════════════╝{Colors.END}
""")


def print_agent_transition(agent_name: str, details: dict = None):
    """Print agent transition with visual formatting."""
    agent_colors = {
        "triage": Colors.YELLOW,
        "kb": Colors.BLUE,
        "specialist": Colors.CYAN,
        "followup": Colors.GREEN,
        "human": Colors.RED
    }

    agent_icons = {
        "triage": "🔀",
        "kb": "📚",
        "specialist": "🔧",
        "followup": "✅",
        "human": "👤"
    }

    color = agent_colors.get(agent_name, Colors.END)
    icon = agent_icons.get(agent_name, "•")

    print(f"\n{color}{'─' * 60}{Colors.END}")
    print(f"{color}{icon} {agent_name.upper()} AGENT{Colors.END}")
    print(f"{color}{'─' * 60}{Colors.END}")

    if details:
        for key, value in details.items():
            if value is not None:
                print(f"   {key}: {value}")


def run_conversation(query: str, customer_id: str = "demo_user") -> dict:
    """Run a single conversation and display results in real-time."""

    print(f"\n{Colors.BOLD}📨 Customer Query:{Colors.END}")
    print(f"   \"{query}\"")
    print(f"\n{Colors.BOLD}🔄 Processing...{Colors.END}")

    builder = MultiAgentWorkflowBuilder(enable_checkpoints=False)
    initial_state, workflow = builder.create_conversation(
        customer_query=query,
        customer_id=customer_id
    )

    agent_sequence = []
    final_state = None
    last_agent = None

    start_time = time.time()

    try:
        for step in workflow.stream(initial_state, stream_mode="values"):
            final_state = step
            current_agent = final_state.get('current_agent', 'unknown')

            # Only print when agent changes
            if current_agent != last_agent:
                agent_sequence.append(current_agent)

                # Prepare details based on agent type
                details = {}
                if current_agent == "triage":
                    details = {
                        "Categories": final_state.get("issue_categories", []),
                        "Urgency": final_state.get("overall_urgency", "unknown"),
                        "Sentiment": final_state.get("customer_sentiment", "unknown"),
                        "Routing": final_state.get("routing_decision", "unknown")
                    }
                elif current_agent == "kb":
                    conf = final_state.get("kb_confidence", 0)
                    details = {
                        "Confidence": f"{conf:.1%}",
                        "Results Found": final_state.get("result_count", 0),
                        "Search Time": f"{final_state.get('kb_search_time_ms', 0)}ms"
                    }
                elif current_agent == "specialist":
                    details = {
                        "Hypothesis": final_state.get("root_cause_hypothesis", "analyzing...")[:50],
                        "Confidence": f"{final_state.get('hypothesis_confidence', 0):.1%}",
                        "Resolution": final_state.get("resolution_status", "pending")
                    }
                elif current_agent == "followup":
                    details = {
                        "Resolution Status": final_state.get("resolution_status", "unknown"),
                        "Followup Required": final_state.get("followup_required", False)
                    }
                elif current_agent == "human":
                    details = {
                        "Escalation Reason": final_state.get("escalation_reason", "Complex issue"),
                        "Ticket": final_state.get("escalation_ticket_id", "Pending")
                    }

                print_agent_transition(current_agent, details)
                last_agent = current_agent

                # Small delay for visual effect in demo
                time.sleep(0.3)

    except Exception as e:
        print(f"\n{Colors.RED}❌ Error: {e}{Colors.END}")
        return {"error": str(e)}

    duration = time.time() - start_time

    # Print final response
    print(f"\n{Colors.GREEN}{'═' * 60}{Colors.END}")
    print(f"{Colors.GREEN}{Colors.BOLD}📤 FINAL RESPONSE TO CUSTOMER:{Colors.END}")
    print(f"{Colors.GREEN}{'═' * 60}{Colors.END}")

    final_message = final_state.get("final_message", "")
    if final_message:
        # Word wrap the message
        words = final_message.split()
        line = ""
        for word in words:
            if len(line) + len(word) > 55:
                print(f"   {line}")
                line = word
            else:
                line = f"{line} {word}" if line else word
        if line:
            print(f"   {line}")
    else:
        print("   [Escalated to human support - awaiting response]")

    # Print summary
    print(f"\n{Colors.BOLD}📊 CONVERSATION SUMMARY:{Colors.END}")
    print(f"   Agent Flow: {' → '.join(agent_sequence)}")
    print(f"   Resolution: {final_state.get('resolution_status', 'unknown')}")
    print(f"   Duration: {duration:.2f}s")

    return {
        "query": query,
        "sequence": agent_sequence,
        "resolution": final_state.get("resolution_status", "unknown"),
        "duration": duration,
        "final_state": final_state
    }


def interactive_mode():
    """Run interactive demo mode."""
    print_banner()

    print(f"{Colors.BOLD}📝 INTERACTIVE MODE{Colors.END}")
    print("   Type your customer support query and press Enter.")
    print("   Type 'quit' to exit, 'demo' for sample queries.\n")

    sample_queries = [
        "How do I reset my password?",
        "What is your refund policy?",
        "I'm getting API error 500",
        "URGENT: Security breach detected!",
        "My account is hacked and I'm taking legal action"
    ]

    results = []

    while True:
        try:
            user_input = input(f"\n{Colors.CYAN}Customer > {Colors.END}").strip()

            if not user_input:
                continue

            if user_input.lower() == 'quit':
                break

            if user_input.lower() == 'demo':
                print(f"\n{Colors.YELLOW}Sample queries you can try:{Colors.END}")
                for i, q in enumerate(sample_queries, 1):
                    print(f"   {i}. {q}")
                continue

            # Run the conversation
            result = run_conversation(user_input)
            results.append(result)

        except KeyboardInterrupt:
            print(f"\n\n{Colors.YELLOW}Interrupted. Exiting...{Colors.END}")
            break

    # Print session summary
    if results:
        print_session_summary(results)


def auto_demo_mode():
    """Run automatic demo with predefined scenarios."""
    print_banner()

    print(f"{Colors.BOLD}🎬 AUTO-DEMO MODE{Colors.END}")
    print("   Running through predefined customer support scenarios...\n")

    scenarios = [
        ("Simple FAQ", "How do I reset my password?"),
        ("Billing Question", "What is your refund policy?"),
        ("Technical Issue", "I'm getting API error 500 when making requests"),
        ("Account Question", "How can I export my data?"),
        ("Security (Escalation)", "URGENT! Security breach detected in production!"),
        ("Legal Threat (Escalation)", "My account is hacked and I'm taking legal action"),
    ]

    results = []

    for name, query in scenarios:
        print(f"\n{Colors.HEADER}{'=' * 70}{Colors.END}")
        print(f"{Colors.HEADER}SCENARIO: {name}{Colors.END}")
        print(f"{Colors.HEADER}{'=' * 70}{Colors.END}")

        result = run_conversation(query, f"demo_{name.lower().replace(' ', '_')}")
        result["scenario_name"] = name
        results.append(result)

        input(f"\n{Colors.YELLOW}Press Enter to continue to next scenario...{Colors.END}")

    print_session_summary(results)


def metrics_mode():
    """Run all scenarios and show metrics only."""
    print_banner()

    print(f"{Colors.BOLD}📈 METRICS MODE{Colors.END}")
    print("   Running all scenarios to calculate metrics...\n")

    # Suppress output during metrics run
    import io
    from contextlib import redirect_stdout

    scenarios = [
        "How do I reset my password?",
        "What is your refund policy?",
        "I'm getting API error 500",
        "How can I export my data?",
        "What happens if I cancel my subscription?",
        "URGENT! Security breach detected!",
        "My account is hacked and I'm taking legal action",
        "Why is my custom integration timing out?",
        "How much does the premium plan cost?",
        "I've been trying to log in for an hour!",
    ]

    results = []

    for i, query in enumerate(scenarios, 1):
        print(f"   Running scenario {i}/{len(scenarios)}...", end="\r")

        builder = MultiAgentWorkflowBuilder(enable_checkpoints=False)
        initial_state, workflow = builder.create_conversation(query, f"metrics_{i}")

        final_state = None
        sequence = []
        start = time.time()

        try:
            for step in workflow.stream(initial_state, stream_mode="values"):
                final_state = step
                agent = final_state.get("current_agent")
                if not sequence or sequence[-1] != agent:
                    sequence.append(agent)
        except:
            pass

        results.append({
            "query": query[:40],
            "resolution": final_state.get("resolution_status", "unknown") if final_state else "error",
            "sequence": sequence,
            "duration": time.time() - start
        })

    print(" " * 50)  # Clear the progress line
    print_session_summary(results, detailed=True)


def print_session_summary(results: list, detailed: bool = False):
    """Print summary of all conversations."""
    print(f"\n\n{Colors.CYAN}{'═' * 70}{Colors.END}")
    print(f"{Colors.CYAN}{Colors.BOLD}📊 SESSION METRICS & SUMMARY{Colors.END}")
    print(f"{Colors.CYAN}{'═' * 70}{Colors.END}")

    # Calculate metrics
    total = len(results)
    resolved = sum(1 for r in results if r.get("resolution") == "resolved")
    mitigated = sum(1 for r in results if r.get("resolution") == "mitigated")
    escalated = sum(1 for r in results if r.get("resolution") == "escalated")
    failed = sum(1 for r in results if r.get("resolution") == "failed")

    automated = resolved + mitigated
    avg_duration = sum(r.get("duration", 0) for r in results) / total if total else 0

    print(f"""
{Colors.BOLD}Resolution Breakdown:{Colors.END}
   ✅ Resolved:   {resolved:3d} ({resolved / total * 100:5.1f}%)
   🔧 Mitigated:  {mitigated:3d} ({mitigated / total * 100:5.1f}%)
   👤 Escalated:  {escalated:3d} ({escalated / total * 100:5.1f}%)
   ❌ Failed:     {failed:3d} ({failed / total * 100:5.1f}%)

{Colors.BOLD}Key Metrics:{Colors.END}
   📈 Automated Resolution Rate: {Colors.GREEN}{automated / total * 100:.1f}%{Colors.END}
   👤 Human Escalation Rate:     {Colors.YELLOW}{escalated / total * 100:.1f}%{Colors.END}
   ⏱️  Average Response Time:     {avg_duration:.2f}s
""")

    if detailed:
        print(f"{Colors.BOLD}Individual Results:{Colors.END}")
        print(f"{'─' * 70}")
        print(f"{'Query':<42} {'Resolution':<12} {'Path'}")
        print(f"{'─' * 70}")
        for r in results:
            query = r.get("query", "")[:40]
            res = r.get("resolution", "unknown")
            path = " → ".join(r.get("sequence", []))

            # Color code resolution
            if res == "resolved":
                res_str = f"{Colors.GREEN}{res}{Colors.END}"
            elif res == "mitigated":
                res_str = f"{Colors.CYAN}{res}{Colors.END}"
            elif res == "escalated":
                res_str = f"{Colors.YELLOW}{res}{Colors.END}"
            else:
                res_str = f"{Colors.RED}{res}{Colors.END}"

            print(f"{query:<42} {res_str:<22} {path}")

    print(f"\n{Colors.CYAN}{'═' * 70}{Colors.END}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent Customer Support System Demo"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run automatic demo with predefined scenarios"
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Run all scenarios and show metrics only"
    )

    args = parser.parse_args()

    try:
        if args.metrics:
            metrics_mode()
        elif args.auto:
            auto_demo_mode()
        else:
            interactive_mode()
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Goodbye!{Colors.END}")
    except Exception as e:
        print(f"\n{Colors.RED}Error: {e}{Colors.END}")
        raise

if __name__ == "__main__":
    main()