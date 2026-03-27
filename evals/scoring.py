import time
import json
from src.orchestration.state import create_initial_state

def evaluate_dataset(workflow, dataset_path: str) -> dict:
    """
    Runs the workflow on a JSON dataset (list of test cases).
    """
    per_query_results = []
    latencies = []
    escalations = 0
    resolved = 0

    with open(dataset_path) as f:
        dataset = json.load(f)

    for sample in dataset:
        query = sample["query"]
        expected = sample.get("expected_resolution")

        initial_state = create_initial_state(
            customer_query=query,
            customer_id=sample.get("customer_id", "eval")
        )

        start = time.time()
        final_state = workflow.invoke(initial_state)
        latency = (time.time() - start) * 1000

        resolution = final_state.get("resolution_status")
        escalated = resolution == "escalated"

        per_query_results.append({
            "query": query,
            "resolution_status": resolution,
            "expected_resolution": expected,
            "passed": resolution == expected,
            "escalated": escalated,
            "latency_ms": latency,
            "kb_confidence": final_state.get("kb_confidence"),
        })

        latencies.append(latency)

        if escalated:
            escalations += 1
        if resolution == "resolved":
            resolved += 1

    total = len(per_query_results)

    return {
        "metrics": {
            "pass_rate": resolved / total,
            "escalation_rate": escalations / total,
            "avg_latency_ms": sum(latencies) / len(latencies),
            "p95_latency_ms": sorted(latencies)[int(0.95 * len(latencies))]
        },
        "per_query_results": per_query_results
    }