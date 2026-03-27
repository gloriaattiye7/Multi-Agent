import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "golden_set.json"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
RESULTS_DIR.mkdir(exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "latest.json"


# =========================
# Scoring Logic
# =========================

def evaluate_case(result: dict, expected: dict) -> dict:
    expected_path = expected.get("expected_path")
    expected_resolution = expected.get("expected_resolution")

    actual_path = result.get("agent_path", [])
    actual_resolution = result.get("resolution_status")

    path_match = (
        expected_path is None or actual_path == expected_path
    )
    resolution_match = (
        expected_resolution is None or actual_resolution == expected_resolution
    )

    return {
        "path_match": path_match,
        "resolution_match": resolution_match,
        "passed": path_match and resolution_match,
        "actual_path": actual_path,
        "actual_resolution": actual_resolution,
    }


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser(description="Golden set evaluation")
    parser.add_argument(
        "--mode",
        choices=["local", "api"],
        default="local",
        help="Evaluation mode: local (white-box) or api (black-box)"
    )
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        print(f" Golden set not found: {DATASET_PATH}")
        sys.exit(1)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    if args.mode == "api":
        from evals.executors.api_executor import run_case
        print(" Running evaluation in API (black-box) mode\n")
    else:
        from evals.executors.local_executor import run_case
        print(" Running evaluation in LOCAL (white-box) mode\n")

    results = []
    passed = 0
    start_time = time.time()

    for i, case in enumerate(cases, start=1):
        query = case["query"]
        customer_id = f"golden_{i}"

        print(f"Case {i}: {query}")

        try:
            result = run_case(query, customer_id)
            score = evaluate_case(result, case)

            if score["passed"]:
                passed += 1
                print("   PASS")
            else:
                print("   FAIL")
                if case.get("expected_path") is not None:
                    print(f"    Expected path: {case.get('expected_path')}")
                    print(f"    Actual path:   {score['actual_path']}")
                if case.get("expected_resolution") is not None:
                    print(f"    Expected resolution: {case.get('expected_resolution')}")
                    print(f"    Actual resolution:   {score['actual_resolution']}")

            results.append({
                "case_num": i,
                "query": query,
                **case,
                **score,
            })

        except Exception as e:
            print("   ERROR")
            print(f"    {str(e)[:200]}")
            results.append({
                "case_num": i,
                "query": query,
                "passed": False,
                "error": str(e),
            })

    duration_ms = int((time.time() - start_time) * 1000)

    summary = {
        "mode": args.mode,
        "total": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "accuracy": round((passed / len(cases)) * 100, 2) if cases else 0.0,
        "duration_ms": duration_ms,
        "results": results,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n==============================")
    print(f"Mode:     {args.mode}")
    print(f"Passed:   {passed}/{len(cases)}")
    print(f"Accuracy: {summary['accuracy']}%")
    print(f"Time:     {duration_ms} ms")
    print(f"Report:   {RESULTS_PATH}")
    print("==============================\n")

    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()