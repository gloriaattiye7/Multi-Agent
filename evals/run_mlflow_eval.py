import mlflow
from datetime import datetime

from evals.scoring import evaluate_dataset
from evals.mlflow_tracker import log_dataset_results
from src.orchestration.graph_builder import MultiAgentWorkflowBuilder

import os
os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

""" 
Runs MLflow evaluation to compare routing performance on golden vs unseen datasets 
and logs parameters, metrics, artifacts, and generalization gap.
"""

def run():
    mlflow.set_experiment("multi-agent-routing-optimization")

    run_name = f"router_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    router_cfg = {
        "llm_model": "gemini-2.5-flash",
        "triage_temperature": 0.3,
        "routing_strategy": "hybrid_rules_llm",
        "kb_low_thr": 0.4,
        "kb_sufficient_thr": 0.5,
        "max_iterations": 5,
        "prompt_version": "triage_v3.2",
    }

    with mlflow.start_run(run_name=run_name):

        for k, v in router_cfg.items():
            mlflow.log_param(k, v)

        workflow = MultiAgentWorkflowBuilder(
            enable_checkpoints=False
        ).build_workflow()

        golden = evaluate_dataset(workflow, "evals/datasets/golden_set.json")
        unseen = evaluate_dataset(workflow, "evals/datasets/unseen_set.json")

        log_dataset_results("golden", golden, "golden_results.json")
        log_dataset_results("unseen", unseen, "unseen_results.json")

        mlflow.log_metric(
            "generalization_gap",
            golden["metrics"]["pass_rate"] - unseen["metrics"]["pass_rate"]
        )

if __name__ == "__main__":
    run()