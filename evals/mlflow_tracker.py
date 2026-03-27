import mlflow
import json

def log_dataset_results(prefix: str, results: dict, artifact_path: str):
    """
    Logs dataset-level metrics and artifacts to MLflow.
    """

    # Metrics
    for metric_name, value in results["metrics"].items():
        mlflow.log_metric(f"{prefix}_{metric_name}", float(value))

    # Artifact: full results
    with open(artifact_path, "w") as f:
        json.dump(results, f, indent=2)

    mlflow.log_artifact(artifact_path)