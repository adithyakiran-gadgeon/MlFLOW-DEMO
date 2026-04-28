"""
Utilities for comparing runs and prompts in MLflow.

This module provides helpers to organize runs for comparison in MLflow's native UI.
Instead of a separate comparison UI, we leverage MLflow's built-in comparison features.
"""

from typing import List, Dict, Any, Optional
import mlflow
from mlflow.entities import Run


def get_runs_by_prompt(experiment_name: str, prompt_name: str, prompt_version: Optional[str] = None) -> List[Run]:
    """
    Fetch all runs with a specific prompt version from an experiment.
    
    Args:
        experiment_name: MLflow experiment name
        prompt_name: Name of the prompt (e.g., "flow_summarizer_prompt")
        prompt_version: Specific version, or None to get all versions of this prompt
    
    Returns:
        List of MLflow Run objects
    """
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        return []
    
    filter_string = f"tags.`prompt.name` = '{prompt_name}'"
    if prompt_version:
        filter_string += f" AND tags.`prompt.version` = '{prompt_version}'"
    
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], filter_string=filter_string)
    return runs.to_dict("records") if len(runs) > 0 else []


def get_runs_by_model(experiment_name: str, model_name: str) -> List[Run]:
    """
    Fetch all runs using a specific model from an experiment.
    
    Args:
        experiment_name: MLflow experiment name
        model_name: Name of the model (e.g., "llama-3.3-70b-versatile")
    
    Returns:
        List of MLflow Run objects
    """
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        return []
    
    filter_string = f"params.model = '{model_name}'"
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], filter_string=filter_string)
    return runs.to_dict("records") if len(runs) > 0 else []


def get_runs_by_session(experiment_name: str, session_id: str) -> List[Run]:
    """
    Fetch all runs from a specific session.
    
    Args:
        experiment_name: MLflow experiment name
        session_id: Session ID (stable identifier for grouped runs)
    
    Returns:
        List of MLflow Run objects
    """
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        return []
    
    filter_string = f"tags.session_id = '{session_id}'"
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], filter_string=filter_string)
    return runs.to_dict("records") if len(runs) > 0 else []


def get_comparison_metrics(run_ids: List[str]) -> Dict[str, Any]:
    """
    Extract comparable metrics from runs.
    
    Args:
        run_ids: List of run IDs to compare
    
    Returns:
        Dict with comparison structure suitable for analysis
    """
    comparison = {}
    
    for run_id in run_ids:
        run = mlflow.get_run(run_id)
        comparison[run_id] = {
            "run_id": run.info.run_id,
            "params": dict(run.data.params),
            "metrics": dict(run.data.metrics),
            "tags": dict(run.data.tags),
        }
    
    return comparison


def print_comparison_guide():
    """Print guidance on how to use MLflow UI for run comparison."""
    guide = """
    ╔════════════════════════════════════════════════════════════════════════╗
    ║          COMPARING RUNS IN MLflow UI (Native Comparison)              ║
    ╚════════════════════════════════════════════════════════════════════════╝

    HOW TO COMPARE TWO RUNS:
    1. Open MLflow UI (http://localhost:5000)
    2. Go to your experiment (e.g., "flow-summarizer")
    3. Select 2-3 runs by clicking checkboxes next to run names
    4. Click "Compare" button at the top
    5. View side-by-side comparison:
       - Parameters (temperature, top_p, max_tokens, model, etc.)
       - Metrics (judge scores, latency, token usage)
       - Artifacts (prompts, inputs, outputs)

    HOW TO COMPARE DIFFERENT PROMPTS:
    1. Filter by tag: Click filter icon and use "prompt.name" or "prompt.version"
    2. Select runs using different prompt versions
    3. Click "Compare" to see side-by-side results
    4. Compare judge scores across prompts

    HOW TO COMPARE DIFFERENT MODELS:
    1. Filter by param: Use "model" parameter to find runs with specific model
    2. Select runs with different models but same prompt
    3. Compare metrics to see which model performs better

    AVAILABLE METRICS FOR COMPARISON:
    - judge.faithfulness (1-5)
    - judge.coverage (1-5)
    - judge.clarity (1-5)
    - judge.conciseness (1-5)
    - judge.overall (1-5)
    - latency_ms.* (per-node timing)
    - tokens.* (token usage breakdown)
    - total_time_ms

    AVAILABLE PARAMETERS FOR COMPARISON:
    - temperature
    - top_p
    - max_tokens
    - model
    - mode (code_nodes or llm_loop)
    - judge_model
    - judge_temperature
    - input_text_length

    AVAILABLE TAGS FOR FILTERING:
    - prompt.name (e.g., "flow_summarizer_prompt")
    - prompt.version (version hash)
    - session_id

    TIPS:
    • Create runs with same input but different prompts to see impact
    • Use session_id to group related experiments
    • Check artifacts (prompt/template.txt, outputs/summary.json) for details
    • View traces: Click run → Trace tab to see node-level I/O
    """
    print(guide)


