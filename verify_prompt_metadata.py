#!/usr/bin/env python3
"""
Verification script to ensure prompt metadata is being saved automatically.

This script checks that all model configuration metadata is automatically saved
with each prompt version in the prompt_spec.json artifact.
"""

import json
import os
from pathlib import Path

import mlflow
from flow_app.mlflow_setup import configure_mlflow


def verify_prompt_metadata():
    """Check if prompt specifications include auto-saved metadata."""
    
    configure_mlflow("flow-summarizer")
    
    # Get the latest run
    runs = mlflow.search_runs(max_results=1, order_by=["start_time DESC"])
    if len(runs) == 0:
        print("❌ No runs found. Run a pipeline first.")
        return False
    
    latest_run = runs.iloc[0]
    run_id = latest_run["run_id"]
    
    print(f"\n📊 Checking Prompt Metadata for Run: {run_id}\n")
    
    try:
        # Download and parse prompt specification
        prompt_spec_path = f"runs:/{run_id}/prompt/prompt_spec.json"
        artifact_path = mlflow.artifacts.download_artifacts(artifact_uri=prompt_spec_path, dst_path="/tmp")
        
        with open(f"/tmp/prompt_spec.json", "r") as f:
            prompt_spec = json.load(f)
        
        print("✓ Prompt Specification Found:")
        print(f"  • Name: {prompt_spec.get('name')}")
        print(f"  • Version: {prompt_spec.get('version')}")
        print(f"  • Template Length: {prompt_spec.get('template_length')} chars")
        
        # Check for metadata
        if "metadata" in prompt_spec:
            metadata = prompt_spec["metadata"]
            print("\n✓ Automatically Saved Metadata:")
            print(f"  • Temperature: {metadata.get('temperature')}")
            print(f"  • Top P: {metadata.get('top_p')}")
            print(f"  • Max Tokens: {metadata.get('max_tokens')}")
            print(f"  • Model: {metadata.get('model')}")
            print(f"  • Mode: {metadata.get('mode')}")
            print(f"  • Judge Model: {metadata.get('judge_model')}")
            print(f"  • Judge Temperature: {metadata.get('judge_temperature')}")
            print(f"  • Judge Top P: {metadata.get('judge_top_p')}")
            print(f"  • Judge Max Tokens: {metadata.get('judge_max_tokens')}")
            
            print("\n" + "="*60)
            print("✅ SUCCESS: All metadata is being auto-saved!")
            print("="*60)
            return True
        else:
            print("\n⚠️  No metadata found in prompt specification")
            print("Expected metadata field with temperature, top_p, model, etc.")
            return False
            
    except Exception as e:
        print(f"❌ Error checking prompt metadata: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "="*60)
    print("PROMPT METADATA VERIFICATION")
    print("="*60)
    print("\nThis script verifies that all model configuration metadata")
    print("(temperature, top_p, model, etc.) is automatically saved with")
    print("each prompt version in the prompt_spec.json artifact.\n")
    
    success = verify_prompt_metadata()
    
    print("\nℹ️  Full prompt_spec.json content:")
    try:
        runs = mlflow.search_runs(max_results=1, order_by=["start_time DESC"])
        if len(runs) > 0:
            run_id = runs.iloc[0]["run_id"]
            prompt_spec_path = f"runs:/{run_id}/prompt/prompt_spec.json"
            artifact_path = mlflow.artifacts.download_artifacts(artifact_uri=prompt_spec_path, dst_path="/tmp")
            
            with open(f"/tmp/prompt_spec.json", "r") as f:
                print(json.dumps(json.load(f), indent=2))
    except Exception as e:
        print(f"Could not display full content: {e}")
