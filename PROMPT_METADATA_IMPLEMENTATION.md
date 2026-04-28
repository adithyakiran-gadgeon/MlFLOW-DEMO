# Automatic Prompt Metadata Saving - Implementation Guide

## Overview
This update ensures that all model configuration metadata (temperature, top_p, max_tokens, model, mode, judge settings, etc.) is **automatically saved** with each prompt version, making it available in the prompt specification artifact.

## Changes Made

### 1. **prompting.py** - Enhanced `log_prompt_as_artifacts()`
- Added new optional `metadata` parameter to accept model configuration data
- Metadata is automatically included in the `prompt_spec.json` artifact
- Maintains backward compatibility with existing code

**Key Changes:**
```python
def log_prompt_as_artifacts(
    prompt: PromptSpec,
    extra: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,  # NEW: Accepts metadata dict
) -> None:
    """
    Args:
        metadata: Dictionary containing:
                  - temperature, top_p, max_tokens
                  - model, mode
                  - judge_model, judge_temperature, judge_top_p, judge_max_tokens
    """
    # ... existing code ...
    if metadata:
        payload["metadata"] = metadata  # NEW: Auto-save metadata
```

### 2. **pipeline.py** - Automatic Metadata Collection & Saving
- Created `prompt_metadata` dictionary with all model configuration
- Passes metadata to `log_prompt_as_artifacts()` automatically
- Added tags for quick filtering and comparison in MLflow UI

**Key Changes:**
```python
# Automatically save all model configuration metadata with prompt version
prompt_metadata = {
    "temperature": temperature,
    "top_p": top_p,
    "max_tokens": max_tokens,
    "model": model,
    "mode": mode,
    "judge_model": judge_model,
    "judge_temperature": judge_temperature,
    "judge_top_p": judge_top_p,
    "judge_max_tokens": judge_max_tokens,
}
log_prompt_as_artifacts(prompt, extra={"model": model}, metadata=prompt_metadata)

# NEW: Added searchable tags for LLM configuration
mlflow.set_tag("llm.model", model)
mlflow.set_tag("llm.temperature", str(temperature))
mlflow.set_tag("llm.top_p", str(top_p))
mlflow.set_tag("llm.max_tokens", str(max_tokens))
mlflow.set_tag("llm.mode", mode)
mlflow.set_tag("judge.model", judge_model)
mlflow.set_tag("judge.temperature", str(judge_temperature))
```

## What Gets Saved Now

### In `prompt_spec.json` Artifact:
```json
{
  "name": "flow_summarizer_prompt",
  "version": "1234567",
  "registry_uri": null,
  "template": "...",
  "template_length": 245,
  "extra": {
    "model": "llama-3.3-70b-versatile"
  },
  "metadata": {
    "temperature": 0.3,
    "top_p": 0.9,
    "max_tokens": 512,
    "model": "llama-3.3-70b-versatile",
    "mode": "code_nodes",
    "judge_model": "llama-3.1-8b-instant",
    "judge_temperature": 0.0,
    "judge_top_p": 0.5,
    "judge_max_tokens": 512
  }
}
```

### As MLflow Tags (searchable in UI):
- `llm.model` - Model used for LLM calls
- `llm.temperature` - Temperature setting
- `llm.top_p` - Top-p setting
- `llm.max_tokens` - Max tokens setting
- `llm.mode` - Pipeline mode (code_nodes or llm_loop)
- `judge.model` - Judge model name
- `judge.temperature` - Judge temperature

## Benefits

✅ **Automatic**: No manual configuration needed - metadata is always captured
✅ **Complete**: All relevant model parameters are stored with prompt version
✅ **Searchable**: Tags make it easy to filter/compare runs by model configuration
✅ **Traceable**: Easy to know exactly what settings were used for each prompt version
✅ **Backward Compatible**: Existing code continues to work

## Usage

No code changes needed! Just run your pipeline as usual:

```python
from flow_app.pipeline import run_pipeline

result = run_pipeline(
    text="Your text here",
    session_id="session-123",
    temperature=0.3,
    top_p=0.9,
    max_tokens=512,
    model="llama-3.3-70b-versatile",
    mode="code_nodes",
    judge_model="llama-3.1-8b-instant",
    judge_temperature=0.0,
)
```

All metadata will be automatically saved in the prompt specification artifact!

## Verification

Run the verification script to confirm metadata is being saved:

```bash
python verify_prompt_metadata.py
```

This will check:
- Prompt specification file exists
- All metadata fields are present
- Model configuration is properly captured

## Viewing in MLflow UI

1. **View Prompt Metadata:**
   - Go to a run
   - Click on "Artifacts" tab
   - Navigate to `prompt/prompt_spec.json`
   - View the complete metadata section

2. **Filter by Configuration:**
   - Use MLflow search filters like:
     - `tags."llm.model" = 'llama-3.3-70b-versatile'`
     - `tags."llm.temperature" = '0.3'`
     - `tags."llm.mode" = 'code_nodes'`

3. **Compare Runs:**
   - Select multiple runs
   - Click "Compare"
   - See how different configurations affect results

## Questions?

The metadata includes all available LLM configuration parameters:
- Core LLM settings: temperature, top_p, max_tokens, model, mode
- Judge settings: judge_model, judge_temperature, judge_top_p, judge_max_tokens
