from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

import mlflow


@dataclass(frozen=True)
class PromptSpec:
    name: str
    version: str
    template: str
    registry_uri: Optional[str] = None


DEFAULT_PROMPT_NAME = "flow_summarizer_prompt"
DEFAULT_PROMPT_TEMPLATE = """You are a  summarizing tool.

Summarize the following text as a single paragraph , you can use bullet points if needed, but make sure to keep it concise and informative.
Do not use JSON, XML, markdown tags, labels, headings.
Return only the final paragraph .

Text:
{{text}}

"""


def _try_register_prompt(prompt_name: str, template: str) -> Optional[PromptSpec]:
    """
    Attempts to use MLflow Prompt Registry.
    This may require a backend that supports the registry; if unavailable, returns None.
    """
    try:
        # MLflow 3.x prompt registry API (may not be available in all OSS deployments)
        prompt = mlflow.genai.register_prompt(
            name=prompt_name,
            template=template,
            commit_message="Flow summarizer prompt",
        )
        # Best effort extraction: prompt may have attributes or be a dict-like object.
        version = getattr(prompt, "version", None) or getattr(prompt, "prompt_version", None) or "unknown"
        return PromptSpec(
            name=prompt_name,
            version=str(version),
            template=template,
            registry_uri=f"prompts:/{prompt_name}/{version}",
        )
    except Exception:
        return None


def get_prompt(prompt_name: str = DEFAULT_PROMPT_NAME, template: str = DEFAULT_PROMPT_TEMPLATE) -> PromptSpec:
    spec = _try_register_prompt(prompt_name, template)
    if spec:
        return spec
    # Fallback: "version" is a deterministic hash-ish marker stored as tags/artifacts.
    version = str(abs(hash(template)) % 10_000_000)
    return PromptSpec(name=prompt_name, version=version, template=template, registry_uri=None)


def log_prompt_as_artifacts(
    prompt: PromptSpec,
    extra: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Log prompt and its associated metadata as artifacts.
    
    Args:
        prompt: PromptSpec containing prompt information
        extra: Legacy extra information (kept for compatibility)
        metadata: Dictionary containing model configuration metadata such as:
                  - temperature, top_p, max_tokens
                  - model, mode
                  - judge_model, judge_temperature, judge_top_p, judge_max_tokens
    """
    payload: Dict[str, Any] = {
        "name": prompt.name,
        "version": prompt.version,
        "registry_uri": prompt.registry_uri,
        "template": prompt.template,
        "template_length": len(prompt.template),
    }
    if extra:
        payload["extra"] = extra
    
    # Automatically include all metadata if provided
    if metadata:
        payload["metadata"] = metadata

    mlflow.set_tag("prompt.name", prompt.name)
    mlflow.set_tag("prompt.version", prompt.version)
    if prompt.registry_uri:
        mlflow.set_tag("prompt.registry_uri", prompt.registry_uri)

    mlflow.log_text(prompt.template, artifact_file="prompt/template.txt")
    mlflow.log_text(json.dumps(payload, indent=2), artifact_file="prompt/prompt_spec.json")


def set_prompt_in_span(span: Any, prompt: PromptSpec) -> None:
    """
    Set prompt information as attributes on a span for trace visibility.
    
    Args:
        span: MLflow span object
        prompt: PromptSpec containing prompt information
    """
    span.set_attribute("prompt.name", prompt.name)
    span.set_attribute("prompt.version", prompt.version)
    span.set_attribute("prompt.template_hash", str(abs(hash(prompt.template)) % 10_000_000))
    span.set_attribute("prompt.template_length", len(prompt.template))
    if prompt.registry_uri:
        span.set_attribute("prompt.registry_uri", prompt.registry_uri)


def get_prompt_info_dict(prompt: PromptSpec) -> Dict[str, Any]:
    """
    Get complete prompt information as a dictionary for logging.
    
    Args:
        prompt: PromptSpec containing prompt information
        
    Returns:
        Dictionary with all prompt metadata
    """
    return {
        "name": prompt.name,
        "version": prompt.version,
        "registry_uri": prompt.registry_uri or "none",
        "template_length": len(prompt.template),
        "template_hash": str(abs(hash(prompt.template)) % 10_000_000),
    }


