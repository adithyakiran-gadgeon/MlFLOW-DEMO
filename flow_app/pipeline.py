from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Literal

import mlflow
from openai import OpenAI
from mlflow.entities import SpanType
from mlflow.entities import AssessmentSource, AssessmentSourceType

from flow_app.prompting import PromptSpec, get_prompt, log_prompt_as_artifacts


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "into",
    "is",
    "it",
    "no",
    "not",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "will",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True)
class NodeResult:
    name: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    attributes: Dict[str, Any]


def _extract_final_text(summary: Any) -> str:
    if isinstance(summary, str):
        return summary.strip()
    if isinstance(summary, dict):
        for key in ["summary", "final_text", "text", "_raw"]:
            value = summary.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _groq_client(api_key: str) -> OpenAI:
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


def _render_prompt(template: str, *, text: str) -> str:
    return template.replace("{{text}}", text)


@contextmanager
def _child_span(name: str, *, parent_span) -> Any:
    """
    Force parent-child relationships so MLflow UI shows a single trace with nested spans.
    """
    # Prefer the built-in context manager nesting; it is the most reliable way
    # to keep all nodes under a single root trace in OSS deployments.
    # parent_span is kept in signature for compatibility with older experiments.
    with mlflow.start_span(name=name) as span:
        yield span

def _llm_json(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> Tuple[Dict[str, Any], str, int]:
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    latency_ms = int((time.time() - t0) * 1000)
    content = (resp.choices[0].message.content or "").strip()
    try:
        parsed = json.loads(content)
    except Exception:
        parsed = {"_raw": content}
    return parsed, content, latency_ms


def _safe_usage(resp: Any) -> Dict[str, Any]:
    usage = getattr(resp, "usage", None)
    if not usage:
        return {}
    out: Dict[str, Any] = {}
    for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
        v = getattr(usage, k, None)
        if v is not None:
            out[k] = int(v)
    return out


def _set_mlflow_token_usage(span: Any, usage: Dict[str, Any]) -> None:
    """
    Emit MLflow-standard token usage fields so the UI can aggregate token charts.
    See: https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/
    """
    if not usage:
        return
    input_tokens = int(usage.get("prompt_tokens", 0) or 0)
    output_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
    token_usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    # MLflow UI expects this key for tokens-per-trace aggregation.
    span.set_attribute("mlflow.chat.tokenUsage", token_usage)
    # Also add the OpenTelemetry-ish keys for interoperability / future mapping.
    span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
    span.set_attribute("gen_ai.usage.total_tokens", total_tokens)


def node_remove_stopwords(text: str) -> Tuple[str, NodeResult]:
    with mlflow.start_span(name="remove_stopwords") as span:
        t0 = time.time()
        span.set_inputs({"text": text})
        tokens = re.findall(r"\b\w+\b", text)
        filtered = [t for t in tokens if t.lower() not in STOPWORDS]
        out = " ".join(filtered)
        latency_ms = int((time.time() - t0) * 1000)
        span.set_outputs({"filtered_text": out, "removed_count": len(tokens) - len(filtered), "latency_ms": latency_ms})
        span.set_attribute("node.type", "preprocess")
        span.set_attribute("node.latency_ms", latency_ms)
        return out, NodeResult(
            name="remove_stopwords",
            inputs={"text": text},
            outputs={"filtered_text": out, "removed_count": len(tokens) - len(filtered), "latency_ms": latency_ms},
            attributes={"node.type": "preprocess", "node.latency_ms": latency_ms},
        )


def node_tokenize(text: str) -> Tuple[List[str], NodeResult]:
    with mlflow.start_span(name="tokenize") as span:
        t0 = time.time()
        span.set_inputs({"text": text})
        toks = re.findall(r"\b\w+\b", text)
        latency_ms = int((time.time() - t0) * 1000)
        span.set_outputs({"tokens": toks, "token_count": len(toks), "latency_ms": latency_ms})
        span.set_attribute("node.type", "transform")
        span.set_attribute("node.latency_ms", latency_ms)
        return toks, NodeResult(
            name="tokenize",
            inputs={"text": text},
            outputs={"tokens": toks, "token_count": len(toks), "latency_ms": latency_ms},
            attributes={"node.type": "transform", "node.latency_ms": latency_ms},
        )


def node_structure_json(original_text: str, filtered_text: str, tokens: List[str]) -> Tuple[Dict[str, Any], NodeResult]:
    with mlflow.start_span(name="structure_json") as span:
        t0 = time.time()
        payload = {
            "original_text": original_text,
            "filtered_text": filtered_text,
            "tokens": tokens,
            "stats": {
                "original_chars": len(original_text),
                "filtered_chars": len(filtered_text),
                "token_count": len(tokens),
            },
        }
        span.set_inputs({"original_text": original_text, "filtered_text": filtered_text, "token_count": len(tokens)})
        latency_ms = int((time.time() - t0) * 1000)
        span.set_outputs({"payload": payload, "latency_ms": latency_ms})
        span.set_attribute("node.type", "structure")
        span.set_attribute("node.latency_ms", latency_ms)
        return payload, NodeResult(
            name="structure_json",
            inputs={"original_text": original_text, "filtered_text": filtered_text, "token_count": len(tokens)},
            outputs={"payload": payload, "latency_ms": latency_ms},
            attributes={"node.type": "structure", "node.latency_ms": latency_ms},
        )


def node_summarize_llm(
    structured: Dict[str, Any],
    *,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    api_key: str,
    prompt: PromptSpec,
) -> Tuple[str, NodeResult]:
    with mlflow.start_span(name="summarize_llm", span_type=SpanType.CHAT_MODEL) as span:
        span.set_attribute("node.type", "llm")
        span.set_attribute("llm.model", model)
        span.set_attribute("prompt.name", prompt.name)
        span.set_attribute("prompt.version", prompt.version)
        if prompt.registry_uri:
            span.set_attribute("prompt.registry_uri", prompt.registry_uri)

        rendered = _render_prompt(prompt.template, text=structured["original_text"])
        system_prompt = "You are a concise assistant. Return only the final summary paragraph."
        span.set_inputs(
            {
                "model": model,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "system_prompt": system_prompt,
                "prompt_name": prompt.name,
                "prompt_version": prompt.version,
                "rendered_prompt": rendered,
            }
        )

        client = _groq_client(api_key)
        t0 = time.time()
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": rendered},
            ],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        latency_ms = int((time.time() - t0) * 1000)

        content = (resp.choices[0].message.content or "").strip()
        model_id = getattr(resp, "model", None) or model
        usage = _safe_usage(resp)
        _set_mlflow_token_usage(span, usage)

        span.set_outputs(
            {
                "raw_response": content,
                "final_text": content,
                "latency_ms": latency_ms,
                "model_id": model_id,
                "usage": usage,
            }
        )
        span.set_attribute("llm.latency_ms", latency_ms)
        span.set_attribute("llm.model_id", str(model_id))
        span.set_attribute("mlflow.llm.model", str(model_id))

        return content, NodeResult(
            name="summarize_llm",
            inputs={
                "model": model,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "system_prompt": system_prompt,
                "prompt": rendered,
            },
            outputs={"final_text": content, "raw_response": content, "latency_ms": latency_ms, "model_id": model_id, "usage": usage},
            attributes={"node.type": "llm", "llm.model": model, "llm.model_id": model_id, "llm.latency_ms": latency_ms},
        )


def node_judge_summary(
    *,
    original_text: str,
    summary_text: str,
    api_key: str,
    judge_model: str,
    judge_temperature: float = 0.0,
    judge_top_p: float = 1.0,
    judge_max_tokens: int = 512,
) -> Tuple[Dict[str, Any], NodeResult]:
    """
    LLM-as-a-judge span. Returns structured scores for dashboards + A/B comparisons.
    """
    with mlflow.start_span(name="judge_summary", span_type=SpanType.CHAT_MODEL) as span:
        system_prompt = (
            "You are a strict evaluator of summaries. "
            "Score the summary against the source text. "
            "Return only valid JSON."
        )
        user_prompt = (
            "Evaluate the SUMMARY against the SOURCE.\n\n"
            "Return JSON with:\n"
            "- faithfulness: integer 1-5\n"
            "- coverage: integer 1-5\n"
            "- clarity: integer 1-5\n"
            "- conciseness: integer 1-5\n"
            "- overall: integer 1-5\n"
            "- issues: array of strings (can be empty)\n"
            "- rationale: short string (<= 3 sentences)\n\n"
            f"SOURCE:\n{original_text}\n\nSUMMARY:\n{summary_text}"
        )

        span.set_attribute("node.type", "judge")
        span.set_attribute("llm.role", "judge")
        span.set_attribute("llm.model", judge_model)
        span.set_inputs(
            {
                "judge_model": judge_model,
                "temperature": judge_temperature,
                "top_p": judge_top_p,
                "max_tokens": judge_max_tokens,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )

        client = _groq_client(api_key)
        t0 = time.time()
        resp = client.chat.completions.create(
            model=judge_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=judge_temperature,
            top_p=judge_top_p,
            max_tokens=judge_max_tokens,
        )
        latency_ms = int((time.time() - t0) * 1000)
        content = (resp.choices[0].message.content or "").strip()

        try:
            judged = json.loads(content)
        except Exception:
            judged = {"_raw": content}

        model_id = getattr(resp, "model", None) or judge_model
        usage = _safe_usage(resp)
        _set_mlflow_token_usage(span, usage)

        span.set_attribute("llm.latency_ms", latency_ms)
        span.set_attribute("llm.model_id", str(model_id))
        span.set_attribute("mlflow.llm.model", str(model_id))

        span.set_outputs(
            {
                "judgement": judged,
                "raw_response": content,
                "latency_ms": latency_ms,
                "model_id": model_id,
                "usage": usage,
            }
        )

        return judged, NodeResult(
            name="judge_summary",
            inputs={
                "judge_model": judge_model,
                "system_prompt": system_prompt,
            },
            outputs={
                "judgement": judged,
                "latency_ms": latency_ms,
                "model_id": model_id,
                "usage": usage,
            },
            attributes={
                "node.type": "judge",
                "llm.role": "judge",
                "llm.model": judge_model,
                "llm.model_id": model_id,
                "llm.latency_ms": latency_ms,
            },
        )

def run_llm_loop_flow(
    text: str,
    *,
    api_key: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    prompt: PromptSpec,
) -> Tuple[str, List[NodeResult], Dict[str, Any], Dict[str, Any]]:
    """
    Iterative, single-trace LLM flow.
    The LLM chooses an action each iteration and updates state until it returns action="done".
    """
    client = _groq_client(api_key)

    t0_total = time.time()
    state: Dict[str, Any] = {
        "original_text": text,
        "filtered_text": None,
        "tokens": None,
        "structured": None,
        "summary": None,
    }

    nodes: List[NodeResult] = []
    time_breakdown_ms: Dict[str, int] = {}
    token_usage_total: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last_model_id = model
    system_prompt_used = "You are a concise assistant. Return only the final summary paragraph."

    def add_usage(u: Dict[str, Any]) -> None:
        for k in token_usage_total:
            if k in u:
                token_usage_total[k] += int(u[k])

    with mlflow.start_span(name="llm_flow", span_type=SpanType.AGENT) as root:
        root.set_attribute("node.type", "agent_loop")
        root.set_attribute("llm.model", model)
        root.set_attribute("prompt.name", prompt.name)
        root.set_attribute("prompt.version", prompt.version)
        if prompt.registry_uri:
            root.set_attribute("prompt.registry_uri", prompt.registry_uri)
        root.set_inputs({"text": text, "model": model, "prompt_name": prompt.name, "prompt_version": prompt.version})

        max_iters = 8
        last_action = None
        for i in range(1, max_iters + 1):
            # Planner step: choose next action
            with mlflow.start_span(f"iter_{i}_plan", span_type=SpanType.CHAT_MODEL) as plan_span:
                plan_span.set_attribute("node.type", "planner")
                system = "Return only valid JSON."
                user = (
                    "You are an agent running a text summarization pipeline.\n"
                    "Choose the NEXT action to run based on current state.\n\n"
                    "Allowed actions: remove_stopwords, tokenize, structure_json, summarize, done.\n"
                    "Rules:\n"
                    "- If filtered_text is null -> choose remove_stopwords\n"
                    "- Else if tokens is null -> choose tokenize\n"
                    "- Else if structured is null -> choose structure_json\n"
                    "- Else if summary is null -> choose summarize\n"
                    "- Else choose done\n"
                    "- Never repeat the same action twice in a row unless necessary.\n\n"
                    "Return JSON: {\"action\": string, \"reason\": string}\n\n"
                    f"State:\n{json.dumps(state, ensure_ascii=False)[:6000]}"
                )
                plan_span.set_inputs({"system": system, "user": user})
                parsed, raw, lat = _llm_json(
                    client,
                    model=model,
                    system=system,
                    user=user,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                action = str(parsed.get("action", "")).strip()
                if action not in {"remove_stopwords", "tokenize", "structure_json", "summarize", "done"}:
                    # deterministic fallback
                    if state["filtered_text"] is None:
                        action = "remove_stopwords"
                    elif state["tokens"] is None:
                        action = "tokenize"
                    elif state["structured"] is None:
                        action = "structure_json"
                    elif state["summary"] is None:
                        action = "summarize"
                    else:
                        action = "done"
                if last_action == action and action != "done":
                    # avoid accidental loops
                    action = "done" if state["summary"] is not None else action

                plan_span.set_outputs({"parsed": parsed, "raw": raw, "latency_ms": lat, "action": action})
                time_breakdown_ms[f"iter_{i}_plan"] = lat
                last_action = action

            if action == "done":
                break

            # Execute the chosen action
            with mlflow.start_span(f"iter_{i}_{action}", span_type=SpanType.CHAT_MODEL) as exec_span:
                exec_span.set_attribute("node.type", "llm_node")
                exec_span.set_attribute("iteration", i)
                exec_span.set_attribute("action", action)

                system = "Return only valid JSON."
                if action == "remove_stopwords":
                    user = (
                        "Remove common English stopwords from the text.\n"
                        "Return JSON: {\"filtered_text\": string, \"removed_estimate\": number}.\n\n"
                        f"Text:\n{state['original_text']}"
                    )
                elif action == "tokenize":
                    user = (
                        "Tokenize the text into word tokens.\n"
                        "Return JSON: {\"tokens\": [string], \"token_count\": number}.\n\n"
                        f"Text:\n{state['filtered_text']}"
                    )
                elif action == "structure_json":
                    user = (
                        "Create a structured JSON object for downstream summarization.\n"
                        "Return JSON: {\"original_text\": string, \"filtered_text\": string, \"tokens\": [string],"
                        " \"stats\": {\"original_chars\": number, \"filtered_chars\": number, \"token_count\": number}}.\n\n"
                        f"Original text:\n{state['original_text']}\n\n"
                        f"Filtered text:\n{state['filtered_text']}\n\n"
                        f"Tokens:\n{json.dumps(state['tokens'], ensure_ascii=False)}"
                    )
                else:  # summarize
                    rendered = _render_prompt(prompt.template, text=state["original_text"])
                    system = system_prompt_used
                    user = rendered

                exec_span.set_inputs({"system": system, "user": user, "model": model})

                # Use raw OpenAI response here to extract model + usage if present
                t0 = time.time()
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                lat_ms = int((time.time() - t0) * 1000)
                content = (resp.choices[0].message.content or "").strip()
                try:
                    parsed_out = json.loads(content)
                except Exception:
                    parsed_out = {"_raw": content}

                usage = _safe_usage(resp)
                add_usage(usage)
                _set_mlflow_token_usage(exec_span, usage)
                model_id = getattr(resp, "model", None) or model
                last_model_id = str(model_id)

                # Update state
                if action == "remove_stopwords":
                    state["filtered_text"] = str(parsed_out.get("filtered_text", "")).strip() or state["original_text"]
                elif action == "tokenize":
                    toks = parsed_out.get("tokens", [])
                    state["tokens"] = toks if isinstance(toks, list) else []
                elif action == "structure_json":
                    structured = parsed_out if isinstance(parsed_out, dict) else {}
                    structured.setdefault("original_text", state["original_text"])
                    structured.setdefault("filtered_text", state["filtered_text"])
                    structured.setdefault("tokens", state["tokens"])
                    structured.setdefault(
                        "stats",
                        {
                            "original_chars": len(state["original_text"]),
                            "filtered_chars": len(state["filtered_text"] or ""),
                            "token_count": len(state["tokens"] or []),
                        },
                    )
                    state["structured"] = structured
                else:  # summarize
                    state["summary"] = content
                    system_prompt_used = system

                exec_span.set_attribute("llm.model_id", str(model_id))
                exec_span.set_attribute("llm.latency_ms", lat_ms)
                exec_span.set_attribute("mlflow.llm.model", str(model_id))
                for k, v in usage.items():
                    exec_span.set_attribute(f"llm.usage.{k}", v)

                exec_span.set_outputs(
                    {
                        "parsed": parsed_out,
                        "raw": content,
                        "latency_ms": lat_ms,
                        "model_id": model_id,
                        "usage": usage,
                        "state_snapshot": state,
                    }
                )

                nodes.append(
                    NodeResult(
                        name=f"iter_{i}_{action}",
                        inputs={"action": action, "iteration": i, "model": model, "prompt_or_input": user[:2000]},
                        outputs={"parsed": parsed_out, "raw_response": content, "latency_ms": lat_ms, "usage": usage, "model_id": model_id},
                        attributes={"node.type": "llm_node", "iteration": i, "action": action, "llm.model_id": model_id},
                    )
                )
                time_breakdown_ms[f"iter_{i}_{action}"] = lat_ms

        total_ms = int((time.time() - t0_total) * 1000)
        root.set_attribute("total_ms", total_ms)
        for k, v in token_usage_total.items():
            root.set_attribute(f"llm.usage_total.{k}", v)
        # Set aggregated token usage at trace root for UI headers.
        _set_mlflow_token_usage(
            root,
            {
                "prompt_tokens": token_usage_total.get("prompt_tokens", 0),
                "completion_tokens": token_usage_total.get("completion_tokens", 0),
                "total_tokens": token_usage_total.get("total_tokens", 0),
            },
        )
        root.set_outputs({"summary": state["summary"], "time_breakdown_ms": time_breakdown_ms, "token_usage_total": token_usage_total})

        # Also log metrics at run-level for easy charts
        mlflow.log_metric("total_time_ms", total_ms)
        for name, ms in time_breakdown_ms.items():
            mlflow.log_metric(f"time_ms.{name}", ms)
        for k, v in token_usage_total.items():
            if v:
                mlflow.log_metric(f"llm_usage_total.{k}", v)

        structured_out = state["structured"] or {
            "original_text": state["original_text"],
            "filtered_text": state["filtered_text"],
            "tokens": state["tokens"],
            "stats": {"original_chars": len(state["original_text"])},
        }
        summary_out = _extract_final_text(state["summary"])
        meta = {
            "total_time_ms": total_ms,
            "time_breakdown_ms": time_breakdown_ms,
            "model_id": last_model_id,
            "system_prompt": system_prompt_used,
            "token_usage_total": token_usage_total,
        }
        return summary_out, nodes, structured_out, meta


def run_pipeline(
    text: str,
    *,
    session_id: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    model: str = "llama-3.3-70b-versatile",
    judge_model: str = "llama-3.1-8b-instant",
    judge_temperature: float = 0.0,
    judge_top_p: float = 1.0,
    judge_max_tokens: int = 512,
    groq_api_key: Optional[str] = None,
    mode: Literal["code_nodes", "llm_loop"] = "code_nodes",
) -> Dict[str, Any]:
    api_key = groq_api_key or os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY. Set it in environment or .env.")

    prompt = get_prompt()

    with mlflow.start_run(run_name="flow-summarize") as run:
        mlflow.set_tag("app", "flow-summarizer")
        mlflow.set_tag("session_id", session_id)
        mlflow.set_tag("prompt.name", prompt.name)
        mlflow.set_tag("prompt.version", prompt.version)
        if prompt.registry_uri:
            mlflow.set_tag("prompt.registry_uri", prompt.registry_uri)
        # Add metadata tags for easy filtering and comparison in MLflow UI
        mlflow.set_tag("llm.model", model)
        mlflow.set_tag("llm.temperature", str(temperature))
        mlflow.set_tag("llm.top_p", str(top_p))
        mlflow.set_tag("llm.max_tokens", str(max_tokens))
        mlflow.set_tag("llm.mode", mode)
        mlflow.set_tag("judge.model", judge_model)
        mlflow.set_tag("judge.temperature", str(judge_temperature))
        # Reserved key used by MLflow Tracing to associate traces with sessions.
        # Include prompt information in trace metadata
        trace_metadata = {
            "mlflow.trace.session": session_id,
            "prompt.name": prompt.name,
            "prompt.version": prompt.version,
        }
        if prompt.registry_uri:
            trace_metadata["prompt.registry_uri"] = prompt.registry_uri
        with mlflow.tracing.context(metadata=trace_metadata):
            mlflow.log_param("temperature", temperature)
            mlflow.log_param("top_p", top_p)
            mlflow.log_param("max_tokens", max_tokens)
            mlflow.log_param("model", model)
            mlflow.log_param("mode", mode)
            mlflow.log_param("judge_model", judge_model)
            mlflow.log_param("judge_temperature", judge_temperature)
            mlflow.log_param("judge_top_p", judge_top_p)
            mlflow.log_param("judge_max_tokens", judge_max_tokens)
            mlflow.log_param("input_text_length", len(text))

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
            mlflow.log_text(text, artifact_file="inputs/original_text.txt")

            # Single root span per run so all nodes show in one graph.
            with mlflow.start_span("pipeline_root") as root_span:
                root_span.set_attribute("mode", mode)
                root_span.set_attribute("llm.model", model)
                root_span.set_attribute("prompt.name", prompt.name)
                root_span.set_attribute("prompt.version", prompt.version)
                root_span.set_attribute("prompt.template_length", len(prompt.template))
                if prompt.registry_uri:
                    root_span.set_attribute("prompt.registry_uri", prompt.registry_uri)
                root_span.set_inputs({
                    "text": text,
                    "prompt_name": prompt.name,
                    "prompt_version": prompt.version,
                })
                trace_id = getattr(root_span, "trace_id", None)

                if mode == "llm_loop":
                    summary, nodes, structured, meta = run_llm_loop_flow(
                        text,
                        api_key=api_key,
                        model=model,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        prompt=prompt,
                    )
                    nodes_payload = [asdict(n) for n in nodes]
                else:
                    filtered, r1 = node_remove_stopwords(text)
                    tokens, r2 = node_tokenize(filtered)
                    structured, r3 = node_structure_json(text, filtered, tokens)
                    summary, r4 = node_summarize_llm(
                        structured,
                        model=model,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        api_key=api_key,
                        prompt=prompt,
                    )

                    nodes = [r1, r2, r3, r4]
                    nodes_payload = [asdict(n) for n in nodes]
                    total_time_ms = sum(
                        int(node.outputs.get("latency_ms", 0))
                        for node in nodes
                    )
                    time_breakdown_ms = {
                        node.name: int(node.outputs.get("latency_ms", 0))
                        for node in nodes
                    }
                    meta = {
                        "total_time_ms": total_time_ms,
                        "time_breakdown_ms": time_breakdown_ms,
                        "model_id": r4.outputs.get("model_id", model),
                        "system_prompt": r4.inputs.get("system_prompt", ""),
                        "token_usage_total": r4.outputs.get("usage", {}),
                    }

                # Judge (separate model) for all modes
                judged, judge_node = node_judge_summary(
                    original_text=text,
                    summary_text=summary,
                    api_key=api_key,
                    judge_model=judge_model,
                    judge_temperature=judge_temperature,
                    judge_top_p=judge_top_p,
                    judge_max_tokens=judge_max_tokens,
                )
                nodes_payload.append(asdict(judge_node))

                # Log judge as metrics for comparisons
                if isinstance(judged, dict):
                    for k in ["faithfulness", "coverage", "clarity", "conciseness", "overall"]:
                        v = judged.get(k)
                        if isinstance(v, (int, float)):
                            mlflow.log_metric(f"judge.{k}", float(v))
                    mlflow.log_text(json.dumps(judged, indent=2), artifact_file="outputs/judge.json")
                    meta["judge"] = judged
                    meta["judge_model_id"] = judge_node.outputs.get("model_id", judge_model)
                    meta["judge_system_prompt"] = judge_node.inputs.get("system_prompt", "")
                    mlflow.set_tag("judge_executed", "true")

                    # Also log feedback assessments to the trace (shows up in MLflow UI trace assessments).
                    if trace_id:
                        source = AssessmentSource(
                            source_type=AssessmentSourceType.LLM_JUDGE,
                            source_id=str(meta.get("judge_model_id", judge_model)),
                        )
                        rationale = judged.get("rationale") if isinstance(judged.get("rationale"), str) else None

                        # Structured feedback
                        mlflow.log_feedback(
                            trace_id=trace_id,
                            name="judge.scores",
                            value={k: judged.get(k) for k in ["faithfulness", "coverage", "clarity", "conciseness", "overall"]},
                            source=source,
                            rationale=rationale,
                            metadata={"judge_model": judge_model},
                        )

                        # Individual feedback items
                        for k in ["faithfulness", "coverage", "clarity", "conciseness", "overall"]:
                            v = judged.get(k)
                            if isinstance(v, (int, float)):
                                mlflow.log_feedback(
                                    trace_id=trace_id,
                                    name=f"judge.{k}",
                                    value=float(v),
                                    source=source,
                                    rationale=rationale,
                                    metadata={"judge_model": judge_model},
                                )

                root_span.set_outputs({
                    "summary": summary,
                    "prompt_name": prompt.name,
                    "prompt_version": prompt.version,
                    "summary_length": len(summary) if isinstance(summary, str) else 0,
                })

            # Log all meta metrics to MLflow for comparison in the UI
            mlflow.log_metric("total_time_ms", meta.get("total_time_ms", 0))
            time_breakdown = meta.get("time_breakdown_ms", {})
            for node_name, latency_ms in time_breakdown.items():
                mlflow.log_metric(f"latency_ms.{node_name}", int(latency_ms))
            
            # Log token usage if available
            token_usage = meta.get("token_usage_total", {})
            for token_type, count in token_usage.items():
                mlflow.log_metric(f"tokens.{token_type}", int(count))

            mlflow.log_text(json.dumps(nodes_payload, indent=2), artifact_file="pipeline/nodes.json")
            mlflow.log_text(json.dumps(structured, indent=2), artifact_file="pipeline/structured.json")
            mlflow.log_text(json.dumps(summary, indent=2), artifact_file="outputs/summary.json")

            return {
                "run_id": run.info.run_id,
                "session_id": session_id,
                "prompt": asdict(prompt),
                "nodes": nodes_payload,
                "structured": structured,
                "summary": summary,
                "meta": meta,
            }

