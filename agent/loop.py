"""The agent: a plain loop over the Messages API with two tools, plus a trace of every step."""
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from pydantic import ValidationError

from agent.prompts import NO_TOOL_CALL_NUDGE, RUN_PYTHON_TOOL, SUBMIT_ANSWER_TOOL, SYSTEM_PROMPT
from agent.schemas import AgentAnswer
from agent.tools import profile_text, run_python

DEFAULT_MODEL = "claude-opus-5-5"
MAX_STEPS = 15
MAX_COST_USD = 0.50
TRACE_DIR = Path("traces")

# USD per million tokens: (input, output, cache write, cache read).
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-opus-4-8": (5.00, 25.00, 6.25, 0.50),
}
_UNKNOWN_MODEL_PRICE = max(PRICES.values())  # if a fallback model answers, over-estimate rather than under


def _cost(model: str, usage) -> float:
    p_in, p_out, p_write, p_read = PRICES.get(model, _UNKNOWN_MODEL_PRICE)
    return (usage.input_tokens * p_in + usage.output_tokens * p_out
            + (usage.cache_creation_input_tokens or 0) * p_write
            + (usage.cache_read_input_tokens or 0) * p_read) / 1e6


def _tool_output(result) -> str:
    parts = [result.stdout.strip()]
    if result.stderr.strip():
        parts.append("STDERR:\n" + result.stderr.strip())
    return "\n".join(p for p in parts if p) or "(no output)"


def _save_trace(trace: dict) -> Path:
    TRACE_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", trace["question"].lower())[:40].strip("-")
    path = TRACE_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{slug}.json"
    path.write_text(json.dumps(trace, indent=2, default=str))
    return path


def run_agent(question: str, data_path: str, model: str = DEFAULT_MODEL, effort: str = "medium",
              client: anthropic.Anthropic | None = None) -> tuple[AgentAnswer | None, dict]:
    """Answer one question. Returns (answer or None, trace). The trace is always saved."""
    client = client or anthropic.Anthropic(max_retries=3, timeout=180)  # SDK retries 429/5xx/timeouts with backoff
    messages = [{"role": "user", "content": f"Data profile:\n{profile_text(data_path)}\n\nQuestion: {question}"}]
    trace = {"question": question, "data_path": str(data_path), "model": model, "effort": effort,
             "started_at": datetime.now(timezone.utc).isoformat(), "steps": [], "stop_reason": None,
             "answer": None, "totals": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
                                         "cache_write_tokens": 0, "cost_usd": 0.0}}
    answer, start = None, time.monotonic()
    try:
        for step in range(1, MAX_STEPS + 1):
            t0 = time.monotonic()
            response = client.beta.messages.create(
                model=model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=[RUN_PYTHON_TOOL, SUBMIT_ANSWER_TOOL],
                messages=messages,
                output_config={"effort": effort},
                cache_control={"type": "ephemeral"},  # cache the growing conversation prefix between steps
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # if the model declines, the API retries on a recommended fallback model
            )
            u, cost = response.usage, _cost(response.model, response.usage)
            totals = trace["totals"]
            totals["input_tokens"] += u.input_tokens
            totals["output_tokens"] += u.output_tokens
            totals["cache_read_tokens"] += u.cache_read_input_tokens or 0
            totals["cache_write_tokens"] += u.cache_creation_input_tokens or 0
            totals["cost_usd"] = round(totals["cost_usd"] + cost, 5)
            record = {"step": step, "model": response.model, "stop_reason": response.stop_reason,
                      "latency_s": round(time.monotonic() - t0, 2), "cost_usd": round(cost, 5),
                      "usage": u.model_dump(include={"input_tokens", "output_tokens", "cache_read_input_tokens",
                                                     "cache_creation_input_tokens"}),
                      "text": [b.text for b in response.content if b.type == "text"], "tool_calls": []}
            trace["steps"].append(record)
            # Append the full content (thinking blocks included) unchanged: the API requires an append-only history.
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason in ("refusal", "max_tokens"):
                trace["stop_reason"] = response.stop_reason
                break
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                messages.append({"role": "user", "content": NO_TOOL_CALL_NUDGE})
                continue

            results = []
            for tu in tool_uses:
                if tu.name == "run_python":
                    out = run_python(tu.input["code"], data_path)
                    content, is_error = _tool_output(out), not out.ok
                    record["tool_calls"].append({"name": tu.name, "code": tu.input["code"], "result": out.model_dump()})
                elif tu.name == "submit_answer":
                    try:
                        answer = AgentAnswer.model_validate(tu.input)
                        content, is_error = "Answer accepted.", False
                    except ValidationError as e:
                        content, is_error = f"Answer rejected, fix and resubmit:\n{e}", True
                    record["tool_calls"].append({"name": tu.name, "input": tu.input, "accepted": not is_error,
                                                 "feedback": None if not is_error else content})
                else:
                    content, is_error = f"Unknown tool {tu.name!r}.", True
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": content, "is_error": is_error})

            if answer is not None:
                trace["stop_reason"] = "submitted"
                break
            if totals["cost_usd"] >= MAX_COST_USD:
                trace["stop_reason"] = "cost_budget"
                break
            messages.append({"role": "user", "content": results})
        else:
            trace["stop_reason"] = "max_steps"
    except anthropic.APIError as e:  # raised only after the SDK's own retries are used up
        trace["stop_reason"] = f"api_error: {type(e).__name__}: {e}"
    finally:
        trace["answer"] = answer.model_dump(mode="json") if answer else None
        trace["latency_s"] = round(time.monotonic() - start, 2)
        trace["trace_path"] = str(_save_trace(trace))
    return answer, trace
