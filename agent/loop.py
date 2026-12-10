"""The agent: a plain loop over OpenAI's Chat Completions API with two tools, plus a trace of every step."""
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import openai
from pydantic import ValidationError

from agent.prompts import NO_TOOL_CALL_NUDGE, RUN_PYTHON_TOOL, SUBMIT_ANSWER_TOOL, SYSTEM_PROMPT
from agent.schemas import AgentAnswer
from agent.tools import profile_text, run_python

DEFAULT_MODEL = "gpt-5"
MAX_STEPS = 15
MAX_COST_USD = 0.50
TRACE_DIR = Path("traces")

# USD per million tokens: (input, cached input, output). Verify against OpenAI's pricing page before relying on it.
PRICES = {
    "gpt-5": (1.25, 0.125, 10.00),
    "gpt-5-mini": (0.25, 0.025, 2.00),
}
# Unknown model: assume a high price so the cost cap stops early rather than late, and flag it in the trace.
_UNKNOWN_MODEL_PRICE = (15.00, 15.00, 60.00)


def _price(model: str) -> tuple[tuple[float, float, float], bool]:
    # The API may return a dated snapshot name, e.g. "gpt-5-2025-08-07": match on the longest known prefix.
    for name in sorted(PRICES, key=len, reverse=True):
        if model == name or model.startswith(name + "-2"):
            return PRICES[name], True
    return _UNKNOWN_MODEL_PRICE, False


def _cost(model: str, usage) -> tuple[float, bool]:
    (p_in, p_cached, p_out), known = _price(model)
    cached = (usage.prompt_tokens_details.cached_tokens or 0) if usage.prompt_tokens_details else 0
    # prompt_tokens includes the cached tokens; completion_tokens includes reasoning tokens.
    cost = ((usage.prompt_tokens - cached) * p_in + cached * p_cached + usage.completion_tokens * p_out) / 1e6
    return cost, known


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
              client: openai.OpenAI | None = None) -> tuple[AgentAnswer | None, dict]:
    """Answer one question. Returns (answer or None, trace). The trace is always saved."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Data profile:\n{profile_text(data_path)}\n\nQuestion: {question}"},
    ]
    trace = {"question": question, "data_path": str(data_path), "model": model, "effort": effort,
             "started_at": datetime.now(timezone.utc).isoformat(), "steps": [], "stop_reason": None,
             "answer": None, "price_known": True,
             "totals": {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                        "reasoning_tokens": 0, "cost_usd": 0.0}}
    answer, start = None, time.monotonic()
    try:
        # The SDK retries connection errors, 408/409/429 and 5xx with backoff; it raises if the key is missing.
        client = client or openai.OpenAI(max_retries=3, timeout=180)
        for step in range(1, MAX_STEPS + 1):
            t0 = time.monotonic()
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=[RUN_PYTHON_TOOL, SUBMIT_ANSWER_TOOL],
                parallel_tool_calls=False,  # one action per step: easier to follow in the trace
                reasoning_effort=effort,
                max_completion_tokens=16000,
            )
            choice, u = response.choices[0], response.usage
            msg = choice.message
            cost, known = _cost(response.model, u)
            trace["price_known"] &= known
            totals = trace["totals"]
            cached = (u.prompt_tokens_details.cached_tokens or 0) if u.prompt_tokens_details else 0
            reasoning = (u.completion_tokens_details.reasoning_tokens or 0) if u.completion_tokens_details else 0
            totals["prompt_tokens"] += u.prompt_tokens
            totals["cached_tokens"] += cached
            totals["completion_tokens"] += u.completion_tokens
            totals["reasoning_tokens"] += reasoning
            totals["cost_usd"] = round(totals["cost_usd"] + cost, 5)
            record = {"step": step, "model": response.model, "finish_reason": choice.finish_reason,
                      "latency_s": round(time.monotonic() - t0, 2), "cost_usd": round(cost, 5),
                      "usage": {"prompt_tokens": u.prompt_tokens, "cached_tokens": cached,
                                "completion_tokens": u.completion_tokens, "reasoning_tokens": reasoning},
                      "text": msg.content, "refusal": msg.refusal, "tool_calls": []}
            trace["steps"].append(record)
            messages.append(msg.model_dump(exclude_none=True))  # assistant turn, including its tool calls

            if msg.refusal or choice.finish_reason in ("length", "content_filter"):
                trace["stop_reason"] = "refusal" if msg.refusal else choice.finish_reason
                break
            if not msg.tool_calls:
                messages.append({"role": "user", "content": NO_TOOL_CALL_NUDGE})
                continue

            for call in msg.tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments)
                except json.JSONDecodeError as e:
                    content = f"ERROR: arguments were not valid JSON ({e}). Call the tool again."
                    record["tool_calls"].append({"name": name, "raw_arguments": call.function.arguments, "error": content})
                else:
                    if name == "run_python":
                        out = run_python(args["code"], data_path)
                        content = _tool_output(out) if out.ok else "ERROR:\n" + _tool_output(out)
                        record["tool_calls"].append({"name": name, "code": args["code"], "result": out.model_dump()})
                    elif name == "submit_answer":
                        try:
                            answer = AgentAnswer.model_validate(args)
                            content = "Answer accepted."
                        except ValidationError as e:
                            content = f"ERROR: answer rejected, fix and resubmit:\n{e}"
                        record["tool_calls"].append({"name": name, "input": args, "accepted": answer is not None,
                                                     "feedback": None if answer else content})
                    else:
                        content = f"ERROR: unknown tool {name!r}."
                # Every tool call must get a reply message with its id, or the next request is rejected.
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

            if answer is not None:
                trace["stop_reason"] = "submitted"
                break
            if totals["cost_usd"] >= MAX_COST_USD:
                trace["stop_reason"] = "cost_budget"
                break
        else:
            trace["stop_reason"] = "max_steps"
    except openai.OpenAIError as e:  # missing key, or an API error after the SDK's retries are used up
        trace["stop_reason"] = f"api_error: {type(e).__name__}: {e}"
    finally:
        trace["answer"] = answer.model_dump(mode="json") if answer else None
        trace["latency_s"] = round(time.monotonic() - start, 2)
        trace["trace_path"] = str(_save_trace(trace))
    return answer, trace
