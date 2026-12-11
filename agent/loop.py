"""The agent: a plain loop over OpenAI's Chat Completions API with two tools, plus a trace of every step."""
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import openai
from pydantic import ValidationError

from agent.prompts import NO_TOOL_CALL_NUDGE, RUN_PYTHON_TOOL, SUBMIT_ANSWER_TOOL, SYSTEM_PROMPT
from agent.checks import check_plausibility, check_provenance, reproduction_count, typed_in_code
from agent.schemas import AgentAnswer, Status
from agent.tools import profile_text, run_python

DEFAULT_MODEL = "gpt-5"
MAX_STEPS = 15
MAX_SUBMISSIONS = 3  # first answer + 2 retries with the problems fed back; then flag for human review
MAX_COST_USD = 0.50
TRACE_DIR = Path("traces")

# USD per million tokens: (input, cached input, output). gpt-5 checked against OpenAI's gpt-5 model page in Dec 2026
# ($1.25 / $0.125 / $10). gpt-5-mini is the launch price, not re-checked. Newer models are not listed: they are costed
# high and flagged, never under-counted.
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


MAX_OUTPUT_TOKENS = 16000  # per model call, reasoning included
MIN_OUTPUT_TOKENS = 2000   # below this a step can't do useful work: stop instead of starting it


def _output_budget(messages: list, model: str, spent: float) -> int:
    """Largest max_completion_tokens that cannot push the question over MAX_COST_USD.

    Worst case for the next call: every input token uncached, estimated generously at 2 characters per
    token (real text and code average 3-4), plus every output token at the output price. So the cap is
    hard: checking cost only after a call could overshoot by a whole call (up to ~$0.20 at gpt-5 prices).
    """
    p_in, _, p_out = _price(model)[0]
    input_cost = len(json.dumps(messages, default=str)) / 2 * p_in / 1e6
    affordable = (MAX_COST_USD - spent - input_cost) * 1e6 / p_out
    return int(min(MAX_OUTPUT_TOKENS, affordable))


def _tool_output(result) -> str:
    parts = [result.stdout.strip()]
    if result.stderr.strip():
        parts.append("STDERR:\n" + result.stderr.strip())
    return "\n".join(p for p in parts if p) or "(no output)"


def _save_trace(trace: dict) -> Path:
    TRACE_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", trace["question"].lower())[:40].strip("-")
    # A short random suffix keeps parallel runs of the same question from overwriting each other.
    path = TRACE_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{slug}_{uuid.uuid4().hex[:6]}.json"
    path.write_text(json.dumps(trace, indent=2, default=str))
    return path


def review_submission(args: dict, sources: list[str], outputs: list[str], last_attempt: bool,
                      warned: set[str] | None = None,
                      codes: list[str] | None = None) -> tuple[AgentAnswer | None, list[str]]:
    """Check a submitted answer in code. Returns (accepted answer or None, problems found).

    Before the last attempt, any problem rejects the answer so the model can fix it.
    On the last attempt, a well-formed answer is accepted but flagged needs_review, never silently trusted.
    Soft plausibility warnings reject only the first time they are seen (`warned` remembers them across
    attempts): if the agent investigates and resubmits the same values, the answer is accepted with
    confidence capped at medium, because a rate above 100% can occasionally be real.
    """
    warned = set() if warned is None else warned
    args = {k: v for k, v in args.items() if k not in ("needs_review", "code_checks")}  # code-only fields
    try:
        candidate = AgentAnswer.model_validate(args)
    except ValidationError as e:
        return None, [f"{'.'.join(map(str, err['loc'])) or 'answer'}: {err['msg']}" for err in e.errors()]

    provenance = check_provenance(candidate, sources)
    hard, soft = check_plausibility(candidate) if candidate.status == Status.answered else ([], [])
    if candidate.status == Status.answered:
        soft += typed_in_code(candidate.result, codes or [])
    new_soft = [w for w in soft if w not in warned]
    warned.update(soft)
    problems = provenance + hard
    if (problems or new_soft) and not last_attempt:
        return None, problems + [f"Plausibility check: {w}" for w in new_soft]
    if provenance:
        candidate.needs_review = True
        candidate.code_checks += [f"FAILED provenance: {p}" for p in provenance]
    else:
        candidate.code_checks.append("provenance: every reported value appears in printed output")
    if hard:
        candidate.needs_review = True
        candidate.code_checks += [f"FAILED plausibility: {p}" for p in hard]
    if new_soft:  # only possible on the last attempt: the agent never got to investigate
        candidate.needs_review = True
        candidate.code_checks += [f"UNCHECKED plausibility: {w}" for w in new_soft]
    elif soft:
        candidate.code_checks += [f"plausibility warning kept after the agent re-checked: {w}" for w in soft]
        if candidate.confidence == "high":
            candidate.confidence = "medium"
            candidate.code_checks.append("confidence capped from high to medium (plausibility warning)")

    if candidate.status == Status.answered:
        runs = reproduction_count(candidate.result, outputs)
        if runs >= 2:
            candidate.code_checks.append(f"reproduction: headline result appears in {runs} separate code runs")
        else:
            candidate.code_checks.append("reproduction: headline result was computed in only one code run")
            if candidate.confidence == "high":
                candidate.confidence = "medium"
                candidate.code_checks.append("confidence capped from high to medium (result not reproduced)")
    return candidate, problems


def run_agent(question: str, data_path: str, model: str = DEFAULT_MODEL, effort: str = "medium",
              client: openai.OpenAI | None = None, context: str | None = None) -> tuple[AgentAnswer | None, dict]:
    """Answer one question. Returns (answer or None, trace). The trace is always saved.

    `context` is the user's answer to an earlier clarifying question (e.g. "use calendar Q4 2011").
    It is shown with the question, and numbers in it count as sources, like numbers in the question.
    """
    profile = profile_text(data_path)
    asked = f"{question}\n\nContext from the user (answers to earlier clarifying questions): {context}" if context else question
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Data profile:\n{profile}\n\nQuestion: {asked}"},
    ]
    outputs: list[str] = []  # printed output of every code run, in order
    codes: list[str] = []    # the code of every run, to spot results typed in rather than computed
    submissions, gave_up = 0, False
    warned: set[str] = set()  # soft plausibility warnings already shown to the model
    trace = {"question": question, "context": context, "data_path": str(data_path), "model": model, "effort": effort,
             "started_at": datetime.now(timezone.utc).isoformat(), "steps": [], "stop_reason": None,
             "answer": None, "price_known": True,
             "totals": {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                        "reasoning_tokens": 0, "cost_usd": 0.0}}
    answer, start = None, time.monotonic()
    try:
        # The SDK retries connection errors, 408/409/429 and 5xx with backoff; it raises if the key is missing.
        client = client or openai.OpenAI(max_retries=3, timeout=180)
        for step in range(1, MAX_STEPS + 1):
            budget = _output_budget(messages, model, trace["totals"]["cost_usd"])
            if budget < MIN_OUTPUT_TOKENS:
                trace["stop_reason"] = "cost_budget"
                break
            t0 = time.monotonic()
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=[RUN_PYTHON_TOOL, SUBMIT_ANSWER_TOOL],
                parallel_tool_calls=False,  # one action per step: easier to follow in the trace
                reasoning_effort=effort,
                max_completion_tokens=budget,  # never more than the remaining budget can pay for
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
                        codes.append(args["code"])
                        content = _tool_output(out) if out.ok else "ERROR:\n" + _tool_output(out)
                        if out.stdout.strip():
                            outputs.append(out.stdout)  # what the model saw; the source of truth for checks
                        record["tool_calls"].append({"name": name, "code": args["code"], "result": out.model_dump()})
                    elif name == "submit_answer":
                        submissions += 1
                        last_attempt = submissions >= MAX_SUBMISSIONS
                        answer, problems = review_submission(args, [profile, asked] + outputs, outputs, last_attempt, warned, codes)
                        if answer is not None:
                            content = "Answer accepted."
                        elif last_attempt:
                            gave_up = True
                            content = "Answer rejected and no attempts left; the question goes to human review."
                        else:
                            content = ("ERROR: answer rejected, fix and resubmit "
                                       f"({MAX_SUBMISSIONS - submissions} attempt(s) left):\n- " + "\n- ".join(problems))
                        record["tool_calls"].append({"name": name, "input": args, "attempt": submissions,
                                                     "accepted": answer is not None, "problems": problems})
                    else:
                        content = f"ERROR: unknown tool {name!r}."
                # Every tool call must get a reply message with its id, or the next request is rejected.
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

            if answer is not None:
                trace["stop_reason"] = "needs_review" if answer.needs_review else "submitted"
                break
            if gave_up:
                trace["stop_reason"] = "needs_review"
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
