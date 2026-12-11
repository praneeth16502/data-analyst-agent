"""Loop scenarios with a scripted fake model (real OpenAI response types), real code tool, real checks.
No API calls and no cost. Uses a small CSV, which also exercises the non-Excel path."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest
from openai.types.chat import ChatCompletion

import agent.loop as loop
from agent.loop import run_agent


def _completion(i, tool=None, args=None, text=None):
    msg = {"role": "assistant", "content": text}
    if tool:
        msg["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                              "function": {"name": tool, "arguments": json.dumps(args)}}]
    return ChatCompletion.model_validate({
        "id": str(i), "object": "chat.completion", "created": 0, "model": "gpt-5",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": msg}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})


class FakeModel:
    def __init__(self, script):
        self.script, self.requests, self.kwargs = [_completion(i, *s) for i, s in enumerate(script)], [], []

    def create(self, **kw):
        self.requests.append(list(kw["messages"]))  # snapshot: the loop keeps appending to the same list
        self.kwargs.append({k: v for k, v in kw.items() if k != "messages"})
        return self.script[len(self.requests) - 1]


def run(script, data):
    fake = FakeModel(script)
    answer, trace = run_agent("Total sales?", str(data), client=NS(chat=NS(completions=fake)))
    return answer, trace, fake


def submit(result, value, confidence="high", status="answered"):
    return {"status": status, "answer": "a", "result": result, "key_numbers":
            [{"label": "total", "value": value, "unit": None}] if value is not None else [],
            "assumptions": [], "confidence": confidence,
            "clarifying_question": "Which year?" if status == "needs_clarification" else None}


TOTAL = ("run_python", {"code": "print('total', df.sales.sum())"})


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "TRACE_DIR", tmp_path / "traces")
    path = tmp_path / "sales.csv"
    pd.DataFrame({"sales": [100.5, 200.25, 50.0]}).to_csv(path, index=False)  # total 350.75
    return path


def test_reproduced_answer_is_accepted_with_model_confidence(data):
    answer, trace, _ = run([TOTAL, TOTAL, ("submit_answer", submit(350.75, 350.75))], data)
    assert trace["stop_reason"] == "submitted" and not answer.needs_review
    assert answer.confidence == "high" and "appears in 2 separate code runs" in answer.code_checks[-1]


def test_single_run_caps_confidence_at_medium(data):
    answer, trace, _ = run([TOTAL, ("submit_answer", submit(350.75, 350.75))], data)
    assert trace["stop_reason"] == "submitted"
    assert answer.confidence == "medium" and "capped" in answer.code_checks[-1]


def test_invented_number_is_rejected_with_feedback_then_fixed(data):
    answer, trace, fake = run([TOTAL, ("submit_answer", submit(352.0, 352.0)),
                               ("submit_answer", submit(350.75, 350.75))], data)
    feedback = fake.requests[2][-1]["content"]
    assert feedback.startswith("ERROR: answer rejected") and "352.0 does not appear" in feedback
    assert "2 attempt(s) left" in feedback
    assert trace["stop_reason"] == "submitted" and answer.result == 350.75 and not answer.needs_review


def test_three_untraceable_answers_are_flagged_for_review_not_trusted(data):
    bad = ("submit_answer", submit(999.0, 999.0))
    answer, trace, _ = run([TOTAL, bad, bad, bad], data)
    assert trace["stop_reason"] == "needs_review" and answer.needs_review
    assert any(c.startswith("FAILED provenance") for c in answer.code_checks)


def test_three_malformed_answers_end_with_no_answer(data):
    bad = ("submit_answer", submit(None, None))  # 'answered' without a result breaks the contract
    answer, trace, _ = run([bad, bad, bad], data)
    assert answer is None and trace["stop_reason"] == "needs_review"
    assert trace["steps"][-1]["tool_calls"][0]["problems"]


def test_clarifying_question_needs_no_numbers(data):
    answer, trace, _ = run([("submit_answer", submit(None, None, "low", "needs_clarification"))], data)
    assert trace["stop_reason"] == "submitted" and answer.status.value == "needs_clarification"


def test_model_cannot_set_code_only_fields(data):
    sneaky = {**submit(999.0, 999.0), "needs_review": False, "code_checks": ["all good"]}
    answer, trace, _ = run([TOTAL, ("submit_answer", sneaky)] * 1 + [("submit_answer", sneaky)] * 2, data)
    assert answer.needs_review and "all good" not in answer.code_checks


def test_trace_is_saved_with_costs(data):
    _, trace, _ = run([TOTAL, TOTAL, ("submit_answer", submit(350.75, 350.75))], data)
    saved = json.loads(open(trace["trace_path"]).read())
    assert saved["stop_reason"] == "submitted" and saved["totals"]["cost_usd"] > 0
    assert saved["steps"][0]["tool_calls"][0]["code"] == TOTAL[1]["code"]


def rate_answer(value, unit=None):
    a = submit(value, value)
    a["key_numbers"] = [{"label": "cancellation rate", "value": value, "unit": unit}]
    return ("submit_answer", a)


RATIOS = ("run_python", {"code": "print('ratio', 30.67); print('pct', 99.0)"})


def test_implausible_rate_is_sent_back_and_fixed(data):
    answer, trace, fake = run([RATIOS, rate_answer(30.67), RATIOS, rate_answer(99.0, "%")], data)
    feedback = fake.requests[2][-1]["content"]
    assert "Plausibility check" in feedback and "outside 0-1" in feedback
    assert trace["stop_reason"] == "submitted" and answer.result == 99.0 and not answer.needs_review


def test_implausible_rate_confirmed_after_review_is_accepted_but_capped(data):
    answer, trace, _ = run([RATIOS, RATIOS, rate_answer(30.67), rate_answer(30.67)], data)
    assert trace["stop_reason"] == "submitted" and not answer.needs_review
    assert answer.confidence == "medium"
    assert any(c.startswith("plausibility warning kept") for c in answer.code_checks)


def test_implausible_rate_on_the_last_attempt_is_flagged_for_review(data):
    bad = ("submit_answer", submit(999.0, 999.0))  # first two attempts fail provenance, never see the warning
    answer, trace, _ = run([RATIOS, bad, bad, rate_answer(30.67)], data)
    assert trace["stop_reason"] == "needs_review" and answer.needs_review
    assert any(c.startswith("UNCHECKED plausibility") for c in answer.code_checks)


def test_context_reaches_the_model_and_counts_as_a_source(data):
    fake = FakeModel([("submit_answer", submit(1.27, 1.27, status="answered"))])
    answer, trace = run_agent("Total sales in USD?", str(data), client=NS(chat=NS(completions=fake)),
                              context="use 1.27 USD per GBP")
    assert "use 1.27 USD per GBP" in fake.requests[0][1]["content"]
    assert trace["context"] == "use 1.27 USD per GBP"
    assert answer is not None and not answer.needs_review  # 1.27 is traceable to the user's context



def test_cost_cap_limits_output_tokens_to_the_remaining_budget(data, monkeypatch):
    _, _, fake = run([TOTAL, TOTAL, ("submit_answer", submit(350.75, 350.75))], data)
    assert fake.kwargs[0]["max_completion_tokens"] == loop.MAX_OUTPUT_TOKENS  # plenty of budget
    monkeypatch.setattr(loop, "MAX_COST_USD", 0.03)  # $0.03 buys < 3,000 output tokens at $10/M
    _, _, fake = run([TOTAL, TOTAL, ("submit_answer", submit(350.75, 350.75))], data)
    assert loop.MIN_OUTPUT_TOKENS <= fake.kwargs[0]["max_completion_tokens"] < 3000


def test_cost_cap_stops_before_a_call_it_cannot_afford(data, monkeypatch):
    monkeypatch.setattr(loop, "MAX_COST_USD", 0.01)  # not enough for a useful step
    answer, trace, fake = run([TOTAL], data)
    assert answer is None and trace["stop_reason"] == "cost_budget"
    assert fake.requests == [] and trace["totals"]["cost_usd"] == 0.0  # no call was made, nothing spent



TYPED = ("run_python", {"code": "print('total', 9700000)"})


def test_number_typed_into_code_is_questioned_then_capped(data):
    # Provenance alone would accept this: 9700000 was printed. But it was typed in, not computed from df.
    answer, trace, fake = run([TYPED, TYPED, ("submit_answer", submit(9700000.0, 9700000.0)),
                               ("submit_answer", submit(9700000.0, 9700000.0))], data)
    assert "typed into your code" in fake.requests[3][-1]["content"]
    assert answer.confidence == "medium" and any("typed into your code" in c for c in answer.code_checks)
