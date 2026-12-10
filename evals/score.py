"""Score one agent run against one eval question. Pure code, no LLM judge.

Verdicts, from best to worst for the ops team:
  pass     correct answer, or correctly asked for clarification / declined
  missed   no usable answer where one was possible (declined, ran out of steps/budget)
  flagged  the agent's own checks failed and it was sent to human review
  error    infrastructure failure (API error, crash): not the agent's reasoning
  wrong    a confident answer that does not match any defensible reference (the worst outcome)
"""
import re
from decimal import Decimal

FLOAT_SLACK = 0.0001  # 0.01%: floating-point noise only. Valid readings differ by 0.3%+, the overlap mistake by 4.5%.


def _decimals(value: float) -> int:
    return max(0, -Decimal(repr(float(value))).normalize().as_tuple().exponent)


def _close(value: float, ref: float, scales=(1.0,)) -> bool:
    """The agent's number must be the reference rounded to the decimals the agent wrote (66.5 for 66.4541 passes,
    9,700,000 for 9,696,548.40 does not), allowing for %/fraction scaling and float noise."""
    rounding = 0.5 * 10 ** -_decimals(value)
    return any(abs(value - ref * s) <= rounding + FLOAT_SLACK * abs(ref * s) for s in scales)


def _norm(text) -> str:
    return " ".join(str(text).lower().replace("_", " ").split())


def _contains(text: str, label: str) -> bool:
    """Whole-word/code match: 'd' must not match inside 'discount', '79323B' not inside '79323BX'."""
    return re.search(r"(?<![a-z0-9])" + re.escape(_norm(label)) + r"(?![a-z0-9])", _norm(text)) is not None


def _known_wrong(q: dict, result) -> str | None:
    for wrong_value, reason in q.get("known_wrong", {}).items():
        try:
            if isinstance(result, (int, float)) and _close(result, float(wrong_value), (1.0, 100.0, 0.01)):
                return reason
        except ValueError:
            pass
        if isinstance(result, (str, list)) and _contains(" ".join(map(str, result)) if isinstance(result, list) else result, wrong_value):
            return reason
    return None


# Only a bare number, optionally with thousands commas and a trailing %. Text like "about 9.7M" stays wrong.
_PLAIN_NUMBER = re.compile(r"^\s*-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?\s*%?\s*$")


def score(q: dict, answer: dict | None, trace: dict) -> tuple[str, str]:
    """Return (verdict, reason)."""
    stop = trace.get("stop_reason") or ""
    if answer is None:
        if stop.startswith("api_error"):
            return "error", stop
        if stop == "needs_review":
            return "flagged", "no well-formed answer after all attempts"
        return "missed", f"no answer ({stop})"
    if answer.get("needs_review"):
        return "flagged", "; ".join(c for c in answer.get("code_checks", []) if c.startswith("FAILED"))

    status, expected = answer["status"], q["expected_status"]
    if status not in expected:
        if status == "answered":
            return "wrong", f"answered, but expected {expected} ({q.get('why', '')})"
        return "missed", f"{status}, but expected {expected}"
    if status != "answered":
        return "pass", f"correctly {status}"

    result, kind = answer.get("result"), q["type"]
    if kind in ("number", "percent"):
        if isinstance(result, str) and _PLAIN_NUMBER.match(result):  # "19.89%" or "2,049,576": same number, as text
            result = float(result.strip().rstrip("%").replace(",", ""))
        if not isinstance(result, (int, float)):
            return "wrong", f"result is not a number: {result!r}"
        scales = (1.0, 0.01, 100.0) if kind == "percent" else (1.0,)
        if any(_close(result, ref, scales) for ref in q["accept"]):
            return "pass", f"{result} matches a reference"
        return "wrong", _known_wrong(q, result) or f"{result} matches no reference {q['accept']}"
    if kind == "ranked_list":
        items = [_norm(x) for x in (result if isinstance(result, list) else [result])]
        for ref in q["accept"]:
            ref = [_norm(x) for x in ref]
            if items[:len(ref)] == ref:
                return "pass", "same items in the same order"
            if sorted(items[:len(ref)]) == sorted(ref):
                return "wrong", "right items, wrong order"
        return "wrong", f"{result} != {q['accept']}"
    if kind == "label":
        text = _norm(result if not isinstance(result, list) else " ".join(map(str, result)))
        if any(_contains(text, label) for label in q["accept"]):
            return "pass", f"{result!r} matches a reference label"
        return "wrong", _known_wrong(q, result) or f"{result!r} matches none of {q['accept']}"
    if kind == "caveat":
        # Here the explanation is what matters: the number is only acceptable if its limitation is stated.
        text = _norm(" ".join([answer.get("answer", "")] + answer.get("assumptions", [])))
        if any(_norm(k) in text for k in q["caveat_keywords"]):
            return "pass", "answered and stated the limitation"
        return "wrong", f"answered without stating the limitation ({q.get('why', '')})"
    if kind == "number_set":
        values = [k["value"] for k in answer.get("key_numbers", [])]
        if isinstance(result, (int, float)):
            values.append(result)
        for ref_set in q["accept"]:
            if all(any(_close(v, ref) for v in values) for ref in ref_set):
                return "pass", "all values of one valid reading found in key_numbers"
        return "wrong", f"key_numbers {values} match no valid reading"
    return "wrong", f"answered a question of type {kind!r}"
