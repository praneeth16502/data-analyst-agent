"""Code checks on the agent's answer. The model proposes; this module verifies.

Rule 1 (provenance): every number the agent reports must be a rounded copy of a number that was
actually printed by its code (or that appears in the question or the data profile it was shown).
Rule 2 (names): every name in a list/text result must appear in printed output.
Rule 3 (reproduction): the headline result should appear in at least two separate code runs.
Each run is a fresh process, so a second appearance means it was computed again, not just re-printed.
Rule 5 (typed in): a headline number that appears as a literal in the agent's code may not have been
computed from the data. Soft, like plausibility.
Rule 4 (plausibility): values must make sense for what they claim to be. "Hard" problems are never right
(NaN, infinity, an empty result). "Soft" warnings are usually a wrong definition but can be true
(a rate above 100%, a fractional count), so the agent is asked to investigate, not forced to change.

These checks catch invented or mis-copied numbers. They cannot tell whether the analysis itself
was right: a wrong number that was printed passes. That is what the eval is for.
"""
import math
import re
from decimal import Decimal

# Thousands-separated numbers first ("9,696,548.40"), then plain or scientific ("0.2351", "1.07e+06").
_NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# A share can be printed as 0.235 and reported as 23.5 (%), or the other way round.
_SCALES = (1.0, 100.0, 0.01)


def extract_numbers(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER.findall(text)]


def _decimals(value: float) -> int:
    """How many decimal places the agent wrote: 9696548.4 -> 1, 23.5 -> 1, 12 -> 0."""
    exponent = Decimal(repr(float(value))).normalize().as_tuple().exponent
    return max(0, -exponent)


def is_rounded_copy(value: float, printed: float) -> bool:
    """True if `value` equals `printed` (up to sign and %/fraction scaling) rounded to value's precision."""
    tolerance = 0.5 * 10 ** -_decimals(value) + 1e-9 * abs(value)
    return any(abs(abs(printed) * s - abs(value)) <= tolerance for s in _SCALES)


def number_in(value: float, text: str) -> bool:
    return any(is_rounded_copy(value, x) for x in extract_numbers(text))


def name_in(name: str, text: str) -> bool:
    return name.strip().lower() in text.lower()


def check_provenance(answer, sources: list[str]) -> list[str]:
    """Return one problem per reported value that cannot be traced to the given texts."""
    text = "\n".join(sources)
    problems = []
    for kn in answer.key_numbers:
        if not number_in(kn.value, text):
            problems.append(f"key_number {kn.label!r} = {kn.value} does not appear in any printed output.")
    result = answer.result
    if isinstance(result, (int, float)) and not number_in(result, text):
        problems.append(f"result {result} does not appear in any printed output.")
    names = result if isinstance(result, list) else [result] if isinstance(result, str) else []
    for name in names:
        if not name_in(name, text):
            problems.append(f"result item {name!r} does not appear in any printed output "
                            "(print it in full; long text may be cut off in tables).")
    return problems


def reproduction_count(result, outputs: list[str]) -> int:
    """In how many separate code runs does the headline result appear?"""
    if isinstance(result, (int, float)):
        return sum(number_in(result, out) for out in outputs)
    names = result if isinstance(result, list) else [result] if isinstance(result, str) else []
    if not names:
        return 0
    return sum(all(name_in(n, out) for n in names) for out in outputs)


# Words that mark a key number as a rate or share (bounded) or a count (whole). Generic, not dataset-specific.
_RATE = re.compile(r"(?<!run[- ])\b(rate|share|percent|percentage|proportion|pct)\b", re.I)  # not "run-rate" (an amount)
_CHANGE = re.compile(r"\b(growth|change|increase|decrease|uplift|lift|difference|vs)\b", re.I)  # may exceed 100%
_COUNT_UNITS = {"count", "customers", "orders", "invoices", "transactions", "products", "items", "rows", "people"}
_COUNT_LABEL = re.compile(r"^\s*(number of|count of|count|#)\b", re.I)


def check_plausibility(answer) -> tuple[list[str], list[str]]:
    """Return (hard problems, soft warnings) for an answered result."""
    hard, soft = [], []
    result = answer.result
    if isinstance(result, float) and not math.isfinite(result):
        hard.append(f"result is {result}; it must be a finite number.")
    if isinstance(result, str) and result.strip().lower() in ("", "nan", "inf", "-inf", "none", "null"):
        hard.append(f"result {result!r} is not a real answer.")
    if isinstance(result, list) and not [r for r in result if str(r).strip()]:
        hard.append("result is an empty list.")
    for kn in answer.key_numbers:
        v, unit = kn.value, (kn.unit or "").strip().lower()
        if not math.isfinite(v):
            hard.append(f"key_number {kn.label!r} is {v}; it must be a finite number.")
            continue
        if (_RATE.search(kn.label) or "%" in unit) and not _CHANGE.search(kn.label):
            low, high, shown = (0, 100, "0-100%") if "%" in unit else (0, 1, "0-1 (use unit '%' for a percentage)")
            if not low <= v <= high:
                soft.append(f"{kn.label!r} = {v} is a rate/share outside {shown}. This usually means the numerator "
                            "counts rows the denominator does not (adjustments, write-offs, or events that started "
                            "before the data). Look at the rows driving it. If it is truly correct, resubmit and "
                            "explain why in assumptions.")
        if (unit in _COUNT_UNITS or _COUNT_LABEL.search(kn.label)) and abs(v - round(v)) > 1e-9:
            soft.append(f"{kn.label!r} = {v} is a count but not a whole number. Check what was counted.")
    return hard, soft


def typed_in_code(result, codes: list[str]) -> list[str]:
    """Soft warning if the numeric headline result appears as a literal in the agent's own code.

    Provenance proves a number was printed, not computed: `print(9700000)` would pass it. A headline typed
    into the code is usually copied from an earlier run (harmless) or made up (not). Small numbers and
    years are skipped: they appear in code as thresholds and filters far more often than as answers.
    """
    if not isinstance(result, (int, float)) or abs(result) < 100:
        return []
    if float(result).is_integer() and 1900 <= abs(result) <= 2100:
        return []
    for code in codes:
        code = re.sub(r"(?<=\d)_(?=\d)", "", code)  # Python allows 9_696_548.40 for 9696548.40
        if any(is_rounded_copy(result, literal) for literal in extract_numbers(code)):
            return [f"the result {result} appears as a number typed into your code, so it may not have been "
                    "computed from df. Compute it from the data in a fresh run and print it. If it truly was "
                    "computed (e.g. copied from an earlier run's output), resubmit and say so in assumptions."]
    return []
