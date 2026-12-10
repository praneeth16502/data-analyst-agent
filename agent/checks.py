"""Code checks on the agent's answer. The model proposes; this module verifies.

Rule 1 (provenance): every number the agent reports must be a rounded copy of a number that was
actually printed by its code (or that appears in the question or the data profile it was shown).
Rule 2 (names): every name in a list/text result must appear in printed output.
Rule 3 (reproduction): the headline result should appear in at least two separate code runs.
Each run is a fresh process, so a second appearance means it was computed again, not just re-printed.

These checks catch invented or mis-copied numbers. They cannot tell whether the analysis itself
was right: a wrong number that was printed passes. That is what the eval is for.
"""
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
