import pytest

from agent.checks import check_plausibility, check_provenance, typed_in_code, extract_numbers, is_rounded_copy, reproduction_count
from agent.schemas import AgentAnswer, KeyNumber


def answer(**kw):
    base = {"status": "answered", "answer": "x", "result": 1.0, "key_numbers": [{"label": "n", "value": 1.0}],
            "assumptions": [], "confidence": "high", "clarifying_question": None}
    return AgentAnswer.model_validate({**base, **kw})


def test_extract_numbers_handles_commas_decimals_negatives_and_scientific():
    text = "total 9,696,548.40 rows (1067371, 9) share 0.2351 loss -678328.75 big 1.07e+06"
    assert extract_numbers(text) == [9696548.40, 1067371, 9, 0.2351, -678328.75, 1.07e6]


def test_rounded_copy_accepts_rounding_but_not_different_numbers():
    assert is_rounded_copy(9696548.4, 9696548.399999998)   # float noise
    assert is_rounded_copy(9696548, 9696548.4)               # rounded to whole pounds
    assert is_rounded_copy(23.5, 0.2351)                     # fraction printed, percent reported
    assert is_rounded_copy(678328.75, -678328.75)            # sign flipped (a "loss" reported as positive)
    assert not is_rounded_copy(9728547.73, 9696548.40)       # a different (0.3% off) number
    assert is_rounded_copy(9.7, 9.65)                        # 9.65 rounds (half up) to 9.7
    assert not is_rounded_copy(9.7, 9.64)                    # 9.64 rounds to 9.6, so 9.7 is not a copy of it
    assert is_rounded_copy(351, 350.75)                      # whole-number rounding is allowed...
    assert not is_rounded_copy(352, 350.75)                  # ...but only to the nearest whole number
    assert not is_rounded_copy(9_700_000, 9_696_548.40)      # a "round" number is not a copy


def test_provenance_flags_invented_numbers_and_names():
    out = ["net revenue: 9,696,548.40\n", "United Kingdom 8000000\nEIRE 300000\n"]
    ok = answer(result=9696548.4, key_numbers=[{"label": "rev", "value": 9696548.4}])
    assert check_provenance(ok, out) == []
    bad = answer(result=9700000.0, key_numbers=[{"label": "rev", "value": 9696548.4}, {"label": "x", "value": 42}])
    problems = check_provenance(bad, out)
    assert len(problems) == 2 and "9700000" in problems[0] + problems[1]
    names = answer(result=["United Kingdom", "Germany"], key_numbers=[{"label": "uk", "value": 8000000}])
    assert check_provenance(names, out) == ["result item 'Germany' does not appear in any printed output "
                                            "(print it in full; long text may be cut off in tables)."]


def test_reproduction_counts_separate_runs():
    assert reproduction_count(9696548.4, ["a 9696548.40", "b 9696548.4", "c 1"]) == 2
    assert reproduction_count(["UK", "EIRE"], ["UK EIRE", "UK only"]) == 1
    assert reproduction_count(None, ["anything"]) == 0


def test_plausibility_hard_problems_are_never_right():
    hard, _ = check_plausibility(answer(result=float("nan")))
    assert hard and "finite" in hard[0]
    hard, _ = check_plausibility(answer(result=[]))
    assert hard == ["result is an empty list."]
    hard, _ = check_plausibility(answer(result="nan"))
    assert hard


@pytest.mark.parametrize("label, value, unit, warned", [
    ("cancellation rate", 30.67, None, True),     # the real q07 failure: ~3,000% as a ratio
    ("cancellation rate", 0.99, None, False),
    ("share of repeat customers", 66.45, "%", False),
    ("share of repeat customers", 66.45, None, True),  # a percentage without '%': asked to label it
    ("share", 104.0, "%", True),
    ("revenue growth rate", 250.0, "%", False),    # growth can legitimately exceed 100%
    ("number of customers", 884.5, None, True),
    ("unique customers", 884.0, "customers", False),
    ("average order value", 481.15, "GBP", False),  # not a rate, not a count
    ("2012 forecast (run-rate)", 9555233.21, None, False),  # a run-rate is an amount (seen in a real trace)
])
def test_plausibility_soft_warnings(label, value, unit, warned):
    _, soft = check_plausibility(answer(result=value, key_numbers=[KeyNumber(label=label, value=value, unit=unit)]))
    assert bool(soft) == warned, soft



@pytest.mark.parametrize("result, codes, warned", [
    (9700000.0, ["print(9700000)"], True),                        # typed in, not computed
    (9696548.4, ["x = 9696548.40\nprint(x)"], True),              # a plain literal
    (9696548.4, ["x = 9_696_548.40\nprint(x)"], True),            # the same, written with underscores
    (9696548.4, ["print(df.rev.sum())"], False),                   # computed: fine
    (2011.0, ["print(df[df.year == 2011].shape)"], False),         # years are filters, not answers
    (66.45, ["print(66.45)"], False),                               # small numbers: too common to judge
    ("United Kingdom", ["print('United Kingdom')"], False),        # only numeric results are checked
])
def test_typed_in_code(result, codes, warned):
    assert bool(typed_in_code(result, codes)) == warned
