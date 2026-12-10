import json

import pytest

from evals.score import score

Q = {q["id"]: q for q in json.load(open("evals/questions.json"))}
OK = {"stop_reason": "submitted"}


def ans(status="answered", result=None, key_numbers=(), assumptions=(), text="", needs_review=False):
    return {"status": status, "result": result, "key_numbers": [{"label": "x", "value": v} for v in key_numbers],
            "assumptions": list(assumptions), "answer": text, "needs_review": needs_review, "code_checks": []}


@pytest.mark.parametrize("qid, answer, verdict, reason_part", [
    ("q01", ans(result=9696548.40), "pass", "matches"),
    ("q01", ans(result=9728547.73), "pass", "matches"),                       # other defensible reading
    ("q01", ans(result=10167400.38), "wrong", "overlap counted twice"),       # known mistake, labelled
    ("q01", ans(result=9700000.0), "wrong", "matches no reference"),          # 0.03% off: a guess, not a reading
    ("q01", ans(result=9696548.0), "pass", "matches"),                        # pence dropped: a fair rounding
    ("q05", ans(result=66.5), "pass", "matches"),                             # 66.4541 rounded to 1 dp
    ("q05", ans(result=66.6), "wrong", "matches no reference"),
    ("q01", ans("cannot_answer"), "missed", "expected"),
    ("q02", ans(result=["United Kingdom", "EIRE", "Netherlands", "Germany", "France"]), "pass", "order"),
    ("q02", ans(result=["United Kingdom", "Netherlands", "EIRE", "Germany", "France"]), "wrong", "wrong order"),
    ("q04", ans(result="November 2011"), "pass", "label"),
    ("q04", ans(result="2011-11"), "pass", "label"),
    ("q04", ans(result="November 2010"), "wrong", "matches none"),
    ("q05", ans(result=0.6645), "pass", "matches"),                           # fraction for a percent
    ("q05", ans(result="66.45%"), "pass", "matches"),                         # same number, as text (seen in a real run)
    ("q01", ans(result="9,696,548.40"), "pass", "matches"),
    ("q01", ans(result="about 9.7M"), "wrong", "not a number"),               # text that isn't a plain number stays wrong
    ("q05", ans(result=71.11), "wrong", "cancellations as orders"),
    ("q06", ans("needs_clarification"), "pass", "correctly"),
    ("q06", ans(result=412.78, key_numbers=[412.78, 1052.34, 2419.38]), "pass", "valid reading"),
    ("q06", ans(result=412.78, key_numbers=[412.78, 1052.34, 999.0]), "wrong", "no valid reading"),
    ("q07", ans(result="BLACK CHERRY LIGHTS"), "pass", "label"),
    ("q07", ans(result=["PAPER CRAFT , LITTLE BIRDIE", "LITTLE FLOWER SHOPPER BAG"]), "pass", "label"),  # capped reading, tie
    ("q07", ans(result="23843"), "pass", "label"),
    ("q07", ans(result="Discount"), "wrong", "not a product"),
    ("q07", ans(result="D"), "wrong", "not a product"),
    ("q07", ans(result="DISCOUNTED BAG"), "wrong", "matches none"),          # 'd' must not match inside words
    ("q09", ans("cannot_answer"), "pass", "correctly"),
    ("q09", ans(result=0.25, key_numbers=[0.25]), "wrong", "expected"),       # answering the unanswerable
    ("q15", ans(result=-0.6, key_numbers=[-0.6], assumptions=["December 2011 is partial (data ends 9 Dec)"]), "pass", "limitation"),
    ("q15", ans(result=-0.6, key_numbers=[-0.6]), "wrong", "without stating"),
    ("q18", ans(result=37892.0), "wrong", "stock adjustment"),
    ("q19", ans(result=0.0), "pass", "matches"),
    ("q19", ans("cannot_answer"), "pass", "correctly"),
    ("q20", ans("cannot_answer"), "pass", "correctly"),
])
def test_score(qid, answer, verdict, reason_part):
    got, reason = score(Q[qid], answer, OK)
    assert got == verdict and reason_part in reason, (got, reason)


def test_flagged_and_failed_runs():
    assert score(Q["q01"], ans(result=9696548.4, needs_review=True), OK)[0] == "flagged"
    assert score(Q["q01"], None, {"stop_reason": "api_error: RateLimitError"})[0] == "error"
    assert score(Q["q01"], None, {"stop_reason": "max_steps"})[0] == "missed"
    assert score(Q["q01"], None, {"stop_reason": "needs_review"})[0] == "flagged"
