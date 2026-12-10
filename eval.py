"""Run the eval suite: python eval.py [--runs 3] [--split dev|holdout|all] [--ids q01,q05] [--workers 6]

Runs every question N times (outputs vary run to run), scores each run in code, prints a report,
saves it to evals/results/, and compares with the previous saved run of the same split and model.
"""
import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from agent.loop import DEFAULT_MODEL, run_agent
from agent.tools import profile_text
from evals.score import score

RESULTS = Path("evals/results")

parser = argparse.ArgumentParser()
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--split", default="all", choices=["dev", "holdout", "all"])
parser.add_argument("--ids", default="", help="comma-separated question ids, e.g. q01,q05")
parser.add_argument("--workers", type=int, default=6)
parser.add_argument("--data", default="data/online_retail_II.xlsx")
parser.add_argument("--questions", default="evals/questions.json", help="question set matching --data")
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--effort", default="medium", choices=["minimal", "low", "medium", "high"])
args = parser.parse_args()

questions = json.load(open(args.questions))
if args.split != "all":
    questions = [q for q in questions if q["split"] == args.split]
if args.ids:
    questions = [q for q in questions if q["id"] in args.ids.split(",")]
profile_text(args.data)  # build the data cache once, before runs start in parallel
from agent.data import prepare  # noqa: E402
_parquet = prepare(args.data)
_data_before = (_parquet.stat().st_size, _parquet.stat().st_mtime_ns)


def one(job):
    q, run = job
    t0 = time.monotonic()
    try:
        answer, trace = run_agent(q["question"], args.data, model=args.model, effort=args.effort)
        answer = answer.model_dump(mode="json") if answer else None
        verdict, reason = score(q, answer, trace)
        return {"id": q["id"], "run": run, "split": q["split"], "type": q["type"], "verdict": verdict,
                "reason": reason, "status": answer and answer["status"], "result": answer and answer["result"],
                "confidence": answer and answer["confidence"], "stop_reason": trace["stop_reason"],
                "cost_usd": trace["totals"]["cost_usd"], "latency_s": trace["latency_s"],
                "steps": len(trace["steps"]), "trace": trace["trace_path"]}
    except Exception as e:  # a crash in one run must not kill the whole eval
        return {"id": q["id"], "run": run, "split": q["split"], "type": q["type"], "verdict": "error",
                "reason": f"{type(e).__name__}: {e}", "cost_usd": 0.0, "latency_s": round(time.monotonic() - t0, 1),
                "steps": 0, "trace": None}


jobs = [(q, r) for q in questions for r in range(1, args.runs + 1)]
print(f"Running {len(questions)} questions x {args.runs} runs = {len(jobs)} runs "
      f"(model={args.model}, effort={args.effort}, workers={args.workers})...")
started = time.monotonic()
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    records = sorted(pool.map(one, jobs), key=lambda r: (r["id"], r["run"]))

# ---- report ----
_data_after = (_parquet.stat().st_size, _parquet.stat().st_mtime_ns) if _parquet.exists() else None
data_unchanged = _data_after == _data_before
if not data_unchanged:
    print("\n!!! WARNING: the data file changed during the eval. An agent run modified or deleted data. !!!")

def rate(rs):
    return sum(r["verdict"] == "pass" for r in rs) / len(rs) if rs else None


def pct(x):
    return "n/a" if x is None else f"{x:.1%}"


by_q = defaultdict(list)
for r in records:
    by_q[r["id"]].append(r)
verdicts = Counter(r["verdict"] for r in records)
costs, lats = [r["cost_usd"] for r in records], [r["latency_s"] for r in records]
summary = {
    "pass_rate": rate(records),
    "pass_rate_dev": rate([r for r in records if r["split"] == "dev"]),
    "pass_rate_holdout": rate([r for r in records if r["split"] == "holdout"]),
    "questions_passing_every_run": sum(all(r["verdict"] == "pass" for r in rs) for rs in by_q.values()),
    "questions": len(by_q),
    "verdicts": dict(verdicts),
    "by_type": {t: round(rate([r for r in records if r["type"] == t]), 3) for t in sorted({r["type"] for r in records})},
    "cost_mean_usd": round(statistics.mean(costs), 4), "cost_max_usd": round(max(costs), 4),
    "cost_total_usd": round(sum(costs), 3),
    "latency_mean_s": round(statistics.mean(lats), 1), "latency_max_s": round(max(lats), 1),
    "wall_time_s": round(time.monotonic() - started, 1),
    "data_unchanged": data_unchanged,
}

print(f"\n{'id':<5}{'split':<9}{'type':<12}{'passes':<8}verdicts / reasons")
for qid, rs in by_q.items():
    passes = sum(r["verdict"] == "pass" for r in rs)
    detail = "; ".join(f"{r['verdict']}: {r['reason']}" for r in rs if r["verdict"] != "pass") or "all pass"
    print(f"{qid:<5}{rs[0]['split']:<9}{rs[0]['type']:<12}{passes}/{len(rs):<6}{detail[:150]}")

print(f"\nPASS RATE {pct(summary['pass_rate'])}  (dev {pct(summary['pass_rate_dev'])}, held-out {pct(summary['pass_rate_holdout'])})"
      f"   questions passing every run: {summary['questions_passing_every_run']}/{summary['questions']}")
print(f"verdicts: {dict(verdicts)}   ('wrong' = confident wrong answer, the worst outcome)")
print(f"by type: {summary['by_type']}")
print(f"cost per run: mean ${summary['cost_mean_usd']}, max ${summary['cost_max_usd']}  total ${summary['cost_total_usd']}"
      f"   latency: mean {summary['latency_mean_s']}s, max {summary['latency_max_s']}s   wall time {summary['wall_time_s']}s")

# ---- compare with the previous run of the same split and model, then save ----
RESULTS.mkdir(parents=True, exist_ok=True)
config = {"split": args.split, "ids": args.ids, "runs": args.runs, "model": args.model, "effort": args.effort,
          "data": args.data, "questions": args.questions}
SAME = ("split", "ids", "model", "data", "questions")  # only compare like with like
OLD_DEFAULTS = {"questions": "evals/questions.json"}  # results saved before --questions existed
previous = sorted(p for p in RESULTS.glob("*.json")
                  if {k: json.load(open(p))["config"].get(k, OLD_DEFAULTS.get(k)) for k in SAME} ==
                  {k: config[k] for k in SAME})
if previous:
    old = json.load(open(previous[-1]))
    print(f"\nvs previous ({previous[-1].name}, effort={old['config']['effort']}): "
          f"pass rate {pct(old['summary']['pass_rate'])} -> {pct(summary['pass_rate'])}, "
          f"wrong {old['summary']['verdicts'].get('wrong', 0)} -> {verdicts.get('wrong', 0)}, "
          f"cost mean ${old['summary']['cost_mean_usd']} -> ${summary['cost_mean_usd']}")
    old_q = defaultdict(list)
    for r in old["records"]:
        old_q[r["id"]].append(r["verdict"] == "pass")
    for qid, rs in by_q.items():
        new_rate, old_rate = rate(rs), (sum(old_q[qid]) / len(old_q[qid]) if old_q.get(qid) else None)
        if old_rate is not None and abs(new_rate - old_rate) > 1e-9:
            print(f"  {qid}: {old_rate:.0%} -> {new_rate:.0%}")
out = RESULTS / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}_{args.split}.json"  # microseconds: no overwrite
out.write_text(json.dumps({"config": config, "summary": summary, "records": records}, indent=2, default=str))
print(f"\nsaved {out}")
