"""Ask the agent one question: python ask.py "your question" [--data path]"""
import argparse
import json

from agent.loop import DEFAULT_MODEL, run_agent

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--data", default="data/online_retail_II.xlsx")
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
args = parser.parse_args()

answer, trace = run_agent(args.question, args.data, model=args.model, effort=args.effort)
print(json.dumps(trace["answer"], indent=2) if answer else f"NO ANSWER (stop reason: {trace['stop_reason']})")
t = trace["totals"]
print(f"\nsteps={len(trace['steps'])} stop={trace['stop_reason']} latency={trace['latency_s']}s "
      f"cost=${t['cost_usd']:.3f} tokens in/out/cache-read={t['input_tokens']}/{t['output_tokens']}/{t['cache_read_tokens']}")
print(f"trace: {trace['trace_path']}")
