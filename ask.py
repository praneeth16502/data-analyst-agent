"""Ask the agent one question: python ask.py "your question" [--data path] [--context "answer to its clarifying question"]"""
import argparse
import json

from agent.loop import DEFAULT_MODEL, run_agent

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--data", default="data/online_retail_II.xlsx")
parser.add_argument("--context", default=None, help="your answer to the agent's clarifying question; re-asks with it")
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--effort", default="medium", choices=["minimal", "low", "medium", "high"])
args = parser.parse_args()

answer, trace = run_agent(args.question, args.data, model=args.model, effort=args.effort, context=args.context)
print(json.dumps(trace["answer"], indent=2) if answer else f"NO ANSWER (stop reason: {trace['stop_reason']})")
t = trace["totals"]
print(f"\nsteps={len(trace['steps'])} stop={trace['stop_reason']} latency={trace['latency_s']}s "
      f"cost=${t['cost_usd']:.3f}{'' if trace['price_known'] else ' (UNKNOWN MODEL PRICE: estimate)'} "
      f"tokens prompt/cached/completion={t['prompt_tokens']}/{t['cached_tokens']}/{t['completion_tokens']}")
print(f"trace: {trace['trace_path']}")
