# Data Analyst Agent

Answers plain-English questions about a table of data. It returns the answer, key numbers, assumptions and a
confidence level, or it asks a clarifying question, or it says it can't answer. It writes and runs pandas code
through its own tool. Code, not the model, checks the result before it is accepted.

No agent framework: a short loop over the OpenAI Chat Completions API with two tools, `run_python` and
`submit_answer`. Design, decisions and trade-offs are in [NOTES.md](NOTES.md).

## Setup
```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...        # your own Terminal only; its value is redacted from anything the agent's code prints
```
Data (not in git):
- **Online Retail II:** download `online_retail_II.xlsx` from the UCI ML Repository (dataset 502) into `data/`.
- **Bike Sharing** (generality test): download it from UCI (dataset 275), then copy its `day.csv` to `data/bike_day.csv`.

## Ask one question
```
python ask.py "Total net revenue in 2010, excluding cancellations."
python ask.py "Which countries grew fastest last quarter?" --context "Q3 vs Q2 2011, by revenue, countries over 10k"
python ask.py "..." --data path/to/other.csv     # any xlsx/csv/parquet table, no code changes
```
Prints the answer JSON, steps, stop reason, latency, cost and tokens, and the path of the saved trace in `traces/`.

## Evaluate
```
python eval.py --runs 3                       # 20 retail questions x 3 runs, report + saved results
python eval.py --split dev --runs 1           # quicker
python eval.py --ids q07,q12 --runs 3         # re-check specific questions
python eval.py --data data/bike_day.csv --questions evals/bike_questions.json --runs 3   # generality test
pytest -q                                     # offline tests, no API calls
```
The report covers:
- pass rate overall, dev and held-out;
- questions passing every run;
- the verdicts: pass / missed / flagged / error / wrong, where wrong means a confident wrong answer, the worst outcome;
- pass rate by question type;
- cost and latency;
- the change since the last comparable run.

Answer keys are built from the data by our own code and confirmed in SQL:
```
python -m evals.build_references && python -m evals.verify_references
python -m evals.build_bike_references
```

## How an answer is checked (in code)
1. **Provenance.** Every reported number must be a rounded copy of a number the agent's code actually printed. Every name must appear in that output.
2. **Plausibility.**
   - Hard: NaN, infinity or an empty result are rejected.
   - Soft: a rate outside 0–100% or a fractional count is sent back once to investigate. If the agent confirms the value, confidence is capped at medium.
3. **Reproduction.** A result computed in only one code run gets at most medium confidence.
   A headline number typed into the agent's code (e.g. `print(9700000)`) rather than computed is questioned once, like a soft plausibility warning.
4. **Capped retry.** Up to 3 submissions with the problems fed back; after that, `needs_review`, never a silent guess.

**Limits per question:**
- 15 model steps;
- $0.50 cost, enforced **before** each model call: output tokens are capped to what the remaining budget can pay for, and the loop stops if that is too little;
- 60 s per code run.

**Safety (guards against accidents and casual attempts, not a sandbox):**
- Code runs in a fresh process, in an empty temporary folder, against a read-only copy of the data.
- Its environment has only an allowlist of variables. Secret values (API keys, tokens) are also redacted from everything it prints, because same-user code can still find them elsewhere, e.g. in its parent's environment.
- **Not isolated:** it runs as the same user, with network access and no memory limit. Determined code can read files it can reach (including the data's location and the raw source file) and send data over the network. Real isolation needs a container with no network, or a separate user. See NOTES.md.

## Layout
```
agent/    schemas.py (answer contract) · data.py (generic loader) · tools.py (code runner, profiler)
          prompts.py · checks.py (provenance, plausibility, typed-in) · loop.py (agent loop, traces, cost cap)
evals/    questions + answer keys, SQL verification, scorer
ask.py    one question        eval.py   the whole eval        tests/   offline tests
```
