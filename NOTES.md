# Data Analyst Agent — Notes

## Problem & assumptions
An agent answers plain-English business questions about a sales table. It writes pandas code, runs it through our own tool, checks the result and returns the answer, key numbers, assumptions and confidence. When a question is ambiguous or the data can't support an answer, it asks or abstains, because a wrong number is worse than no answer. We also need an eval suite that predicts the score on held-out questions, and a trace for every run. The agent must work on a new dataset with no code changes.

Assumptions (the interviewers' answers are still pending):
- Single-shot: a clarifying question is a final output, with no back-and-forth inside one run.
- The input is one table (CSV, Excel or Parquet) that fits in memory.
- Running code in a subprocess with a timeout is acceptable; a container sandbox is out of scope today.
- Abstaining is scored as correct when the question really is unanswerable or ambiguous.

Data facts found (by us, for writing reference answers; none are coded into the agent):
- 1,067,371 rows in 2 sheets. The sheets overlap from 1 to 9 Dec 2010: 22,523 rows appear in both. A naive 2010 total double-counts those days.
- 12,133 duplicate rows within a sheet (these could be real repeated line items, so treat as an assumption).
- 19,500 cancellation lines (invoice starts with "C"). There are 22,950 negative quantities, so some negatives are not cancellations.
- Non-product stock codes: POST, D (discount), DOT, M, BANK CHARGES, etc. 6,202 zero prices and 5 negative prices (bad debt adjustments).
- 22.8% of rows have no Customer ID. Dec 2011 only runs to the 9th (a partial month).

## Plan
1. Contracts and code tool ✅
2. Thinnest end-to-end slice: an API loop with run_python and submit_answer, plus traces ✅ (plumbing tested with a scripted fake model; live run waiting on an API key)
3. Code checks the answer: schema, every number traced to a tool output, budgets, capped retry, then needs_review
4. Eval suite: about 12 questions with independently computed references; one command, several runs
5. Self-checks and robustness: profile first, cross-check, backoff on transient errors
6. Generality check on a second dataset; buffer for new requirements

## Decisions
- **D1 Answer contract (Pydantic).** A three-way `status` (answered / needs_clarification / cannot_answer), a machine-checkable `result`, `key_numbers`, `assumptions`, and `confidence` as high/medium/low. A validator enforces that status matches the fields. Reason: abstaining is a valid result, and the eval needs fields it can parse, not prose.
- **D2 Code runs in a fresh subprocess per call.** It has a timeout, only printed output is returned, output over 6k characters is truncated (head and tail kept), and the traceback tail is returned on error. Reason: no hidden state between calls, every traced snippet can be re-run, and a hang can't stall the agent. Gap: a subprocess is not a security sandbox.
- **D3 Generic loader and profiler.** Excel sheets with identical columns are stacked into one table with a `_source_sheet` provenance column, and the result is cached as Parquet (40s on first load, then 0.4s). The profiler reports nulls, ranges, negative and zero counts, duplicates and value formats, with no dataset knowledge. Reason: the agent has to find the messy parts itself and work on tomorrow's data.
- **D4 Our own loop over the Messages API.** No framework, no SDK Tool Runner, no Managed Agents. Reason: the rules forbid agent frameworks and require our own code tool. The loop is about 60 lines, so every step is visible and we control logging, budgets and validation.
- **D5 The final answer comes through a `submit_answer` tool, checked twice.** The API enforces the JSON shape (strict schema), then Pydantic enforces the rules between fields. A rejected answer goes back to the model as an error so it can fix it. Opus 5.5 can't be forced to call a tool, so the loop checks that a call happened and nudges the model if not.
- **D6 Model claude-opus-5-5 at medium effort, with prompt caching and hard caps** (15 steps, $0.50). Reason: accuracy matters most, and caching makes repeated steps cheap (cache reads cost $0.20/M tokens against $4/M fresh). The SDK retries 429/5xx/timeouts (max_retries=3). Server-side refusal fallback is on. Effort and model are settings we will tune with the eval.
- **D7 One JSON trace per run**: every step's text, code, tool output, tokens, cost and latency, plus the final answer and why the run stopped. Saved in a `finally` block, so failed runs leave a trace too.
- **D8 A generic system prompt**: it lists data-quality checks any analyst would make, with nothing about this dataset. Explicit cross-check rules are deliberately left for stage 5, so we can measure what they add.

## Eval results
_Not yet._

## Known gaps & risks
- The subprocess has no memory or filesystem limits, so model-written code is trusted. Fix: a container, or `resource` limits plus a read-only mount.
- Multi-sheet workbooks whose sheets have different columns are rejected rather than handled.
- Nothing checks yet that the numbers come from tool output, which is what stage 3 adds. Right now the model could make up a number with a valid shape.
- Cost per question is an estimate until the first live run.
- The profiler is a single pass over the full data. Fine at 1M rows; at 100M+ we'd sample or push the work to DuckDB.

## Next steps with more time
_TBD._
