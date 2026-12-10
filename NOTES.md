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
2. Thinnest end-to-end slice: an API loop with run_python and submit_answer, plus traces ✅ (moved to OpenAI; plumbing tested with real OpenAI response types; live run pending on the Mac)
3. Code checks the answer: schema, every number traced to a tool output, budgets, capped retry, then needs_review
4. Eval suite: about 12 questions with independently computed references; one command, several runs
5. Self-checks and robustness: profile first, cross-check, backoff on transient errors
6. Generality check on a second dataset; buffer for new requirements

## Decisions
- **D1 Answer contract (Pydantic).** A three-way `status` (answered / needs_clarification / cannot_answer), a machine-checkable `result`, `key_numbers`, `assumptions`, and `confidence` as high/medium/low. A validator enforces that status matches the fields. Reason: abstaining is a valid result, and the eval needs fields it can parse, not prose.
- **D2 Code runs in a fresh subprocess per call.** It has a timeout, only printed output is returned, output over 6k characters is truncated (head and tail kept), and the traceback tail is returned on error. Reason: no hidden state between calls, every traced snippet can be re-run, and a hang can't stall the agent. Gap: a subprocess is not a security sandbox.
- **D3 Generic loader and profiler.** Excel sheets with identical columns are stacked into one table with a `_source_sheet` provenance column, and the result is cached as Parquet (40s on first load, then 0.4s). The profiler reports nulls, ranges, negative and zero counts, duplicates and value formats, with no dataset knowledge. Reason: the agent has to find the messy parts itself and work on tomorrow's data.
- **D4 Our own loop over the model API.** No framework and no SDK agent helpers. Reason: the rules forbid frameworks and require our own code tool. The loop is about 80 lines, so every step is visible and we control logging, budgets and validation. Only the model call and the token accounting depend on the provider.
- **D5 The final answer comes through a `submit_answer` tool, checked twice.** Strict function schema at the API, then Pydantic rules between fields. Rejected answers and malformed JSON arguments go back to the model as `ERROR:` tool replies so it can fix them. A reply with no tool call gets a nudge.
- **D6 Provider OpenAI (the interviewers' capped key), default model gpt-5 at medium reasoning effort, one tool call per step, hard caps** (15 steps, $0.50). OpenAI caches repeated prompt prefixes automatically, so later steps cost less. The SDK retries connection errors, 429 and 5xx (max_retries=3). Prices sit in a table that has to be checked against OpenAI's pricing page. An unknown model is costed high and flagged, so the cap errs on the safe side. Model and effort are settings we will tune with the eval.
- **D7 One JSON trace per run**: every step's text, code, tool output, tokens, cost and latency, plus the final answer and why the run stopped. Saved in a `finally` block, so failed runs leave a trace too.
- **D9 Switched from Anthropic to OpenAI** because the interviewers' key is OpenAI. Only `loop.py` and the tool wrapper format changed; the tools, contract, validation and traces did not. That shows the design isn't tied to one vendor.
- **D10 Count duplicates without our own added columns, and show each sheet's date range.** Found on the first live run: the agent dropped "fully duplicated rows", but `_source_sheet` made the 22,523 rows in both sheets look different, so the 1-9 Dec 2010 overlap was counted twice (10,134,179 vs a correct 9,696,548). The agent still said high confidence. The provenance column stays, the decision stays with the agent, and the profile cache filename now carries a version number so cached profiles are rebuilt.
- **D8 A generic system prompt**: it lists data-quality checks any analyst would make, with nothing about this dataset. Explicit cross-check rules are deliberately left for stage 5, so we can measure what they add.

## Eval results
- First live run (gpt-5, medium effort): Q1 2010 revenue gave 10,134,179.42 ❌ with high confidence, 5 steps, 75s, $0.065. Root cause was our loader (D10), not the model.

## Known gaps & risks
- The subprocess has no memory or filesystem limits, so model-written code is trusted. Fix: a container, or `resource` limits plus a read-only mount.
- Multi-sheet workbooks whose sheets have different columns are rejected rather than handled.
- Nothing checks yet that the numbers come from tool output, which is what stage 3 adds. Right now the model could make up a number with a valid shape.
- Cost per question is an estimate until the first live run. The default model name and prices are unverified against the current OpenAI catalogue.
- The profiler is a single pass over the full data. Fine at 1M rows; at 100M+ we'd sample or push the work to DuckDB.

## Next steps with more time
_TBD._
