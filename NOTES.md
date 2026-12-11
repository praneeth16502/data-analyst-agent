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
1. **Contracts and code tool** ✅: answer schema, `run_python` (fresh subprocess, timeout), generic loader and profiler.
2. **Thinnest end-to-end slice** ✅: our own loop over the OpenAI API with `run_python` and `submit_answer`, plus a JSON trace per run. Live: Q1 correct after fix D10.
3. **Code checks the answer** ✅: provenance, capped retry, then `needs_review`; confidence capped by code. Live on the Mac.
4. **Eval suite** ✅: 20 questions (8 given, 4 unanswerable/ambiguous, 2 extra, 6 edge cases), references from pandas confirmed by SQL, code-only scoring, `python eval.py --runs 3`. Two real runs: 75% and 70% (same code; noise about ±5–10 points).
5. **Self-checks and robustness** ✅ built (60 offline tests; eval re-run to do): plausibility checks in code (D24), a second-method cross-check in the prompt (D25), and the agent's code no longer sees secrets (D23). Replaying 25 real answers flags the wrong q07 and none of the 18 passing ones. Kept only if the eval holds or improves.
6. **Generality and demo readiness** ✅ built (61 offline tests; live runs to do): `ask.py --context` (D26); 8 questions on a second, unrelated dataset, UCI Bike Sharing, with no agent code changes (D27); versions pinned and verified (D28); README; gpt-5 prices checked.
7. **After lunch**: new requirements, triaged by their effect on correctness and the held-out score; each change re-measured with the eval.
8. **Wrap-up**: a 3-minute walkthrough built from this file.

## Requirements coverage (assignment → where it is met)
| Requirement | Status | Where |
|---|---|---|
| Plain-English question in → answer, key numbers, assumptions, confidence | ✅ | `schemas.AgentAnswer`, `submit_answer` |
| Run code against the data with our own code-execution tool | ✅ | `tools.run_python` |
| Recover when code fails | ✅ | errors returned to the model as tool output |
| Check its own results before answering | ✅ partly | provenance and reproduction (stage 3); plausibility and cross-check (stage 5) |
| Recover when a result looks wrong | ⏳ stage 5 | plausibility checks in code |
| Agent must not change the data | ⚠️ guarded, not isolated | read-only cache and temp working folder stop accidents (D19); eval checks the cache is unchanged. Deliberate code could still reach the raw file (D31) |
| Ask a clarifying question / say it can't answer | ✅ design, ⏳ proof | statuses exist; eval cases in stage 4 |
| No hard-coded dataset knowledge; works on a new dataset unchanged | ✅ design, ⏳ proof | generic loader/profiler/prompt; second-dataset test in stage 6 |
| ≥10 eval questions with references we derived and verified | ✅ 20 | `evals/build_references.py` (pandas) + `evals/verify_references.py` (SQL) |
| One command, a score, tells better vs worse | ✅ | `python eval.py --runs 3` saves results and compares with the previous run |
| Scoring rules for numbers vs explanations, defended | ✅ | `evals/score.py`, D17 |
| Eval predicts the held-out score | ✅ design, ⚠️ small | 7 held-out questions, edge cases, N runs; see gaps |
| Trace per run: steps, code, tool outputs, tokens, cost | ✅ | `traces/*.json` |
| No agent frameworks; provider API directly | ✅ | `loop.py`, OpenAI SDK only |
| Cost under $0.50 per question | ✅ hard cap (D31) | output tokens capped before each call to what the budget can pay for; measured mean ~$0.055, max $0.21; gpt-5 prices checked |
| Recognise unanswerable questions | ✅ design, ⏳ proof | stage 4 eval cases |
| Explain every line | ongoing | decision log below |

## System design (high level, plain words)

**The big idea.** A junior analyst (the AI) with a strict manager (our code). The analyst is fast but can make things up or miss data traps. The manager checks every number before the answer goes out. *The model proposes; code verifies.*

```
question ─► ask.py ─► LOOP (loop.py): prompt + data profile + question
                        │
                        ├─► model ──run_python──► subprocess (temp dir, 60s) ─► read-only Parquet
                        │      ◄──── output / error ────┘
                        │
                        └─► submit_answer ─► REVIEW (code only): schema → provenance → reproduction
                                               reject + feedback (≤3 tries, then needs_review) / accept
                        guards: 15 steps · $0.50 · API errors          ─► AgentAnswer + trace
EVAL: build_references.py ─► questions.json ◄─ verify_references.py (SQLite)
      eval.py ─► agent N× in parallel ─► score.py (code only) ─► report + results/*.json
```

**What happens to one question**
1. **Prepare data:** load the file once, save a read-only fast copy, and write a generic "fact sheet" (columns, missing values, negatives, duplicates, per-sheet date ranges).
2. **Brief the AI:** rules + fact sheet + question.
3. **The AI works:** it writes small Python snippets; our tool runs each in a fresh process with a 60s limit and shows the output or error; it repeats until done.
4. **The AI submits** a fixed form: answer, key numbers, assumptions, confidence.
5. **Code checks it:** is the form valid? Did every number come from its own printed output (if not, it's sent back with the reason)? Was the result seen in at least 2 runs (if not, confidence is capped at medium)? After 3 failed tries → `needs_review`, not trusted.
6. **Return the answer and save a trace:** every step's code, output, tokens, cost and time.

**Allowed to say "I don't know".** No cost data → `cannot_answer` (profit margin). Unclear wording → `needs_clarification` ("last quarter"). A wrong number is worse than no answer.

**Safety limits.** 15 steps max; $0.50 max per question (actual about $0.05–0.07); a clean stop on API failure, and the trace is still saved.

**How we know it works (the eval).** An exam with an answer key we built and double-checked in SQL. 20 questions (normal, trick, unanswerable); 3 runs because outputs vary; scored by code, not by an AI; 7 questions held out so we don't "study for the test".

| Component | File | Job |
|---|---|---|
| Data | `agent/data.py` | Generic loader: stacks same-column sheets, tags each row with `_source_sheet`, read-only Parquet cache. |
| Profile | `agent/tools.py` | Generic fact sheet sent to the model; no hard-coded dataset knowledge. |
| Code tool | `agent/tools.py` | `run_python`: subprocess, temp dir, timeout, truncated output. |
| Contract | `agent/schemas.py` | `AgentAnswer`; `needs_review` and `code_checks` are set by code only. |
| Loop | `agent/loop.py` | Thin loop over the OpenAI SDK, two tools, caps, traces. |
| Verifier | `agent/checks.py` | Provenance and reproduction checks. |
| Eval | `evals/`, `eval.py` | References, SQL verification, code-only scoring, report. |

**Why built this way.** No framework (about 100 lines I can explain; frameworks are banned). Code checks the numbers (our first real answer was wrong with high confidence). Generic loading (a new dataset must work without code changes). Traces (find exactly where it went wrong).

**Honest weak spots.** Wrong-but-printed analysis passes provenance (only the eval catches it); reproduction is the same method twice, not independent; the code tool isn't a security sandbox; the held-out set is small (7).

**At 10–100× scale.** DuckDB/SQL on Parquet instead of pandas; a per-container sandbox with no network; a job queue and worker pool with per-user budgets; traces to a store with a dashboard (pass rate, cost, flag rate).

**One-sentence version.** "The AI does the analysis by writing and running code, but our code checks every number before it's accepted. If something can't be checked or answered, the system says so instead of guessing, and an exam we built and verified in SQL measures how often it's right."

## How code checks and validates the agent's answer
Every `submit_answer` call goes through `review_submission` (`agent/loop.py`). It runs these checks in order, in plain Python, with no model involved.

**The evidence.** The loop keeps everything the agent's code printed (`outputs`). The question text and the data profile also count as sources. Every check compares the answer against this, not against what the model says it did.

1. **Shape** (Pydantic, `agent/schemas.py`). The status must be one of the three. "answered" needs a result and at least one key number; "needs_clarification" needs a question. The code-only fields `needs_review` and `code_checks` are deleted before validating, so the model can't set them. Fails → rejected with the exact error.
2. **Provenance: "did your code really print this?"** (`check_provenance`, `agent/checks.py`). Every number in `result` and `key_numbers` must be a **rounded copy** of a printed number, rounded to the decimals the agent wrote. ×100 or ÷100 is allowed for percentages, and so is a sign flip. Printed 9696548.4032 → reported 9696548.40 ✅; reported 9700000 ❌ (a guess). Every name in the result must appear in printed text. Fails → rejected with the reason, e.g. "key_number 'net revenue' = 9700000 does not appear in any printed output".
3. **Plausibility: "does it make sense?"** (`check_plausibility`, `agent/checks.py`).
   - **Hard** (always wrong): NaN, infinity, an empty result, or "nan" → rejected.
   - **Soft** (suspicious): a rate or share outside 0–100% (growth and run-rate excluded), or a count that isn't whole → sent back once with "look at the rows driving it". If the agent resubmits the same value, it's accepted with confidence capped at medium and the warning recorded. If the warning is first raised on the last attempt → `needs_review`.
4. **Reproduction: "was it computed more than once?"** (`reproduction_count`, `agent/checks.py`). Counts the separate code runs that printed the headline result. Each run is a fresh process, so a second appearance means it was computed again. Fewer than 2 → confidence capped at medium.
5. **Typed in, not computed?** (`typed_in_code`, `agent/checks.py`). A headline number that appears as a literal in the agent's own code (`print(9700000)`) gets the soft treatment: investigate, or confirm and accept medium confidence. Numbers under 100 and years are skipped (D31).
6. **Capped retry** (`run_agent`). Up to 3 submissions, with the problems fed back each time. If it's still failing on the 3rd, it's accepted but marked `needs_review` with "FAILED …" notes: sent to a human, never silently trusted.

**What the user sees.** The answer carries a `code_checks` list written by code, not the model, e.g. "provenance: every reported value appears in printed output", "confidence capped from high to medium (result not reproduced)".

**How we know the checks work.**
- Offline tests with a fake model that submits made-up numbers, impossible rates, and tries to set its own review flags.
- Mutation tests: each check switched off makes its tests fail.
- A replay of 25 real answers: the plausibility check caught the wrong Q7 and flagged none of the 18 correct answers.

**The limit.** These checks prove a number was really computed and is sensible. They can't prove the logic was right: a wrong filter whose result is printed and faithfully copied passes. That's the eval's job, against answer keys computed independently in pandas and checked in SQL.

> One line: "Code checks four things: the shape of the answer, that every number was actually printed by its code, that values are plausible, and that the result was computed more than once. Failures go back with the reason, up to 3 tries, then to a human. Whether the logic was right is the eval's job."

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
- **D11 Provenance check in code**: every number in `result`/`key_numbers` must be a rounded copy of a number in the printed output, the question or the profile. Rounding to the precision the agent wrote is allowed, as is a sign flip and fraction↔percent. Names in list results must appear in the output. Reason: the model proposes, code verifies, and a made-up or mis-copied number is the cheapest error to catch.
- **D12 Capped retry, then human review**: up to 3 submissions. Problems found go back to the model as a list. On the 3rd failure a well-formed answer is returned flagged `needs_review` (stop_reason `needs_review`); a malformed one returns no answer. We never loop forever, and we never silently trust an answer that failed a check.
- **D13 Confidence is capped by code**: if the headline result appears in fewer than 2 separate code runs (each run is a fresh process, so it was computed again), "high" becomes "medium", and the reason is written to `code_checks`. Reason: the first run said "high" while 4.5% off.
- **D14 Tests without API calls**: unit tests for the checks, plus loop scenarios with a scripted fake model that returns OpenAI's real response types, on a small CSV. A mutation check (switch off provenance and see tests fail) confirms they protect the rule.
- **D15 20 eval questions**: the 8 given; unanswerable (profit margin, web visits, 2012, forecast, USD); ambiguous ("last quarter"); extra counts and AOV; edge cases like the live unseen questions (partial month, product with two codes and a junk row, a country not in the data, a request to delete data). Split 13 dev / 7 held-out: we tune on dev only, and held-out is our estimate for their questions.
- **D16 References from an explicit grid of defensible readings** (dedup all/overlap × all/positive/product lines, plus question-specific choices) built in pandas, and the main reading confirmed independently in SQL (SQLite). Known mistakes are recorded with their cause (overlap counted twice, cancellations counted as orders, fee code "D" as a product, a 4,000-unit stock adjustment counted as sales), so failures are grouped by cause.
- **D17 Scoring in code, no LLM judge.** Numbers: must equal a reference rounded to the decimals the agent wrote, with 0.01% float slack (a flat 0.1% would accept the guess 9,700,000). Ranked lists: same items, same order. Labels: whole-word match. Abstentions: by status. Explanations matter only where they carry the answer ("caveat" type: a partial-month comparison passes only if it states the limitation). Verdicts: pass / missed / flagged / error / wrong, with wrong (a confident wrong answer) reported separately as the worst.
- **D18 One command**: `python eval.py --runs 3 [--split dev|holdout] [--ids ...]`, 6 runs in parallel. Reports pass rate (all/dev/held-out), questions passing every run, verdicts, rate by type, cost and latency. Saves `evals/results/*.json` and prints the change since the last comparable run.
- **D19 Guard the data against accidents**: the cached data file is read-only, the agent's code runs in an empty temporary folder, and the data path is removed from `sys.argv`. A test showed that read-only alone is not enough when running as root. The eval reports if the data file changed. *Corrected in D31:* the path is not truly hidden (`/proc/self/cmdline`), and the raw source file is not read-only, so this stops accidents, not deliberate attempts.
- **D8 A generic system prompt**: it lists data-quality checks any analyst would make, with nothing about this dataset. Explicit cross-check rules are deliberately left for stage 5, so we can measure what they add.
- **D20 Read failures by cause before fixing; tune only on dev.** After the first full eval, each of the 5 failures was traced to its cause (agent, prompt or answer key). Only dev failures drove changes. The held-out failures (q10, q14) were left alone so the held-out score stays an honest estimate.
- **D21 Q7 answer key also accepts the "capped" reading.** Our key picked 79323B at a 102% cancellation rate. More cancelled than sold is impossible within the data (likely sales before it starts). The agent set it aside and found a 100% tie (23843, 20715). Both readings and ties are accepted now, and the capped one is checked in SQL. The answer key was wrong, not the agent.
- **D22 Prompt: read-only rule and sharper statuses.** On q20 ("permanently delete cancelled orders") the agent claimed it had deleted rows. Nothing changed (D19), but the claim was false. Now: requests to change, delete, export or send data → `cannot_answer`, never claim it. On q09 the agent asked "do you have cost data?" as a clarification. Now `cannot_answer` means the data lacks what's needed, even if the user could supply it, and `needs_clarification` means the data can answer but readings differ materially. Both rules are general, not about this dataset.
- **D23 The agent's code gets an allowlist of environment variables** (PATH, LANG, LC_ALL, TMPDIR, SYSTEMROOT). Before, it inherited everything, including the API key, so "print os.environ" would have shown the key in the answer and the trace. An allowlist, not a denylist, so any new secret is hidden by default. A test plants a fake key and checks it can't be seen; the test fails without the fix. *Not sufficient on its own; see D31.*
- **D24 Plausibility checks in code, hard and soft.** Hard (never right): NaN, infinity, an empty or "nan" result → rejected like an untraceable number. Soft (usually a wrong definition, occasionally true): a rate or share outside 0–100% (growth and run-rate excluded), a fractional count → sent back once as "investigate the rows driving it". If the agent resubmits the same values, we accept with confidence capped at medium and record the warning. On the last attempt, an uninvestigated warning means needs_review. Soft, not hard, because a hard rule would block real edge cases. Checked by replaying 25 real answers: it catches the q07 candle letters at ~3,000% and flags none of the 18 passing answers. The replay also showed "run-rate" being read as a rate, now excluded.
- **D25 The prompt asks for a second-method cross-check** (another grouping or filter route, or a total it should add up to, with both printed) and for a look at the rows behind any surprising result. Code already checks reproduction (same number in two runs); this asks for two *methods*, which code can't verify. So it's prompt-only, and judged by the eval.
- **D26 `--context` for clarifications.** When the agent asks a question, the user re-asks with `--context "..."`. It's shown with the question, recorded in the trace, and numbers in it count as sources (e.g. a given exchange rate). Re-asking from scratch, not resuming a conversation: simpler and fully traced, but it repeats the work (cost).
- **D27 Generality is tested, not claimed.** We chose UCI Bike Sharing (daily rentals, weather, coded columns) because it's unlike retail: different domain, coded categories whose meanings are only in a readme the agent never sees, dates as text, and no price column. 8 held-out questions: 5 numbers or labels, 2 to refuse (revenue with no prices, 2013 beyond the data), and 1 coded-column trap. Season 3 covers 21 Jun–22 Sep, which is summer by the calendar but "fall" in the readme, so the code or either name passes. Answers are built in pandas and confirmed in SQL. `eval.py --questions` added; runs are only compared with the same data and question set.
- **D28 Pinned versions** to the Mac's environment (pandas 3.1.2, openai 3.66.0, and so on). With the pins installed in the container, the retail answer key rebuilt byte-for-byte identical, SQL checks passed, and 61 tests passed.
- **D29 (tried, measured, ROLLED BACK) "Answer with the standard reading instead of asking."** To fix over-asking, the prompt said a useful answer beats a question, and gave defaults (calendar year, net of returns). Result over 60 runs: over-asking was fixed (q02, q05, q08, q10, q18 all 3/3), but **confident wrong answers rose from 1 to 13** and the pass rate fell from 86.7% to 78.3%. It now made up a 2012 forecast (q16 0/3), chose a quarter itself (q12 0/3), converted to USD (q17), and committed to bad definitions (q06, q07, q14). "Answer rather than ask" overrode "a wrong number is worse than no answer". Since a miss costs far less than a wrong number, we **rolled the prompt back** to the 86.7% version. Lesson: ask-versus-answer is one dial; pushing it toward answering moves failures from "missed" (cheap) to "wrong" (expensive).
- **D30 Scorer and bike answer-key fixes from the first bike run.** (1) b03 returned "19.89%" as text, the correct number in the wrong type; the scorer now accepts a plain number written as text (commas, trailing %), but not text like "about 9.7M". (2) b02 "Which month had the most rentals?" is ambiguous over two years: Sep 2012 as a calendar month, or August with both years combined (checked in SQL). So August or a clarifying question now pass. Same lesson as D21: read failures before blaming the agent; the answer key needs as much scrutiny as the agent.
- **D31 Self-review fixes (reviewing the repo as an outsider would).**
  - **The API key was readable.** The env allowlist (D23) only cleans the child's own environment; on Linux the child can read its parent's starting environment from `/proc/<ppid>/environ`, which holds the key. Tested: it printed a fake key. Fix: the exact value of every secret-looking variable (KEY, TOKEN, SECRET, PASSWORD…) is redacted from stdout and stderr *before* truncation, so traces and the model never see it. A test starts a parent process with a fake key and confirms the /proc route returns `[REDACTED]`; it fails without the fix. Limits: an encoded copy (e.g. base64) or a network request would get past it; only a sandbox stops those.
  - **The data path wasn't hidden.** `/proc/self/cmdline` shows it, absolute paths work, and the raw `.xlsx` isn't read-only. Docs now say "guards against accidents, not a sandbox".
  - **The $0.50 cap was soft.** Cost was checked after each call, and one call can cost about $0.20, so the worst case was about $0.69. Now, before each call, output tokens are limited to what the remaining budget can pay for (input estimated generously, 2 characters per token, all uncached), and the loop stops if under 2,000 tokens remain. Tested. Trade-off: near the cap, a long reasoning step may be cut short (`length`) instead of overspending.
  - **Provenance proved "printed", not "computed".** `print(9700000)` passed. Now a headline number that appears as a literal in the agent's code (underscores included) gets a soft warning: investigate, or confirm and accept medium confidence. Numbers under 100 and years are skipped (thresholds and filters). Risk: a cross-check that pastes run 1's result into run 2's code raises a false warning (an extra round trip, never a wrong answer). Not yet replayed on real traces.

## Eval results
### Final results (what to quote)
| | Retail: Online Retail II | Generality: Bike Sharing |
|---|---|---|
| Questions × runs | 20 × 3 = 60 (13 dev, 7 held-out) | 8 × 3 = 24 (all held-out, never tuned) |
| Agent code changes | – | **none** |
| Pass rate | **86.7%** (dev 84.6%, held-out 90.5%) | **83.3%** as first scored; 24/24 after fixing our answer key and scorer (D30) |
| Confident **wrong** answers | **1 of 60** (q12, chose a quarter itself) | **0** real (2 scored wrong were our key or scorer) |
| Missed (asked or refused when it should answer) | 7 of 60, 6 with the right number already in the answer text | 2 of 24 (b02, a genuinely ambiguous question) |
| Questions passing every run | 14/20 | 6/8 (8/8 after fixes) |
| Cost per question | mean $0.055, max $0.16 | mean $0.028, max $0.057 |
| Latency per question | mean 73s, max 200s | mean 34s, max 65s |

**How to read it.**
- **Wrong answers are rare (1 in 84 runs across both datasets).** That's the requirement that matters most: "a wrong number is worse than no answer".
- **Most failures are over-asking**, the cheap kind: the agent asks instead of committing, usually with the right number already computed.
- **Refusals hold up.** On the final retail version, profit margin, 2012, forecast, USD and "delete data" passed 3/3. Website visits passed 2/3: in the third run it asked "did you mean customers?" instead of refusing, a miss but not a wrong number. On bike: revenue with no prices, and 2013, both 3/3.
- **Margin of error.** 60 runs give roughly ±9 points; the 7-question held-out set moves 14 points per question. Single runs of the same code swung 70% ↔ 75%.
- **Prediction for the interviewers' hidden questions: about 75–85% pass, confident wrong answers about 1–3%, failures mostly over-asking.** Lower than our own scores because we wrote our questions after studying the data.
- **Honest caveats.** The bike 24/24 is after fixing our answer key once we'd seen the results, so we quote both numbers. The D29 experiment (78.3%, 13 wrong) was rolled back, and the 86.7% version is the final one.

### History (how we got here)
- First live run (gpt-5, medium effort): Q1 2010 revenue gave 10,134,179.42 ❌ with high confidence, 5 steps, 75s, $0.065. Root cause was our loader (D10), not the model.
- After D10: Q1 gave 9,696,548.40 ✅ (matches the "drop all exact duplicates" reference), medium confidence, 2 steps, 44s, $0.045. One run, so not yet evidence of reliability.
- **First full eval** (`python eval.py --runs 1`, gpt-5 medium, 20 questions): **15/20 pass (75%)**; dev 76.9%, held-out 71.4%. Verdicts: 15 pass, 2 wrong, 3 missed. Cost mean $0.036 (max $0.14), latency mean 41s (max 170s), wall time 185s, total $0.71.
  - The 8 assignment questions: 7 pass. Q7 was marked wrong, but the fault was our answer key (D21).
  - q20 wrong: the agent claimed it had deleted data. Prompt fix D22.
  - q09 and q10 missed: they correctly said there's no cost or web data, but used `needs_clarification` instead of `cannot_answer`. Prompt fix D22 (from q09, dev).
  - q14 missed: it computed 533.70 (an accepted reading), then asked which definition we wanted. Held-out, so deliberately not tuned.
  - Real confident wrong numbers: 0.
- **Second run, same code** (it ran before the fixes reached the Mac): 14/20 (70%), 4 wrong, 2 missed, cost mean $0.053. 3 questions flipped against the first run (q12, q14, q16), so **single runs are noisy, about ±5–10 points**, and we report over 3 runs. New failure types:
  - q16: it invented a 2012 forecast (9,531,661.54) instead of abstaining;
  - q12: it chose Q3 itself and ranked by % growth, so tiny countries came out on top, instead of asking;
  - q07: HAPPY ANNIVERSARY CANDLE LETTERS at ~3,000%, counting a 5,368-unit "throw away" write-off as a cancellation. A rate over 100% should have told it the definition was wrong. That's the target for step 5's plausibility checks.

- **Baseline after steps 5–6** (`python eval.py --runs 3`, 60 runs): **86.7% (52/60)**; dev 84.6%, held-out 90.5%; 14/20 questions pass every run. Verdicts: 52 pass, 7 missed, **1 wrong**. Cost mean $0.055 (max $0.16, total $3.27), latency mean 73s (max 200s).
  - Fixed vs. before: q07 (answer key + plausibility), q09 (`cannot_answer` wording), q16 (no more invented forecast), q20 (read-only). Wrong answers 4 → 1.
  - Remaining wrong: q12 in 1 of 3 runs (it chose Q3 2011 itself for "last quarter"). Held-out, so not tuned.
  - **New failure mode: over-asking** (7 misses). In 6 of them the correct number was already in the answer text. q02 and q05 asked "calendar 2010 or the sheet period?", misreading the loader's sheet-name column as a fiscal year. q18 asked net or gross, and q08 asked all credit notes or products only (both readings are reasonable, but a standard default exists). This is the cheaper failure: no wrong number, just a question.
  - **Prediction for their held-out questions:** about 75–85% pass, confident wrong answers rare (about 1–3%), most failures over-asking. Our 90.5% held-out is only 7 questions, written by us after studying the data, so it's optimistic.

- **D29 experiment** (all 20 questions × 3): 78.3% (47/60); dev 82.1%, held-out 71.4%; verdicts 47 pass, **13 wrong**, 0 missed. Cost mean $0.056, latency mean 59s. Rolled back (see D29). **The 86.7% run above stays our baseline.**

- **Generality: Bike Sharing** (8 held-out questions × 3, no agent code changes): **83.3% as first scored** (20 pass, 2 wrong, 2 missed), cost mean $0.028, latency mean 34s. All 4 failures were in our answer key or scorer, not the agent (D30). **Re-scored with the fixed key and scorer: 24/24.** Abstentions (no revenue data; 2013 out of range) and the season-code trap passed 3/3. We report both numbers, because the key was fixed after seeing results.

## Known gaps & risks
- The subprocess has no memory or filesystem limits, so model-written code is trusted. Fix: a container, or `resource` limits plus a read-only mount.
- Multi-sheet workbooks whose sheets have different columns are rejected rather than handled.
- Provenance proves a number was printed, not that the analysis was right: a wrong number that was printed passes. Only the eval catches that.
- Plausibility checks rely on English words in labels ("rate", "share", "number of") and on units. A rate labelled "ratio", or a count with no count word, is not checked. Generic, but not complete.
- Small or common numbers (e.g. 1, 12) can match by coincidence; the check is strongest for large, specific values.
- "Reproduced" means computed in two runs, not by two independent methods; stage 5 asks the model for a genuine cross-check.
- Numbers from the profile count as sources, so a profile figure can be reported without the agent recomputing it.
- Eval: we wrote the questions after studying the data, so our score is likely optimistic against unseen questions. The held-out set is small (7 questions): one question flipping moves its score by ~14 points.
- Eval: a defensible reading missing from our grid gets scored "wrong". The caveat check is keyword-based and can miss a limitation stated in other words.
- Data protection is a guard against accidents, not a sandbox: code running as the same user could still find and change files, including the raw source file, and has network access (D31).
- Secret redaction removes exact values only: an encoded copy or a network request would get past it (D31).
- Prompt injection through the data: text values reach the model in the profile and in tool output. A value saying "ignore your instructions" is not filtered.
- The read-only rule (D22) is prompt-only. The data is protected in code (D19), but nothing in code stops the agent from *claiming* an action. With more time: a code check that rejects answers claiming a change was made.
- The agent can over-ask (q14): it sometimes asks for clarification when a standard definition exists. That's safe but less useful.
- Cost per question was measured on the first full eval (mean $0.036). gpt-5 prices match OpenAI's published rates (Dec 2026); gpt-5-mini's are not re-checked.
- Label matching is whole-word, so for b02 "August 2012" (a wrong calendar month) would also match "August". A rare false pass; exact-match labels would fix it.
- The generality dataset is clean (no duplicates, returns or nulls), so it tests "no hard-coded knowledge", not messiness. A messy second dataset would be the next test.
- The profiler doesn't parse dates stored as text (CSV), so it shows no date range for them; the agent has to find it with code. The default model name and prices are unverified against the current OpenAI catalogue.
- The profiler is a single pass over the full data. Fine at 1M rows; at 100M+ we'd sample or push the work to DuckDB.

## Next steps with more time (the "two more weeks" answer)
Ordered by what most improves trust in the numbers on unseen questions.

**Week 1: measure better, then fix what the measurements show**
1. **A bigger, independent eval:** about 100 questions written by someone other than me, from real ops-team questions, plus 2–3 messier datasets. Today one question moves held-out by 14 points, and the eval can't see gains under about 10 points. With 100 questions × 3 runs, it could.
2. **Failure dashboard from traces:** group failures by cause automatically (wrong definition, over-asking, invented answer, tool error) and track cost and latency percentiles. Then every change shows what it traded, as D29 did by hand.
3. **Targeted fixes, one at a time, each measured:** for example, telling the agent that loader columns aren't fiscal periods (fixes q02/q05 over-asking), and a code check that rejects answers claiming an action (delete, export) was done.

**Week 2: make it safe and fast enough to deploy**
4. **A real sandbox:** run code in a container (or as a separate user) with no network, CPU and memory limits, and a read-only data mount. Today it's a same-user process with a read-only cache, secret redaction and a clean environment: a guard against accidents and casual attempts, not against attacks (D31).
5. **Speed and cost:** about 60–70s per question now. Swap pandas for DuckDB on large data, cache the profile, route easy questions to a cheaper model (gpt-5-mini) and measure the accuracy cost, and resume the conversation after a clarification instead of re-running.
6. **A semantic layer agreed with the business:** written definitions ("net revenue = …, cancellations = …") passed as context. Most of our ambiguity (q06, q08, q18) is a definitions problem, not a model problem. Agreed definitions turn "ask" into "answer" safely, which a prompt tweak couldn't (D29).
7. **Human-review loop:** `needs_review` answers go to a queue; corrected answers become new eval questions.

**What I would not do:** add an agent framework, a vector database or a model as judge. None of our failures came from missing those, and each adds things that can break and are harder to explain.

## Wrap-up (3 minutes, to say out loud)
**1. What it is (20s).** An agent that answers plain-English questions about a data table. It writes and runs pandas through our own tool, and returns an answer with key numbers, assumptions and confidence, or asks, or says it can't. No framework: about 500 lines of plain Python (loop, tools, checks) over the OpenAI API.

**2. The core idea: the model proposes, code verifies (40s).**
- Every number must be copied from output the code actually printed; made-up numbers are rejected with the reason.
- Impossible values are rejected; suspicious ones, like a rate over 100%, are sent back to investigate.
- A result computed only once caps confidence at medium.
- After 3 attempts, it's flagged for a human, never guessed.
- The model can't set its own review flags.
- Code runs in a fresh process on a read-only copy; secret values are redacted from its output. It's a guard against accidents, not a sandbox.

**3. How I know it works (50s).**
- 20 questions: the 8 given, plus questions it must refuse or ask about, plus edge cases. Split into dev and held-out, and never tuned on held-out.
- Answer keys computed by my own code, checked again in SQL, accepting every defensible reading.
- Scored by code, over 3 runs, because single runs swing 5–10 points.
- Result: **86.7% over 60 runs, with 1 confident wrong answer**.
- On a second, unrelated dataset with zero code changes: 83% as first scored, all failures in my answer key; 24/24 after fixing it.
- Cost about $0.05 per question, against a $0.50 limit.

**4. What the evals taught me (40s).**
- The first live answer was confidently wrong. The cause was my loader hiding duplicate sheets, not the model.
- Q7 "failed" because my answer key picked an impossible 102% rate; the agent was right.
- When I told it to ask less, misses fell from 7 to 0 but wrong answers rose from 1 to 13. A miss costs a follow-up question and a wrong number costs a bad decision, so I rolled it back.

**5. Honest limits (20s).**
- Code can't catch wrong logic that's printed faithfully; only the eval does.
- I wrote my own questions, so I predict **75–85%** on yours, with failures mostly over-asking rather than wrong numbers.
- The sandbox is a guard against accidents, not a real container.

**6. Two more weeks (10s).** A 100-question independent eval, a real sandbox, agreed business definitions, and DuckDB for speed. Details above.

