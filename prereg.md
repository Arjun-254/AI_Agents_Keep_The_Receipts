# Pre-registration: Exp 3 (confirmatory study)

Written on 2026-11-24, before any Exp 3 run was launched. The motivation is in results.md (Exp 1 and Exp 2, discovery data). Nothing below may be changed after the runs start. Deviations get reported as deviations.

## Design

- **Tasks:** `configs/exp3_tasks.txt`. These are all 108 AppWorld test_normal tasks (36 scenarios) **not** used in Exp 2, so none was ever run or inspected before.
- **Models:**
  - **Primary:** Qwen3-14B (bf16, vLLM 0.13), seeds 0, 1, 2. Output: `exp3`.
  - **Replication:** Qwen3.6-27B-FP8 (vLLM 0.33), seeds 0, 1. Output: `exp3_q36`.
  - Both models use the same harness, prompts, 40,960-token window, thinking mode, sampling (temperature 0.6, top_p 0.95, top_k 20), step cap 40 and k = 5.
- **Arms:** defined in `src/config.py`.

| Arm | Definition |
|---|---|
| C0 | Full context |
| C1 | Observation masking (k = 5) |
| C3 | C1 + status-only checklist |
| C1s | C1 + standalone-stop rule (`complete_task` bundled with other API calls is intercepted; not a rejection) |
| C6 | C1s + the first stop is always rejected with a generic "verify first" message (1 rejection) |
| C3v | C3 + standalone-stop rule + a stop is rejected while any checklist item is not marked done; the message names the items (up to 2 rejections) |
| C5b | C4 (receipt ledger) + standalone-stop rule + the receipt gate, with the same verify message naming the unresolved requirements (up to 2 rejections) |
| ORACLE | C1s + a stop is rejected only if AppWorld's mid-run tests say the task is not done, with C6's message (up to 2 rejections; action tasks only). This is an analysis upper bound, not a method. |

## Primary hypotheses

Each hypothesis is tested separately per model, with Holm correction across the five tests within each model.

| # | Hypothesis | Metric | Comparison |
|---|---|---|---|
| P1 | A requirement checklist reduces premature stopping | premature | C3 < C0 |
| P2a | A generic verify step improves success | success | C6 > C1s |
| P2b | Naming the unfinished requirements at stop time improves success | success | C3v > C1s |
| P2c | The receipt gate with the verify message improves success | success | C5b > C1s |
| P3 | Agents can recover when correctly told they are not done | success | ORACLE > C1s |

**Test:** the paired difference (same task, same seed) with a 95% cluster-bootstrap CI that resamples scenarios (2,000 resamples, `src/metrics.py`). We report Holm-adjusted p-values from the same bootstrap. A hypothesis is supported if its adjusted p-value is below 0.05 and the effect has the predicted sign.

## Secondary analyses (exploratory, uncorrected, labelled as such)

- **Pairwise comparisons:** C3v vs C6 (does naming the requirements matter?), C5b vs C3v (do receipts matter?), C1s vs C1 (the standalone rule alone), and C3 vs C1.
- **Per-arm metrics:** false success, wrong answer, gave up, steps, tokens per run, re-stop rate after a rejection, and gate true/false reject rates.
- **Breakdowns:** action vs QA tasks, and difficulty levels 1 to 3.
- **Model comparison:** Qwen3-14B vs Qwen3.6-27B on every arm.
- **Probe:** Exp 1b extends the stop probe with more source runs (`exp1_src` seed 1, plus `configs/exp1b_tasks.txt`). It adds paired equivalence tests vs C0 with a ±0.10 margin on P(stop | not done).
  - **Test details** (added after the Exp 3 launch, before any Exp 1b probe sample was drawn):
    - The difference is computed per moment, as the condition's stop rate minus C0's, on the same moments.
    - CIs come from a cluster bootstrap over scenarios.
    - The rule is TOST at alpha 0.05: a condition is "equivalent" if its 90% CI lies inside ±0.10. The 95% CI is reported too.
    - Run with `python -m src.probe summarize`.
    - The Exp 1 probe numbers are discovery data. Exp 1b is the test.

## Change from Exp 2 (made before launch)

The 14B smoke run showed that agents often pass an answer (such as a new record's id) to `complete_task` on action tasks. AppWorld scores this as a failure. In Exp 2, 31 of 288 action runs (11%) did all the required work and failed only on the answer test. Before launch, we added one sentence to the system prompt for **every** arm: "If the task does not ask a question, call `apis.supervisor.complete_task()` with no answer: passing an answer (such as an id) to a task that asks no question counts as a failure." The verify message now says to pass no answer when the task asks no question. All Exp 3 arms share this prompt, so comparisons within Exp 3 are unaffected. Absolute rates are not directly comparable to Exp 2.

## Deviations (logged as they happen)

1. **Endpoint crash, found after the first launch (2026-11-25).**
   - **What happened:** about 1 in 85 model requests came back from the Modal endpoint as a non-JSON body, and the run crashed (`end_reason == "error"`). On Qwen3.6-27B this hit 275 of 1,728 runs. Crashes were spread evenly across steps, so arms with longer runs (C6, ORACLE) lost more runs.
   - **Fix:** `src/llm.py` now retries such responses up to 5 times with backoff. No prompt, arm or setting changed.
   - **Rerun:** following the inclusion rule above, every crashed run is relaunched once with the fix. The crashed first attempt is kept as `<task>.jsonl.err1`.
   - **Exclusion:** a run that still crashes is excluded from both sides of its paired comparisons.
   - **Outcome of the rerun (2026-11-25):** 276 runs were relaunched. 89 crashed again (5.2% of 1,728), every one with six empty replies in a row from the endpoint (`bad response after 6 tries: ''`). Prompt sizes at the crash were normal (median 6k tokens), so this is endpoint failure, not context overflow. By arm: C0 9, C1 13, C1s 12, C3 6, C3v 11, C5b 6, C6 13, ORACLE 19. Following the rule, they are excluded from both sides of every pair (`src/metrics.py` default). As a sensitivity check, `--keep-errors` counts them as failures (`outputs/exp3_q36_metrics_keep_errors.txt`). Every primary test reaches the same verdict either way. Qwen3-14B had 0 crashes.

2. **Second relaunch of the 89 twice-crashed 27B runs (2026-11-25, after the results above were computed).**
   - **Why:** to get a complete 8 arms x 108 tasks x 2 seeds matrix for Qwen3.6-27B. The decision covers every crashed run in every arm, regardless of outcome, and no arm, prompt or setting changed.
   - **Likely cause and fix (harness only):** both crash rounds happened with about 100 runs in flight against at most 3 server containers (48 sequences each, about 6 minutes to cold-start), so requests queued at the Modal proxy and came back empty. The second relaunch runs about 30 at a time (`launch_plan --batch-size 9`), which one warm server can hold. `src/llm.py` now retries an empty reply up to 10 times (about 7 minutes of backoff). The second crashed attempt is kept as `.err2`.
   - **Reporting:** both analyses are reported. The primary one is on the complete matrix. The pre-relaunch numbers (exclusion rule, and crashes counted as failures) are kept as `outputs/exp3_q36_metrics_prerelaunch*.txt`. Any run that still crashes is excluded from both sides of its pairs.
   - **Outcome:** all 89 runs finished with no crash. The Qwen3.6-27B matrix is complete (1,728 of 1,728; end reasons: complete_task 1,588, step_cap 114, gave_up 24, context_overflow 2). The primary-test verdicts are the same as before the relaunch: none supported.

## Rules

- **Inclusion:** every run that writes a `final` record is included. Runs that end with `end_reason == "error"` (harness crash) are relaunched once. If they fail again, they are reported and excluded from both sides of every paired comparison.
- **No peeking:** no arm, prompt or setting changes after launch. If a bug is found, the affected arm is fixed, rerun in full under a new name, and reported as a deviation.
