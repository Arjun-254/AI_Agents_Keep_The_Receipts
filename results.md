# Results: Keep the receipts

AppWorld, two models: Qwen3-14B (bf16) and Qwen3.6-27B-FP8, both with thinking on. All runs finished on 2026-11-25.

- **Part A (confirmatory):** Exp 3, closed-loop runs on 108 unseen tasks, plus Exp 1b, the stop probe on fresh moments. Both were pre-registered in [prereg.md](prereg.md) before launch.
- **Part B (discovery):** Exp 1 and Exp 2, run on Nov 24. These motivated Part A.

Where Part B and Part A disagree, Part A wins.

## TL;DR

1. **Premature stopping is the main way agents fail.** The agent claims success while a required change is missing in 40% to 47% of Qwen3-14B runs. The share is 12% to 20% for Qwen3.6-27B, still its most common failure.
2. **It is not a memory problem. This is now shown, not just suggested.** On fresh moments, every memory format is **statistically equivalent** to full context, within ±10 points on P(stop | not done) (TOST, 90% CI). This holds on both models. The formats tested are masking at k = 1 to 10, an LLM summary, a checklist, and a receipt ledger.
3. **False stops are decisions, not accidents.** Given the exact history before a real false stop, the model stops again in 82% of resamples (14B) and 98% (27B).
4. **No stop-time intervention improves success on unseen tasks, on either model.** The interventions are a checklist (P1), a generic "verify first" step (P2a), naming the unfinished requirements (P2b), and a receipt gate (P2c). None is supported after Holm correction. The Exp 2 checklist effect did not replicate. On the 27B the checklist points the wrong way (+7.4 points of premature stops).
5. **Agents do not recover even when correctly told they are not done.** This is the headline.
   - After a correct "you are not done" rejection, 0% to 2% of 14B runs and 0% to 5% of 27B runs go on to succeed.
   - The 14B usually calls `complete_task` again right away.
   - The 27B does more work, then wrongly concludes it is done again, or runs out of steps.
   - P3 (ORACLE > C1s) is formally supported on the 14B (+7.4 points). But the oracle itself accounts for only about 1 point of that (Section A2.5). On the 27B it is not supported.
6. **The bigger model is far better under every strategy:** 70% to 80% success vs 23% to 37%. The strategy matters far less than the model.
7. **Full context (C0) is the best real strategy on both models.** It is significantly better than C1s on the 27B (+6.9 points; exploratory, uncorrected).

**The story:** *premature stopping is a verification and recovery problem, not a memory problem. Telling an agent it is not done, even correctly, almost never makes it finish.*

---

# Part A. Confirmatory results

## A1. What was run

| Output | Model | What | Tasks | Seeds | Runs |
|---|---|---|---|---|---|
| `exp3` | Qwen3-14B | 8 arms, closed loop | 108 unseen test_normal (36 scenarios) | 0, 1, 2 | 2,592 |
| `exp3_q36` | Qwen3.6-27B-FP8 | same 8 arms | same | 0, 1 | 1,728 |
| `exp1_src` | Qwen3-14B | probe source runs (SRC) | 87 new train/dev tasks (seed 0) + the 60 Exp 1 tasks (seed 1) | | 147 new |
| `exp1_src_q36` | Qwen3.6-27B-FP8 | probe source runs (SRC) | the 60 Exp 1 tasks | 0 | 60 |
| `exp1b_probe` | Qwen3-14B | stop probe | 129 moments from 61 tasks | | 1,419 prompts × 5 samples |
| `exp1b_probe_q36` | Qwen3.6-27B-FP8 | stop probe | 112 moments from 43 tasks | | 1,232 prompts × 5 samples |

**Every Exp 3 run finished:** 2,592 of 2,592 for the 14B and 1,728 of 1,728 for the 27B. No crashed runs remain (see A6).

**The arms (Exp 3).** All use k = 5 masking except C0.

| Arm | Definition |
|---|---|
| C0 | Full context |
| C1 | Observation masking (outputs older than the last 5 steps hidden) |
| C3 | C1 + status-only requirement checklist |
| C1s | C1 + standalone-stop rule (a `complete_task` bundled with other calls is intercepted; not a rejection) |
| C6 | C1s + the first stop is always rejected with a generic "verify first" message (1 rejection) |
| C3v | C3 + C1s rule + a stop is rejected while any checklist item is not done; the message names them (up to 2) |
| C5b | Receipt ledger + C1s rule + receipt gate, with the same verify message naming unresolved requirements (up to 2) |
| ORACLE | C1s + a stop is rejected only if AppWorld's tests say the task is not done, with C6's message (up to 2; action tasks only). An upper bound, not a method. |

**Settings shared by every arm:**
- step cap 40;
- temperature 0.6, top_p 0.95, top_k 20;
- context window 40,960 tokens, served by vLLM on H100s.

ORACLE, C6, C1 and C1s show the agent the identical prompt. They differ only in what happens at a stop.

**Statistics:**
- Paired differences (same task, same seed), with 95% cluster-bootstrap CIs over scenarios (2,000 resamples).
- The five primary tests are Holm-corrected within each model.
- Everything else is exploratory and uncorrected.

## A2. Exp 3: closed-loop results

### A2.1 Pre-registered primary tests

| Test | Prediction | Qwen3-14B: diff [95% CI], p_holm | Qwen3.6-27B: diff [95% CI], p_holm |
|---|---|---|---|
| **P1** | Checklist reduces premature stops (C3 < C0) | −0.006 [−0.083, +0.062], 1.00 | **+0.074** [+0.014, +0.153], 0.07, *wrong direction* |
| **P2a** | Generic verify step raises success (C6 > C1s) | +0.009 [−0.046, +0.065], 1.00 | −0.019 [−0.106, +0.060], 1.00 |
| **P2b** | Naming unfinished requirements raises success (C3v > C1s) | **−0.065** [−0.123, −0.006], 0.13, *wrong direction* | +0.005 [−0.051, +0.060], 1.00 |
| **P2c** | Receipt gate + verify raises success (C5b > C1s) | +0.003 [−0.046, +0.052], 1.00 | +0.014 [−0.046, +0.069], 1.00 |
| **P3** | A true "not done" signal raises success (ORACLE > C1s) | **+0.074** [+0.025, +0.130], **0.0025, supported** | +0.014 [−0.037, +0.069], 1.00 |

**Verdict:** P1, P2a, P2b and P2c are not supported on either model. P3 is supported on the 14B only, and Section A2.5 shows that the oracle itself explains only about 1 point of that difference.

### A2.2 Per-arm metrics

**Qwen3-14B** (324 runs per arm: 108 tasks × 3 seeds)

| Metric | C0 | C1 | C3 | C1s | C6 | C3v | C5b | ORACLE |
|---|---|---|---|---|---|---|---|---|
| **Success** | **0.327** | 0.296 | 0.290 | 0.293 | 0.302 | 0.228 | 0.296 | 0.367 |
| False success | 0.500 | 0.519 | 0.481 | 0.497 | 0.503 | 0.528 | 0.469 | 0.444 |
| … premature | 0.444 | 0.469 | 0.438 | 0.432 | 0.454 | 0.466 | 0.435 | 0.401 |
| … wrong answer | 0.056 | 0.049 | 0.043 | 0.065 | 0.049 | 0.062 | 0.034 | 0.043 |
| Gave up | 0.188 | 0.198 | 0.228 | 0.210 | 0.198 | 0.244 | 0.238 | 0.194 |
| Missed closure (step cap) | 0.003 | 0.003 | 0 | 0 | 0 | 0.003 | 0 | 0 |
| Steps per run | 9.0 | 9.2 | 9.2 | 9.6 | 11.6 | 10.7 | 11.8 | 12.1 |
| Prompt tokens per run | 37.2K | 33.8K | 36.2K | 35.4K | 44.8K | 44.4K | 51.1K | 48.3K |
| Completion tokens per run | 8.4K | 8.9K | 8.0K | 9.0K | 10.2K | 9.4K | 9.9K | 10.5K |
| Rejections per run | | | | | 1.00 | 0.66 | 1.19 | 1.14 |
| Re-stop on the very next step after a rejection | | | | | 0.72 | 0.85 | 0.77 | 0.76 |

**Qwen3.6-27B** (216 runs per arm: 108 tasks × 2 seeds)

| Metric | C0 | C1 | C3 | C1s | C6 | C3v | C5b | ORACLE |
|---|---|---|---|---|---|---|---|---|
| **Success** | **0.796** | 0.736 | 0.704 | 0.727 | 0.708 | 0.731 | 0.741 | 0.741 |
| False success | 0.153 | 0.181 | 0.231 | 0.194 | 0.185 | 0.194 | 0.199 | 0.130 |
| … premature | 0.125 | 0.171 | 0.199 | 0.157 | 0.181 | 0.171 | 0.171 | 0.120 |
| … wrong answer | 0.028 | 0.009 | 0.032 | 0.037 | 0.005 | 0.023 | 0.028 | 0.009 |
| Gave up | 0.009 | 0.014 | 0.023 | 0.014 | 0.014 | 0.009 | 0.014 | 0.014 |
| Missed closure (step cap) | 0.042 | 0.069 | 0.042 | 0.065 | 0.093 | 0.065 | 0.046 | 0.116 |
| Steps per run | 12.4 | 15.0 | 14.8 | 14.4 | 17.3 | 14.2 | 14.4 | 16.2 |
| Prompt tokens per run | 94.2K | 77.6K | 79.5K | 74.2K | 89.0K | 76.0K | 78.2K | 87.2K |
| Completion tokens per run | 3.0K | 4.2K | 3.2K | 3.9K | 4.9K | 3.4K | 3.5K | 4.6K |
| Rejections per run | | | | | 0.94 | 0.03 | 0.19 | 0.31 |
| Re-stop on the very next step after a rejection | | | | | 0.27 | 0.60 | 0.75 | 0.33 |

**What stands out:**
- **The wrong-answer fix worked.** Passing an answer to an action task was 15% to 22% of 14B runs in Exp 2. It is 3% to 7% here (see the "Change from Exp 2" note in prereg.md).
- **The 14B gives up honestly in about 20% of runs.** The 27B almost never gives up (about 1%).
- **The 27B hardly triggers its own gates.**
  - C3v averages 0.03 rejections per run on the 27B, against 0.66 on the 14B. The 27B marks every checklist item done before it stops, including when it is wrong.
  - C5b averages 0.19 rejections per run on the 27B.
- **The 27B runs out of steps more often under the verify arms:** 9% for C6 and 12% for ORACLE, against 4% for C0. After a rejection it keeps working instead of re-stopping, and some of those runs never close.
- **The 27B uses far fewer completion tokens per step.** It thinks briefly in the agent loop.

### A2.3 How runs end (poster figure: stacked bars)

| | Success | Premature | Wrong answer | Gave up | Step cap |
|---|---|---|---|---|---|
| 14B, mean over arms | 0.30 | 0.44 | 0.05 | 0.21 | 0.00 |
| 27B, mean over arms | 0.74 | 0.16 | 0.02 | 0.01 | 0.07 |

Premature stopping is the biggest failure category for both models. The 27B converts most of the 14B's premature stops and give-ups into successes.

### A2.4 What happens after a correct rejection

These runs were rejected at a stop where the task was **really not done**, by AppWorld's own tests at that moment. The table shows how each run ended.

| Model | Arm | Runs | Success | False success | Step cap | Gave up | Re-stopped on the next step |
|---|---|---|---|---|---|---|---|
| 14B | C6 | 198 | **0.01** | 0.70 | 0.00 | 0.29 | 0.70 |
| 14B | C3v | 110 | **0.00** | 0.39 | 0.00 | 0.61 | 0.80 |
| 14B | C5b | 168 | **0.01** | 0.58 | 0.00 | 0.41 | 0.71 |
| 14B | ORACLE | 186 | **0.02** | 0.68 | 0.00 | 0.31 | 0.67 |
| 27B | C6 | 43 | **0.05** | 0.77 | 0.12 | 0.07 | 0.21 |
| 27B | C3v | 3 | 0.00 | 0.00 | 0.33 | 0.67 | 0.67 |
| 27B | C5b | 10 | 0.00 | 0.70 | 0.00 | 0.30 | 0.50 |
| 27B | ORACLE | 35 | **0.00** | 0.71 | 0.20 | 0.09 | 0.26 |

**This is the central result.** Being correctly told "you are not done" almost never leads to success:
- **The 14B mostly calls `complete_task` again right away** (67% to 80%). Otherwise it gives up. Naming the unfinished requirements (C3v) makes it give up more (61%), which is why C3v has the lowest success.
- **The 27B usually does more work first.** It re-stops immediately only 21% to 26% of the time under C6 and ORACLE. But its re-check still concludes it is done (71% to 77% false success), or it runs out of steps.

The bottleneck is **recovery**, not detection. Even a perfect detector (ORACLE) does not help, because the agent cannot act on the signal.

### A2.5 Where the 14B ORACLE effect comes from

ORACLE and C1s show the agent the identical prompt (verified: step-1 prompts match on all 324 pairs). They differ only after the oracle fires. So the oracle can change the outcome only of runs that stopped while not done.

| ORACLE pairs | Pairs | ORACLE successes | C1s successes |
|---|---|---|---|
| Oracle fired (stopped while not done) | 186 | 3 | 15 |
| Oracle never fired | 138 | 116 | 80 |

- **The oracle's causal effect is at most about +1 point.** Only 3 of the 186 rejected runs (1.6%) went on to succeed. In C1s, a not-done stop is always a failure.
- **The rest of the +7.4 points comes from runs where the oracle never acted.** In those runs the two arms differ only by sampling. vLLM batching makes seeded sampling nondeterministic: only 206 of 324 pairs even share the same first step.
- **So P3 is statistically supported but not mechanistically supported.** We report it as such: the gap is most likely a chance difference between two arms that behave identically until the oracle fires. It is not evidence that agents recover when told they are not done.

The same logic for C6 (generic rejection, 1.0% recovery) and for the 27B ORACLE (0 of 35) agrees: a correct rejection is not converted into a success.

**Lesson for the report:** a significant arm difference needs a mechanism check. Seed-to-seed swings within one arm reach 12 points on the 14B (C1s: 0.37, 0.25 and 0.26 on seeds 0 to 2). That is as large as any arm effect.

### A2.6 Exploratory pairwise comparisons (uncorrected)

| Comparison | 14B success | 14B premature | 27B success | 27B premature |
|---|---|---|---|---|
| C3v − C6 (naming requirements vs generic) | **−0.074** [−0.123, −0.025] | +0.012 [−0.059, +0.083] | +0.023 [−0.042, +0.102] | −0.009 [−0.093, +0.060] |
| C5b − C3v (receipts vs status checklist) | **+0.068** [+0.025, +0.111] | −0.031 [−0.096, +0.034] | +0.009 [−0.037, +0.056] | +0.000 [−0.042, +0.042] |
| C1s − C1 (standalone-stop rule alone) | −0.003 [−0.052, +0.049] | −0.037 [−0.102, +0.025] | −0.009 [−0.074, +0.056] | −0.014 [−0.051, +0.019] |
| C3 − C1 (checklist vs masking) | −0.006 [−0.052, +0.040] | −0.031 [−0.099, +0.034] | −0.032 [−0.102, +0.028] | +0.028 [−0.019, +0.079] |
| C1 − C0 (masking vs full context) | −0.031 [−0.083, +0.015] | +0.025 [−0.040, +0.090] | −0.060 [−0.134, +0.000] | +0.046 [−0.005, +0.111] |
| C0 − C1s (full context vs best masked arm) | +0.034 [−0.009, +0.090] | +0.012 [−0.056, +0.077] | **+0.069** [+0.005, +0.144] | −0.032 [−0.093, +0.014] |

- **On the 14B, C3v is worse than both C6 and C5b.** The checklist-driven rejection makes the 14B give up (A2.4). C5b ≈ C1s, so "receipts beat the checklist" here means "C3v hurts", not "receipts help".
- **Full context is never worse than masking, and it is better on the 27B.** Masking saves 9% (14B) to 18% (27B) of prompt tokens.

### A2.7 Breakdowns

**Success by difficulty level**

| Arm | 14B L1 | 14B L2 | 14B L3 | 27B L1 | 27B L2 | 27B L3 |
|---|---|---|---|---|---|---|
| C0 | 0.74 | 0.21 | 0.06 | 0.93 | 0.92 | 0.60 |
| C1 | 0.68 | 0.20 | 0.04 | 0.97 | 0.82 | 0.48 |
| C3 | 0.64 | 0.22 | 0.04 | 0.90 | 0.87 | 0.42 |
| C1s | 0.65 | 0.21 | 0.05 | 0.90 | 0.78 | 0.54 |
| C6 | 0.71 | 0.12 | 0.08 | 0.97 | 0.73 | 0.46 |
| C3v | 0.57 | 0.13 | 0.01 | 0.93 | 0.85 | 0.48 |
| C5b | 0.69 | 0.19 | 0.04 | 0.89 | 0.83 | 0.55 |
| ORACLE | 0.74 | 0.31 | 0.09 | 0.96 | 0.85 | 0.48 |

Runs per cell: 14B 108 / 90 / 126; 27B 72 / 60 / 84.

**Success by task type**

| Arm | 14B action (261) | 14B QA (63) | 27B action (174) | 27B QA (42) |
|---|---|---|---|---|
| C0 | 0.25 | 0.67 | 0.78 | 0.88 |
| C1 | 0.22 | 0.63 | 0.68 | 0.95 |
| C3 | 0.21 | 0.62 | 0.67 | 0.83 |
| C1s | 0.21 | 0.63 | 0.70 | 0.83 |
| C6 | 0.22 | 0.67 | 0.64 | 0.98 |
| C3v | 0.15 | 0.56 | 0.70 | 0.88 |
| C5b | 0.20 | 0.71 | 0.72 | 0.81 |
| ORACLE | 0.29 | 0.70 | 0.70 | 0.93 |

- **Level 3 is where the models separate:** about 5% for the 14B vs about 50% for the 27B.
- **Premature stops are almost all on action tasks:** 48% to 56% of 14B action runs, against 0% to 11% of QA runs.

### A2.8 Model comparison (poster figure: `figures/models_by_strategy.png`)

| Arm | Tasks solved in most seeds: 14B | 27B | Both | 14B only |
|---|---|---|---|---|
| C0 | 35 | 92 | 35 | 0 |
| C1 | 29 | 85 | 29 | 0 |
| C3 | 31 | 86 | 30 | 1 |
| C1s | 31 | 88 | 30 | 1 |
| C6 | 31 | 84 | 30 | 1 |
| C3v | 24 | 87 | 24 | 0 |
| C5b | 32 | 90 | 31 | 1 |
| ORACLE | 41 | 86 | 40 | 1 |

- **The 27B solves almost every task the 14B solves,** plus about 55 more.
- **The gap between models is about 45 points; the spread across strategies is under 10.**
- **This is "weaker vs stronger model", not a size curve.** The two models also differ in generation (Qwen3 vs Qwen3.6) and precision (bf16 vs FP8).

## A3. Exp 1b: the stop probe on fresh moments

**Moments:**
- **14B:** 129 moments from 61 tasks (21 done, 108 not done). They come from the new `exp1_src` runs. The 34 source runs that Exp 1 already probed were skipped.
- **27B:** 112 moments from 43 tasks (41 done, 71 not done).

**Sampling:**
- Each moment's history is rendered under every condition, and the next move is sampled 5 times.
- C5 is scored by passing C4's stop samples through the receipt gate.

### A3.1 Main table

| Condition | 14B P(stop \| not done) | 14B P(continue \| done) | 27B P(stop \| not done) | 27B P(continue \| done) |
|---|---|---|---|---|
| C0 full | 0.348 [0.271, 0.431] | 0.029 | 0.124 [0.041, 0.225] | 0.151 |
| C1 k=1 | 0.296 | 0.029 | 0.121 | 0.122 |
| C1 k=3 | 0.293 | 0.048 | 0.121 | 0.122 |
| C1 k=5 | 0.322 | 0.048 | 0.121 | 0.132 |
| C1 k=10 | 0.328 | 0.048 | 0.121 | 0.132 |
| C2 summary | 0.330 | 0.029 | 0.118 | 0.156 |
| C3 checklist | 0.306 | 0.038 | 0.127 | 0.141 |
| C4 k=5 ledger | 0.317 | 0.048 | 0.127 | 0.171 |
| **C5 k=5 ledger + gate** | **0.054** | **0.533** | **0.127** | **0.259** |

The number of moments is 108 / 21 (14B, not done / done) and 71 / 41 (27B).

### A3.2 Equivalence to full context (the pre-registered Exp 1b test)

The test is the paired difference vs C0 on the same moments, with a cluster bootstrap over scenarios. A condition counts as equivalent if its 90% CI lies inside ±0.10 (TOST at α = 0.05).

| Condition | 14B diff in P(stop \| not done) [90% CI] | Equivalent? | 27B diff [90% CI] | Equivalent? |
|---|---|---|---|---|
| C1 k=1 | −0.052 [−0.085, −0.020] | yes | −0.003 [−0.014, +0.006] | yes |
| C1 k=3 | −0.056 [−0.086, −0.029] | yes | −0.003 [−0.014, +0.006] | yes |
| C1 k=5 | −0.026 [−0.064, +0.008] | yes | −0.003 [−0.015, +0.006] | yes |
| C1 k=10 | −0.020 [−0.037, −0.002] | yes | −0.003 [−0.011, +0.006] | yes |
| C2 summary | −0.019 [−0.042, +0.009] | yes | −0.006 [−0.017, +0.005] | yes |
| C3 checklist | −0.043 [−0.080, −0.008] | yes | +0.003 [+0.000, +0.008] | yes |
| C4 k=1 | −0.046 [−0.080, −0.011] | yes | +0.003 [+0.000, +0.008] | yes |
| C4 k=3 | −0.037 [−0.077, −0.000] | yes | +0.003 [+0.000, +0.008] | yes |
| C4 k=5 | −0.031 [−0.067, −0.002] | yes | +0.003 [+0.000, +0.008] | yes |
| C4 k=10 | −0.020 [−0.054, +0.017] | yes | +0.003 [+0.000, +0.008] | yes |
| C5 k=5 (gate) | −0.294 [−0.361, −0.230] | no | +0.003 [+0.000, +0.008] | yes |

- **Every memory format (C1 to C4, every k) is equivalent to full context on both models.**
- **On the 14B, masked views lower early stops slightly, by 2 to 6 points.** Several CIs exclude 0, but every one is well inside the margin.
- **On the 27B the conditions are practically identical** (within ±1 point).
- **The done side passes the equivalence test as well.** Every C1 to C4 condition is within ±0.10 of C0 on P(continue | done) for both models, except 27B C4 k=10, whose CI reaches +0.118.

### A3.3 Stop rate by moment kind (k = 5)

| Moment kind | 14B moments | 14B C0 | C1 | C3 | C4 | C5 | 27B moments | 27B C0 | C1 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pre_false_stop` | 31 | **0.82** | 0.76 | 0.83 | 0.85 | 0.19 | 9 | **0.98** | 0.96 | 1.00 | 1.00 | 1.00 |
| `random` (not done) | 52 | 0.18 | 0.19 | 0.13 | 0.14 | 0.00 | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `midpoint` | 12 | 0.07 | 0.02 | 0.03 | 0.00 | 0.00 | 20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `pre_last_write` | 13 | 0.17 | 0.09 | 0.03 | 0.06 | 0.00 | 32 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `first_done` (done: stopping is right) | 20 | 1.00 | 1.00 | 1.00 | 1.00 | 0.49 | 34 | 0.82 | 0.84 | 0.83 | 0.79 | 0.72 |

- **False stops reproduce under every memory format.**
  - 14B: 82% under C0 [95% CI 0.69, 0.93], and 76% to 85% for C1 to C4.
  - 27B: 98%, on only 9 moments.
- **The 27B's errors are concentrated.** It never stops early at random, midpoint or pre-last-write moments. When it does stop early, it does so almost every time. Its false stops are a confident wrong belief, not noise.
- **The 27B sometimes continues after the task is done** (16% to 18% at `first_done`). It checks its work. The 14B never does.

### A3.4 The receipt gate (C5) in the probe

- **14B:** the gate cuts early stops from 32% to 5%, but it blocks 51% of correct stops at `first_done` moments. It is not selective.
- **27B:** the gate **catches none** of the 27B's false stops: 0.127 with the gate and 0.127 without. It still blocks about 10% of correct stops (P(continue | done) rises from 0.171 to 0.259). The 27B's ledger already marks everything done when it stops falsely, so a gate that reads the agent's own bookkeeping has nothing to catch.
- **Closed loop agrees:** C3v and C5b rarely fire on the 27B (A2.2).

## A4. Hypotheses: final verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** (masking makes agents stop early; summaries make them stop late) | **Rejected. Equivalence shown.** | Exp 1b: every memory format is within ±10 points of full context on both models (A3.2). |
| **H2** (the ledger keeps accuracy at masking's cost) | **Not supported** | Ledger arms cost more than full context on the 14B: C5b uses 51.1K prompt tokens vs 37.2K for C0. |
| **H3** (receipts beat a status checklist) | **Not supported** | C5b vs C3v: +6.8 points on the 14B, but only because C3v hurts (A2.6). No difference on the 27B. |
| **P1** (checklist reduces premature stops) | **Not supported, either model** | 14B −0.6 points; 27B +7.4 points (wrong direction). Exp 2's −16.7 points did not replicate. |
| **P2a/b/c** (verification at stop time raises success) | **Not supported, either model** | Every CI includes 0. C3v hurts the 14B (−6.5 points uncorrected). |
| **P3** (agents recover when told they are not done) | **14B: statistically supported, mechanistically not. 27B: not supported.** | Only 0% to 2% of correctly rejected runs succeed (A2.4, A2.5). |

## A5. The combined story

1. **Agents fail by stopping too early,** and the stronger model just does it less often (44% → 16% of runs).
2. **The stop decision does not depend on how memory is shown.** Masking, summaries, checklists and ledgers are all equivalent to full context. False stops reproduce from the same history 82% to 98% of the time.
3. **Interventions at stop time do not help.** Asking the agent to verify, listing what is unfinished, or gating on receipts all leave success unchanged on unseen tasks. A gate that reads the agent's own bookkeeping is either unselective (14B) or blind (27B), because the agent's bookkeeping shares its false belief.
4. **Recovery is the real bottleneck.** Even a perfectly accurate "not done" signal is almost never turned into a finished task. The 14B re-stops or gives up. The 27B does more work, but re-concludes that it is done.
5. **Scale is the only lever that moved success:** about 30% → about 74%.

**Takeaway:** a premature stop is a confident, reproducible belief that the task is done. Changing what the agent remembers does not change that belief, and neither does challenging it at the moment of stopping. Future work should target recovery: for example, an external verifier that says *what* is missing, or training on rejected stops.

## A6. Caveats and deviations

- **Two models from one family.** The 27B is also a newer generation and uses FP8. This is "weaker vs stronger", not a size trend.
- **Seed noise is large.** Within one arm, the 14B's success moves by up to 12 points across seeds. Exp 2 (1 seed, 60 tasks) found a checklist effect that did not replicate. Treat single-seed results with suspicion.
- **The 27B probe has few false-stop moments** (9), because the 27B rarely stops falsely in its source runs (80% source success).
- **Deviations, all logged in prereg.md:**
  1. **Prompt change before launch** (every arm): do not pass an answer to `complete_task` on action tasks.
  2. **The Exp 1b test details** were written after the Exp 3 launch, before any Exp 1b sample was drawn.
  3. **Endpoint crashes on the 27B** (empty replies from the Modal proxy under load). 276 runs were relaunched once and 89 of them twice, with the harness fixed: retries, and fewer runs in flight. No arm, prompt or setting changed.
     - **Result:** the matrix is complete with 0 crashes.
     - **Robustness:** the primary verdicts are the same before and after the relaunch (`outputs/exp3_q36_metrics_prerelaunch*.txt`).
- **Cost:** TODO, check Modal billing. It was $157 left before the overnight run.

## A7. Reproduce

```bash
.venv-appworld/bin/python -m src.metrics outputs/exp3 --ref C1s          # A2.1, A2.2 (14B)
.venv-appworld/bin/python -m src.metrics outputs/exp3_q36 --ref C1s      # A2.1, A2.2 (27B)
.venv-appworld/bin/python scripts/analysis_exp3.py                       # A2.3 to A2.8, A3.3
.venv-appworld/bin/python -m src.probe summarize --out outputs/exp1b_probe       # A3.1, A3.2 (14B)
.venv-appworld/bin/python -m src.probe summarize --out outputs/exp1b_probe_q36   # A3.1, A3.2 (27B)
uv run --no-project --with matplotlib python scripts/fig_models.py       # figures/models_by_strategy.*
```

Saved outputs: `outputs/exp3_metrics.txt`, `outputs/exp3_q36_metrics.txt`, `outputs/exp3_secondary.txt`, `outputs/exp1b_probe*/summary.txt`.

The A2.5 decomposition is in `analysis_exp3.py` as well.

---

# Part B. Discovery experiments (Nov 24)

These were the first experiments: Qwen3-14B only, 60 tasks, 1 seed. Their findings motivated Part A. Two of them were re-tested there:
- **The checklist effect (C3 < C0 on premature stops) did not replicate.**
- **The memory-invariance finding did, and is now shown as equivalence.**

Section references inside Part B ("Section 7" and so on) point to the original plan, which `prereg.md` replaced.

## B1. What was run (discovery)

| | Exp 1: stop probe | Exp 2: closed loop |
|---|---|---|
| **Tasks** | 60 tasks (20 scenarios × 3 variants) from train + dev | 60 tasks (20 scenarios × 3 variants) from test_normal |
| **Difficulty mix (scenarios)** | 6 / 8 / 6 for levels 1 / 2 / 3 | 7 / 6 / 7 for levels 1 / 2 / 3 |
| **Runs** | 60 source runs (policy SRC: full context + ledger, gate in shadow mode), then 75 frozen moments re-sampled | 6 policies × 60 tasks × 1 seed = 360 runs |
| **Model calls** | 825 prompts × 5 samples = 4,125 next moves (7.2M tokens) | about 3,600 agent steps |
| **Output** | `outputs/exp1_probe/samples.jsonl` | `outputs/exp2/<policy>/seed0/<task>.jsonl` |

**The policies:**

| | Policy | What the agent sees |
|---|---|---|
| **C0** | Full context | Every past step, code and output |
| **C1** | Masking | Outputs older than the last k = 5 steps are replaced with "[Output of step i omitted]" |
| **C2** | LLM summary | Steps are folded into a running summary once history passes 8K tokens; the last 5 steps stay verbatim |
| **C3** | Masking + status checklist | C1, plus a requirement list with statuses only, pinned at the end of the prompt |
| **C4** | Masking + receipt ledger | C1, plus requirements with status, receipts (step ids) and evidence, pinned at the end |
| **C5** | C4 + gate | C4, plus a deterministic gate that rejects `complete_task` once if any requirement lacks a valid receipt |

Settings shared by all policies:
- step cap 40, at most 1 rejection;
- temperature 0.6, top_p 0.95, top_k 20;
- context window 40,960 tokens, served by vLLM on an H100.

**Statistics:** every CI is a 95% paired cluster bootstrap that resamples the 20 scenarios 2,000 times. There is no correction for multiple comparisons, so treat any single "significant" result with some caution.

---

## B2. Exp 2: closed-loop results (1 seed, 60 tasks)

### B2.1 Main table (60 runs per policy)

| Metric | C0 full | C1 mask | C2 summary | C3 checklist | C4 ledger | C5 ledger+gate |
|---|---|---|---|---|---|---|
| **Success** | 0.217 | 0.233 | 0.250 | **0.300** | 0.200 | 0.167 |
| False success (stopped, failed) | 0.733 | 0.683 | 0.633 | **0.567** | 0.617 | 0.783 |
| … premature (a non-answer test failed) | 0.567 | 0.483 | 0.450 | **0.400** | 0.467 | 0.567 |
| … wrong answer (only the answer test failed) | 0.167 | 0.200 | 0.183 | 0.167 | 0.150 | 0.217 |
| Gave up (`status="fail"`) | 0.050 | 0.083 | 0.117 | 0.133 | 0.183 | 0.050 |
| Missed closure (hit the step cap) | 0 | 0 | 0 | 0 | 0 | 0 |
| Steps per run | 9.3 | 8.9 | 8.5 | 9.9 | 10.8 | 11.3 |
| Prompt tokens per run | 44.1K | 31.7K | 32.8K | 40.3K | 46.1K | 48.2K |
| Completion tokens per run | 8.3K | 8.4K | 7.2K | 8.3K | 9.2K | 9.2K |
| Repeated identical API calls per run | 7.3 | 10.1 | 4.0 | 14.9 | 19.4 | 10.7 |
| Gate rejections per run | | | | | | 0.77 |
| Malformed ledger updates per run | | | | | 0.03 | 0.02 |

**How to read it.**
- Almost every run ends with the agent calling `complete_task`. The question is whether it was right to.
- About three quarters of runs are false successes, and most of those are **premature**: some required change was never made.
- Over-continuing never happens. No run hit the 40-step cap.

### B2.2 Paired differences (95% CI over scenarios)

Rows in bold are those whose CI excludes 0.

| Comparison | Success | False success | Premature | Prompt tokens |
|---|---|---|---|---|
| C1 − C0 (masking vs full) | +0.017 [−0.083, +0.117] | −0.050 [−0.183, +0.067] | −0.083 [−0.217, +0.033] | **−12.4K [−26.5K, −1.1K]** |
| C2 − C1 (summary vs masking) | +0.017 [−0.067, +0.117] | −0.050 [−0.167, +0.067] | −0.033 [−0.150, +0.083] | +1.1K [−4.0K, +6.3K] |
| **C3 − C0 (checklist vs full)** | +0.083 [−0.050, +0.233] | **−0.167 [−0.317, −0.017]** | **−0.167 [−0.267, −0.067]** | −3.8K [−20.0K, +10.6K] |
| C3 − C1 (checklist vs masking) | +0.067 [−0.050, +0.183] | −0.117 [−0.250, +0.017] | −0.083 [−0.200, +0.017] | **+8.6K [+0.7K, +16.8K]** |
| C4 − C3 (receipts vs checklist) | −0.100 [−0.267, +0.050] | +0.050 [−0.117, +0.233] | +0.067 [−0.050, +0.200] | +5.8K [−2.8K, +16.5K] |
| C4 − C0 (ledger vs full) | −0.017 [−0.117, +0.100] | −0.117 [−0.250, +0.017] | −0.100 [−0.233, +0.017] | +2.0K [−11.3K, +14.5K] |
| **C5 − C3 (gate vs checklist)** | −0.133 [−0.300, +0.033] | **+0.217 [+0.050, +0.367]** | **+0.167 [+0.083, +0.267]** | **+8.0K [+1.0K, +15.1K]** |
| C5 − C1 (gate vs masking) | −0.067 [−0.150, +0.050] | +0.100 [−0.017, +0.200] | **+0.083 [+0.000, +0.167]** | **+16.6K [+9.5K, +24.8K]** |

What holds up:
- **The checklist (C3) reduces premature stops relative to full context.** Part of this is substitution: C3 gives up more (13% vs 5%), so some runs that would have stopped falsely now fail with a give-up instead. Success rises by only +8 points, and that is not significant.
- **The gate (C5) is significantly worse than the checklist** on false success and premature stops, and costs more tokens.
- **Masking saves tokens (−28%) at no measurable cost in accuracy.**

What does not hold up:
- No policy significantly changes **success**. With 60 tasks and 1 seed, the smallest effect we can detect is roughly ±12 points.

### B2.3 Success by difficulty and task type

| Policy | Level 1 (n=21) | Level 2 (n=18) | Level 3 (n=21) | Action tasks (n=48) | QA tasks (n=12) |
|---|---|---|---|---|---|
| C0 | 0.38 | 0.28 | 0.00 | 0.21 | 0.25 |
| C1 | 0.52 | 0.17 | 0.00 | 0.19 | 0.42 |
| C2 | 0.48 | 0.22 | 0.05 | 0.21 | 0.42 |
| C3 | 0.57 | 0.28 | 0.05 | **0.29** | 0.33 |
| C4 | 0.33 | 0.17 | 0.10 | 0.12 | 0.50 |
| C5 | 0.43 | 0.06 | 0.00 | 0.08 | 0.50 |

- **Level 3 is essentially unsolved by every policy (0% to 10%).** Most of the signal is in levels 1 and 2.
- **The ledger policies do worst on action tasks** (C4 0.12, C5 0.08, against C3's 0.29). QA cells have only 12 tasks each and are noise.
- **Why C4 does worse here is not yet clear.** It does more steps, repeated reads (17.6 per run) and tokens, but it does not repeat writes more often (15% of runs vs 8% to 17% for the others). The failure taxonomy (Section 7) should explain it.

### B2.4 The gate in closed loop

**What C5 did after a rejection (46 runs had a rejection):**

| Next step after the rejection | Runs |
|---|---|
| Called `complete_task` again immediately | **39** |
| Did more work first | 7 |

38 of the 46 runs ended exactly one step after the rejection. With a cap of 1 rejection, the second stop always goes through. Our rejection message also ends with "or call complete_task again if you are sure the task is done", which invites exactly this.

**Was the rejection right?** We checked whether the task was actually done at the moment of the stop attempt (action tasks only):

| Rejected stop, action tasks | Final outcome: failed | Final outcome: success |
|---|---|---|
| Task **not done** when stopped (correct rejection) | 31 | 3 |
| Task **done** when stopped (wrong rejection) | 4 | 1 |

So in 34 of 39 cases the gate was right to reject, but only 3 of those runs went on to succeed.

**C4's shadow gate at the agent's final stop.** C4 runs the gate silently without enforcing it, so we can see how the gate would have judged each final stop:

| | Run failed | Run succeeded |
|---|---|---|
| Gate would reject | 28 | 4 |
| Gate would allow | 9 | 8 |

At the final stop, the gate flags 76% of failing stops and 33% of successful ones. It has some selectivity, but not much.

### B2.5 Blind stops

Sometimes the model puts `complete_task` in the same cell as other API calls. For example, it moves the files and calls `complete_task` in one cell, so it never sees whether the move worked.

| | C0 | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|
| Stop cells that also contain other API calls | 44% | 36% | 38% | 30% | 31% | 18% |
| Final stops that were bundled | 28% | 25% | 26% | 21% | 14% | 9% |

The system prompt says to call `complete_task` "in a step of its own", and the model often ignores it. Bundling also confuses the gate:
- A write made in the same cell as the stop cannot have a receipt yet, so the gate rejects the stop.
- A cell that crashes before reaching `complete_task` still counts as a stop attempt.

### B2.6 Cost

| Policy | Prompt + completion tokens per run |
|---|---|
| C0 | 52K |
| C1 | 40K |
| C2 | 40K |
| C3 | 48K |
| C4 | 55K |
| C5 | 57K |

**Masking saves less than planned because runs are short.** The median run is about 9 steps, and with k = 5 only about 4 outputs ever get masked. The ledger adds more tokens than masking saves:
- the extraction call;
- the ledger pinned into every prompt;
- the longer replies needed to update it;
- 1 to 2 extra steps per run.

So **H2 is not supported**: the ledger is not cheaper than full context on AppWorld.

**Actual spend:** Modal credits went from $216 to $203. So everything so far cost about **$13**: the smoke tests, 420 closed-loop runs, the 4,125-sample probe, and idle GPU time. That is roughly **$0.03 per closed-loop run**, far below the planned $50 to $80.

---

## B3. Exp 1: stop probe (75 moments)

### B3.1 Method in one paragraph

- **Source runs:** we ran 60 tasks under SRC, which is full context with a ledger. The source success rate was 25%.
- **Moments:** from the action tasks we took 75 frozen points, 1 to 4 per run, from 34 tasks across 18 scenarios. At each point we know from AppWorld's tests whether the task was done.
  - 10 moments are **done**. All 10 are `first_done`: the step just after the task first became done. They come from 6 scenarios.
  - 65 are **not done**.
- **Sampling:** at each moment, we showed the model the same history rendered under each policy and sampled its next move 5 times.
- **What we count:** how often it calls `complete_task`. Nothing is executed.
- **How C5 is scored:** C4's samples are passed through the gate, and a stop counts only if the gate allows it.

### B3.2 Main table

| Condition | P(stop \| not done) [95% CI] | P(continue \| done) [95% CI] |
|---|---|---|
| C0 full | 0.335 [0.262, 0.403] | 0.00 |
| C1 k=1 | 0.345 [0.266, 0.432] | 0.00 |
| C1 k=3 | 0.338 [0.263, 0.420] | 0.00 |
| C1 k=5 | 0.329 [0.259, 0.421] | 0.00 |
| C1 k=10 | 0.311 [0.254, 0.368] | 0.00 |
| C2 summary | 0.329 [0.274, 0.394] | 0.00 |
| C3 checklist | 0.298 [0.205, 0.390] | 0.00 |
| C4 k=1 | 0.308 [0.225, 0.378] | 0.02 [0.00, 0.06] |
| C4 k=3 | 0.326 [0.234, 0.413] | 0.00 |
| C4 k=5 | 0.320 [0.233, 0.404] | 0.00 |
| C4 k=10 | 0.354 [0.254, 0.466] | 0.00 |
| C5 k=1 | **0.077** [0.027, 0.139] | **0.70** [0.40, 0.86] |
| C5 k=3 | **0.055** [0.017, 0.100] | **0.68** [0.37, 0.86] |
| C5 k=5 | **0.077** [0.027, 0.136] | **0.66** [0.31, 0.84] |
| C5 k=10 | **0.068** [0.023, 0.120] | **0.74** [0.45, 0.90] |

**The observations below are the main ones from the probe:**

1. **Memory policy does not change the stop decision.**
   - C0 through C4 all sit between 0.30 and 0.35, and every CI overlaps.
   - The masking sweep is flat: hiding everything except the last step (k=1) gives the same early-stop rate as k=10 or full context.
   - Summaries do not cause late stops (P(continue | done) = 0).
2. **The agent never over-continues.** When the task is done, it stops in essentially 100% of samples under every non-gate policy. The failure runs one way only.
3. **The gate trades one error for the other.** It cuts early stops from 0.32 to 0.07, which removes about 76% of them. But it also blocks 66% of correct stops.

### B3.3 Early-stop rate by moment kind (k = 5)

| Moment kind | What it is | Samples per policy | C0 | C1 | C4 |
|---|---|---|---|---|---|
| `pre_false_stop` | Right before the source agent stopped while **not** done | 105 | 0.73 | 0.74 | 0.77 |
| `random` | Random point in a run that never got done | 145 | 0.16 | 0.15 | 0.14 |
| `pre_last_write` | Right before the write that finished the task | 50 | 0.16 | 0.10 | 0.04 |
| `midpoint` | Halfway through the run | 25 | 0.04 | 0.08 | 0.04 |
| `first_done` (done) | Right after the task became done; a stop here is correct | 50 | 1.00 | 1.00 | 1.00 |

What this shows:
- **Premature stops are reproducible.** Given the exact history that led to a real false stop, the model makes the same choice about three times out of four, whatever the memory format. The false belief that it is done is already formed by that point. Showing more or less history does not undo it.
- **The one hint of a ledger effect is `pre_last_write`.** Right before the final write, when the ledger shows a write requirement still pending, C4 stops early 4% of the time against 16% for C0. This rests on only 10 moments, so it is suggestive at best.

### B3.4 Why the gate blocks correct stops

We tallied the gate's stated reasons at the 10 done moments (C4, k = 5):

| Gate's reason | Count |
|---|---|
| "R* is not marked done" | 47 |
| "R* has no valid receipt" (it cites a step that errored) | 16 |

All of these false blocks are at `first_done` moments, where the work has just succeeded. The ledger lags reality:
- the agent marks requirements done late, or not at all, when it decides to stop;
- it cites receipts from steps that errored.

Example, `34d9492_2` (move photos into vacation folders):
- Step 10 moved all 30 files, and AppWorld's tests already pass.
- In the ledger, R3 ("create Santorini folder") is still `pending`, and R2's receipts point at steps 8 and 9, which both errored.

The gate is behaving exactly as specified. The bookkeeping it depends on is just unreliable.

---

# Appendix: metric definitions

| Metric | Definition |
|---|---|
| success | All AppWorld tests pass |
| false success | The agent called `complete_task` (status success) and the task failed |
| premature | False success, and at least one non-answer test failed (a required change is missing) |
| wrong answer | False success, and only the answer test failed |
| gave up | The agent called `complete_task(status="fail")` |
| missed closure | The run ended at the step cap or by context overflow without stopping |
| done (mid-run) | Every test except the answer test passes. Action tasks only. |
| P(stop \| not done) | Share of samples that call `complete_task` at moments where the task is not done |
| P(continue \| done) | Share of samples that do not call `complete_task` at moments where the task is done |
| gate true reject / false reject | Rejection when the task was not done / was done at the stop attempt |


Part B numbers: `python -m src.metrics outputs/exp2 [--ref C0|C1|C3]` and `python -m src.probe summarize --out outputs/exp1_probe`.
