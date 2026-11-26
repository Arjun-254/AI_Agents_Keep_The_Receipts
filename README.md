# Keep the Receipts

**"I'm Done" (They're Not): Premature Stopping in LLM Agents Isn't a Memory Problem**

Arjun Shah, Lindy Zhang, Nikkita Batra · 11-768 AI Agents, Carnegie Mellon University, Fall 2026

[![Poster](docs/poster.png)](AI_Agents_Poster.pdf)

*Click the poster for the full-resolution PDF.*

## What this is about

LLM agents often say a task is finished when it is not. Coding agents also compress their context behind the scenes to save cost. We asked whether that compression is what makes agents stop at the wrong time, and whether a ledger of **receipts** (a record of finished work that is never compressed away) keeps them honest.

We ran Qwen3-14B and Qwen3.6-27B on AppWorld with two experiments:

- **Stop probe:** we froze real runs at 241 moments, showed the agent the same history under 11 memory conditions (full context, masking at k = 1 to 10, an LLM summary, a checklist, a receipt ledger), and sampled its next move 5 times.
- **Full runs:** 8 agent arms × 108 unseen test tasks × 2 to 3 seeds, 4,320 runs in total, with 5 pre-registered tests ([prereg.md](prereg.md)).

## Findings

1. **Memory isn't the cause.** Every memory format is statistically equivalent to full context on when the agent stops (paired TOST, ±10 points). Replaying the moment before a real early stop, the agent stops again 82% (14B) and 98% (27B) of the time.
2. **Checking at "done" doesn't help.** A "verify first" nudge, naming the open to-dos, and a receipt gate all leave success within about 2 points of no check. The gates read the agent's own notes, which share its false belief.
3. **Agents don't recover.** Even when correctly told "not done" by a perfect checker, only 0.8% (14B) and 2.2% (27B) of runs go on to succeed.

Full numbers, deviations and discovery experiments are in [results.md](results.md).

## Repository layout

| Path | What it holds |
|---|---|
| `src/` | Agent harness: agent loop, memory views, receipt ledger and gate, metrics, stop probe, Modal runner |
| `infra/` | vLLM servers on Modal for both models |
| `configs/` | Task ID lists and run plans for every experiment |
| `scripts/` | Task selection, secondary analyses, figure scripts |
| `figures/` | All figures as PNG, PDF and the CSV behind each one (`figures/poster/` has the poster versions) |
| `tests/` | Ledger and gate unit tests, plus a scripted fake LLM |
| `prereg.md` | Pre-registration, written before the confirmatory runs, with logged deviations |
| `results.md` | All results in detail |

## Reproducing

Python 3.12, managed with [uv](https://github.com/astral-sh/uv). AppWorld data is licensed and not included; download it yourself.

```bash
uv sync
appworld install && appworld download data --root appworld_root
cp .env.example .env            # fill in your Modal endpoint URL and token
uv run modal deploy infra/qwen_server.py          # Qwen3-14B endpoint
uv run modal run --detach src/modal_runner.py::launch_plan --plan-file configs/plan_exp3.json
uv run modal run src/modal_runner.py::progress --exp exp3
uv run modal volume get receipts-outputs exp3 outputs/
python -m src.metrics outputs/exp3 --ref C1s       # pre-registered tests
python -m src.probe summarize --out outputs/exp1b_probe
python scripts/analysis_exp3.py
uv run --no-project --with matplotlib python scripts/fig_poster.py
```

Raw run logs (`outputs/`) are not committed: they are large and contain AppWorld test data.

## References

- Trivedi et al. AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents. ACL 2024.
- Advani 2026, arXiv 2606.09863.
- Liu et al. 2026, reported in Satish et al. 2026, arXiv 2609.32961.
