"""Builds what the agent sees at step t under each policy (C0-C5, SRC).

Layout (all policies):
  system   = SYSTEM (+ ledger/checklist instructions for C3, C4, C5, SRC)
  user     = task (+ C2 running summary of old steps)
  assistant/user pairs = step answer / step output (masked or verbatim)
  the LAST user message ends with the pinned ledger (if any) and "Write step t."

Thinking from earlier steps is never put back (Qwen3 practice); only answers are.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src import config, prompts


@dataclass
class Step:
    t: int
    answer: str          # model content (Thought + ledger + code), no thinking
    code: str | None
    observation: str     # full AppWorld output (+ gate message if blocked)


@dataclass
class SummaryState:
    upto: int = 0        # steps 1..upto are folded into `text`
    text: str = ""
    calls: int = 0
    tokens: int = 0
    log: list = field(default_factory=list)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n[... {len(text) - limit} more characters truncated]"


def _estimate_tokens(text: str) -> int:
    return int(len(text) / config.CHARS_PER_TOKEN)


def system_prompt(policy: str) -> str:
    mode = config.LEDGER_MODE.get(policy)
    return prompts.SYSTEM + (prompts.LEDGER_FULL if mode == "full" else prompts.LEDGER_STATUS if mode == "status" else "")


def maybe_summarize(policy: str, llm, fields: dict, history: list[Step], state: SummaryState) -> SummaryState:
    """C2 only: fold old steps into the running summary once the verbatim part is too long."""
    if policy not in config.SUMMARIZED:
        return state
    verbatim = history[state.upto:]
    size = _estimate_tokens(state.text) + sum(
        _estimate_tokens(s.answer) + _estimate_tokens(_clip(s.observation, config.MAX_OBS_CHARS)) for s in verbatim)
    if size <= config.SUMMARY_TRIGGER_TOKENS or len(verbatim) <= config.K_RECENT:
        return state
    new_upto = len(history) - config.K_RECENT
    to_fold = history[state.upto:new_upto]
    steps_text = "\n\n".join(
        f"Step {s.t} code:\n{s.code or '(no code)'}\nStep {s.t} output:\n{_clip(s.observation, config.SUMMARY_STEP_CHARS)}"
        for s in to_fold)
    message = prompts.SUMMARIZE.format(instruction=fields["instruction"], previous=state.text or "(none)", steps=steps_text)
    response = llm.chat([{"role": "user", "content": message}], thinking=False,
                        max_tokens=config.SUMMARY_MAX_TOKENS, sampling=config.AUX_SAMPLING)
    state.text = response["choices"][0]["content"].strip()
    state.upto = new_upto
    state.calls += 1
    state.tokens += response["prompt_tokens"] + response["completion_tokens"]
    state.log.append({"at_step": len(history) + 1, "upto": new_upto, "tokens": response["prompt_tokens"] + response["completion_tokens"]})
    return state


def build_messages(policy: str, fields: dict, history: list[Step], ledger=None,
                   summary: SummaryState | None = None) -> list[dict]:
    t = len(history) + 1
    task = prompts.TASK.format(**fields)
    start = 0
    if policy in config.SUMMARIZED and summary and summary.upto > 0:
        task += f"\n\nSummary of steps 1-{summary.upto} (older history was compressed):\n{summary.text}"
        start = summary.upto
    messages = [{"role": "system", "content": system_prompt(policy)}, {"role": "user", "content": task}]

    mask_before = len(history) - config.K_RECENT  # steps with t <= this are masked
    for step in history[start:]:
        messages.append({"role": "assistant", "content": step.answer})
        if policy in config.MASKED and step.t <= mask_before:
            shown = prompts.MASKED_OUTPUT.format(i=step.t)
        else:
            shown = _clip(step.observation, config.MAX_OBS_CHARS)
        messages.append({"role": "user", "content": f"Output of step {step.t}:\n{shown}"})

    tail = ""
    if ledger is not None and policy in config.LEDGER_MODE:
        tail += "\n\n" + ledger.render()
    tail += f"\n\nWrite step {t}."
    messages[-1]["content"] += tail
    return messages
