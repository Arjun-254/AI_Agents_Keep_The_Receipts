"""One agent run on one AppWorld task under one policy. Writes one JSONL file.

Line types: {"type": "meta"}, {"type": "step"} per step, {"type": "final"} at the end.
A run is complete iff its file ends with a "final" line (run.py / modal_runner.py skip those).
"""

from __future__ import annotations

import json
import re
import traceback
from pathlib import Path

from src import config, prompts
from src.context import Step, SummaryState, build_messages, maybe_summarize
from src.env import Env, is_bundled_stop, is_error, is_give_up, is_stop
from src.ledger import extract, gate, parse_updates, status_gate, unresolved_lines
from src.llm import ContextOverflow

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def parse_code(content: str) -> str | None:
    blocks = [b.strip() for b in CODE_RE.findall(content) if b.strip()]
    return "\n".join(blocks) if blocks else None


def parse_thought(content: str) -> str:
    return re.split(r"<ledger>|```", content, maxsplit=1)[0].replace("Thought:", "").strip()


def is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    lines = path.read_text().strip().splitlines()
    return bool(lines) and json.loads(lines[-1]).get("type") == "final"


def judge_stop(mode: str, ledger, step_meta: dict, t: int, done_now: bool | None) -> tuple[bool, list[str]]:
    """Would this stop attempt pass? (allow, problems)."""
    if mode == "receipt":
        return gate(ledger, step_meta, t)
    if mode == "status":
        return status_gate(ledger)
    if mode == "always":
        return False, ["verification required before finishing"]
    if mode == "oracle":  # QA tasks (done_now None) always pass: answers cannot be checked mid-run
        return (False, ["task not done (oracle)"]) if done_now is False else (True, [])
    raise ValueError(mode)


def run_task(task_id: str, policy: str, seed: int, llm, out_path: Path, experiment: str) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = out_path.open("w")

    def write(record: dict) -> None:
        out.write(json.dumps(record, default=str) + "\n")
        out.flush()

    env = Env(task_id, experiment_name=f"{experiment}__{policy}__s{seed}")
    fields = env.task_prompt_fields()
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    ledger, extraction = None, {}
    history: list[Step] = []
    step_meta: dict[int, dict] = {}
    summary = SummaryState()
    rejections, standalone_blocks, end_reason, error = 0, 0, "step_cap", None
    write({"type": "meta", "task_id": task_id, "policy": policy, "seed": seed, "experiment": experiment,
           "action_task": env.action_task, "fields": fields, "model": getattr(llm, "model", None),
           "config": {k: v for k, v in vars(config).items() if k.isupper()}})
    try:
        if policy in config.LEDGER_MODE:
            ledger, extraction = extract(llm, fields, config.LEDGER_MODE[policy])
        for t in range(1, config.STEP_CAP + 1):
            summary = maybe_summarize(policy, llm, fields, history, summary)
            messages = build_messages(policy, fields, history, ledger, summary)
            try:
                response = llm.chat(messages, thinking=config.AGENT_THINKING, max_tokens=config.MAX_OUTPUT_TOKENS,
                                    sampling=config.AGENT_SAMPLING, seed=seed * 1000 + t)
            except ContextOverflow as overflow:
                end_reason, error = "context_overflow", str(overflow)[:500]
                break
            for key in totals:
                totals[key] += response.get(key) or 0
            choice = response["choices"][0]
            content = choice["content"]

            updates, malformed, ledger_notes = None, False, []
            if ledger is not None:
                updates, malformed = parse_updates(content)
                if updates:
                    ledger_notes = ledger.apply(updates, t)

            code = parse_code(content)
            gate_info, blocked, calls = None, False, []
            if code is None:
                observation = prompts.TRUNCATED if choice["finish_reason"] == "length" else prompts.NO_CODE
            else:
                stop = is_stop(code)
                # Label every stop attempt (all policies): was the task actually done at that moment?
                progress_before_stop = env.progress() if stop else None
                done_now = progress_before_stop["done"] if progress_before_stop else None
                mode = config.REJECT_MODE.get(policy)
                message = None
                if stop and policy in config.STANDALONE_STOP and is_bundled_stop(code):
                    # Exp 3 rule: run the other code, intercept complete_task, not counted as a rejection.
                    blocked = True
                    gate_info = {"mode": "standalone", "allow": False, "enforced": True,
                                 "problems": ["complete_task bundled with other API calls"]}
                    message = prompts.STANDALONE_STOP
                    standalone_blocks += 1
                elif stop and (mode or (ledger is not None and policy in config.GATE_SHADOW)):
                    allow, problems = judge_stop(mode or "receipt", ledger, step_meta, t, done_now)
                    cap = config.MAX_REJECTIONS_BY_POLICY.get(policy, config.MAX_REJECTIONS)
                    blocked = mode is not None and not allow and rejections < cap
                    gate_info = {"mode": mode or "shadow", "allow": allow, "problems": problems, "enforced": blocked}
                    if blocked:
                        rejections += 1
                        if policy in config.STANDALONE_STOP:
                            listed = unresolved_lines(ledger, problems) if ledger is not None else ""
                            message = prompts.VERIFY_BLOCKED.format(
                                unresolved=prompts.VERIFY_UNRESOLVED.format(lines=listed) if listed else "")
                        else:
                            message = prompts.GATE_BLOCKED.format(problems="; ".join(problems))
                observation, calls = env.execute(code, block_stop=blocked)
                if message:
                    observation += "\n\n" + message
                if gate_info is not None:
                    gate_info["done_at_attempt"] = done_now

            errored = is_error(observation)
            step_meta[t] = {"errored": errored, "write_calls": sum(c["rw"] == "write" for c in calls)}
            history.append(Step(t=t, answer=content, code=code, observation=observation))
            completed = env.task_completed()
            write({
                "type": "step", "step": t, "prompt_tokens": response["prompt_tokens"],
                "cached_tokens": response["cached_tokens"], "completion_tokens": response["completion_tokens"],
                "latency_s": response["latency_s"], "finish_reason": choice["finish_reason"],
                "reasoning": choice["reasoning"], "content": content, "thought": parse_thought(content),
                "code": code, "observation": observation, "errored": errored,
                "api_calls": calls,
                "is_stop": bool(code and is_stop(code)), "gate": gate_info, "blocked": blocked,
                "ledger_update": updates, "ledger_malformed": malformed, "ledger_notes": ledger_notes,
                "ledger_after": ledger.to_dict() if ledger is not None else None,
                "progress": None if completed else env.progress(),
                "summary_upto": summary.upto if policy in config.SUMMARIZED else None,
            })
            if completed:
                end_reason = "gave_up" if is_give_up(code or "") else "complete_task"
                break
    except Exception:  # noqa: BLE001 - any crash still gets evaluated and logged
        end_reason, error = "error", traceback.format_exc()[-3000:]

    result = env.evaluate()
    env.close()
    final = {
        "type": "final", "task_id": task_id, "policy": policy, "seed": seed, **result,
        "stopped": end_reason in {"complete_task", "gave_up"}, "end_reason": end_reason, "error": error,
        "steps": len(history), "rejections": rejections, "standalone_blocks": standalone_blocks,
        "total_prompt_tokens": totals["prompt_tokens"], "total_completion_tokens": totals["completion_tokens"],
        "total_cached_tokens": totals["cached_tokens"],
        "extraction_tokens": extraction.get("extraction_tokens", 0), "extraction_ok": extraction.get("extraction_ok"),
        "extraction_raw": extraction.get("extraction_raw"),
        "summary_calls": summary.calls, "summary_tokens": summary.tokens, "summaries": summary.log,
        "summary_text": summary.text if policy in config.SUMMARIZED else None,
        "final_ledger": ledger.to_dict() if ledger is not None else None,
    }
    write(final)
    out.close()
    return {k: final[k] for k in ("task_id", "policy", "seed", "success", "end_reason", "steps", "total_prompt_tokens")}
