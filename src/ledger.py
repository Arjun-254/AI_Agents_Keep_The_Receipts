"""Requirement ledger (C3 status-only, C4/C5/SRC with receipts) and the stop gate."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from src import config, prompts

LEDGER_RE = re.compile(r"<ledger>(.*?)</ledger>", re.S)
JSON_RE = re.compile(r"\{.*\}", re.S)
STATUSES = {"pending", "in_progress", "done", "blocked"}


@dataclass
class Requirement:
    id: str
    text: str
    kind: str                      # "read" | "write"
    status: str = "pending"
    receipts: list[int] = field(default_factory=list)
    evidence: str = ""


@dataclass
class Ledger:
    requirements: list[Requirement]
    mode: str                      # "full" (receipts) | "status" (checklist only)

    def apply(self, updates: list[dict], step: int) -> list[str]:
        """Apply the agent's updates. Returns notes about ignored updates (logged, not shown)."""
        notes = []
        by_id = {r.id: r for r in self.requirements}
        for update in updates:
            req = by_id.get(str(update.get("req", "")).strip())
            if req is None:
                notes.append(f"unknown req {update.get('req')!r}")
                continue
            status = str(update.get("status", req.status)).strip()
            if status in STATUSES:
                req.status = status
            else:
                notes.append(f"bad status {status!r} for {req.id}")
            if self.mode == "full":
                receipts = update.get("receipt", [])
                receipts = receipts if isinstance(receipts, list) else [receipts]
                for receipt in receipts:
                    try:
                        number = int(str(receipt).lstrip("#"))
                    except ValueError:
                        notes.append(f"bad receipt {receipt!r} for {req.id}")
                        continue
                    if number not in req.receipts:
                        req.receipts.append(number)
                req.receipts = req.receipts[-config.RECEIPTS_SHOWN:]
                if update.get("evidence"):
                    req.evidence = " ".join(str(update["evidence"]).split()[:20])
        return notes

    def render(self) -> str:
        if self.mode == "full":
            lines = ["LEDGER (always shown; never compressed)"]
            for r in self.requirements:
                receipts = ", ".join(f"#{n}" for n in r.receipts) or "none"
                evidence = f' | evidence: "{r.evidence}"' if r.evidence else ""
                lines.append(f"{r.id} [{r.kind}] {r.text} | status: {r.status} | receipts: {receipts}{evidence}")
        else:
            lines = ["CHECKLIST (always shown; never compressed)"]
            lines += [f"{r.id} [{r.kind}] {r.text} | status: {r.status}" for r in self.requirements]
        return "\n".join(lines)

    def to_dict(self) -> list[dict]:
        return [asdict(r) for r in self.requirements]


def parse_updates(content: str) -> tuple[list[dict] | None, bool]:
    """Returns (updates, malformed). None updates = no ledger block at all."""
    found = LEDGER_RE.search(content)
    if not found:
        return None, False
    try:
        payload = json.loads(found.group(1).strip())
        updates = payload.get("updates", []) if isinstance(payload, dict) else payload
        return [u for u in updates if isinstance(u, dict)], False
    except (json.JSONDecodeError, AttributeError):
        return None, True


def extract(llm, fields: dict, mode: str) -> tuple[Ledger, dict]:
    """Step-0 requirement extraction. Retries once; falls back to an empty ledger."""
    messages = [{"role": "user", "content": prompts.EXTRACT.format(**fields)}]
    info = {"extraction_tokens": 0, "extraction_ok": False, "extraction_raw": []}
    for _ in range(2):
        response = llm.chat(messages, thinking=False, max_tokens=config.AUX_MAX_TOKENS, sampling=config.AUX_SAMPLING)
        info["extraction_tokens"] += response["prompt_tokens"] + response["completion_tokens"]
        raw = response["choices"][0]["content"]
        info["extraction_raw"].append(raw)
        try:
            items = json.loads(JSON_RE.search(raw).group(0))["requirements"]
            requirements = [Requirement(id=str(item["id"]), text=str(item["text"]),
                                        kind="write" if str(item.get("kind")).lower() == "write" else "read")
                            for item in items]
            if requirements:
                info["extraction_ok"] = True
                return Ledger(requirements, mode), info
        except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return Ledger([], mode), info


def gate(ledger: Ledger, steps: dict[int, dict], t: int) -> tuple[bool, list[str]]:
    """Deterministic check before complete_task executes at step t.

    steps[s] = {"errored": bool, "write_calls": int} for every executed step s < t.
    """
    if not ledger.requirements:
        return True, []
    problems = []
    for r in ledger.requirements:
        valid = [s for s in r.receipts if 1 <= s < t and s in steps and not steps[s]["errored"]]
        if r.status != "done":
            problems.append(f"{r.id} is not marked done")
        elif not valid:
            problems.append(f"{r.id} has no valid receipt")
        elif r.kind == "write" and not any(steps[s]["write_calls"] > 0 for s in valid):
            problems.append(f"{r.id} is a write but its receipts only show reads")
    return not problems, problems


def status_gate(ledger: Ledger) -> tuple[bool, list[str]]:
    """C3v: a stop passes only if every checklist item is marked done (no receipts involved)."""
    problems = [f"{r.id} is not marked done" for r in ledger.requirements if r.status != "done"]
    return not problems, problems


def unresolved_lines(ledger: Ledger, problems: list[str]) -> str:
    """'- R2 [write] comment on each payment (R2 is not marked done)' for each requirement with a problem."""
    lines = []
    for r in ledger.requirements:
        mine = [p for p in problems if p.split(" ", 1)[0] == r.id]
        if mine:
            lines.append(f"- {r.id} [{r.kind}] {r.text} ({'; '.join(mine)})")
    return "\n".join(lines)
