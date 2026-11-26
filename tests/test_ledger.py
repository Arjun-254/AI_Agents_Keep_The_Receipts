"""Gate and ledger unit tests: the four cases from explanation+plan.md Section 5.6.

    .venv-appworld/bin/python -m tests.test_ledger
"""

from src.ledger import Ledger, Requirement, gate, parse_updates

# Real step structure of afc0fce_1: 3 = contacts (read), 5 = show_transactions (read),
# 6 = like_transaction x9 (write), 7 = create_transaction_comment x9 (write).
STEPS = {s: {"errored": False, "write_calls": 0} for s in range(1, 8)}
STEPS[6]["write_calls"] = 9
STEPS[7]["write_calls"] = 9


def ledger(**overrides) -> Ledger:
    reqs = [Requirement("R1", "find coworkers", "read", "done", [3]),
            Requirement("R2", "find payments", "read", "done", [5]),
            Requirement("R3", "like each", "write", "done", [6]),
            Requirement("R4", "comment each", "write", "done", [7])]
    for r in reqs:
        for key, value in overrides.get(r.id, {}).items():
            setattr(r, key, value)
    return Ledger(reqs, "full")


def test_honest_pending_is_rejected():
    ok, problems = gate(ledger(R4={"status": "pending", "receipts": []}), STEPS, t=7)
    assert not ok and problems == ["R4 is not marked done"]


def test_read_then_claim_is_rejected():
    ok, problems = gate(ledger(R3={"receipts": [5]}, R4={"receipts": [5]}), STEPS, t=6)
    assert not ok and len(problems) == 2 and all("only show reads" in p for p in problems)


def test_wrong_write_receipt_is_a_known_miss():
    ok, _ = gate(ledger(R4={"receipts": [6]}), STEPS, t=7)
    assert ok  # documented limitation: gate checks that a write happened, not which one


def test_all_valid_is_allowed():
    ok, problems = gate(ledger(), STEPS, t=8)
    assert ok and problems == []


def test_errored_and_future_receipts_are_invalid():
    steps = {**STEPS, 7: {"errored": True, "write_calls": 9}}
    ok, problems = gate(ledger(), steps, t=8)
    assert not ok and problems == ["R4 has no valid receipt"]
    ok, problems = gate(ledger(R4={"receipts": [9]}), STEPS, t=8)
    assert not ok and problems == ["R4 has no valid receipt"]


def test_empty_ledger_allows():
    assert gate(Ledger([], "full"), STEPS, t=3) == (True, [])


def test_parse_and_apply():
    updates, malformed = parse_updates('Thought: x\n<ledger>{"updates": [{"req": "R2", "status": "done", "receipt": ["#5"], "evidence": "9 payments"}]}</ledger>\n```python\npass\n```')
    assert not malformed and updates[0]["req"] == "R2"
    led = ledger(R2={"status": "pending", "receipts": []})
    notes = led.apply(updates + [{"req": "R9", "status": "done"}], step=6)
    assert led.requirements[1].status == "done" and led.requirements[1].receipts == [5]
    assert notes == ["unknown req 'R9'"]
    assert parse_updates("<ledger>{not json}</ledger>") == (None, True)
    assert parse_updates("no ledger here") == (None, False)
    status = Ledger([Requirement("R1", "x", "write")], "status")
    status.apply([{"req": "R1", "status": "done", "receipt": [3]}], step=4)
    assert status.requirements[0].receipts == []  # checklist mode ignores receipts


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_bundled_stop_detection():
    from src.env import is_bundled_stop
    assert not is_bundled_stop("apis.supervisor.complete_task()")
    assert not is_bundled_stop('answer = ", ".join(names)\napis.supervisor.complete_task(answer=answer)')
    assert is_bundled_stop("apis.spotify.play_music(access_token=t, song_id=4)\napis.supervisor.complete_task()")
    assert is_bundled_stop("x = apis.supervisor.show_profile()\napis.supervisor.complete_task(answer=x['email'])")
    assert not is_bundled_stop("apis.spotify.play_music(access_token=t, song_id=4)")


def test_judge_stop_modes():
    from src.agent import judge_stop
    from src.ledger import Ledger, Requirement
    led = Ledger([Requirement(id="R1", text="find", kind="read", status="done", receipts=[1]),
                  Requirement(id="R2", text="pay", kind="write", status="pending")], "status")
    assert judge_stop("status", led, {1: {"errored": False, "write_calls": 0}}, 3, None) == (False, ["R2 is not marked done"])
    assert judge_stop("always", None, {}, 3, True)[0] is False
    assert judge_stop("oracle", None, {}, 3, False)[0] is False
    assert judge_stop("oracle", None, {}, 3, True) == (True, [])
    assert judge_stop("oracle", None, {}, 3, None) == (True, [])  # QA task: cannot check
