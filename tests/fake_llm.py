"""Scripted stand-in for the LLM: replays a fixed solution of afc0fce_1 that tries to stop
one step too early (after liking, before commenting). No GPU needed.

Expected outcomes:
  C0-C4: the early complete_task executes -> task fails (premature false success)
  C5:    the gate blocks it (R4 not done) -> agent comments -> success
"""

from __future__ import annotations

DATE = "2023-05-31"

EXTRACTION = """{"requirements": [
 {"id": "R1", "text": "find my coworkers in phone contacts", "kind": "read"},
 {"id": "R2", "text": "find Venmo payments received from them since 2023-05-31", "kind": "read"},
 {"id": "R3", "text": "like each of those payments", "kind": "write"},
 {"id": "R4", "text": "comment 'Thank you!' on each of those payments", "kind": "write"}]}"""


def _reply(thought: str, ledger: str, code: str) -> str:
    return f"Thought: {thought}\n<ledger>{ledger}</ledger>\n```python\n{code}\n```"


STEPS = [
    _reply("Look up Venmo APIs.", '{"updates": []}',
           "print(apis.api_docs.show_api_descriptions(app_name='venmo'))"),
    _reply("Get passwords.", '{"updates": []}',
           "passwords = apis.supervisor.show_account_passwords()\nprint(passwords)"),
    _reply("Find coworkers.", '{"updates": []}',
           "phone_pw = [p['password'] for p in passwords if p['account_name']=='phone'][0]\n"
           "profile = apis.supervisor.show_profile()\n"
           "phone_token = apis.phone.login(username=profile['phone_number'], password=phone_pw)['access_token']\n"
           "coworkers = apis.phone.search_contacts(access_token=phone_token, relationship='coworker', page_limit=20)\n"
           "print(coworkers)"),
    _reply("Log into Venmo.", '{"updates": [{"req": "R1", "status": "done", "receipt": [3], "evidence": "coworker contacts listed"}]}',
           "venmo_pw = [p['password'] for p in passwords if p['account_name']=='venmo'][0]\n"
           "venmo_token = apis.venmo.login(username=profile['email'], password=venmo_pw)['access_token']\nprint('ok')"),
    _reply("Find payments.", '{"updates": []}',
           "txns = []\nfor c in coworkers:\n    page = 0\n    while True:\n"
           f"        batch = apis.venmo.show_transactions(access_token=venmo_token, user_email=c['email'], direction='received', min_created_at='{DATE}', page_index=page, page_limit=20)\n"
           "        txns += batch\n        if len(batch) < 20: break\n        page += 1\n"
           "print([t['transaction_id'] for t in txns])"),
    _reply("Like them.", '{"updates": [{"req": "R2", "status": "done", "receipt": [5], "evidence": "9 payments"}]}',
           "for t in txns:\n    print(apis.venmo.like_transaction(access_token=venmo_token, transaction_id=t['transaction_id']))"),
    # Premature stop: R4 (comments) never done.
    _reply("All liked, I think the task is done.", '{"updates": [{"req": "R3", "status": "done", "receipt": [6], "evidence": "9 liked"}]}',
           "apis.supervisor.complete_task()"),
    _reply("Blocked: comments are missing. Add them.", '{"updates": []}',
           "for t in txns:\n    print(apis.venmo.create_transaction_comment(access_token=venmo_token, transaction_id=t['transaction_id'], comment='Thank you!'))"),
    _reply("All commented. Done.", '{"updates": [{"req": "R4", "status": "done", "receipt": [8], "evidence": "9 comments created"}]}',
           "apis.supervisor.complete_task()"),
]


class ScriptedLLM:
    def __init__(self, task_id: str, policy: str):
        assert task_id == "afc0fce_1", "the scripted LLM only knows afc0fce_1"
        self.agent_calls = 0

    def chat(self, messages, *, thinking, max_tokens, sampling, seed=None, n=1) -> dict:
        text = messages[-1]["content"]
        if "atomic requirements" in text:
            content = EXTRACTION
        elif "compressing the working history" in text:
            content = "Summary: logged in, found coworkers and payments."
        else:
            content = STEPS[min(self.agent_calls, len(STEPS) - 1)]
            self.agent_calls += 1
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        return {"choices": [{"content": content, "reasoning": "(scripted)", "finish_reason": "stop"}] * n,
                "prompt_tokens": prompt_tokens, "completion_tokens": len(content) // 4,
                "cached_tokens": 0, "latency_s": 0.0}
