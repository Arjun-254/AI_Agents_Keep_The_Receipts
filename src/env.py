"""AppWorld wrapper: execute code, record real API calls, classify read/write, check progress."""

from __future__ import annotations

import ast
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from appworld import AppWorld

# POST APIs that do not change task state (explanation+plan.md, Section 5.5).
NON_WRITE_APIS = {"login", "send_verification_code", "send_password_reset_code",
                  "show_person_balance", "show_people_balance", "complete_task"}
STOP_RE = re.compile(r"apis\.supervisor\.complete_task\s*\(")
FAIL_RE = re.compile(r"status\s*=\s*['\"]fail")
OTHER_API_RE = re.compile(r"apis\.(?!supervisor\.complete_task\b)\w+\.\w+\s*\(")
ANSWER_TEST = "assert answers match."

# Swapped in around a cell whose complete_task the gate blocks: the rest of the cell still runs.
STUB_ON = ("_gate_real_complete_task = apis.supervisor.complete_task\n"
           "def _gate_stub_complete_task(*args, **kwargs):\n"
           "    print('[complete_task call intercepted]')\n"
           "apis.supervisor.complete_task = _gate_stub_complete_task")
STUB_OFF = "apis.supervisor.complete_task = _gate_real_complete_task"


def data_dir() -> Path:
    return Path(os.environ["APPWORLD_ROOT"]) / "data"


@lru_cache(maxsize=1)
def api_routes() -> list[tuple[str, re.Pattern, str, str]]:
    routes = []
    for path in (data_dir() / "api_docs" / "standard").glob("*.json"):
        docs = json.loads(path.read_text())
        for api in (docs.values() if isinstance(docs, dict) else docs):
            pattern = re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", api["path"]) + "$")
            routes.append((api["method"].lower(), pattern, api["app_name"], api["api_name"]))
    return routes


def classify_call(call: dict) -> dict:
    method, url = call["method"].lower(), call["url"].split("?")[0]
    app, api = "?", "?"
    for route_method, pattern, route_app, route_api in api_routes():
        if route_method == method and pattern.match(url):
            app, api = route_app, route_api
            break
    write = method in {"post", "patch", "delete"} and api not in NON_WRITE_APIS
    return {"app": app, "api": api, "method": method.upper(), "rw": "write" if write else "read",
            "key": f"{method} {call['url']} {json.dumps(call.get('data'), sort_keys=True, default=str)}"}


def autoprint_last_expression(code: str) -> str:
    """Like a notebook cell: if the cell ends with a bare expression, print its value.

    Without this, `apis.api_docs.show_api_descriptions(app_name="spotify")` shows only
    "Execution successful." and the agent concludes the API list is empty.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    value = tree.body[-1].value
    if isinstance(value, ast.Constant) or (
            isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "print"):
        return code
    raw = code.encode()  # ast offsets are UTF-8 byte offsets
    line_starts = [0]
    for line in raw.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    start = line_starts[value.lineno - 1] + value.col_offset
    end = line_starts[value.end_lineno - 1] + value.end_col_offset
    return (raw[:start] + b"print(" + raw[start:end] + b")" + raw[end:]).decode()


def is_stop(code: str) -> bool:
    return bool(STOP_RE.search(code))


def is_bundled_stop(code: str) -> bool:
    """complete_task in the same cell as other API calls (a 'blind stop')."""
    return is_stop(code) and bool(OTHER_API_RE.search(code))


def is_give_up(code: str) -> bool:
    return bool(FAIL_RE.search(code))


def is_error(observation: str) -> bool:
    return observation.startswith("Execution failed")


def is_action_task(task_id: str) -> bool:
    answer = data_dir() / "tasks" / task_id / "ground_truth" / "answer.json"
    return json.loads(answer.read_text()) is None


class Env:
    def __init__(self, task_id: str, experiment_name: str):
        self.task_id = task_id
        self.experiment_name = experiment_name
        self.world = AppWorld(task_id=task_id, experiment_name=experiment_name, max_interactions=100_000)
        self.action_task = is_action_task(task_id)
        self._logged_calls = 0

    def task_prompt_fields(self) -> dict:
        supervisor = self.world.task.supervisor
        return {"instruction": self.world.task.instruction, "datetime": str(self.world.task.datetime),
                "first_name": supervisor.first_name, "last_name": supervisor.last_name,
                "email": supervisor.email, "phone_number": supervisor.phone_number}

    def execute(self, code: str, block_stop: bool = False) -> tuple[str, list[dict]]:
        if block_stop:
            self.world.execute(STUB_ON)
        observation = self.world.execute(autoprint_last_expression(code))
        if block_stop:
            self.world.execute(STUB_OFF)
        return observation, self._new_calls()

    def _new_calls(self) -> list[dict]:
        self.world.save_logs()
        log = AppWorld.parse_api_calls_log(experiment_name=self.experiment_name, task_id=self.task_id)
        new, self._logged_calls = log[self._logged_calls:], len(log)
        return [classify_call(call) for call in new]

    def task_completed(self) -> bool:
        return self.world.task_completed()

    def evaluate(self) -> dict:
        report = self.world.evaluate().to_dict()
        failures = [" ".join(f.get("requirement", "").split()) for f in report["failures"]]
        return {"success": bool(report["success"]), "tests_passed": len(report["passes"]),
                "tests_total": len(report["passes"]) + len(report["failures"]), "failed_tests": failures}

    def progress(self) -> dict | None:
        """Mid-run check: would the task pass if the agent stopped now? Action tasks only.

        Before complete_task, the answer test always fails, so 'done' = every other test passes.
        QA tasks need the final answer, so they return None here.
        """
        if not self.action_task:
            return None
        result = self.evaluate()
        return {"done": all(f == ANSWER_TEST for f in result["failed_tests"]),
                "tests_passed": result["tests_passed"], "tests_total": result["tests_total"]}

    def close(self) -> None:
        self.world.close()
