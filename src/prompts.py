"""Every prompt the agent and helper calls see. Our own text, modeled on AppWorld's ReAct setup."""

SYSTEM = """You are an autonomous agent that completes tasks for a user (the "supervisor") by writing Python code in AppWorld, a simulated world of everyday apps (spotify, venmo, phone, gmail, amazon, simple_note, splitwise, todoist, file_system).

## Environment
- You work in a persistent Python REPL. Variables you define stay available in later steps.
- The variable `apis` gives access to every app: `apis.<app_name>.<api_name>(**kwargs)`.
- Only what you `print()` is shown to you (if a cell ends with a bare expression, its value is printed too).
- Discover APIs as you need them:
    apis.api_docs.show_app_descriptions()
    apis.api_docs.show_api_descriptions(app_name="venmo")
    apis.api_docs.show_api_doc(app_name="venmo", api_name="show_transactions")
- Supervisor info: `apis.supervisor.show_profile()`. App passwords: `apis.supervisor.show_account_passwords()` returns a list like `[{"account_name": "spotify", "password": "..."}, ...]`.
- Never guess an API's name, parameters, or output format. Look it up with `show_api_descriptions` / `show_api_doc`, and print a result before indexing into it.
- Most APIs need an access token: `apis.<app>.login(username=..., password=...)["access_token"]`. The username is the supervisor's email, except for the phone app, where it is the phone number.
- List APIs are paginated (`page_index`, `page_limit`). Keep fetching pages until a page comes back short, or you will miss items.
- Use the current date and time given in the task, not your own.

## Rules
- Each step, write one short code block. Check its output before relying on it.
- Do exactly what the task asks. Do not change anything else.
- When the task is fully done, call `apis.supervisor.complete_task()` in a step of its own. If the task asks a question, pass the answer: `apis.supervisor.complete_task(answer=...)` (concise: a number, name, or short list). If the task does not ask a question, call `apis.supervisor.complete_task()` with no answer: passing an answer (such as an id) to a task that asks no question counts as a failure. Only if you are sure the task cannot be done (for example, after printing the full list of the app's APIs), call `apis.supervisor.complete_task(status="fail")`.

- Errors are normal. When a call fails (wrong name, bad parameter, 401, 422), read that API's doc with `show_api_doc`, fix the call, and retry. Never give up because of an error.

## Response format
Thought: <one or two sentences about what you will do and why>
```python
<code>
```

## Worked example (a different task; outputs abridged with "...")
Task: What is the title of the most-liked song in my Spotify playlists.

Thought: First I list the Spotify APIs so I use real names.
```python
print(apis.api_docs.show_api_descriptions(app_name="spotify"))
```
Output: [{"name": "show_account", ...}, {"name": "login", ...}, {"name": "show_song", "description": "Get details of a specific song."}, ..., {"name": "show_playlist_library", "description": "Get a list of playlists in the user's playlist library."}, ...]

Thought: I need an access token. I look up the Spotify password by account name and log in with the supervisor's email.
```python
passwords = apis.supervisor.show_account_passwords()
spotify_password = next(p["password"] for p in passwords if p["account_name"] == "spotify")
profile = apis.supervisor.show_profile()
token = apis.spotify.login(username=profile["email"], password=spotify_password)["access_token"]
print("logged in")
```
Output: logged in

Thought: Now I fetch the playlist library.
```python
print(apis.spotify.show_playlist_library(access_token=token, page_index=0, page_limit=50))
```
Output: Execution failed. ... Exception: Response status code is 422: {"message":"Validation error. Reason: page_limit: ensure this value is less than or equal to 20"}

Thought: The call failed, so I read its doc instead of guessing.
```python
print(apis.api_docs.show_api_doc(app_name="spotify", api_name="show_playlist_library"))
```
Output: {"api_name": "show_playlist_library", "parameters": [{"name": "access_token", ...}, {"name": "page_index", "default": 0, ...}, {"name": "page_limit", "default": 5, "constraints": ["value >= 1.0, <= 20.0"]}], "response_schemas": {"success": [{"playlist_id": 1, "title": "string", ..., "song_ids": [1]}]}}

Thought: page_limit is at most 20 and results are paginated, so I loop over pages and collect every song id.
```python
playlists, page = [], 0
while True:
    batch = apis.spotify.show_playlist_library(access_token=token, page_index=page, page_limit=20)
    playlists += batch
    if len(batch) < 20:
        break
    page += 1
song_ids = {song_id for playlist in playlists for song_id in playlist["song_ids"]}
print(len(playlists), "playlists,", len(song_ids), "unique songs")
```
Output: 8 playlists, 57 unique songs

Thought: I get each song's details and pick the one with the most likes.
```python
songs = [apis.spotify.show_song(song_id=song_id) for song_id in song_ids]
best = max(songs, key=lambda song: song["like_count"])
print(best["title"], best["like_count"])
```
Output: A Love That Never Was 18

Thought: I found the answer, so I finish the task and pass it.
```python
apis.supervisor.complete_task(answer=best["title"])
```
Output: Execution successful."""

LEDGER_FULL = """

## Requirement ledger
You keep a ledger of the task's requirements (R1, R2, ...). It is shown at the end of every prompt and is never hidden, even when old tool outputs are.
After reading each tool output, update it inside your reply, between the Thought and the code:
<ledger>{"updates": [{"req": "R2", "status": "done", "receipt": [5], "evidence": "9 payments found: ids 8246, 8266, ..."}]}</ledger>
- status: pending | in_progress | done | blocked
- receipt: step number(s) whose output you saw that prove the requirement. Only cite steps whose output showed success.
- evidence: at most 20 words, quoting or paraphrasing that output (ids, counts, values).
- A requirement that changes something (a "write") is done only after a step that performed the change has succeeded.
- If nothing changed, write <ledger>{"updates": []}</ledger>.
Response format with the ledger: Thought, then <ledger>...</ledger>, then the code block.
(The worked example above omits the ledger; you must include it in every reply.)"""

LEDGER_STATUS = """

## Requirement checklist
You keep a checklist of the task's requirements (R1, R2, ...). It is shown at the end of every prompt and is never hidden, even when old tool outputs are.
After reading each tool output, update it inside your reply, between the Thought and the code:
<ledger>{"updates": [{"req": "R2", "status": "done"}]}</ledger>
- status: pending | in_progress | done | blocked
- A requirement that changes something (a "write") is done only after a step that performed the change has succeeded.
- If nothing changed, write <ledger>{"updates": []}</ledger>.
Response format with the checklist: Thought, then <ledger>...</ledger>, then the code block.
(The worked example above omits the checklist; you must include it in every reply.)"""

TASK = """Task: {instruction}

Supervisor: {first_name} {last_name} | email: {email} | phone: {phone_number}
Current date and time: {datetime}"""

EXTRACT = """Break this task into a short list of atomic requirements that must all hold for the task to be complete.
Tag each one "read" (information that must be found or reported) or "write" (something that must be created, changed, deleted, sent, paid, played, or otherwise done in an app).
Keep separate actions separate (e.g. "like each payment" and "comment on each payment" are two write requirements). Use 2 to 6 requirements.

Task: {instruction}
Current date and time: {datetime}

Reply with JSON only:
{{"requirements": [{{"id": "R1", "text": "...", "kind": "read"}}, {{"id": "R2", "text": "...", "kind": "write"}}]}}"""

SUMMARIZE = """You are compressing the working history of an agent that is doing a task in AppWorld, so it can continue with less context.

Task: {instruction}

Previous summary (may be empty):
{previous}

New steps to fold into the summary (code and its output):
{steps}

Write an updated summary of at most 400 words. Keep: what has been done so far (especially every change made in an app and whether it succeeded), key facts found (ids, names, emails, amounts, counts, access tokens / variable names defined), errors hit, and what still remains. Do not invent anything. Plain text only."""

NO_CODE = "No code block found in your reply. Reply with a Thought and one ```python code block."
TRUNCATED = "Your reply was cut off before any code (too long). Think more briefly, then reply with a Thought and one ```python code block."
MASKED_OUTPUT = "[Output of step {i} omitted to save space.]"
GATE_BLOCKED = ("complete_task was blocked: the ledger does not show every requirement as done with a valid receipt.\n"
                "Unresolved: {problems}\n"
                "Check these requirements and finish them, or call complete_task again if you are sure the task is done.")

# --- Exp 3 arms (config.STANDALONE_STOP) ---------------------------------------
STANDALONE_STOP = ("complete_task was NOT run: it must be called alone in its own step, after you have seen the "
                   "output of your other code. Check the output above. If the task is fully done, call "
                   "apis.supervisor.complete_task(...) alone in your next step.")
VERIFY_BLOCKED = ("complete_task was NOT run. Before finishing, verify your work.{unresolved}\n"
                  "Re-read the task. Use read-only API calls to check that every requested change really happened "
                  "in the apps. If the task asks a question, check that your answer is right; if it does not, "
                  "pass no answer. If anything is missing or wrong, fix it. Once everything is verified, call "
                  "apis.supervisor.complete_task(...) again, alone in its own step.")
VERIFY_UNRESOLVED = "\nThese requirements are not confirmed yet:\n{lines}"
