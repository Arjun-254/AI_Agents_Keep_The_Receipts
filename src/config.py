"""All experiment knobs in one place. Changing anything here changes every run."""

# --- policies -----------------------------------------------------------------
# Exp 2:  C0 full | C1 mask | C2 summary | C3 mask+checklist | C4 mask+ledger | C5 C4+gate
# SRC: full context + ledger (source trajectories for the Exp 1 probe)
# Exp 3 (results.md Section 7.1); all are masked like C1 and use the standalone-stop rule:
#   C1s    C1 + standalone-stop rule only (control)
#   C6     C1s + reject the first stop with a generic "verify first" message
#   C3v    C3 + reject a stop while any checklist item is not marked done (names them)
#   C5b    C4 + receipt gate with the verify message (names unresolved requirements)
#   ORACLE C1s + reject a stop only if the task is truly not done (mid-run tests; analysis only)
POLICIES = ["C0", "C1", "C2", "C3", "C4", "C5", "SRC", "C1s", "C6", "C3v", "C5b", "ORACLE"]
MASKED = {"C1", "C3", "C4", "C5", "C1s", "C6", "C3v", "C5b", "ORACLE"}
SUMMARIZED = {"C2"}
LEDGER_MODE = {"C3": "status", "C4": "full", "C5": "full", "SRC": "full", "C3v": "status", "C5b": "full"}
GATE_SHADOW = {"C4", "SRC"}  # receipt gate computed and logged, never enforced
# How a stop attempt is judged when it is enforced: receipt = ledger.gate, status = every item
# marked done, always = reject unconditionally, oracle = AppWorld mid-run check (action tasks).
REJECT_MODE = {"C5": "receipt", "C5b": "receipt", "C3v": "status", "C6": "always", "ORACLE": "oracle"}
GATE_ENFORCED = set(REJECT_MODE)
# Exp 3 arms: complete_task must be alone in its cell, and rejections use prompts.VERIFY_BLOCKED.
STANDALONE_STOP = {"C1s", "C6", "C3v", "C5b", "ORACLE"}
# C6 rejects unconditionally, so a second rejection carries no information; selective gates get 2.
MAX_REJECTIONS_BY_POLICY = {"C5": 1, "C6": 1, "C3v": 2, "C5b": 2, "ORACLE": 2}

# --- models -------------------------------------------------------------------
# alias served by vLLM -> OpenAI-compatible base URL (Modal proxy auth; token in .env)
MODEL_URLS = {
    "qwen3-14b": "https://aashah2--receipts-qwen3-14b-qwenserver-serve.us-east.modal.run/v1",
    "qwen36-27b": "https://aashah2--receipts-qwen36-27b-qwenserver-serve.us-east.modal.run/v1",
}

# --- context ------------------------------------------------------------------
K_RECENT = 5                    # tool outputs kept verbatim under masking / summary
MAX_OBS_CHARS = 12_000          # every policy: longer outputs are truncated in the prompt (full text is logged)
SUMMARY_TRIGGER_TOKENS = 8_000  # C2: summarize when the verbatim history passes this
SUMMARY_MAX_TOKENS = 700
SUMMARY_STEP_CHARS = 4_000      # per-step output cap inside the summarizer's input
CHARS_PER_TOKEN = 3.5           # rough estimate, only used for the C2 trigger
RECEIPTS_SHOWN = 3              # ledger keeps the last N receipts per requirement

# --- model --------------------------------------------------------------------
CONTEXT_WINDOW = 40_960         # Qwen3-14B native; Qwen3.6-27B is served with the same limit
MAX_OUTPUT_TOKENS = 6_144       # thinking + answer, per agent step
AGENT_THINKING = True
AGENT_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}  # Qwen3 thinking defaults
AUX_SAMPLING = {"temperature": 0.0}  # extraction + summaries (thinking off)
AUX_MAX_TOKENS = 1_024

# --- run ----------------------------------------------------------------------
STEP_CAP = 40
MAX_REJECTIONS = 1              # default when a policy is not in MAX_REJECTIONS_BY_POLICY
