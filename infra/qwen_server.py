"""Qwen3-14B behind vLLM's OpenAI-compatible API on Modal.

Deploy from the project root:

    uv run modal deploy infra/qwen_server.py

Then put the printed URL (+ "/v1") in .env as LLM_BASE_URL, and a Modal proxy
token in combined <token-id>.<token-secret> form as LLM_API_KEY.

Thinking mode is ON for the agent (Qwen3's default). The qwen3 reasoning parser
splits each reply into `reasoning_content` (the <think> block) and `content` (the
answer with the ledger + code), so the harness never has to parse <think> tags.
Auxiliary calls (extraction, C2 summaries) can still pass
chat_template_kwargs={"enable_thinking": False} per request.

Context: Qwen3-14B's native window is 40,960 tokens (prompt + thinking + answer).
"""

from __future__ import annotations

import modal
import serving

MODEL = "Qwen/Qwen3-14B"
ALIAS = "qwen3-14b"

# bf16 weights are ~28 GiB; an H100-80GB leaves ~45 GiB for KV cache, which is
# what lets many agent runs share one GPU with prefix caching. Two containers
# max keeps the worst-case burn at ~2 H100s.
MAX_CONTAINERS = 3
MAX_SEQS = 48

app = modal.App("receipts-qwen3-14b")


@app.cls(
    image=serving.base_image(),
    gpu="H100:1",
    max_containers=MAX_CONTAINERS,
    scaledown_window=5 * serving.MINUTES,
    timeout=15 * serving.MINUTES,
    volumes=serving.volumes(),
)
@modal.concurrent(max_inputs=MAX_SEQS)
class QwenServer:
    @modal.enter()
    def start(self) -> None:
        self.process = serving.start(MODEL, ALIAS, [
            "--max-model-len", "40960",
            "--max-num-seqs", str(MAX_SEQS),
            "--max-num-batched-tokens", "32768",
            "--enable-prefix-caching",
            "--reasoning-parser", "qwen3",
            # report usage.prompt_tokens_details.cached_tokens (prefix-cache hits) for the cost analysis
            "--enable-prompt-tokens-details",
        ])

    @modal.web_server(port=serving.PORT, startup_timeout=15 * serving.MINUTES,
                      requires_proxy_auth=True)
    def serve(self) -> None:
        pass

    @modal.exit()
    def stop(self) -> None:
        serving.stop(self.process)
