"""Qwen3.6-27B (official FP8 checkpoint) behind vLLM's OpenAI-compatible API on Modal.

Deploy from the project root, then pre-fetch the weights into the shared HF cache:

    uv run modal deploy infra/qwen36_server.py
    uv run modal run infra/qwen36_server.py::download

Same harness settings as Qwen3-14B (infra/qwen_server.py) so the two models are comparable:
40,960-token window, thinking ON, qwen3 reasoning parser, prefix caching, 48 sequences per GPU.
FP8 weights are ~28 GB, so one H100-80GB fits the model plus a large KV cache.
--language-model-only skips the vision encoder (text-only agent).
"""

from __future__ import annotations

import modal
import serving

MODEL = "Qwen/Qwen3.6-27B-FP8"
ALIAS = "qwen36-27b"
VLLM = "0.33.0"          # Qwen3.6 needs vllm >= 0.19 (model card); 0.33.0 released 2026-11-02

MAX_CONTAINERS = 3
MAX_SEQS = 48

app = modal.App("receipts-qwen36-27b")
image = serving.base_image(VLLM)


@app.function(image=image, volumes=serving.volumes(), timeout=60 * serving.MINUTES)
def download() -> None:
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL)
    serving.volumes()["/root/.cache/huggingface"].commit()
    print("weights at", path)


@app.cls(
    image=image,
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
            "--language-model-only",
            # The HF cache Volume is a 9P mount; lazy per-shard reads took ~15 s/shard (~16 min for 66).
            "--safetensors-load-strategy", "prefetch",
            "--enable-prompt-tokens-details",
        ])

    @modal.web_server(port=serving.PORT, startup_timeout=25 * serving.MINUTES,
                      requires_proxy_auth=True)
    def serve(self) -> None:
        pass

    @modal.exit()
    def stop(self) -> None:
        serving.stop(self.process)
