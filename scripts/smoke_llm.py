"""One request to the deployed endpoint: checks auth, thinking mode, and latency.

    uv run python scripts/smoke_llm.py
"""

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
key = os.environ["LLM_API_KEY"].strip()
token_id, _, secret = key.replace(":", ".", 1).partition(".")
headers = {"Modal-Key": token_id, "Modal-Secret": secret} if token_id.startswith("wk-") else {}
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=key, default_headers=headers,
                timeout=900, max_retries=1)

start = time.time()
response = client.chat.completions.create(
    model=os.environ.get("LLM_MODEL", "qwen3-14b"),
    messages=[{"role": "user", "content": "Write a Python one-liner that sums 1..10. Code only."}],
    # Qwen3 thinking-mode sampling defaults
    temperature=0.6,
    top_p=0.95,
    max_tokens=4096,
    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
)
print(f"{time.time() - start:.1f}s (includes cold start if the container was idle)")
message = response.choices[0].message.model_dump()
# vLLM versions differ on the field name for the parsed <think> block.
reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
print(f"--- reasoning ({len(reasoning)} chars) ---\n{reasoning[:800]}")
print(f"--- answer ---\n{message.get('content')}")
print(f"finish_reason={response.choices[0].finish_reason}")
print(response.usage)
