"""OpenAI-compatible client for the vLLM endpoint, with token accounting."""

from __future__ import annotations

import os
import re
import time

from openai import BadRequestError, OpenAI

THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
BAD_RESPONSE_RETRIES = 10  # non-JSON replies from the endpoint (see LLM.chat); backoff totals ~7 min


class ContextOverflow(Exception):
    pass


def modal_proxy_headers(key: str) -> dict:
    """Modal proxy auth: a combined 'wk-<id>.ws-<secret>' (or ':') token is also sent as
    Modal-Key / Modal-Secret headers, which is the documented form."""
    parts = re.split(r"[.:]", key.strip(), maxsplit=1)
    if len(parts) == 2 and parts[0].startswith("wk-") and parts[1].startswith("ws-"):
        return {"Modal-Key": parts[0], "Modal-Secret": parts[1]}
    return {}


class LLM:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        key = api_key or os.environ["LLM_API_KEY"]
        self.client = OpenAI(
            base_url=base_url or os.environ["LLM_BASE_URL"],
            api_key=key,
            default_headers=modal_proxy_headers(key),
            timeout=30 * 60,     # cold starts + long thinking
            max_retries=6,
        )
        self.model = model or os.environ.get("LLM_MODEL", "qwen3-14b")

    def chat(self, messages: list[dict], *, thinking: bool, max_tokens: int, sampling: dict,
             seed: int | None = None, n: int = 1) -> dict:
        sampling = dict(sampling)
        extra = {"chat_template_kwargs": {"enable_thinking": thinking}}
        if "top_k" in sampling:
            extra["top_k"] = sampling.pop("top_k")
        start = time.time()
        for attempt in range(BAD_RESPONSE_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max_tokens, n=n, seed=seed,
                    extra_body=extra, **sampling)
            except BadRequestError as error:
                if "context length" in str(error) or "maximum context" in str(error) or "too long" in str(error):
                    raise ContextOverflow(str(error)) from error
                raise
            # Under load the Modal proxy sometimes answers with a non-JSON body (the client then returns a str).
            # Exp 3 first launch: about 1 request in 85 on the 27B. Retry it like any transient server error.
            if hasattr(response, "choices") and response.choices:
                break
            if attempt == BAD_RESPONSE_RETRIES:
                raise RuntimeError(f"bad response after {attempt + 1} tries: {str(response)[:300]!r}")
            time.sleep(min(60, 5 * 2 ** attempt))
        choices = []
        for choice in response.choices:
            message = choice.message.model_dump()
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            # Fallback if the server runs without --reasoning-parser.
            if not reasoning and "<think>" in content:
                found = THINK_RE.search(content)
                reasoning = found.group(1) if found else ""
                content = THINK_RE.sub("", content).strip()
            choices.append({"content": content, "reasoning": reasoning, "finish_reason": choice.finish_reason})
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return {
            "choices": choices,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_tokens": getattr(details, "cached_tokens", None) if details else None,
            "latency_s": round(time.time() - start, 2),
        }
