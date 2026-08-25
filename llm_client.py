"""
Thin provider-agnostic wrapper around a single chat completion.

Two clients: agents and extraction use the local provider, the ruling uses a
stronger hosted one. Both speak the OpenAI request shape, so Ollama, Gemini,
Groq, OpenRouter and NVIDIA NIM all work with no code change.

The `system` param is what keeps debate agents from blurring into each other:
each agent gets its own clean context with only its own mandate.

Reasoning handling differs by role and provider:
  - Local Qwen3.x: reasoning OFF. Left on, it consumes the whole token budget
    and returns empty content.
  - Judge: whatever JUDGE_REASONING_EFFORT says. Some routes ignore the
    parameter entirely and reason regardless, leaking the trace into content.
    Callers strip it by anchoring on the expected output shape.
"""

import time

import httpx
from openai import APIError, BadRequestError, OpenAI, RateLimitError

import config

# TLS-intercepting proxies (Zscaler and friends) re-sign traffic with a root
# that lives in the OS keychain but not in certifi. config.CA_BUNDLE points at
# a bundle exported from the keychain. None means use the library default.
#
# The long timeout is deliberate: a 550B model that reasons before answering
# can take several minutes on a free route. The SDK default is far too short
# and surfaces as APITimeoutError partway through generation.
_http = (
    httpx.Client(verify=config.CA_BUNDLE, timeout=600.0)
    if config.CA_BUNDLE
    else httpx.Client(timeout=600.0)
)

client = OpenAI(base_url=config.BASE_URL, api_key=config.API_KEY, http_client=_http)

_judge_client = (
    client
    if config.JUDGE_BASE_URL == config.BASE_URL
    and config.JUDGE_API_KEY == config.API_KEY
    else OpenAI(
        base_url=config.JUDGE_BASE_URL,
        api_key=config.JUDGE_API_KEY,
        http_client=_http,
    )
)

# OpenRouter reads these for attribution; other providers ignore them.
_HEADERS = {"HTTP-Referer": config.APP_URL, "X-Title": config.APP_NAME}

# Flipped off permanently if a provider rejects the reasoning parameter.
_agent_reasoning_ok = bool(config.REASONING_EFFORT)
_judge_reasoning_ok = bool(config.JUDGE_REASONING_EFFORT)


def _reasoning_body(use_judge: bool):
    """Return the extra_body dict for reasoning control, or None."""
    if use_judge:
        if not _judge_reasoning_ok or not config.JUDGE_REASONING_EFFORT:
            return None
        # OpenRouter unified form: think, but keep the trace out of content.
        # Not honoured by every route — strip the preamble downstream too.
        return {
            "reasoning": {
                "effort": config.JUDGE_REASONING_EFFORT,
                "exclude": True,
            }
        }

    if not _agent_reasoning_ok or not config.REASONING_EFFORT:
        return None
    # Ollama's OpenAI shim honours this to disable Qwen3.x thinking.
    return {"reasoning_effort": config.REASONING_EFFORT}


def call_llm(
    prompt: str,
    system: str = None,
    max_retries: int = 3,
    max_tokens: int = None,
    use_judge: bool = False,
) -> str:
    global _agent_reasoning_ok, _judge_reasoning_ok

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    active = _judge_client if use_judge else client
    model = config.JUDGE_MODEL if use_judge else config.MODEL
    limit = max_tokens or config.MAX_TOKENS

    for attempt in range(max_retries):
        kwargs = {
            "model": model,
            "max_tokens": limit,
            "temperature": config.TEMPERATURE,
            "messages": messages,
            "extra_headers": _HEADERS,
        }

        body = _reasoning_body(use_judge)
        if body:
            kwargs["extra_body"] = body

        try:
            response = active.chat.completions.create(**kwargs)

            # A truncated or malformed provider response can carry
            # choices=None. Indexing that raises TypeError, which escapes the
            # handlers below and surfaces as an opaque error with no retry.
            # Check explicitly and raise something retryable instead.
            choices = getattr(response, "choices", None)
            if not choices:
                raise RuntimeError(
                    f"{model} returned no choices — truncated or malformed "
                    f"response from the provider."
                )

            choice = choices[0]
            message = getattr(choice, "message", None)
            content = (getattr(message, "content", None) or "").strip()

            if not content:
                usage = getattr(response, "usage", None)
                spent = getattr(usage, "completion_tokens", "?") if usage else "?"
                raise RuntimeError(
                    f"Empty response from {model}: {spent} tokens spent with "
                    f"nothing returned. Reasoning likely consumed the budget — "
                    f"raise the token limit for this call."
                )

            if getattr(choice, "finish_reason", None) == "length":
                print(f"[warn] {model} truncated at {limit} tokens")

            return content

        except BadRequestError as e:
            # Provider rejected the reasoning parameter. Drop it and retry.
            if body:
                label = "judge" if use_judge else "agent"
                print(f"[info] {label} provider rejected reasoning param, dropping it: {e}")
                if use_judge:
                    _judge_reasoning_ok = False
                else:
                    _agent_reasoning_ok = False
                continue
            raise

        except (RateLimitError, APIError, RuntimeError) as e:
            if attempt == max_retries - 1:
                raise
            wait = 2**attempt
            print(f"[retry] {type(e).__name__} on {model}: retrying in {wait}s")
            time.sleep(wait)

    raise RuntimeError("Max retries exceeded")