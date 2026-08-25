"""
Central config. Every provider-specific value lives here so nothing else
in the project reads env vars directly.

Two providers: the agents run on whatever LLM_* points at (local Ollama by
default), and the ruling optionally runs on a stronger hosted model via
JUDGE_*. Leave JUDGE_MODEL unset and stage 4 is skipped entirely.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Agent provider ---
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("LLM_API_KEY", "ollama")
MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")

# --- Judge provider (optional) ---
# Unset JUDGE_MODEL to disable stage 4 and keep the pipeline fully local.
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or None
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL") or BASE_URL
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY") or API_KEY

# --- Token budgets ---
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "400"))
EXTRACT_MAX_TOKENS = int(os.getenv("LLM_EXTRACT_MAX_TOKENS", "300"))
EXTRACT_JUDGE_MAX_TOKENS = int(os.getenv("LLM_EXTRACT_JUDGE_MAX_TOKENS", "2500"))
RULE_MAX_TOKENS = int(os.getenv("LLM_RULE_MAX_TOKENS", "2500"))

# 0 = deterministic. Required if you want prompt edits to be measurable.
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# Qwen3.x reasons by default and will spend the whole budget doing it,
# returning empty content. "none" disables it via Ollama's OpenAI shim.
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none")

# Hosted judges are usually better WITH reasoning on. Set to empty string
# to send no flag at all, which is the safe default for unknown providers.
JUDGE_REASONING_EFFORT = os.getenv("JUDGE_REASONING_EFFORT", "")

# Concurrent agent calls. Local Ollama also needs:
#   OLLAMA_NUM_PARALLEL=3 ollama serve
MAX_WORKERS = int(os.getenv("LLM_MAX_WORKERS", "3"))

# Sent by OpenRouter convention for attribution. Harmless elsewhere.
APP_URL = os.getenv("APP_URL", "http://localhost:8501")
APP_NAME = os.getenv("APP_NAME", "restaurant-debate")

CA_BUNDLE = os.getenv("SSL_CA_BUNDLE") or None
ADJUDICATE_MAX_TOKENS = int(os.getenv("LLM_ADJUDICATE_MAX_TOKENS", "1200"))