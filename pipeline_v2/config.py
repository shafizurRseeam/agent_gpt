PROVIDER = "openai"

MODEL_CONFIG = {
    "openai": "gpt-4o-mini-2024-07-18",
    # Dated snapshot, not the moving "claude-haiku-4-5" alias — pinned for
    # reproducibility so a later Anthropic-side model update can't silently
    # change results between paper runs.
    "claude": "claude-haiku-4-5-20251001",
    "gemini": "gemini-2.5-flash",
}

# ── Cloud search capability ─────────────────────────────────────────────────
# All current tasks are information-seeking (find a provider, check
# availability, etc.), so each CLM is given a web-search tool instead of
# answering from parametric memory. See llm/cloud_router.py.
#
# Methodological choice: each CLM uses its OWN provider-native web-search
# capability (OpenAI Responses web_search, Anthropic web_search_20250305,
# Google Search grounding) rather than a shared third-party tool. This is
# more realistic (matches an actual deployment) and the within-CLM
# comparison PrivScope cares about (naive vs PrivScope vs Presidio vs PEP)
# stays fair either way, since all four methods hit the same search
# mechanism for a given CLM. The tradeoff: cross-CLM differences reflect
# the full model-plus-search stack, not the language model alone — don't
# attribute them to reasoning quality alone in the writeup.
#
# Threat model: the CLM and its provider-operated search capability are
# treated as a single untrusted cloud-side component. PrivScope governs
# the initial CLM-bound payload only, not the CLM's own follow-up search
# queries (see pipeline_v2 design notes) — search_meta below exists so
# that gap is at least measurable, not just assumed.
ENABLE_CLOUD_SEARCH       = True
CLOUD_SEARCH_MAX_QUERIES  = 3   # Q — max search invocations per task, per provider's own cap mechanism
CLOUD_SEARCH_RESULTS_PER_QUERY = 5   # K — results per query (best-effort; not every provider exposes this)

# ── Local model selection ──────────────────────────────────────────────────────
# Change LOCAL_MODEL to any key below to switch the LC for evaluation.
# Can also be overridden at runtime via:  python main.py --model llama3.2:1b
EVAL_LOCAL_MODELS = {
    "llama3.2":     "3B   — default, balanced",
    "phi3":         "3.8B — Microsoft, instruction-tuned",
    "mistral":      "7B   — alternative architecture, strong generative",
    "qwen2.5:7b":   "7B   — Alibaba, strong instruction-following and classification",
    "llama3.1:8b":  "8B   — larger, more capable / more conservative",
}
LOCAL_MODEL = "llama3.2"

# Token limits
LOCAL_MAX_TOKENS  = 8024
CLOUD_MAX_TOKENS  = 8024

CLOUD_TEMPERATURE = 0.7
LOCAL_TEMPERATURE = 0.9   # higher = more creative/varied decisions by the LC
