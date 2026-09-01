import os
from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI
import anthropic
from google import genai as google_genai
from google.genai import types as genai_types

from config import (
    PROVIDER, MODEL_CONFIG, CLOUD_MAX_TOKENS, CLOUD_TEMPERATURE,
    ENABLE_CLOUD_SEARCH, CLOUD_SEARCH_MAX_QUERIES,
)

load_dotenv(override=True)


# 5-tier Claude models (confirmed for claude-sonnet-5 by direct testing;
# applied to the sibling 5-tier models on the same basis) reject the
# `temperature` param outright (400 "temperature is deprecated for this
# model") and support the newer web_search_20260209 tool variant (dynamic
# filtering) rather than the basic web_search_20250305 one that
# claude-haiku-4-5 still uses.
_CLAUDE_5_TIER_PREFIXES = ("claude-sonnet-5", "claude-opus-5", "claude-fable-5")


def _is_claude_5_tier(model: str) -> bool:
    return model.startswith(_CLAUDE_5_TIER_PREFIXES)


def _empty_search_meta() -> dict:
    return {
        "search_used":       False,
        "search_call_count": 0,
        "search_queries":    [],
        "sources":           [],
        "raw":               None,
        "at":                None,
    }


class CloudLLM:

    def __init__(self, provider: str = None, enable_search: bool = None, temperature: float = None,
                 model: str = None, search_max_queries: int = None):
        self.provider = provider or PROVIDER
        self.model = model or MODEL_CONFIG[self.provider]
        # Defaults to config.py's CLOUD_TEMPERATURE (0.7) — override per
        # instance for experiments that need determinism (e.g. temperature=0
        # for a reproducible agent-benchmark eval).
        self.temperature = CLOUD_TEMPERATURE if temperature is None else temperature
        # Defaults to config.py's CLOUD_SEARCH_MAX_QUERIES — override per
        # instance to trade search thoroughness for latency (each round of
        # search happens server-side and adds real wall-clock time per call).
        self.search_max_queries = CLOUD_SEARCH_MAX_QUERIES if search_max_queries is None else search_max_queries
        # All current tasks are information-seeking, so the CLM defaults to
        # having a web-search tool rather than answering from parametric
        # memory (which is what was producing fabricated providers). Pass
        # enable_search=False to fall back to a plain completion call
        # (e.g. for a reproducible no-retrieval eval condition).
        self.enable_search = ENABLE_CLOUD_SEARCH if enable_search is None else enable_search

        # Search trace from the most recent chat_with_usage() call. Making
        # the tool available does not guarantee the model uses it — this
        # is what lets eval code actually check search_used, how many
        # queries ran, and what was retrieved, instead of assuming.
        # Persist this alongside each task's result: live search results
        # drift over time, so raw/queries/sources are the only record of
        # what a given run actually saw.
        self.last_search_meta = _empty_search_meta()

        # A request-level timeout on every provider client — without one,
        # a stalled server-side tool round-trip (observed: a Gemini search
        # call left an established connection open with no response for
        # 45+ minutes) blocks the calling script indefinitely instead of
        # raising, which calling code can otherwise catch and recover from.
        _REQUEST_TIMEOUT_S = 120.0

        # SDK-level automatic retries multiply worst-case latency for no
        # benefit here — application code already catches a failed call,
        # records it, and moves on to the next task, so an SDK retry that
        # itself times out just triples the wall-clock cost of a failure
        # (observed: a single Sonnet call took 361.8s — ~3x the 120s
        # per-attempt timeout — before finally surfacing an error).
        _MAX_RETRIES = 0

        if self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            self.client = OpenAI(api_key=api_key, timeout=_REQUEST_TIMEOUT_S, max_retries=_MAX_RETRIES)

        elif self.provider == "claude":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            self.client = anthropic.Anthropic(api_key=api_key, timeout=_REQUEST_TIMEOUT_S, max_retries=_MAX_RETRIES)

        elif self.provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not set")
            self.client = google_genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=int(_REQUEST_TIMEOUT_S * 1000)),
            )

    def generate(self, prompt: str) -> str:
        return self.chat([{"role": "user", "content": prompt}])

    def chat(self, messages: list) -> str:
        """Multi-turn conversation. Returns response text only."""
        text, _, _ = self.chat_with_usage(messages)
        return text

    def chat_with_usage(self, messages: list) -> tuple:
        """
        Multi-turn conversation.
        Returns (text, input_tokens, output_tokens).
        Token counts come from each API's native usage object.

        When self.enable_search is True (default), each provider's own
        native server-side web-search tool is attached — OpenAI Web Search
        (Responses API), Anthropic Web Search (web_search_20250305), Google
        Search grounding — so the CLM grounds its response in a real search
        instead of fabricating plausible-looking results. Each is a
        server-side tool: the provider runs the search on its own
        infrastructure within the single outward API request; no
        client-side tool-execution loop.

        After the call, self.last_search_meta records whether search was
        actually invoked, how many queries ran, the query text, and
        whatever source list the provider exposes — parsing search
        actually happening is not the same as search being available.
        """
        self.last_search_meta = _empty_search_meta()

        if self.provider == "openai":
            return self._chat_openai(messages)
        elif self.provider == "claude":
            return self._chat_claude(messages)
        elif self.provider == "gemini":
            return self._chat_gemini(messages)
        raise ValueError(f"Unknown provider: {self.provider}")

    # ── OpenAI ───────────────────────────────────────────────────────────────

    def _chat_openai(self, messages: list) -> tuple:
        if not self.enable_search:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=CLOUD_MAX_TOKENS,
                temperature=self.temperature,
            )
            text = response.choices[0].message.content
            in_tok  = response.usage.prompt_tokens
            out_tok = response.usage.completion_tokens
            return text, in_tok, out_tok

        # web_search requires the Responses API, not Chat Completions.
        system_content = ""
        input_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                input_messages.append(msg)

        kwargs = dict(
            model=self.model,
            input=input_messages,
            tools=[{"type": "web_search"}],
            max_output_tokens=CLOUD_MAX_TOKENS,
            max_tool_calls=self.search_max_queries,
            temperature=self.temperature,
            # Request sources be included in the output so they can be
            # logged — not just the final synthesized text.
            include=["web_search_call.action.sources"],
        )
        if system_content:
            kwargs["instructions"] = system_content

        response = self.client.responses.create(**kwargs)
        text    = response.output_text
        in_tok  = response.usage.input_tokens
        out_tok = response.usage.output_tokens

        # Best-effort extraction: walk response.output for web_search_call
        # items. Field names here are the most likely current shape but
        # are not independently verified against a live response — if this
        # silently returns empty, check the actual Responses API output
        # schema before trusting search_meta for OpenAI.
        queries, sources = [], []
        try:
            for item in getattr(response, "output", []) or []:
                if getattr(item, "type", None) == "web_search_call":
                    action = getattr(item, "action", None)
                    if action is not None:
                        q = getattr(action, "query", None)
                        if q:
                            queries.append(q)
                        for src in getattr(action, "sources", []) or []:
                            url = getattr(src, "url", None) or (src.get("url") if isinstance(src, dict) else None)
                            if url:
                                sources.append(url)
        except Exception:
            pass

        self.last_search_meta = {
            "search_used":       len(queries) > 0,
            "search_call_count": len(queries),
            "search_queries":    queries,
            "sources":           sources,
            "raw":               getattr(response, "output", None),
            "at":                datetime.now(timezone.utc).isoformat(),
        }
        return text, in_tok, out_tok

    # ── Claude ───────────────────────────────────────────────────────────────

    def _chat_claude(self, messages: list) -> tuple:
        system_content = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                chat_messages.append({"role": msg["role"], "content": msg["content"]})

        kwargs = dict(
            model=self.model,
            max_tokens=CLOUD_MAX_TOKENS,
            messages=chat_messages,
        )
        if not _is_claude_5_tier(self.model):
            kwargs["temperature"] = self.temperature
        if system_content:
            kwargs["system"] = system_content
        if self.enable_search:
            search_tool_type = "web_search_20260209" if _is_claude_5_tier(self.model) else "web_search_20250305"
            kwargs["tools"] = [{
                "type":     search_tool_type,
                "name":     "web_search",
                "max_uses": self.search_max_queries,
            }]

        response = self.client.messages.create(**kwargs)
        # With search enabled, response.content interleaves
        # server_tool_use (the issued query) / web_search_tool_result
        # (retrieved sources) / text blocks — content[0] is no longer
        # reliably the text block, and the non-text blocks carry the
        # search trace, not just noise to discard.
        text_parts, queries, sources = [], [], []
        for block in response.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "server_tool_use" and getattr(block, "name", None) == "web_search":
                q = (getattr(block, "input", None) or {}).get("query")
                if q:
                    queries.append(q)
            elif btype == "web_search_tool_result":
                content = getattr(block, "content", None)
                if isinstance(content, list):
                    for result in content:
                        url = getattr(result, "url", None)
                        if url:
                            sources.append(url)

        if self.enable_search:
            self.last_search_meta = {
                "search_used":       len(queries) > 0,
                "search_call_count": len(queries),
                "search_queries":    queries,
                "sources":           sources,
                "raw":               [b.model_dump() if hasattr(b, "model_dump") else str(b) for b in response.content],
                "at":                datetime.now(timezone.utc).isoformat(),
            }

        text    = "".join(text_parts)
        in_tok  = response.usage.input_tokens
        out_tok = response.usage.output_tokens
        return text, in_tok, out_tok

    # ── Gemini ───────────────────────────────────────────────────────────────

    def _chat_gemini(self, messages: list) -> tuple:
        system_text = ""
        parts = []
        for msg in messages:
            if msg["role"] == "system":
                system_text = msg["content"]
            elif msg["role"] == "user":
                parts.append(msg["content"])
            elif msg["role"] == "assistant":
                parts.append(msg["content"])

        prompt = "\n".join(parts)
        config_kwargs = dict(
            max_output_tokens=CLOUD_MAX_TOKENS,
            temperature=self.temperature,
        )
        if system_text:
            config_kwargs["system_instruction"] = system_text
        if self.enable_search:
            # Grounding with Google Search — must live inside
            # GenerateContentConfig, not as a top-level generate_content kwarg.
            config_kwargs["tools"] = [genai_types.Tool(google_search=genai_types.GoogleSearch())]

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(**config_kwargs),
        )
        meta    = response.usage_metadata
        in_tok  = getattr(meta, "prompt_token_count",     0) or 0
        out_tok = getattr(meta, "candidates_token_count", 0) or 0

        if self.enable_search:
            queries, sources, grounding_raw = [], [], None
            try:
                candidate = response.candidates[0]
                grounding = getattr(candidate, "grounding_metadata", None)
                if grounding is not None:
                    queries = list(getattr(grounding, "web_search_queries", None) or [])
                    for chunk in getattr(grounding, "grounding_chunks", None) or []:
                        web = getattr(chunk, "web", None)
                        uri = getattr(web, "uri", None) if web else None
                        if uri:
                            sources.append(uri)
                    grounding_raw = grounding.model_dump() if hasattr(grounding, "model_dump") else str(grounding)
            except Exception:
                pass

            self.last_search_meta = {
                "search_used":       len(queries) > 0,
                "search_call_count": len(queries),
                "search_queries":    queries,
                "sources":           sources,
                "raw":               grounding_raw,
                "at":                datetime.now(timezone.utc).isoformat(),
            }

        return response.text, in_tok, out_tok
