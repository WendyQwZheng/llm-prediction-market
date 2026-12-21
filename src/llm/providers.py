"""One interface for every LLM provider.

    client = make_client("deepseek")
    text = client.complete(system_prompt, user_prompt)

Providers (set the API key as an environment variable, never in code):

    name        env var             notes
    ---------   -----------------   ---------------------------------------
    deepseek    DEEPSEEK_API_KEY    OpenAI-compatible, very cheap
    gemini      GEMINI_API_KEY      OpenAI-compatible endpoint, free tier
    openai      OPENAI_API_KEY
    anthropic   ANTHROPIC_API_KEY
    ollama      (none)              free local models, http://localhost:11434
    mock        (none)              offline fake, for tests and dry runs

Model names live in config/models.yaml so they can be updated without
touching code. Every response is cached on disk (see cache.py), so
re-running an experiment with the same settings costs nothing.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.llm.cache import ResponseCache

ROOT = Path(__file__).resolve().parents[2]

try:  # read API keys from a .env file in the repo root, if present
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

OPENAI_COMPATIBLE = {
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


@dataclass
class ModelSpec:
    alias: str  # short name used in configs and results, e.g. "deepseek"
    provider: str
    model: str
    temperature: float = 0.7
    max_tokens: int = 400
    json_mode: bool = True
    min_seconds_between_calls: float = 0.0  # for free-tier rate limits
    extra_body: dict | None = None  # provider-specific options, e.g. DeepSeek thinking on/off
    reasoning_effort: str | None = None  # OpenAI reasoning models, e.g. "none"


def load_model_specs(path: Path | None = None) -> dict[str, ModelSpec]:
    path = path or ROOT / "config" / "models.yaml"
    raw = yaml.safe_load(path.read_text())
    return {alias: ModelSpec(alias=alias, **cfg) for alias, cfg in raw["models"].items()}


class LLMClient:
    def __init__(self, spec: ModelSpec, cache: ResponseCache | None = None, max_retries: int = 8):
        self.spec = spec
        self.cache = cache if cache is not None else ResponseCache(ROOT / "results" / "llm_cache.sqlite")
        self.max_retries = max_retries
        self._last_call = 0.0
        self._rate_lock = threading.Lock()
        self.dropped_params: set[str] = set()  # settings this model rejected
        self._sdk = None  # one reusable connection pool per model
        self._sdk_lock = threading.Lock()
        self.calls_made = 0
        self.cache_hits = 0

    def complete(self, system: str, user: str, sample_id: str = "") -> str:
        """Return the model's text. `sample_id` makes repeated identical
        prompts (e.g. different random seeds) get separate cache entries."""
        key_parts = [self.spec.provider, self.spec.model, str(self.spec.temperature), system, user, sample_id]
        cached = self.cache.get(key_parts)
        if cached is not None:
            self.cache_hits += 1
            return cached

        if self.spec.min_seconds_between_calls > 0:
            with self._rate_lock:  # space out calls across threads
                wait = self.spec.min_seconds_between_calls - (time.time() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
                self._last_call = time.time()

        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                text = self._call(system, user)
                self.calls_made += 1
                self.cache.put(key_parts, text)
                return text
            except (TypeError, ValueError, RuntimeError):
                raise  # setup problems (bad settings, missing key): retrying will not help
            except Exception as exc:  # network errors, rate limits, 5xx
                code = getattr(exc, "status_code", None)
                if code is not None and 400 <= code < 500 and code != 429:
                    raise  # e.g. wrong key (401), no credit, bad model name: retrying will not help
                if attempt == self.max_retries - 1:
                    raise
                print(f"[{self.spec.alias}] call failed ({type(exc).__name__}: {exc}); retrying in {delay:.0f}s")
                time.sleep(delay)
                delay = min(delay * 2, 30)
        raise RuntimeError("unreachable")

    def _call(self, system: str, user: str) -> str:
        p = self.spec.provider
        if p == "mock":
            return _mock_response(user)
        if p == "anthropic":
            import anthropic

            client = self._sdk_client(lambda: anthropic.Anthropic(api_key=_require_env("ANTHROPIC_API_KEY")))
            # The current Anthropic API has no temperature setting (Claude uses its
            # default sampling). Extended thinking is switched off so Claude answers
            # directly, like the other models.
            kwargs = dict(
                model=self.spec.model,
                max_tokens=self.spec.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                thinking={"type": "disabled"},
            )
            msg = self._create_dropping_unsupported(client.messages.create, kwargs, optional=["thinking", "temperature"])
            return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        if p in OPENAI_COMPATIBLE:
            from openai import OpenAI

            base_url, env = OPENAI_COMPATIBLE[p]
            api_key = _require_env(env) if env else "ollama"
            client = self._sdk_client(
                lambda: OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key))
            kwargs = dict(
                model=self.spec.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            if p == "openai":
                # OpenAI's reasoning models (GPT-5 and later) use max_completion_tokens
                # (which also counts hidden reasoning tokens) and only accept the
                # default temperature of 1, so 1.0 is simply left out.
                kwargs["max_completion_tokens"] = self.spec.max_tokens
                if self.spec.temperature != 1.0:
                    kwargs["temperature"] = self.spec.temperature
                if self.spec.reasoning_effort:
                    kwargs["reasoning_effort"] = self.spec.reasoning_effort
            else:
                kwargs["max_tokens"] = self.spec.max_tokens
                kwargs["temperature"] = self.spec.temperature
            if self.spec.json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if self.spec.extra_body:
                kwargs["extra_body"] = self.spec.extra_body
            resp = self._create_dropping_unsupported(
                client.chat.completions.create, kwargs,
                optional=["temperature", "response_format", "reasoning_effort", "max_completion_tokens", "max_tokens"],
            )
            return resp.choices[0].message.content or ""
        raise ValueError(f"unknown provider {p!r}")


    def _sdk_client(self, factory):
        """Create the provider's client once and reuse it for every call.

        Each client keeps a pool of open network connections. Creating a new
        client per call (an earlier version did) leaks connections until the
        operating system's limit is hit and even DNS lookups start failing.
        """
        with self._sdk_lock:
            if self._sdk is None:
                self._sdk = factory()
            return self._sdk

    def _create_dropping_unsupported(self, create, kwargs: dict, optional: list[str]):
        """Call the API; if it rejects an optional setting, drop it and retry.

        Providers change their APIs: a newer model or library version may
        refuse a setting such as temperature. Rather than crash, the setting
        is removed, a warning is printed once, and the removal is remembered
        for later calls. Removals are logged so they can be reported.
        """
        for name in self.dropped_params:
            kwargs.pop(name, None)
        while True:
            try:
                return create(**kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                culprit = next((n for n in optional if n in kwargs and n in msg), None)
                rejected = isinstance(exc, TypeError) and "unexpected keyword" in msg or any(
                    w in msg for w in ("unsupported", "not supported", "invalid", "does not support", "not permitted", "extra inputs"))
                if culprit is None or not rejected:
                    raise
                print(f"[{self.spec.alias}] model rejected '{culprit}'; continuing without it.")
                self.dropped_params.add(culprit)
                kwargs.pop(culprit)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set the {name} environment variable (see README, 'API keys').")
    return value


def _mock_response(user: str) -> str:
    """A cheap stand-in for an LLM, used to test the pipeline offline.

    It reads its own report counts from the prompt, forms a belief with a
    deliberate long-shot tilt (so the analysis has something to detect),
    and returns valid JSON in the same format a real model must use.
    """
    m = re.search(r"(\d+) of the (\d+) reports", user)
    k, n = (int(m.group(1)), int(m.group(2))) if m else (5, 10)
    rnd = random.Random(hash(user) & 0xFFFFFFFF)
    belief = (k + 1) / (n + 2)
    belief = 0.8 * belief + 0.2 * 0.5 + rnd.uniform(-0.03, 0.03)
    belief = min(0.97, max(0.03, belief))
    q = re.search(r"buy YES at (\d+) cents or buy NO at (\d+) cents", user)
    ref = round((int(q.group(1)) + 100 - int(q.group(2))) / 2) if q else 50
    b = round(belief * 100)
    if b >= ref:
        action, price = "buy_yes", max(1, b - 2)
    else:
        action, price = "buy_no", max(1, 100 - b - 2)
    return json.dumps(
        {
            "reasoning": f"Mock agent: {k}/{n} reports positive, belief {belief:.2f}.",
            "probability_estimate": round(belief, 3),
            "action": action,
            "price_cents": price,
            "quantity": rnd.randint(3, 10),
        }
    )
