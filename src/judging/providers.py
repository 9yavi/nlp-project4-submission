"""Stdlib-only LLM judge and TypeSafe AI Jev provider adapters for M3."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from .io_safety import ROOT

RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_MAX_RETRY_WAIT_SECONDS = 90.0

_DURATION_FULL_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)?(?:h|m|s)\s*)+$", re.IGNORECASE)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(h|m|s)", re.IGNORECASE)
_MSG_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)

# Default endpoints for documented APIs.
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"

TransportResult = tuple[int, str] | tuple[int, str, Mapping[str, str]]
TransportFn = Callable[[str, Mapping[str, str], Mapping[str, Any], float], TransportResult]


@dataclass(frozen=True)
class JudgeResponse:
    """Immutable metadata and output returned by a single stateless judge call."""

    provider: str
    model: str
    resolved_model: str
    raw_text: str
    created_at: str
    settings: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    raw_api_response: dict[str, Any] = field(default_factory=dict)
    structured_override: dict[str, Any] | None = None


def load_dotenv_if_present(path: Path | None = None) -> list[str]:
    """Load missing KEY=VALUE pairs from a local .env file without logging values.

    Returns only the list of variable names loaded (never values).
    """
    env_path = path or (ROOT / ".env")
    if not env_path.is_file():
        return []
    loaded: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def _require_api_key(env_vars: tuple[str, ...], provider_name: str) -> str:
    for name in env_vars:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    expected = " or ".join(env_vars)
    raise RuntimeError(
        f"missing API key for {provider_name}; set {expected} in environment or local .env"
    )


def parse_duration_seconds(raw: Any) -> float | None:
    """Parse a Google API duration string (e.g. '42s', '12.5s', '1m15s') into seconds."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) and val >= 0 else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) and val >= 0 else None
    except ValueError:
        pass
    if _DURATION_FULL_RE.fullmatch(text) is None:
        return None
    matches = _DURATION_PART_RE.findall(text)
    if not matches:
        return None
    multipliers = {"h": 3600.0, "m": 60.0, "s": 1.0}
    total = sum(float(amount) * multipliers[unit.lower()] for amount, unit in matches)
    return total if math.isfinite(total) and total >= 0 else None


def parse_retry_after_seconds(headers: Mapping[str, str] | None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or RFC 7231 HTTP-date)."""
    if not isinstance(headers, Mapping):
        return None
    raw_val: str | None = None
    for key, val in headers.items():
        if str(key).strip().lower() == "retry-after":
            raw_val = str(val).strip()
            break
    if not raw_val:
        return None
    try:
        secs = float(raw_val)
        return secs if math.isfinite(secs) and secs >= 0 else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw_val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def inspect_rate_limit_error(
    body: str,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Extract quota type, violation identifiers, and retry delay from an HTTP 429 response."""
    retry_delay: float | None = None
    retry_delay_source: str | None = None
    quota_ids: list[str] = []
    quota_metrics: list[str] = []
    message = ""

    header_delay = parse_retry_after_seconds(headers)
    if header_delay is not None:
        retry_delay = header_delay
        retry_delay_source = "Retry-After"

    try:
        parsed = json.loads(body) if body else None
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, Mapping):
        err = parsed.get("error")
        if isinstance(err, Mapping):
            if isinstance(err.get("message"), str):
                message = err["message"]
            details = err.get("details")
            if isinstance(details, list):
                for detail in details:
                    if not isinstance(detail, Mapping):
                        continue
                    dtype = str(detail.get("@type") or "")
                    if "RetryInfo" in dtype or "retryDelay" in detail:
                        parsed_delay = parse_duration_seconds(detail.get("retryDelay"))
                        if parsed_delay is not None and retry_delay is None:
                            retry_delay = parsed_delay
                            retry_delay_source = "retryDelay"
                    if "QuotaFailure" in dtype or isinstance(detail.get("violations"), list):
                        for violation in detail.get("violations") or []:
                            if not isinstance(violation, Mapping):
                                continue
                            qid = violation.get("quotaId")
                            qmetric = violation.get("quotaMetric")
                            if isinstance(qid, str) and qid.strip() and qid not in quota_ids:
                                quota_ids.append(qid.strip())
                            if isinstance(qmetric, str) and qmetric.strip() and qmetric not in quota_metrics:
                                quota_metrics.append(qmetric.strip())

    if retry_delay is None and message:
        match = _MSG_RETRY_IN_RE.search(message)
        if match:
            retry_delay = float(match.group(1))
            retry_delay_source = "error_message"

    combined_signals = " ".join([*quota_ids, *quota_metrics, message]).lower()
    if any(
        token in combined_signals
        for token in (
            "perday",
            "requestsperday",
            "requests_per_day",
            "daily quota",
            "daily limit",
            "per day",
        )
    ):
        quota_type = "rpd"
        retryable = False
    elif any(
        token in combined_signals
        for token in (
            "tokensperminute",
            "tokens_per_minute",
            "input_token",
            "token_count",
        )
    ):
        quota_type = "tpm"
        retryable = True
    elif any(
        token in combined_signals
        for token in (
            "perminute",
            "requestsperminute",
            "requests_per_minute",
            "per minute",
            "rpm",
        )
    ):
        quota_type = "rpm"
        retryable = True
    else:
        quota_type = "rate_limit_unknown"
        retryable = True

    return {
        "quota_type": quota_type,
        "retryable": retryable,
        "retry_delay_seconds": retry_delay,
        "retry_delay_source": retry_delay_source,
        "quota_ids": quota_ids,
        "quota_metrics": quota_metrics,
        "message": message.replace("\n", " ").strip(),
    }


def _urllib_post_json(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout: float,
) -> tuple[int, str, dict[str, str]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers=dict(headers),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            resp_headers = (
                {k.lower(): v for k, v in response.headers.items()}
                if getattr(response, "headers", None) is not None
                else {}
            )
            return int(status), response.read().decode("utf-8", errors="replace"), resp_headers
    except urllib.error.HTTPError as exc:
        error_body = ""
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        resp_headers = (
            {k.lower(): v for k, v in exc.headers.items()}
            if getattr(exc, "headers", None) is not None
            else {}
        )
        return int(exc.code), error_body, resp_headers


def post_json_with_retry(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    *,
    timeout: float = 60.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.5,
    max_retry_wait_seconds: float = DEFAULT_MAX_RETRY_WAIT_SECONDS,
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """POST JSON with retry on transient HTTP failures and structured 429 handling."""
    if timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout}")
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")
    if max_retry_wait_seconds < 0:
        raise ValueError(
            f"max_retry_wait_seconds must be >= 0, got {max_retry_wait_seconds}"
        )
    send = transport or _urllib_post_json
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        try:
            raw_result = send(url, headers, payload, timeout)
            if len(raw_result) == 3:
                status, body, resp_headers = raw_result
            else:
                status, body = raw_result
                resp_headers = {}
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
        ) as exc:
            detail = getattr(exc, "reason", None) or str(exc) or type(exc).__name__
            last_error = f"network/timeout error contacting {url}: {detail}"
            if attempt < max_retries:
                time.sleep(backoff_seconds * (2**attempt))
                continue
            raise RuntimeError(last_error) from exc

        if 200 <= status < 300:
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"provider at {url} returned invalid JSON") from exc
            if not isinstance(parsed, dict):
                raise RuntimeError(f"provider at {url} returned non-object JSON")
            return parsed

        if status == 429:
            rate_info = inspect_rate_limit_error(body, resp_headers)
            quota_type = rate_info["quota_type"]
            quota_ids = rate_info["quota_ids"]
            quota_metrics = rate_info["quota_metrics"]
            server_delay = rate_info["retry_delay_seconds"]
            delay_source = rate_info["retry_delay_source"]
            snippet = body[:600].replace("\n", " ").strip()
            meta_parts = [f"quota_type={quota_type}"]
            if quota_ids:
                meta_parts.append(f"quota_ids={quota_ids}")
            if quota_metrics:
                meta_parts.append(f"quota_metrics={quota_metrics}")
            if server_delay is not None:
                meta_parts.append(f"retry_delay={server_delay:.2f}s ({delay_source})")
            meta_str = ", ".join(meta_parts)
            last_error = f"HTTP 429 ({meta_str}) from {url}: {snippet}"

            if not rate_info["retryable"]:
                raise RuntimeError(
                    f"Daily quota exhausted ({meta_str}); stopping without retrying: {snippet}"
                )

            if server_delay is not None:
                if server_delay > max_retry_wait_seconds:
                    raise RuntimeError(
                        f"HTTP 429 server retry delay {server_delay:.2f}s ({delay_source}) "
                        f"exceeds max_retry_wait_seconds={max_retry_wait_seconds:.2f}s "
                        f"({meta_str}); stopping safely: {snippet}"
                    )
                if attempt < max_retries:
                    wait_seconds = min(max_retry_wait_seconds, server_delay + 0.5)
                    time.sleep(wait_seconds)
                    continue
            else:
                if attempt < max_retries:
                    wait_seconds = backoff_seconds * (2**attempt)
                    if wait_seconds > max_retry_wait_seconds:
                        raise RuntimeError(
                            f"HTTP 429 backoff {wait_seconds:.2f}s exceeds "
                            f"max_retry_wait_seconds={max_retry_wait_seconds:.2f}s "
                            f"({meta_str}); stopping safely: {snippet}"
                        )
                    time.sleep(wait_seconds)
                    continue

            raise RuntimeError(last_error)

        snippet = body[:600].replace("\n", " ").strip()
        last_error = f"HTTP {status} from {url}: {snippet}"
        if status in RETRYABLE_HTTP_CODES and attempt < max_retries:
            time.sleep(backoff_seconds * (2**attempt))
            continue
        raise RuntimeError(last_error)

    raise RuntimeError(last_error or f"request to {url} failed")


class BaseJudgeProvider:
    """Stateless judge interface ensuring every round runs in a fresh session."""

    provider_name: str = "base"

    def __init__(self, model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model name must be a nonempty string")
        self.model = model.strip()

    def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_tokens: int = 512,
    ) -> JudgeResponse:
        raise NotImplementedError


class MockJudgeProvider(BaseJudgeProvider):
    """Deterministic offline mock provider for unit tests and dry runs."""

    provider_name = "mock"

    def __init__(
        self,
        model: str = "mock-judge-v1",
        *,
        responder: Callable[[str, str, int], dict[str, Any] | str] | None = None,
        default_label: str = "A",
    ) -> None:
        super().__init__(model)
        self._responder = responder
        self._default_label = default_label
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []

    def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_tokens: int = 512,
    ) -> JudgeResponse:
        self.call_count += 1
        self.calls.append({
            "call_index": self.call_count,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
        })
        if self._responder is not None:
            reply = self._responder(system_prompt, user_prompt, self.call_count)
            raw_text = (
                reply
                if isinstance(reply, str)
                else json.dumps(reply, ensure_ascii=False)
            )
        else:
            raw_text = json.dumps(
                {
                    "label": self._default_label,
                    "reason": "Offline mock decision for pipeline verification.",
                    "source_facts": [],
                    "critical_spans": [],
                },
                ensure_ascii=False,
            )
        return JudgeResponse(
            provider=self.provider_name,
            model=self.model,
            resolved_model=self.model,
            raw_text=raw_text,
            created_at=datetime.now(timezone.utc).isoformat(),
            settings={"temperature": temperature, "seed": seed, "max_tokens": max_tokens},
            usage={"prompt_tokens": 0, "completion_tokens": 0},
            raw_api_response={"mock": True, "call_index": self.call_count},
        )


class OpenAICompatibleProvider(BaseJudgeProvider):
    """Chat Completions adapter for OpenAI, OpenRouter, Groq, or compatible endpoints."""

    def __init__(
        self,
        model: str,
        *,
        provider_name: str = "openai",
        base_url: str = OPENAI_CHAT_URL,
        api_key_envs: tuple[str, ...] = ("OPENAI_API_KEY",),
        extra_headers: Mapping[str, str] | None = None,
        json_mode: bool = True,
        timeout: float = 60.0,
        max_retries: int = 3,
        transport: TransportFn | None = None,
    ) -> None:
        super().__init__(model)
        self.provider_name = provider_name
        self.base_url = base_url
        self.api_key_envs = api_key_envs
        self.extra_headers = dict(extra_headers or {})
        self.json_mode = json_mode
        self.timeout = timeout
        self.max_retries = max_retries
        self.transport = transport

    def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_tokens: int = 512,
    ) -> JudgeResponse:
        api_key = _require_api_key(self.api_key_envs, self.provider_name)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = post_json_with_retry(
            self.base_url,
            headers,
            payload,
            timeout=self.timeout,
            max_retries=self.max_retries,
            transport=self.transport,
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"{self.provider_name} response missing choices")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"{self.provider_name} response contained empty content")

        return JudgeResponse(
            provider=self.provider_name,
            model=self.model,
            resolved_model=str(data.get("model") or self.model),
            raw_text=content,
            created_at=datetime.now(timezone.utc).isoformat(),
            settings={
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
                "json_mode": self.json_mode,
            },
            usage=dict(data.get("usage") or {}),
            raw_api_response=data,
        )


class AnthropicProvider(BaseJudgeProvider):
    """Anthropic Messages API adapter (stateless per round)."""

    provider_name = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        base_url: str = ANTHROPIC_MESSAGES_URL,
        api_key_envs: tuple[str, ...] = ("ANTHROPIC_API_KEY",),
        anthropic_version: str = "2023-06-01",
        timeout: float = 60.0,
        max_retries: int = 3,
        transport: TransportFn | None = None,
    ) -> None:
        super().__init__(model)
        self.base_url = base_url
        self.api_key_envs = api_key_envs
        self.anthropic_version = anthropic_version
        self.timeout = timeout
        self.max_retries = max_retries
        self.transport = transport

    def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_tokens: int = 512,
    ) -> JudgeResponse:
        api_key = _require_api_key(self.api_key_envs, self.provider_name)
        headers = {
            "x-api-key": api_key,
            "anthropic-version": self.anthropic_version,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = post_json_with_retry(
            self.base_url,
            headers,
            payload,
            timeout=self.timeout,
            max_retries=self.max_retries,
            transport=self.transport,
        )
        blocks = data.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise RuntimeError("anthropic response missing content blocks")
        text_parts = [
            block.get("text", "")
            for block in blocks
            if isinstance(block, Mapping) and block.get("type") == "text"
        ]
        raw_text = "\n".join(part for part in text_parts if part).strip()
        if not raw_text:
            raise RuntimeError("anthropic response contained empty text")

        return JudgeResponse(
            provider=self.provider_name,
            model=self.model,
            resolved_model=str(data.get("model") or self.model),
            raw_text=raw_text,
            created_at=datetime.now(timezone.utc).isoformat(),
            settings={"temperature": temperature, "seed": seed, "max_tokens": max_tokens},
            usage=dict(data.get("usage") or {}),
            raw_api_response=data,
        )


class GeminiProvider(BaseJudgeProvider):
    """Google Gemini REST API adapter passing API key strictly via request header."""

    provider_name = "gemini"

    def __init__(
        self,
        model: str,
        *,
        api_base: str = GEMINI_API_BASE,
        api_key_envs: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        timeout: float = 60.0,
        max_retries: int = 3,
        max_retry_wait_seconds: float = DEFAULT_MAX_RETRY_WAIT_SECONDS,
        request_delay: float = 0.0,
        transport: TransportFn | None = None,
    ) -> None:
        super().__init__(model)
        if request_delay < 0:
            raise ValueError(f"request_delay must be >= 0, got {request_delay}")
        if max_retry_wait_seconds < 0:
            raise ValueError(
                f"max_retry_wait_seconds must be >= 0, got {max_retry_wait_seconds}"
            )
        self.api_base = api_base.rstrip("/")
        self.api_key_envs = api_key_envs
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_retry_wait_seconds = float(max_retry_wait_seconds)
        self.request_delay = float(request_delay)
        self.transport = transport
        self._last_request_monotonic: float | None = None

    def _pace_request(self) -> None:
        if self.request_delay <= 0:
            return
        now = time.monotonic()
        if self._last_request_monotonic is not None:
            elapsed = now - self._last_request_monotonic
            remaining = self.request_delay - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_request_monotonic = time.monotonic()

    def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = 0.0,
        seed: int | None = 42,
        max_tokens: int = 512,
    ) -> JudgeResponse:
        api_key = _require_api_key(self.api_key_envs, self.provider_name)
        self._pace_request()
        url = f"{self.api_base}/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        generation_config: dict[str, Any] = {
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
        }
        if temperature is not None:
            generation_config["temperature"] = temperature
        if seed is not None:
            generation_config["seed"] = seed

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        data = post_json_with_retry(
            url,
            headers,
            payload,
            timeout=self.timeout,
            max_retries=self.max_retries,
            max_retry_wait_seconds=self.max_retry_wait_seconds,
            transport=self.transport,
        )
        if self.request_delay > 0:
            self._last_request_monotonic = time.monotonic()
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback")
            block_reason = (
                feedback.get("blockReason")
                if isinstance(feedback, Mapping)
                else None
            )
            suffix = f" (blockReason={block_reason!r})" if block_reason else ""
            raise RuntimeError(f"gemini response missing candidates{suffix}")
        first_candidate = candidates[0]
        if not isinstance(first_candidate, Mapping):
            raise RuntimeError("gemini response candidate[0] must be a JSON object")
        content = first_candidate.get("content")
        parts = content.get("parts", []) if isinstance(content, Mapping) else []
        if not isinstance(parts, list):
            raise RuntimeError("gemini response content.parts must be a list")
        # Skip Gemini 2.5 thinking parts (thought=True) so JSON extraction only sees the answer.
        raw_text = "\n".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, Mapping)
            and isinstance(part.get("text"), str)
            and not part.get("thought", False)
        ).strip()
        if not raw_text:
            finish_reason = first_candidate.get("finishReason")
            suffix = f" (finishReason={finish_reason!r})" if finish_reason else ""
            raise RuntimeError(f"gemini response contained empty text{suffix}")

        return JudgeResponse(
            provider=self.provider_name,
            model=self.model,
            resolved_model=str(data.get("modelVersion") or self.model),
            raw_text=raw_text,
            created_at=datetime.now(timezone.utc).isoformat(),
            settings={"temperature": temperature, "seed": seed, "max_tokens": max_tokens},
            usage=dict(data.get("usageMetadata") or {}),
            raw_api_response=data,
        )


class JevTypeSafeProvider(BaseJudgeProvider):
    """Documented TypeSafe AI System One (Jev) adapter preserving REVIEW outcomes.

    Uses POST https://api.typesafe.ai/v1/systemone with a typed `choice` primitive.
    """

    provider_name = "jev"

    def __init__(
        self,
        model: str = "jev-latest",
        *,
        base_url: str = TYPESAFE_SYSTEMONE_URL,
        api_key_envs: tuple[str, ...] = ("TYPESAFE_API_KEY",),
        review_confidence_threshold: float | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        transport: TransportFn | None = None,
    ) -> None:
        super().__init__(model)
        if not isinstance(base_url, str) or not base_url.strip().startswith(("https://", "http://")):
            raise ValueError(f"invalid Jev base_url {base_url!r}; expected http(s) URL")
        self.base_url = base_url.strip()
        self.api_key_envs = api_key_envs
        if review_confidence_threshold is not None and (
            isinstance(review_confidence_threshold, bool)
            or not math.isfinite(float(review_confidence_threshold))
            or not (0.0 <= float(review_confidence_threshold) <= 1.0)
        ):
            raise ValueError("review_confidence_threshold must be within [0.0, 1.0]")
        self.review_confidence_threshold = (
            float(review_confidence_threshold)
            if review_confidence_threshold is not None
            else None
        )
        self.timeout = timeout
        self.max_retries = max_retries
        self.transport = transport

    def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int | None = 42,
        max_tokens: int = 512,
    ) -> JudgeResponse:
        api_key = _require_api_key(self.api_key_envs, self.provider_name)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "state": f"{system_prompt}\n\n{user_prompt}",
            "questions": {
                "verdict": {
                    "type": "choice",
                    "instructions": (
                        "Select the better anonymous translation (A or B), TIE if equal, "
                        "or REVIEW if confidence is low and human inspection is required."
                    ),
                    "criteria": {
                        "A": "Translation A preserves meaning, facts, and target script better than B.",
                        "B": "Translation B preserves meaning, facts, and target script better than A.",
                        "TIE": "Translation A and Translation B are equivalent in overall quality.",
                        "REVIEW": "Low confidence or ambiguous difference requiring human inspection.",
                    },
                }
            },
        }
        data = post_json_with_retry(
            self.base_url,
            headers,
            payload,
            timeout=self.timeout,
            max_retries=self.max_retries,
            transport=self.transport,
        )
        answers = data.get("answers")
        if not isinstance(answers, Mapping) or "verdict" not in answers:
            raise RuntimeError("Jev System One response missing answers.verdict")
        verdict = answers["verdict"]
        if not isinstance(verdict, Mapping):
            raise RuntimeError("Jev System One answers.verdict must be an object")

        raw_choice = str(verdict.get("choice", "")).strip().upper()
        if raw_choice not in ("A", "B", "TIE", "REVIEW"):
            raise RuntimeError(f"unexpected Jev choice value: {verdict.get('choice')!r}")

        raw_probs = verdict.get("probabilities")
        probabilities: dict[str, float] = {}
        if raw_probs is not None:
            if not isinstance(raw_probs, Mapping):
                raise RuntimeError("Jev System One verdict.probabilities must be an object")
            for opt_key, prob_val in raw_probs.items():
                if isinstance(prob_val, bool) or not isinstance(prob_val, (int, float)):
                    raise RuntimeError(
                        f"Jev probability for {opt_key!r} must be a number, got {prob_val!r}"
                    )
                p_num = float(prob_val)
                if not math.isfinite(p_num) or not (0.0 <= p_num <= 1.0):
                    raise RuntimeError(
                        f"Jev probability for {opt_key!r} out of range [0.0, 1.0]: {prob_val!r}"
                    )
                probabilities[str(opt_key)] = round(p_num, 6)

        raw_conf = verdict.get("confidence")
        confidence: float | None = None
        if raw_conf is not None:
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                raise RuntimeError(
                    f"Jev confidence must be a number in [0.0, 1.0], got {raw_conf!r}"
                )
            c_num = float(raw_conf)
            if not math.isfinite(c_num) or not (0.0 <= c_num <= 1.0):
                raise RuntimeError(
                    f"Jev confidence out of range [0.0, 1.0]: {raw_conf!r}"
                )
            confidence = round(c_num, 6)

        final_label = raw_choice
        routed_by_threshold = False
        if (
            self.review_confidence_threshold is not None
            and confidence is not None
            and confidence < self.review_confidence_threshold
            and final_label != "REVIEW"
        ):
            final_label = "REVIEW"
            routed_by_threshold = True

        reason = (
            f"Jev System One choice={raw_choice}, confidence={confidence}"
            + (
                f" (routed to REVIEW below threshold {self.review_confidence_threshold})"
                if routed_by_threshold
                else ""
            )
        )
        normalized_json = {
            "label": final_label,
            "reason": reason,
            "source_facts": [],
            "critical_spans": [],
        }
        return JudgeResponse(
            provider=self.provider_name,
            model=self.model,
            resolved_model=str(data.get("model") or self.model),
            raw_text=json.dumps(normalized_json, ensure_ascii=False),
            created_at=datetime.now(timezone.utc).isoformat(),
            settings={
                "review_confidence_threshold": self.review_confidence_threshold,
                "endpoint": self.base_url,
            },
            usage=dict(data.get("usage") or {}),
            raw_api_response=data,
            structured_override={
                "raw_choice": raw_choice,
                "label": final_label,
                "probabilities": probabilities,
                "confidence": confidence,
                "routed_by_threshold": routed_by_threshold,
            },
        )


def create_provider(
    provider_name: str,
    model: str,
    *,
    base_url: str | None = None,
    transport: TransportFn | None = None,
    **kwargs: Any,
) -> BaseJudgeProvider:
    """Instantiate a supported judge provider by name."""
    name = provider_name.strip().lower()
    if name == "mock":
        return MockJudgeProvider(model=model, **kwargs)
    if name == "openai":
        return OpenAICompatibleProvider(
            model=model,
            provider_name="openai",
            base_url=base_url or OPENAI_CHAT_URL,
            api_key_envs=("OPENAI_API_KEY",),
            transport=transport,
            **kwargs,
        )
    if name == "openrouter":
        return OpenAICompatibleProvider(
            model=model,
            provider_name="openrouter",
            base_url=base_url or OPENROUTER_CHAT_URL,
            api_key_envs=("OPENROUTER_API_KEY",),
            transport=transport,
            **kwargs,
        )
    if name == "groq":
        return OpenAICompatibleProvider(
            model=model,
            provider_name="groq",
            base_url=base_url or GROQ_CHAT_URL,
            api_key_envs=("GROQ_API_KEY",),
            transport=transport,
            **kwargs,
        )
    if name == "anthropic":
        return AnthropicProvider(
            model=model,
            base_url=base_url or ANTHROPIC_MESSAGES_URL,
            transport=transport,
            **kwargs,
        )
    if name == "gemini":
        return GeminiProvider(
            model=model,
            api_base=base_url or GEMINI_API_BASE,
            transport=transport,
            **kwargs,
        )
    if name == "jev":
        return JevTypeSafeProvider(
            model=model,
            base_url=base_url or TYPESAFE_SYSTEMONE_URL,
            transport=transport,
            **kwargs,
        )
    raise ValueError(
        f"unsupported provider {provider_name!r}; expected one of: "
        "mock, openai, openrouter, groq, anthropic, gemini, jev"
    )
