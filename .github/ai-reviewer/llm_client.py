"""Zero-dependency LLM client supporting OpenAI-compatible APIs and Google Gemini."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when an LLM API call or response parse fails."""


@dataclass
class LLMConfig:
    """Resolved LLM provider configuration."""

    provider: str  # "gemini" | "openai"
    api_key: str
    model: str
    base_url: str
    temperature: float = 0.2
    timeout_seconds: int = 120
    max_retries: int = 3


def resolve_llm_config(provider_cfg: dict[str, Any], env: dict[str, str] | None = None) -> LLMConfig | None:
    """Resolve LLM provider, API key, base URL, and model from environment & config.toml.

    Returns None if no API key is configured (e.g. untrusted external fork PRs).
    """
    environ = env if env is not None else dict(os.environ)

    requested = (environ.get("AI_PROVIDER") or provider_cfg.get("name") or "auto").strip().lower()
    gemini_key = (environ.get("GEMINI_API_KEY") or "").strip()
    openai_key = (environ.get("OPENAI_API_KEY") or "").strip()

    if requested == "auto":
        if gemini_key:
            provider = "gemini"
        elif openai_key:
            provider = "openai"
        else:
            return None
    elif requested in ("gemini", "google"):
        if not gemini_key:
            return None
        provider = "gemini"
    elif requested in ("openai", "openai-compatible", "deepseek", "openrouter"):
        if not openai_key:
            return None
        provider = "openai"
    else:
        raise LLMError(f"不支持的 AI_PROVIDER 配置值: {requested!r}（支持 auto / gemini / openai）")

    temperature = float(
        environ.get("AI_TEMPERATURE") or provider_cfg.get("temperature", 0.2)
    )
    timeout_seconds = int(
        environ.get("AI_TIMEOUT_SECONDS") or provider_cfg.get("timeout_seconds", 120)
    )
    max_retries = int(provider_cfg.get("max_retries", 3))

    if provider == "gemini":
        model = (
            environ.get("GEMINI_MODEL")
            or environ.get("AI_MODEL")
            or provider_cfg.get("gemini_model")
            or "gemini-2.5-pro"
        ).strip()
        base_url = (
            environ.get("GEMINI_BASE_URL")
            or "https://generativelanguage.googleapis.com/v1beta"
        ).strip().rstrip("/")
        return LLMConfig(
            provider="gemini",
            api_key=gemini_key,
            model=model,
            base_url=base_url,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )

    model = (
        environ.get("OPENAI_MODEL")
        or environ.get("AI_MODEL")
        or provider_cfg.get("openai_model")
        or "gpt-4.1"
    ).strip()
    base_url = (
        environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    ).strip().rstrip("/")
    return LLMConfig(
        provider="openai",
        api_key=openai_key,
        model=model,
        base_url=base_url,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM text, tolerating <think> tags and code fences."""
    if not raw_text or not raw_text.strip():
        raise LLMError("大模型返回内容为空")

    cleaned = THINK_TAG_RE.sub("", raw_text).strip()

    # 1. Direct JSON parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` block
    fence_match = FENCED_JSON_RE.search(cleaned)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 3. Balanced outer {...} extraction
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = cleaned[first_brace : last_brace + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            raise LLMError(f"无法解析大模型输出的 JSON: {exc}") from exc

    raise LLMError("大模型输出中未找到合法的 JSON 对象")


class LLMClient:
    """Unified client for Google Gemini and OpenAI-compatible chat completion endpoints."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def review_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Send system & user prompts to the configured LLM and return parsed JSON."""
        if self.config.provider == "gemini":
            raw_text = self._call_gemini(system_prompt, user_prompt)
        else:
            raw_text = self._call_openai_compatible(system_prompt, user_prompt)
        return extract_json_object(raw_text)

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None

        for attempt in range(1, self.config.max_retries + 1):
            req = urllib.request.Request(
                url=url,
                data=body_bytes,
                headers={"Content-Type": "application/json", "User-Agent": "ai-pr-reviewer/1.0", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    resp_text = resp.read().decode("utf-8", errors="replace")
                    return json.loads(resp_text)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:800]
                except Exception:
                    pass
                if exc.code in RETRYABLE_HTTP_CODES and attempt < self.config.max_retries:
                    sleep_s = min(2**attempt, 15)
                    time.sleep(sleep_s)
                    last_error = LLMError(f"HTTP {exc.code}: {err_body}")
                    continue
                raise LLMError(f"大模型 API 请求失败 (HTTP {exc.code}): {err_body}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(min(2**attempt, 15))
                    continue
                raise LLMError(f"大模型 API 网络请求超时或连接异常: {exc}") from exc

        raise LLMError(f"大模型 API 重试耗尽: {last_error}")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        encoded_model = urllib.parse.quote(self.config.model, safe="")
        url = f"{self.config.base_url}/models/{encoded_model}:generateContent"
        headers = {"x-goog-api-key": self.config.api_key}
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "responseMimeType": "application/json",
            },
        }
        data = self._post_json(url, headers, payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini 未返回有效候选结果: {json.dumps(data, ensure_ascii=False)[:500]}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p]
        return "\n".join(texts)

    def _call_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.config.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        base_payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
        }

        # Try structured JSON mode first; automatically fall back if the compatible endpoint rejects response_format
        payload_with_json_mode = {
            **base_payload,
            "response_format": {"type": "json_object"},
        }
        try:
            data = self._post_json(url, headers, payload_with_json_mode)
        except LLMError as exc:
            msg = str(exc).lower()
            if ("http 400" in msg or "http 422" in msg) and "response_format" in msg:
                data = self._post_json(url, headers, base_payload)
            else:
                raise

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"OpenAI 兼容接口未返回 choices: {json.dumps(data, ensure_ascii=False)[:500]}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            return "\n".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content or "")
