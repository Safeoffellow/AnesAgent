"""OpenAI-compatible chat client used by AnesAgent workflows.

The client intentionally has no SDK dependency. It supports local vLLM,
DeepSeek-compatible chat endpoints, optional JSON output, and API keys loaded
from environment variables.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LLMConfig:
    api_base: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    api_key_env: str = ""
    model: str = "Qwen"
    temperature: float = 0.1
    max_tokens: int = 128
    timeout_s: int = 30
    retries: int = 2
    response_format: Optional[Dict[str, Any]] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict) -> "LLMConfig":
        return cls(
            api_base=str(cfg.get("llm_api_base", cls.api_base)),
            api_key=str(cfg.get("llm_api_key", cls.api_key)),
            api_key_env=str(cfg.get("llm_api_key_env", "")),
            model=str(cfg.get("llm_model", cls.model)),
            temperature=float(cfg.get("llm_temperature", cls.temperature)),
            max_tokens=int(cfg.get("llm_max_tokens", cls.max_tokens)),
            timeout_s=int(cfg.get("llm_timeout_s", cls.timeout_s)),
            retries=int(cfg.get("llm_retries", cls.retries)),
            response_format=cfg.get("llm_response_format"),
            extra_body=dict(cfg.get("llm_extra_body", {}) or {}),
        )

    @classmethod
    def from_agent_config(cls, cfg: dict) -> "LLMConfig":
        """Build a client config from a per-agent config block."""
        return cls(
            api_base=str(cfg.get("api_base", cls.api_base)),
            api_key=str(cfg.get("api_key", cls.api_key)),
            api_key_env=str(cfg.get("api_key_env", "")),
            model=str(cfg.get("model", cls.model)),
            temperature=float(cfg.get("temperature", cls.temperature)),
            max_tokens=int(cfg.get("max_tokens", cls.max_tokens)),
            timeout_s=int(cfg.get("timeout_s", cls.timeout_s)),
            retries=int(cfg.get("retries", cls.retries)),
            response_format=cfg.get("response_format"),
            extra_body=dict(cfg.get("extra_body", {}) or {}),
        )

    def resolved_api_key(self) -> str:
        if self.api_key_env:
            value = os.environ.get(self.api_key_env, "")
            if value:
                return value
        return self.api_key


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.calls = 0
        self.errors = 0

    def _post_messages(self, messages: List[Dict[str, Any]]) -> str:
        url = self.cfg.api_base.rstrip("/") + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.response_format:
            payload["response_format"] = self.cfg.response_format
        payload.update(self.cfg.extra_body)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.resolved_api_key()}",
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
            body = resp.read().decode("utf-8")
        obj = json.loads(body)
        return str(obj["choices"][0]["message"]["content"]).strip()

    def _post(self, system_prompt: str, user_prompt: str) -> str:
        return self._post_messages(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

    def chat_messages(self, messages: List[Dict[str, Any]]) -> str:
        """Call the endpoint with a raw OpenAI-compatible message list."""
        last_err = ""
        for _ in range(max(1, self.cfg.retries)):
            self.calls += 1
            try:
                return self._post_messages(messages)
            except urllib.error.HTTPError as e:  # noqa: PERF203
                last_err = f"http_{e.code}: {e.read().decode('utf-8', errors='ignore')[:300]}"
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
            self.errors += 1
            time.sleep(0.2)
        raise LLMError(last_err)

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Call the endpoint with retries. Raises LLMError if all attempts fail."""
        last_err = ""
        for _ in range(max(1, self.cfg.retries)):
            self.calls += 1
            try:
                return self._post(system_prompt, user_prompt)
            except urllib.error.HTTPError as e:  # noqa: PERF203
                last_err = f"http_{e.code}: {e.read().decode('utf-8', errors='ignore')[:300]}"
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
            self.errors += 1
            time.sleep(0.2)
        raise LLMError(last_err)

    def chat_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """Call the model and parse a JSON object from the response."""
        content = self.chat(system_prompt, user_prompt)
        return parse_json_object(content)


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse strict JSON first, then a fenced/object substring fallback."""
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise LLMError("model response did not contain a JSON object") from exc
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise LLMError("model response JSON root is not an object")
    return obj
