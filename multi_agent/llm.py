"""LLM 接口层 — Agent 调用语言模型的抽象。

提供统一接口，支持不同后端（OpenAI 兼容 API / 本地模型 / Mock）。
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .exceptions import LLMError, LLMAuthError, LLMRateLimitError

logger = logging.getLogger("multi_agent.llm")


@dataclass
class LLMResponse:
    """LLM 响应结构。"""
    content: str
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)  # prompt_tokens, completion_tokens
    raw: Any = None  # 原始响应对象

    @property
    def total_tokens(self) -> int:
        return self.usage.get("prompt_tokens", 0) + self.usage.get("completion_tokens", 0)

    def json(self) -> Any:
        """尝试将 content 解析为 JSON。"""
        # 处理 markdown 代码块包裹的 JSON
        text = self.content.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        return json.loads(text)


class LLM(ABC):
    """LLM 抽象基类。"""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        """发送聊天请求，返回响应。"""
        ...

    async def generate(self, prompt: str, *, system: str = "", **kw) -> str:
        """简化接口：单轮生成。"""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = await self.chat(msgs, **kw)
        return resp.content


class MockLLM(LLM):
    """Mock LLM — 用于测试和演示。

    根据输入的关键词返回模板化响应。
    """

    def __init__(self, responses: dict[str, str] | None = None):
        self._responses = responses or {}
        self._call_count = 0

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        self._call_count += 1
        last_msg = messages[-1]["content"] if messages else ""

        # 按关键词匹配
        for keyword, response in self._responses.items():
            if keyword in last_msg:
                return LLMResponse(content=response, model="mock", usage={"prompt_tokens": 10, "completion_tokens": 20})

        # 默认响应
        if json_mode:
            default = '{"result": "ok", "detail": "mock response"}'
        else:
            default = f"[MockLLM] 收到消息，长度 {len(last_msg)} 字符。这是第 {self._call_count} 次调用。"

        return LLMResponse(content=default, model="mock", usage={"prompt_tokens": 10, "completion_tokens": 20})


class OpenAICompatible(LLM):
    """OpenAI 兼容 API 客户端。

    支持任何 OpenAI 兼容的 endpoint（OpenAI、vLLM、Ollama、MiMo 等）。
    仅依赖 httpx，不依赖 openai SDK。
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)

                if resp.status_code == 401:
                    raise LLMAuthError("Invalid API key")
                if resp.status_code == 429:
                    retry_after = resp.headers.get("retry-after")
                    raise LLMRateLimitError(retry_after=float(retry_after) if retry_after else None)
                resp.raise_for_status()

                data = resp.json()
        except httpx.HTTPStatusError as e:
            raise LLMError(f"HTTP {e.response.status_code}: {e.response.text[:200]}") from e
        except httpx.RequestError as e:
            raise LLMError(f"Request failed: {e}") from e

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})

        return LLMResponse(
            content=content,
            model=data.get("model", ""),
            usage={
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
            },
            raw=data,
        )
