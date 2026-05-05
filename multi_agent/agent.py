"""Agent 基类 — 所有 Agent 的抽象父类。

设计：
- Agent 通过 Bus 收发消息，不直接持有其他 Agent 的引用
- 支持 LLM 调用（可选）
- 支持工作记忆 + 长期记忆
- 生命周期：register → setup → handle (N次) → teardown
- 支持 async context manager
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from .bus import MessageBus
from .exceptions import BusNotRegisteredError
from .llm import LLM, MockLLM
from .memory import WorkingMemory
from .message import Message, MsgType


class Agent(ABC):
    """Agent 基类。

    子类必须定义：
    - name: str    — Agent 唯一名称
    - role: str    — 角色描述

    子类必须实现：
    - handle(msg) → Message | None  — 消息处理核心逻辑

    可选重写：
    - setup()     — 注册到 bus 之后的初始化
    - teardown()  — 销毁前的清理
    """

    name: str = ""
    role: str = ""

    def __init__(self, llm: LLM | None = None):
        self.llm: LLM = llm or MockLLM()
        self.memory: WorkingMemory = WorkingMemory(max_entries=30)
        self.logger: logging.Logger = logging.getLogger(f"agent.{self.name}")
        self.bus: MessageBus | None = None
        self._setup_done: bool = False

    # ── 生命周期 ────────────────────────────────────────

    def register(self, bus: MessageBus) -> None:
        """注册到消息总线。"""
        self.bus = bus
        bus.subscribe(self.name, self._dispatch)
        self.logger.debug("Registered")

    async def setup(self) -> None:
        """初始化钩子。"""
        self._setup_done = True

    async def teardown(self) -> None:
        """清理钩子。"""
        self._setup_done = False

    async def __aenter__(self) -> Agent:
        await self.setup()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.teardown()

    # ── 消息处理 ────────────────────────────────────────

    async def _dispatch(self, msg: Message) -> Message | None:
        """内部调度：记录上下文 → 调用 handle → 记录响应。"""
        self.memory.add(str(msg.payload), role="user")
        result = await self.handle(msg)
        if result:
            self.memory.add(str(result.payload), role="assistant")
        return result

    @abstractmethod
    async def handle(self, msg: Message) -> Message | None:
        """处理消息，返回响应（或 None 不回复）。"""
        ...

    # ── 便捷发送 ────────────────────────────────────────

    async def ask(self, dst: str, payload: Any, timeout: float = 30.0) -> Message | None:
        """向另一个 Agent 发送请求并等待响应。"""
        if self.bus is None:
            raise BusNotRegisteredError(self.name)
        msg = Message(src=self.name, dst=dst, payload=payload)
        return await self.bus.request(msg, timeout=timeout)

    async def tell(self, dst: str, payload: Any) -> Message | None:
        """向另一个 Agent 发送事件消息（不等待响应）。"""
        if self.bus is None:
            raise BusNotRegisteredError(self.name)
        msg = Message(src=self.name, dst=dst, payload=payload, type=MsgType.EVENT)
        return await self.bus.send(msg)

    async def broadcast(self, payload: Any) -> None:
        """广播事件。"""
        if self.bus is None:
            raise BusNotRegisteredError(self.name)
        msg = Message.event(self.name, "*", payload)
        await self.bus.send(msg)

    # ── LLM 便捷方法 ────────────────────────────────────

    async def llm_chat(self, prompt: str, *, system: str = "", json_mode: bool = False) -> str:
        """调用 LLM 进行单轮对话（自动记忆）。"""
        self.memory.add(prompt, role="user")

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(self.memory.get_messages(last_n=10))

        resp = await self.llm.chat(messages, json_mode=json_mode)
        self.memory.add(resp.content, role="assistant")
        return resp.content

    async def llm_json(self, prompt: str, *, system: str = "") -> Any:
        """调用 LLM 并解析 JSON 响应。"""
        resp = await self.llm_chat(prompt, system=system, json_mode=True)
        import json
        text = resp.strip()
        # 处理 ```json ... ``` 包裹
        if text.startswith("```"):
            lines = text.split("\n")
            json_lines: list[str] = []
            in_block = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_block = not in_block
                    continue
                if in_block:
                    json_lines.append(line)
            text = "\n".join(json_lines)
        return json.loads(text)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} '{self.name}'>"
