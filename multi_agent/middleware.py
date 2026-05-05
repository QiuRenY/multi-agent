"""中间件管线 — 拦截消息的发送/接收过程。

设计：洋葱模型，中间件包裹核心 handler。
  send:  mw1.on_send(mw2.on_send(... → dispatch))
  recv:  mw1.on_recv(mw2.on_recv(... → handler))
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Coroutine

from .message import Message

logger = logging.getLogger("multi_agent.middleware")

SendFn = Callable[[Message], Coroutine[Any, Any, Message | None]]


class Middleware(ABC):
    """中间件基类。"""

    @abstractmethod
    async def on_send(self, msg: Message, next_fn: SendFn) -> Message | None:
        """拦截发出的消息。调用 await next_fn(msg) 继续管线。"""
        ...

    async def on_receive(self, msg: Message, next_fn: SendFn) -> Message | None:
        """拦截收到的消息（默认直接放行）。"""
        return await next_fn(msg)


class LoggingMiddleware(Middleware):
    """日志中间件。"""

    def __init__(self, level: int = logging.DEBUG):
        self.level = level

    async def on_send(self, msg: Message, next_fn: SendFn) -> Message | None:
        logger.log(self.level, f">>> {msg}")
        result = await next_fn(msg)
        if result:
            logger.log(self.level, f"<<< {result}")
        return result


class RetryMiddleware(Middleware):
    """重试中间件 — REQUEST 消息发送失败时自动重试。"""

    def __init__(self, max_retries: int = 2, delay: float = 0.1):
        self.max_retries = max_retries
        self.delay = delay

    async def on_send(self, msg: Message, next_fn: SendFn) -> Message | None:
        import asyncio

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await next_fn(msg)
            except Exception as e:
                last_exc = e
                if attempt < self.max_retries:
                    logger.warning(f"Retry {attempt + 1}/{self.max_retries} for {msg.id}: {e}")
                    await asyncio.sleep(self.delay * (attempt + 1))

        logger.error(f"All retries failed for {msg.id}: {last_exc}")
        return None


class MetricsMiddleware(Middleware):
    """指标中间件 — 统计消息数量和错误。"""

    def __init__(self):
        self.sent = 0
        self.received = 0
        self.errors = 0

    async def on_send(self, msg: Message, next_fn: SendFn) -> Message | None:
        self.sent += 1
        result = await next_fn(msg)
        if result and result.type.value == "err":
            self.errors += 1
        return result

    async def on_receive(self, msg: Message, next_fn: SendFn) -> Message | None:
        self.received += 1
        return await next_fn(msg)

    def snapshot(self) -> dict:
        return {"sent": self.sent, "received": self.received, "errors": self.errors}


def wrap_with_middlewares(
    middlewares: list[Middleware],
    core_fn: SendFn,
    direction: str = "send",
) -> SendFn:
    """将中间件列表包裹在核心函数外面，返回管线函数。

    Args:
        middlewares: 中间件列表（从外到内）
        core_fn:    最内层的核心处理函数
        direction:  "send" 或 "receive"

    Returns:
        包裹后的管线函数。
    """
    fn = core_fn

    for mw in reversed(middlewares):
        prev = fn

        if direction == "send":
            async def _wrap(msg: Message, _mw=mw, _prev=prev) -> Message | None:
                return await _mw.on_send(msg, _prev)
        else:
            async def _wrap(msg: Message, _mw=mw, _prev=prev) -> Message | None:
                return await _mw.on_receive(msg, _prev)

        fn = _wrap

    return fn
