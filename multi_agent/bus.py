"""异步消息总线 — Agent 间通信的核心基础设施。

职责：
- 消息路由（点对点 / 广播）
- 请求-响应匹配（Future-based）
- 中间件管线（包裹实际 dispatch）
- 消息历史记录
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, Callable, Coroutine

from .message import Message, MsgType
from .middleware import Middleware, MetricsMiddleware, wrap_with_middlewares

logger = logging.getLogger("multi_agent.bus")

Handler = Callable[[Message], Coroutine[Any, Any, Message | None]]


class MessageBus:
    """异步消息总线。"""

    def __init__(self, middlewares: list[Middleware] | None = None, history_limit: int = 500):
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self._history: list[Message] = []
        self._history_limit = history_limit
        self._pending: dict[str, asyncio.Future] = {}

        # 中间件管线：包裹 _core_dispatch
        mw_list = list(middlewares or [])
        self._metrics = MetricsMiddleware()
        mw_list.append(self._metrics)
        self._send_pipe = wrap_with_middlewares(mw_list, self._core_dispatch, direction="send")

    # ── 注册 ────────────────────────────────────────────

    def subscribe(self, name: str, handler: Handler) -> None:
        self._handlers[name].append(handler)

    def unsubscribe(self, name: str) -> None:
        self._handlers.pop(name, None)

    # ── 公开接口 ────────────────────────────────────────

    async def send(self, msg: Message) -> Message | None:
        """发送一条消息（经过中间件管线）。"""
        self._record(msg)

        # 响应消息：直接 resolve pending future
        if msg.is_response and msg.reply_to:
            future = self._pending.pop(msg.reply_to, None)
            if future and not future.done():
                future.set_result(msg)
                return None

        return await self._send_pipe(msg)

    async def request(self, msg: Message, timeout: float = 30.0) -> Message | None:
        """发送请求并等待响应。"""
        msg = Message(
            src=msg.src, dst=msg.dst, payload=msg.payload,
            type=MsgType.REQUEST, reply_to=msg.reply_to, trace_id=msg.trace_id,
        )
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Message] = loop.create_future()
        self._pending[msg.id] = future

        await self.send(msg)

        if future.done():
            return future.result()

        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(msg.id, None)
            logger.warning(f"Request {msg.id} timed out ({timeout}s)")
            return None

    # ── 核心分发 ────────────────────────────────────────

    async def _core_dispatch(self, msg: Message) -> Message | None:
        """实际的消息分发逻辑（管线最内层）。

        两条路径：
        - request（有 pending future）：task 异步执行，异常 resolve future 为 error
        - 普通 send：直接 await，异常向上传播（让中间件处理）
        """
        if msg.is_broadcast:
            return await self._dispatch_broadcast(msg)

        handlers = self._handlers.get(msg.dst, [])
        if not handlers:
            logger.warning(f"No handler for '{msg.dst}' (msg {msg.id})")
            return None

        # request 路径：task 异步执行，异常 resolve future
        if msg.id in self._pending:
            loop = asyncio.get_running_loop()
            loop.create_task(self._run_request(handlers, msg))
            return None

        # 普通 send 路径：直接 await，异常向上传播
        return await self._run_handlers(handlers, msg)

    async def _run_request(self, handlers: list[Handler], msg: Message) -> None:
        """在 task 中执行 request handler，异常 resolve future。"""
        try:
            result = await self._run_handlers(handlers, msg)
            if result and msg.id in self._pending:
                future = self._pending.pop(msg.id)
                if not future.done():
                    future.set_result(result)
        except Exception as e:
            logger.error(f"Request handler error ({msg.dst}): {e}", exc_info=True)
            future = self._pending.pop(msg.id, None)
            if future and not future.done():
                future.set_result(msg.error(f"[{msg.dst}] 处理失败: {e}", msg.dst))

    async def _run_handlers(self, handlers: list[Handler], msg: Message) -> Message | None:
        """依次执行 handlers。异常直接传播。"""
        result = None
        for handler in handlers:
            result = await handler(msg)
        return result

    async def _dispatch_broadcast(self, msg: Message) -> Message | None:
        """广播分发。"""
        results = []
        for name, handlers in self._handlers.items():
            if name == msg.src:
                continue
            for handler in handlers:
                try:
                    result = await handler(msg)
                    if result:
                        results.append(result)
                except Exception as e:
                    logger.error(f"Broadcast handler error ({name}): {e}")
        return results[0] if results else None

    # ── 历史 & 指标 ────────────────────────────────────

    def _record(self, msg: Message) -> None:
        self._history.append(msg)
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]

    @property
    def metrics(self) -> dict:
        return self._metrics.snapshot()

    @property
    def history(self) -> list[Message]:
        return list(self._history)
