"""消息协议 — Agent间通信的原子单元。

设计原则：
- 不可变语义（通过 copy 传递，防止并发修改）
- 支持链式 reply（reply_to 形成有向图）
- 类型化消息，方便路由和过滤
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MsgType(str, Enum):
    """消息类型枚举。"""
    REQUEST  = "req"    # 请求：期待响应
    RESPONSE = "res"    # 响应：对请求的应答
    EVENT    = "evt"    # 事件：无需响应的通知
    ERROR    = "err"    # 错误：异常信息
    SYSTEM   = "sys"    # 系统：框架内部控制


@dataclass(frozen=True, slots=True)
class Message:
    """不可变消息对象。

    Attributes:
        id:         唯一标识（自动生成 12 位 hex）
        src:        发送方 Agent 名称
        dst:        接收方 Agent 名称（"*" 表示广播）
        payload:    消息载荷（str / dict / list / 任意类型）
        type:       消息类型
        reply_to:   关联的请求消息 id（用于匹配响应）
        trace_id:   链路追踪 id（贯穿一次完整交互）
        ts:         创建时间戳（epoch seconds）
    """
    src: str
    dst: str
    payload: Any
    type: MsgType = MsgType.REQUEST
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    reply_to: str | None = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    ts: float = field(default_factory=time.time)

    # ── 工厂方法 ────────────────────────────────────────

    def respond(self, payload: Any, src: str) -> Message:
        """构造一条回复消息（自动关联 reply_to 和 trace_id）。"""
        return Message(
            src=src, dst=self.src, payload=payload,
            type=MsgType.RESPONSE, reply_to=self.id, trace_id=self.trace_id,
        )

    def error(self, payload: Any, src: str) -> Message:
        """构造一条错误回复。"""
        return Message(
            src=src, dst=self.src, payload=payload,
            type=MsgType.ERROR, reply_to=self.id, trace_id=self.trace_id,
        )

    @staticmethod
    def event(src: str, dst: str, payload: Any, trace_id: str | None = None) -> Message:
        """构造一条事件消息。"""
        return Message(
            src=src, dst=dst, payload=payload,
            type=MsgType.EVENT, trace_id=trace_id or uuid.uuid4().hex[:8],
        )

    # ── 辅助 ────────────────────────────────────────────

    @property
    def is_broadcast(self) -> bool:
        return self.dst == "*"

    @property
    def is_request(self) -> bool:
        return self.type == MsgType.REQUEST

    @property
    def is_response(self) -> bool:
        return self.type in (MsgType.RESPONSE, MsgType.ERROR)

    def __repr__(self) -> str:
        preview = str(self.payload)[:50]
        return f"Msg({self.type.value} {self.src}→{self.dst}: {preview})"
