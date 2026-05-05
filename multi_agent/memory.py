"""Agent记忆系统 — 短期工作记忆 + 长期持久记忆。

短期记忆：当前会话内的上下文窗口（自动裁剪）
长期记忆：跨会话持久化的关键信息（手动/自动写入）
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MemoryEntry:
    """一条记忆。"""
    content: Any
    role: str = "system"        # system / user / assistant / tool
    timestamp: float = field(default_factory=time.time)
    importance: float = 0.5     # 0~1，重要性评分
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "role": self.role,
            "timestamp": self.timestamp,
            "importance": self.importance,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> MemoryEntry:
        return cls(**d)


class WorkingMemory:
    """工作记忆 — 滑动窗口，保存最近的对话上下文。

    用于构造 LLM 的 messages 列表。
    """

    def __init__(self, max_entries: int = 50):
        self._entries: deque[MemoryEntry] = deque(maxlen=max_entries)

    def add(self, content: Any, role: str = "user", **kw) -> None:
        self._entries.append(MemoryEntry(content=content, role=role, **kw))

    def get_context(self, last_n: int | None = None) -> list[MemoryEntry]:
        """获取最近 n 条记忆。"""
        if last_n is None:
            return list(self._entries)
        return list(self._entries)[-last_n:]

    def get_messages(self, last_n: int | None = None) -> list[dict]:
        """获取 LLM 格式的 messages 列表。"""
        return [
            {"role": e.role, "content": str(e.content)}
            for e in self.get_context(last_n)
        ]

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class LongTermMemory:
    """长期记忆 — 跨会话持久化的关键信息。

    存储为 JSONL 文件，每行一条记忆。
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._entries: list[MemoryEntry] = []
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        for line in self._path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    self._entries.append(MemoryEntry.from_dict(json.loads(line)))
                except json.JSONDecodeError:
                    continue

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as f:
            for entry in self._entries:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def store(self, content: Any, importance: float = 0.5, tags: list[str] | None = None) -> None:
        """存储一条长期记忆。"""
        entry = MemoryEntry(content=content, importance=importance, tags=tags or [])
        self._entries.append(entry)
        self._save()

    def recall(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """基于关键词召回相关记忆（简单实现，生产环境换向量检索）。"""
        query_lower = query.lower()
        scored = []
        for entry in self._entries:
            text = str(entry.content).lower()
            # 简单的关键词匹配评分
            score = sum(1 for word in query_lower.split() if word in text)
            score += entry.importance  # 重要性加权
            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def prune(self, max_entries: int = 1000) -> None:
        """裁剪低重要性的旧记忆。"""
        if len(self._entries) <= max_entries:
            return
        self._entries.sort(key=lambda e: e.importance, reverse=True)
        self._entries = self._entries[:max_entries]
        self._save()

    def __len__(self) -> int:
        return len(self._entries)
