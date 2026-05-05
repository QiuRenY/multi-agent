"""Orchestrator — 任务编排器。

支持的编排模式：
- sequential : 顺序执行，前一步输出 → 后一步输入
- parallel   : 并行执行，同时分发到多个 Agent
- pipeline   : 数据管道，依次流经多个 Agent 变换
- debate     : 多轮辩论，互相可见历史发言
- consensus  : 投票共识，多个 Agent 投票后聚合
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .agent import Agent
from .bus import MessageBus
from .exceptions import AgentNotFoundError, PipelineError
from .llm import LLM, MockLLM
from .message import Message, MsgType
from .middleware import LoggingMiddleware, RetryMiddleware

logger = logging.getLogger("multi_agent.orchestrator")


class Orchestrator:
    """多 Agent 编排器。"""

    def __init__(self, llm: LLM | None = None, debug: bool = False):
        middlewares: list = []
        if debug:
            middlewares.append(LoggingMiddleware())
        middlewares.append(RetryMiddleware(max_retries=1))

        self.bus = MessageBus(middlewares=middlewares)
        self.llm: LLM = llm or MockLLM()
        self.agents: dict[str, Agent] = {}
        self._debug = debug

    async def __aenter__(self) -> Orchestrator:
        await self.setup_all()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.teardown_all()

    # ── Agent 管理 ──────────────────────────────────────

    def add_agent(self, agent: Agent) -> None:
        """注册 Agent（自动注入 LLM 和 Bus）。"""
        if not agent.llm or isinstance(agent.llm, MockLLM):
            agent.llm = self.llm
        agent.register(self.bus)
        self.agents[agent.name] = agent
        logger.info(f"Added: {agent}")

    def get(self, name: str) -> Agent:
        """获取 Agent，不存在则抛异常。"""
        agent = self.agents.get(name)
        if agent is None:
            raise AgentNotFoundError(name)
        return agent

    def get_or_none(self, name: str) -> Agent | None:
        """获取 Agent，不存在返回 None。"""
        return self.agents.get(name)

    async def setup_all(self) -> None:
        for agent in self.agents.values():
            await agent.setup()

    async def teardown_all(self) -> None:
        for agent in self.agents.values():
            await agent.teardown()
        for name in list(self.agents):
            self.bus.unsubscribe(name)

    # ── 编排模式 ────────────────────────────────────────

    async def sequential(self, steps: list[tuple[str, Any]], timeout: float = 30.0) -> list[Message]:
        """顺序执行：前一步的输出作为后一步的输入。"""
        results: list[Message] = []
        current: Any = None

        for agent_name, payload in steps:
            if current is not None:
                merged = self._merge_payload(payload, current)
            else:
                merged = payload

            msg = Message(src="orchestrator", dst=agent_name, payload=merged)
            resp = await self.bus.request(msg, timeout=timeout)

            if resp:
                results.append(resp)
                current = resp.payload
            else:
                logger.error(f"Sequential [{agent_name}] timeout")
                break

        return results

    async def parallel(self, tasks: list[tuple[str, Any]], timeout: float = 30.0) -> list[Message]:
        """并行执行：同时向多个 Agent 发送任务。失败的任务记录到日志但不中断其他任务。"""
        async def _send(agent_name: str, payload: Any) -> Message | None:
            msg = Message(src="orchestrator", dst=agent_name, payload=payload)
            return await self.bus.request(msg, timeout=timeout)

        results = await asyncio.gather(
            *[_send(n, p) for n, p in tasks],
            return_exceptions=True,
        )

        valid: list[Message] = []
        for i, r in enumerate(results):
            if isinstance(r, Message):
                valid.append(r)
            elif isinstance(r, Exception):
                logger.error(f"Parallel task [{tasks[i][0]}] failed: {r}")
        return valid

    async def pipeline(self, data: Any, agents: list[str], timeout: float = 30.0) -> Any:
        """管道：数据依次流经多个 Agent。任何阶段失败会抛 PipelineError。"""
        current = data
        for agent_name in agents:
            msg = Message(src="orchestrator", dst=agent_name, payload=current)
            try:
                resp = await self.bus.request(msg, timeout=timeout)
            except Exception as e:
                raise PipelineError(agent_name, e) from e
            if resp:
                current = resp.payload
            else:
                raise PipelineError(agent_name, TimeoutError(f"{agent_name} timeout"))
        return current

    async def debate(
        self,
        topic: str,
        agents: list[str],
        rounds: int = 3,
        timeout: float = 30.0,
        max_transcript_chars: int = 4000,
    ) -> list[list[Message]]:
        """辩论模式：多 Agent 就一个话题进行多轮讨论。

        Args:
            max_transcript_chars: 历史记录最大字符数，超出时截断早期内容。
        """
        all_rounds: list[list[Message]] = []
        transcript = [f"# 辩论话题\n{topic}\n"]

        for r in range(1, rounds + 1):
            logger.info(f"Debate round {r}/{rounds}")
            round_msgs: list[Message] = []
            transcript.append(f"\n## 第 {r} 轮\n")

            # 截断 transcript 防止无限增长
            full_text = "\n".join(transcript)
            if len(full_text) > max_transcript_chars:
                transcript = [f"# 辩论话题\n{topic}\n", f"\n...(前文已截断)...\n"]
                full_text = "\n".join(transcript)

            for agent_name in agents:
                prompt = f"{full_text}\n\n请给出你的第{r}轮观点。简洁有力，有理有据。"
                msg = Message(src="orchestrator", dst=agent_name, payload=prompt)
                resp = await self.bus.request(msg, timeout=timeout)

                if resp:
                    round_msgs.append(resp)
                    transcript.append(f"**{agent_name}**: {resp.payload}\n")

            all_rounds.append(round_msgs)

        return all_rounds

    async def consensus(
        self,
        question: str,
        agents: list[str],
        options: list[str] | None = None,
        timeout: float = 30.0,
    ) -> dict:
        """投票共识：多个 Agent 独立给出判断，然后聚合。"""
        async def _vote(agent_name: str) -> tuple[str, Any]:
            payload: dict[str, Any] = {"question": question}
            if options:
                payload["options"] = options
            msg = Message(src="orchestrator", dst=agent_name, payload=payload)
            resp = await self.bus.request(msg, timeout=timeout)
            return agent_name, (resp.payload if resp else None)

        results = await asyncio.gather(*[_vote(n) for n in agents])
        votes = {name: answer for name, answer in results if answer is not None}

        from collections import Counter
        answers = [str(v) for v in votes.values()]
        if answers:
            counter = Counter(answers)
            winner, count = counter.most_common(1)[0]
            agreement = count / len(answers)
        else:
            winner, agreement = None, 0.0

        return {"votes": votes, "winner": winner, "agreement": agreement}

    # ── 辅助 ────────────────────────────────────────────

    @staticmethod
    def _merge_payload(payload: Any, context: Any) -> Any:
        """合并当前 payload 和前一步的上下文。"""
        if isinstance(payload, dict) and isinstance(context, dict):
            return {**payload, "context": context}
        if isinstance(payload, str):
            return f"{payload}\n\n---\n前置上下文:\n{context}"
        return payload

    def summary(self) -> str:
        lines = [
            f"Orchestrator: {len(self.agents)} agents",
            f"Bus: {len(self.bus.history)} messages, metrics={self.bus.metrics}",
            "Agents:",
        ]
        for name, agent in self.agents.items():
            lines.append(f"  [{name}] {agent.role}")
        return "\n".join(lines)
