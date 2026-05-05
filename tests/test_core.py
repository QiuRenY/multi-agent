"""核心模块测试 — 42 测试用例覆盖所有核心组件。"""

import asyncio
from typing import Any

import pytest

from multi_agent.message import Message, MsgType
from multi_agent.bus import MessageBus
from multi_agent.agent import Agent
from multi_agent.orchestrator import Orchestrator
from multi_agent.memory import WorkingMemory, LongTermMemory
from multi_agent.middleware import MetricsMiddleware, RetryMiddleware
from multi_agent.exceptions import AgentNotFoundError, BusNotRegisteredError
from tests.conftest import EchoAgent, UpperAgent, SlowAgent, ErrorAgent


# ═══════════════════════════════════════════════════════
# Message
# ═══════════════════════════════════════════════════════

class TestMessage:
    def test_create_defaults(self):
        msg = Message(src="a", dst="b", payload="hello")
        assert msg.src == "a" and msg.dst == "b" and msg.payload == "hello"
        assert msg.type == MsgType.REQUEST
        assert len(msg.id) == 12 and len(msg.trace_id) == 8

    def test_immutable(self):
        msg = Message(src="a", dst="b", payload="x")
        with pytest.raises(AttributeError):
            msg.src = "z"  # type: ignore

    def test_respond(self):
        msg = Message(src="a", dst="b", payload="q")
        resp = msg.respond("ans", "b")
        assert resp.src == "b" and resp.dst == "a"
        assert resp.payload == "ans"
        assert resp.type == MsgType.RESPONSE
        assert resp.reply_to == msg.id
        assert resp.trace_id == msg.trace_id

    def test_error_reply(self):
        msg = Message(src="a", dst="b", payload="q")
        err = msg.error("boom", "b")
        assert err.type == MsgType.ERROR and err.payload == "boom"

    def test_event_factory(self):
        msg = Message.event("a", "*", "ping")
        assert msg.type == MsgType.EVENT and msg.is_broadcast

    def test_is_broadcast(self):
        assert Message(src="a", dst="*", payload="x").is_broadcast
        assert not Message(src="a", dst="b", payload="x").is_broadcast

    def test_is_request_response(self):
        req = Message(src="a", dst="b", payload="q")
        assert req.is_request and not req.is_response
        resp = req.respond("a", "b")
        assert resp.is_response and not resp.is_request
        assert req.error("e", "b").is_response

    def test_repr(self):
        assert "a→b" in repr(Message(src="a", dst="b", payload="hi"))


# ═══════════════════════════════════════════════════════
# MessageBus
# ═══════════════════════════════════════════════════════

class TestMessageBus:
    @pytest.mark.asyncio
    async def test_point_to_point(self):
        bus = MessageBus()
        bus.subscribe("w", EchoAgent().handle)
        r = await bus.send(Message(src="c", dst="w", payload="hi"))
        assert r is not None and r.payload == "echo: hi"

    @pytest.mark.asyncio
    async def test_request_response(self):
        bus = MessageBus()
        bus.subscribe("w", EchoAgent().handle)
        r = await bus.request(Message(src="c", dst="w", payload="task"), timeout=5)
        assert r is not None and r.payload == "echo: task" and r.type == MsgType.RESPONSE

    @pytest.mark.asyncio
    async def test_request_timeout(self):
        bus = MessageBus(middlewares=[])
        bus.subscribe("slow", SlowAgent(delay=5).handle)
        r = await bus.request(Message(src="c", dst="slow", payload="x"), timeout=0.05)
        assert r is None

    @pytest.mark.asyncio
    async def test_request_handler_error_returns_error_msg(self):
        """Request 路径 handler 异常 → 返回 error Message（不丢失）。"""
        bus = MessageBus(middlewares=[])
        bus.subscribe("err", ErrorAgent().handle)
        r = await bus.request(Message(src="c", dst="err", payload="x"), timeout=5)
        assert r is not None and r.type == MsgType.ERROR
        assert "intentional error" in str(r.payload)

    @pytest.mark.asyncio
    async def test_broadcast(self):
        bus = MessageBus()
        received: list[str] = []
        bus.subscribe("a", lambda m: (received.append("a"), None)[1])
        bus.subscribe("b", lambda m: (received.append("b"), None)[1])
        await bus.send(Message.event("s", "*", "ping"))
        assert received == ["a", "b"]

    @pytest.mark.asyncio
    async def test_no_handler(self):
        bus = MessageBus()
        assert await bus.send(Message(src="a", dst="ghost", payload="x")) is None

    @pytest.mark.asyncio
    async def test_metrics(self):
        bus = MessageBus()
        bus.subscribe("w", EchoAgent().handle)
        await bus.send(Message(src="a", dst="w", payload="1"))
        await bus.send(Message(src="a", dst="w", payload="2"))
        assert bus.metrics["sent"] == 2

    @pytest.mark.asyncio
    async def test_history(self):
        bus = MessageBus()
        bus.subscribe("w", EchoAgent().handle)
        await bus.send(Message(src="a", dst="w", payload="1"))
        await bus.send(Message(src="a", dst="w", payload="2"))
        assert len(bus.history) >= 2

    @pytest.mark.asyncio
    async def test_retry_on_send_path(self):
        """RetryMiddleware 在普通 send 路径上重试 handler 异常。"""
        call_count = 0

        async def flaky(msg):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise RuntimeError("transient")
            return msg.respond("ok", "flaky")

        bus = MessageBus(middlewares=[RetryMiddleware(max_retries=2, delay=0.01)])
        bus.subscribe("flaky", flaky)

        # 用 send（非 request）让 retry middleware 直接看到异常
        result = await bus.send(Message(src="c", dst="flaky", payload="x"))
        assert result is not None and result.payload == "ok"
        assert call_count == 2


# ═══════════════════════════════════════════════════════
# Agent
# ═══════════════════════════════════════════════════════

class TestAgent:
    @pytest.mark.asyncio
    async def test_lifecycle(self):
        agent = EchoAgent()
        bus = MessageBus()
        agent.register(bus)
        assert agent.bus is bus
        await agent.setup()
        assert agent._setup_done
        await agent.teardown()
        assert not agent._setup_done

    @pytest.mark.asyncio
    async def test_context_manager(self):
        agent = EchoAgent()
        agent.register(MessageBus())
        async with agent:
            assert agent._setup_done
        assert not agent._setup_done

    @pytest.mark.asyncio
    async def test_handle(self):
        bus = MessageBus()
        EchoAgent().register(bus)
        r = await bus.request(Message(src="c", dst="echo", payload="yo"), timeout=5)
        assert r is not None and r.payload == "echo: yo"

    @pytest.mark.asyncio
    async def test_error_handling(self):
        """ErrorAgent 通过 request 路径返回 error Message。"""
        bus = MessageBus(middlewares=[])
        ErrorAgent().register(bus)
        r = await bus.request(Message(src="c", dst="error", payload="x"), timeout=5)
        assert r is not None and r.type == MsgType.ERROR

    @pytest.mark.asyncio
    async def test_ask(self):
        bus = MessageBus()
        UpperAgent().register(bus)
        agent = EchoAgent()
        agent.register(bus)
        r = await agent.ask("upper", "hello")
        assert r is not None and r.payload == "HELLO"

    @pytest.mark.asyncio
    async def test_ask_unregistered(self):
        with pytest.raises(BusNotRegisteredError):
            await EchoAgent().ask("anyone", "hi")

    @pytest.mark.asyncio
    async def test_memory_recorded(self):
        bus = MessageBus()
        agent = EchoAgent()
        agent.register(bus)
        await bus.request(Message(src="c", dst="echo", payload="test"), timeout=5)
        ctx = agent.memory.get_messages()
        assert any(m["role"] == "user" for m in ctx)
        assert any(m["role"] == "assistant" for m in ctx)


# ═══════════════════════════════════════════════════════
# Memory
# ═══════════════════════════════════════════════════════

class TestWorkingMemory:
    def test_add_and_get(self):
        mem = WorkingMemory(max_entries=5)
        mem.add("a", role="user")
        mem.add("b", role="assistant")
        assert len(mem) == 2 and mem.get_context()[0].content == "a"

    def test_eviction(self):
        mem = WorkingMemory(max_entries=3)
        for i in range(5):
            mem.add(f"m{i}", role="user")
        assert len(mem) == 3 and mem.get_context()[0].content == "m2"

    def test_get_messages(self):
        mem = WorkingMemory()
        mem.add("hi", role="user")
        mem.add("yo", role="assistant")
        assert mem.get_messages() == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]

    def test_clear(self):
        mem = WorkingMemory()
        mem.add("x", role="user")
        mem.clear()
        assert len(mem) == 0


class TestLongTermMemory:
    def test_store_recall(self, tmp_path):
        mem = LongTermMemory(tmp_path / "m.jsonl")
        mem.store("Python is great", importance=0.8)
        mem.store("Rust is fast", importance=0.6)
        r = mem.recall("Python")
        assert len(r) >= 1 and "Python" in str(r[0].content)

    def test_persistence(self, tmp_path):
        p = tmp_path / "m.jsonl"
        LongTermMemory(p).store("fact", importance=0.9)
        assert len(LongTermMemory(p)) == 1

    def test_prune(self, tmp_path):
        mem = LongTermMemory(tmp_path / "m.jsonl")
        for i in range(10):
            mem.store(f"e{i}", importance=i * 0.1)
        mem.prune(max_entries=3)
        assert len(mem) == 3


# ═══════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════

class TestOrchestrator:
    def test_add_get(self):
        orch = Orchestrator()
        a = EchoAgent()
        orch.add_agent(a)
        assert orch.get("echo") is a

    def test_get_not_found(self):
        with pytest.raises(AgentNotFoundError):
            Orchestrator().get("ghost")

    def test_get_or_none(self):
        assert Orchestrator().get_or_none("ghost") is None

    @pytest.mark.asyncio
    async def test_context_manager(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        async with orch:
            assert orch.get("echo")._setup_done

    @pytest.mark.asyncio
    async def test_sequential(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        async with orch:
            r = await orch.sequential([("echo", "a"), ("echo", "b")])
            assert len(r) == 2
            assert r[0].payload == "echo: a"
            assert "echo: a" in str(r[1].payload)

    @pytest.mark.asyncio
    async def test_parallel(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        async with orch:
            r = await orch.parallel([("echo", "x"), ("echo", "y")])
            assert len(r) == 2

    @pytest.mark.asyncio
    async def test_parallel_partial_failure(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        orch.add_agent(ErrorAgent())
        async with orch:
            r = await orch.parallel([("echo", "ok"), ("error", "fail")])
            # error agent 返回 error Message，parallel 收集所有非异常结果
            assert len(r) == 2
            assert any(m.type == MsgType.ERROR for m in r)

    @pytest.mark.asyncio
    async def test_pipeline(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        async with orch:
            assert await orch.pipeline("d", ["echo", "echo"]) == "echo: echo: d"

    @pytest.mark.asyncio
    async def test_pipeline_error_propagates(self):
        """Pipeline 中 handler 异常 → error Message payload 作为结果。"""
        orch = Orchestrator()
        orch.add_agent(ErrorAgent())
        async with orch:
            result = await orch.pipeline("d", ["error"])
            # request 路径返回 error Message，pipeline 提取其 payload
            assert "intentional error" in str(result)

    @pytest.mark.asyncio
    async def test_consensus(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        orch.add_agent(UpperAgent())
        async with orch:
            r = await orch.consensus("q?", ["echo", "upper"])
            assert "votes" in r and r["agreement"] >= 0

    def test_summary(self):
        orch = Orchestrator()
        orch.add_agent(EchoAgent())
        assert "echo" in orch.summary()
