"""共享测试 fixtures。"""

import pytest
from multi_agent.bus import MessageBus
from multi_agent.message import Message
from multi_agent.agent import Agent
from multi_agent.llm import MockLLM


class EchoAgent(Agent):
    """测试用 Agent：原样回显 payload。"""
    name = "echo"
    role = "test echo"

    async def handle(self, msg: Message) -> Message | None:
        return msg.respond(f"echo: {msg.payload}", self.name)


class UpperAgent(Agent):
    """测试用 Agent：将 payload 转大写。"""
    name = "upper"
    role = "test upper"

    async def handle(self, msg: Message) -> Message | None:
        text = str(msg.payload).upper()
        return msg.respond(text, self.name)


class SlowAgent(Agent):
    """测试用 Agent：延迟响应（用于超时测试）。"""
    name = "slow"
    role = "test slow"

    def __init__(self, delay: float = 5.0):
        super().__init__()
        self.delay = delay

    async def handle(self, msg: Message) -> Message | None:
        import asyncio
        await asyncio.sleep(self.delay)
        return msg.respond("done", self.name)


class ErrorAgent(Agent):
    """测试用 Agent：总是抛异常。"""
    name = "error"
    role = "test error"

    async def handle(self, msg: Message) -> Message | None:
        raise ValueError("intentional error")


@pytest.fixture
def bus():
    return MessageBus()


@pytest.fixture
def echo_agent():
    return EchoAgent()


@pytest.fixture
def upper_agent():
    return UpperAgent()


@pytest.fixture
def mock_llm():
    return MockLLM()
