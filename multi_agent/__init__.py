"""Multi-Agent Collaboration Framework."""

from .agent import Agent
from .bus import MessageBus
from .exceptions import (
    AgentNotFoundError,
    BusNotRegisteredError,
    HandlerError,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    MultiAgentError,
    PipelineError,
    RequestTimeoutError,
)
from .llm import LLM, LLMResponse, MockLLM, OpenAICompatible
from .memory import LongTermMemory, WorkingMemory
from .message import Message, MsgType
from .orchestrator import Orchestrator

__version__ = "0.2.0"
__all__ = [
    # Core
    "Agent", "MessageBus", "Message", "MsgType", "Orchestrator",
    # LLM
    "LLM", "LLMResponse", "MockLLM", "OpenAICompatible",
    # Memory
    "WorkingMemory", "LongTermMemory",
    # Exceptions
    "MultiAgentError", "AgentNotFoundError", "BusNotRegisteredError",
    "RequestTimeoutError", "HandlerError", "PipelineError",
    "LLMError", "LLMAuthError", "LLMRateLimitError",
]
