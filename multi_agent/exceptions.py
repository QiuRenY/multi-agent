"""自定义异常 — 统一错误处理。"""


class MultiAgentError(Exception):
    """框架基础异常。"""


class AgentNotFoundError(MultiAgentError):
    """Agent 不存在。"""

    def __init__(self, name: str):
        super().__init__(f"Agent '{name}' not found")
        self.agent_name = name


class BusNotRegisteredError(MultiAgentError):
    """Agent 未注册到 Bus。"""

    def __init__(self, agent_name: str):
        super().__init__(f"Agent '{agent_name}' not registered to a bus")
        self.agent_name = agent_name


class RequestTimeoutError(MultiAgentError):
    """请求超时。"""

    def __init__(self, msg_id: str, timeout: float):
        super().__init__(f"Request {msg_id} timed out after {timeout}s")
        self.msg_id = msg_id
        self.timeout = timeout


class HandlerError(MultiAgentError):
    """Handler 执行异常。"""

    def __init__(self, agent_name: str, cause: Exception):
        super().__init__(f"Handler error in '{agent_name}': {cause}")
        self.agent_name = agent_name
        self.__cause__ = cause


class LLMError(MultiAgentError):
    """LLM 调用异常。"""


class LLMAuthError(LLMError):
    """LLM 认证失败。"""


class LLMRateLimitError(LLMError):
    """LLM 限流。"""

    def __init__(self, retry_after: float | None = None):
        super().__init__(f"Rate limited (retry after {retry_after}s)")
        self.retry_after = retry_after


class PipelineError(MultiAgentError):
    """编排管线执行异常。"""

    def __init__(self, stage: str, cause: Exception):
        super().__init__(f"Pipeline error at stage '{stage}': {cause}")
        self.stage = stage
        self.__cause__ = cause
