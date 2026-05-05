# Multi-Agent Collaboration Framework

轻量级多 Agent 协作框架，纯 Python 实现，零外部依赖。

## 架构

```
Orchestrator (编排器)
├── PlannerAgent     需求分析 & 任务拆解
├── ResearcherAgent  信息检索 & 知识查询
├── CoderAgent       代码生成 & 技术实现
├── ReviewerAgent    质量审查 & 反馈
└── SummarizerAgent  信息总结 & 报告生成
         │
    MessageBus (异步消息总线 + 中间件管线)
```

## 核心设计

| 模块 | 职责 |
|------|------|
| `message.py` | 不可变消息对象，支持链式 reply 和链路追踪 |
| `bus.py` | 异步消息总线，支持点对点/广播/请求-响应 |
| `middleware.py` | 中间件管线（日志/重试/指标） |
| `memory.py` | 工作记忆（滑动窗口）+ 长期记忆（JSONL 持久化） |
| `llm.py` | LLM 抽象层（Mock / OpenAI 兼容 API） |
| `agent.py` | Agent 基类，统一生命周期和消息处理 |
| `orchestrator.py` | 5 种编排模式 |

## 编排模式

- **Sequential** — 顺序执行，前一步输出 → 后一步输入
- **Parallel** — 并行分发，同时向多个 Agent 发送任务
- **Pipeline** — 数据管道，依次流经多个 Agent 变换
- **Debate** — 多轮辩论，互相可见历史发言
- **Consensus** — 投票共识，独立判断后聚合

## 快速开始

```bash
# 演示模式（使用 Mock LLM）
uv run python -m multi_agent.cli --demo

# 交互模式
uv run python -m multi_agent.cli

# 接入真实 LLM
uv run python -m multi_agent.cli --api-key sk-xxx --base-url https://api.openai.com/v1 --model gpt-4o-mini

# 详细日志
uv run python -m multi_agent.cli --demo -v
```

## 自定义 Agent

```python
from multi_agent import Agent, Message

class MyAgent(Agent):
    name = "my_agent"
    role = "自定义角色"

    async def handle(self, msg: Message) -> Message | None:
        # 使用 LLM
        result = await self.llm_chat(f"处理: {msg.payload}", system="你是一个专家")
        return msg.respond({"result": result}, self.name)
```

## 接入 MiMo / 其他模型

```python
from multi_agent.llm import OpenAICompatible

llm = OpenAICompatible(
    api_key="your-key",
    base_url="https://api.mimo.xiaomi.com/v1",  # MiMo API
    default_model="mimo-v2-pro",
)

orch = Orchestrator(llm=llm)
```
