"""PlannerAgent — 需求分析与任务拆解。

职责：
- 接收自然语言需求，输出结构化执行计划
- 识别依赖关系，建议并行/串行执行
- 评估复杂度和风险
"""

from __future__ import annotations

import json
from typing import Any

from ..agent import Agent
from ..message import Message

SYSTEM_PROMPT = """你是一个任务规划专家。你的职责是：
1. 分析用户需求，理解意图
2. 将复杂任务拆解为可执行的子任务
3. 为每个子任务分配合适的执行角色
4. 识别任务间的依赖关系

可用的执行角色：
- researcher: 信息检索、知识查询、数据收集
- coder: 代码生成、脚本编写、技术实现
- reviewer: 质量审查、代码检查、结果验证
- summarizer: 信息总结、报告生成

请以 JSON 格式输出计划：
{
  "understood": "对需求的理解",
  "complexity": "low/medium/high",
  "subtasks": [
    {
      "id": 1,
      "title": "子任务标题",
      "description": "详细描述",
      "assigned_to": "agent_name",
      "depends_on": [],
      "priority": "high/medium/low"
    }
  ],
  "risks": ["潜在风险"],
  "notes": "补充说明"
}"""


class PlannerAgent(Agent):
    name = "planner"
    role = "需求分析与任务拆解"

    async def handle(self, msg: Message) -> Message | None:
        payload = msg.payload

        # 结构化输入
        if isinstance(payload, dict):
            task = payload.get("task", payload.get("description", json.dumps(payload, ensure_ascii=False)))
        else:
            task = str(payload)

        # 调用 LLM 做规划
        prompt = f"请分析以下需求并制定执行计划：\n\n{task}"
        plan = await self.llm_json(prompt, system=SYSTEM_PROMPT)

        self.logger.info(f"Planned {len(plan.get('subtasks', []))} subtasks")
        return msg.respond(plan, self.name)
