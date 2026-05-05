"""ReviewerAgent — 质量审查与反馈。

职责：
- 审查代码质量
- 评估方案合理性
- 提供改进建议
"""

from __future__ import annotations

import json
from typing import Any

from ..agent import Agent
from ..message import Message

SYSTEM_PROMPT = """你是一个质量审查专家。你的职责是：
1. 审查代码/方案的质量
2. 发现潜在问题和风险
3. 提供具体的改进建议
4. 给出客观的评分

请以 JSON 格式返回：
{
  "score": 0-100,
  "rating": "优秀/良好/及格/不及格",
  "passed": true/false,
  "strengths": ["优点列表"],
  "issues": [
    {"severity": "high/medium/low", "description": "问题描述"}
  ],
  "suggestions": ["改进建议"],
  "summary": "总体评价"
}"""


class ReviewerAgent(Agent):
    name = "reviewer"
    role = "质量审查与反馈"

    async def handle(self, msg: Message) -> Message | None:
        payload = msg.payload

        # 提取待审查内容
        if isinstance(payload, dict):
            content = payload.get("code", payload.get("content", payload.get("plan", "")))
            review_type = payload.get("type", "general")
        else:
            content = str(payload)
            review_type = "general"

        # 调用 LLM 审查
        prompt = f"请审查以下 {review_type} 内容的质量：\n\n{content}"
        result = await self.llm_json(prompt, system=SYSTEM_PROMPT)

        self.logger.info(f"Review: score={result.get('score')}, passed={result.get('passed')}")
        return msg.respond(result, self.name)
