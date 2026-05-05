"""CoderAgent — 代码生成与执行。

职责：
- 根据需求生成代码
- 代码审查和优化建议
- 支持多种编程语言
"""

from __future__ import annotations

import json
from typing import Any

from ..agent import Agent
from ..message import Message

SYSTEM_PROMPT = """你是一个资深软件工程师。你的职责是：
1. 理解代码需求
2. 生成高质量、可运行的代码
3. 添加必要的注释和文档
4. 考虑边界情况和错误处理

请以 JSON 格式返回：
{
  "language": "python",
  "description": "代码功能描述",
  "code": "完整代码",
  "explanation": "实现思路说明",
  "dependencies": ["依赖包列表"],
  "usage": "使用示例",
  "edge_cases": ["边界情况说明"]
}"""


class CoderAgent(Agent):
    name = "coder"
    role = "代码生成与技术实现"

    async def handle(self, msg: Message) -> Message | None:
        payload = msg.payload

        # 提取需求
        if isinstance(payload, dict):
            task = payload.get("task", payload.get("description", ""))
            context = payload.get("context", "")
            language = payload.get("language", "python")
        else:
            task = str(payload)
            context = ""
            language = "python"

        # 调用 LLM 生成代码
        prompt = f"请为以下需求生成 {language} 代码：\n\n需求：{task}"
        if context:
            prompt += f"\n\n上下文：\n{context}"

        result = await self.llm_json(prompt, system=SYSTEM_PROMPT)

        self.logger.info(f"Generated {result.get('language', '?')} code for: {task[:40]}...")
        return msg.respond(result, self.name)
