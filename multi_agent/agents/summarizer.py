"""SummarizerAgent — 信息总结与报告生成。

职责：
- 将长文本/结构化数据压缩为摘要
- 生成不同粒度的总结（摘要/要点/一句话）
- 支持多文档汇总
"""

from __future__ import annotations

import json
from typing import Any

from ..agent import Agent
from ..message import Message

SYSTEM_PROMPT = """你是一个信息总结专家。你的职责是：
1. 提取关键信息
2. 去除冗余和噪声
3. 按重要性排序
4. 生成清晰简洁的总结

请以 JSON 格式返回：
{
  "one_liner": "一句话总结",
  "key_points": ["要点1", "要点2", ...],
  "details": "详细摘要",
  "word_count_original": 0,
  "word_count_summary": 0,
  "compression_ratio": 0.0
}"""


class SummarizerAgent(Agent):
    name = "summarizer"
    role = "信息总结与报告生成"

    async def handle(self, msg: Message) -> Message | None:
        payload = msg.payload

        # 提取内容
        if isinstance(payload, dict):
            content = payload.get("content", payload.get("text", json.dumps(payload, ensure_ascii=False)))
            style = payload.get("style", "detailed")  # detailed / brief / one_liner
        else:
            content = str(payload)
            style = "detailed"

        # 调用 LLM 总结
        prompt = f"请总结以下内容（风格：{style}）：\n\n{content}"
        result = await self.llm_json(prompt, system=SYSTEM_PROMPT)

        self.logger.info(f"Summarized: {result.get('compression_ratio', 0):.0%} compression")
        return msg.respond(result, self.name)
