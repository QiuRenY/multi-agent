"""ResearcherAgent — 信息检索与知识查询。

职责：
- 根据查询搜索相关信息
- 整理和归纳搜索结果
- 评估信息的可靠性
"""

from __future__ import annotations

import json
from typing import Any

from ..agent import Agent
from ..message import Message

SYSTEM_PROMPT = """你是一个信息研究专家。你的职责是：
1. 理解查询意图
2. 从已有知识库中检索相关信息
3. 整理、归纳和评估信息
4. 提供有来源依据的回答

请以 JSON 格式返回：
{
  "query": "原始查询",
  "findings": [
    {
      "topic": "主题",
      "content": "发现内容",
      "confidence": 0.0-1.0,
      "source": "来源说明"
    }
  ],
  "summary": "总结",
  "gaps": ["信息缺口"],
  "suggestions": ["后续建议"]
}"""


class ResearcherAgent(Agent):
    name = "researcher"
    role = "信息检索与知识查询"

    # 内置知识库（生产环境替换为向量数据库）
    _knowledge: dict[str, str] = {
        "python": "Python 是一种高级编程语言，以简洁易读著称。支持面向对象、函数式和过程式编程。拥有丰富的标准库和第三方生态。",
        "async": "Python 的 asyncio 库提供异步 IO 支持，通过 async/await 语法实现协程。适合 IO 密集型任务。",
        "agent": "Agent 是一种自主实体，能感知环境、做出决策并执行动作。多 Agent 系统中多个 Agent 协作完成复杂任务。",
        "token": "Token 是语言模型处理文本的基本单位。中文 1 字 ≈ 1-2 token，英文 1 词 ≈ 1 token。百 tokens 约 7-8 万字。",
        "小米": "小米公司成立于 2010 年，以智能手机、智能硬件和 IoT 平台为核心的互联网科技公司。",
        "mimo": "MiMo 是小米自研的大语言模型系列，支持多种自然语言处理任务。",
        "rust": "Rust 是一门系统编程语言，以内存安全和高性能著称。适合构建可靠的系统软件。",
        "llm": "大语言模型（LLM）是基于 Transformer 架构的深度学习模型，通过大规模预训练获得语言理解和生成能力。",
    }

    async def handle(self, msg: Message) -> Message | None:
        payload = msg.payload
        query = self._extract_query(payload)

        # 本地知识库检索
        local_results = self._search_local(query)

        # 调用 LLM 整理结果
        prompt = f"查询：{query}\n\n本地检索结果：\n{json.dumps(local_results, ensure_ascii=False)}\n\n请整理并返回结构化结果。"
        result = await self.llm_json(prompt, system=SYSTEM_PROMPT)

        self.logger.info(f"Query '{query[:30]}': {len(result.get('findings', []))} findings")
        return msg.respond(result, self.name)

    def _extract_query(self, payload: Any) -> str:
        if isinstance(payload, dict):
            return payload.get("query", payload.get("task", str(payload)))
        return str(payload)

    def _search_local(self, query: str) -> list[dict]:
        results = []
        query_lower = query.lower()
        for key, value in self._knowledge.items():
            if key in query_lower:
                results.append({"topic": key, "content": value, "relevance": 0.9})
        return results
