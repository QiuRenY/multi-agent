"""内置演示 — 展示所有编排模式。"""

from __future__ import annotations

import json
import sys

from .orchestrator import Orchestrator


async def run_demo(orch: Orchestrator) -> None:
    """运行完整演示。"""
    await orch.setup_all()

    print("\n" + "=" * 60)
    print("Multi-Agent Collaboration Framework - Demo")
    print("=" * 60)
    print(orch.summary())

    # ── Demo 1: Sequential ──────────────────────────────
    print("\n" + "-" * 60)
    print("[1] Sequential: Planner -> Coder -> Reviewer")
    print("-" * 60)

    results = await orch.sequential([
        ("planner", "实现一个 Python 快速排序"),
        ("coder", "根据计划生成代码"),
        ("reviewer", "审查代码质量"),
    ])

    for i, r in enumerate(results, 1):
        summary = _extract_summary(r.payload)
        print(f"  Step {i} [{r.src}]: {summary}")

    # ── Demo 2: Parallel ────────────────────────────────
    print("\n" + "-" * 60)
    print("[2] Parallel: 同时查询多个主题")
    print("-" * 60)

    results = await orch.parallel([
        ("researcher", "Python 异步编程"),
        ("researcher", "Rust 语言特点"),
        ("coder", "实现二分搜索"),
    ])

    for r in results:
        summary = _extract_summary(r.payload)
        print(f"  [{r.src}]: {summary}")

    # ── Demo 3: Debate ──────────────────────────────────
    print("\n" + "-" * 60)
    print("[3] Debate: Python vs Rust for data pipeline")
    print("-" * 60)

    rounds = await orch.debate(
        topic="构建大规模数据处理 pipeline，Python 和 Rust 哪个更合适？",
        agents=["researcher", "coder", "reviewer"],
        rounds=2,
    )

    for i, msgs in enumerate(rounds, 1):
        print(f"  Round {i}:")
        for m in msgs:
            summary = _extract_summary(m.payload)
            print(f"    [{m.src}]: {summary}")

    # ── Demo 4: Pipeline ────────────────────────────────
    print("\n" + "-" * 60)
    print("[4] Pipeline: Research -> Plan -> Code -> Review -> Summarize")
    print("-" * 60)

    result = await orch.pipeline(
        data="设计一个 token 计数器，支持中英文混合文本",
        agents=["researcher", "planner", "coder", "reviewer", "summarizer"],
    )

    print(f"  Final: {_extract_summary(result)}")

    # ── Summary ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print(orch.summary())
    print("=" * 60)

    await orch.teardown_all()
    print("\nDone!")


def _extract_summary(payload) -> str:
    """从 payload 中提取摘要文本。"""
    if isinstance(payload, dict):
        for key in ("one_liner", "summary", "description", "understood", "content"):
            if key in payload:
                val = payload[key]
                return str(val)[:100] if val else ""
        return str(payload)[:100]
    return str(payload)[:100]
