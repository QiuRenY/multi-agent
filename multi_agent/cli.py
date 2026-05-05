"""CLI 入口 — 交互式多 Agent 演示。

支持：
- 交互式命令行（带颜色输出）
- Demo 模式
- 接入任意 OpenAI 兼容 API
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from typing import Any

from .llm import LLM, MockLLM, OpenAICompatible
from .orchestrator import Orchestrator
from .agents import PlannerAgent, ResearcherAgent, CoderAgent, ReviewerAgent, SummarizerAgent


# ── 颜色输出 ────────────────────────────────────────────

class C:
    """ANSI 颜色码（Windows 10+ 终端支持）。"""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"

    @staticmethod
    def init() -> None:
        """启用 Windows 终端 ANSI 支持。"""
        if sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
            except Exception:
                # 回退：去掉颜色码
                for attr in ("RESET", "BOLD", "DIM", "RED", "GREEN", "YELLOW", "BLUE", "MAGENTA", "CYAN"):
                    setattr(C, attr, "")


def _format_payload(payload: Any, max_len: int = 300) -> str:
    """格式化 payload 用于显示。"""
    if isinstance(payload, dict):
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        text = str(payload)

    if len(text) > max_len:
        text = text[:max_len] + "..."
    return text


def _extract_summary(payload: Any) -> str:
    """从 payload 提取摘要。"""
    if isinstance(payload, dict):
        for key in ("one_liner", "summary", "description", "understood", "content", "result"):
            if key in payload and payload[key]:
                return str(payload[key])[:120]
        return str(payload)[:120]
    return str(payload)[:120]


# ── 日志 ────────────────────────────────────────────────

def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        f"{C.DIM}%(asctime)s [{C.CYAN}%(name)s{C.DIM}]{C.RESET} %(message)s",
        datefmt="%H:%M:%S",
    ))
    logging.root.handlers = [handler]
    logging.root.setLevel(level)


# ── 构建 ────────────────────────────────────────────────

def build_orchestrator(llm: LLM | None = None, debug: bool = False) -> Orchestrator:
    """构建包含所有内置 Agent 的编排器。"""
    orch = Orchestrator(llm=llm, debug=debug)
    orch.add_agent(PlannerAgent())
    orch.add_agent(ResearcherAgent())
    orch.add_agent(CoderAgent())
    orch.add_agent(ReviewerAgent())
    orch.add_agent(SummarizerAgent())
    return orch


# ── 交互式命令 ──────────────────────────────────────────

COMMANDS = {
    "plan":      ("planner",     "需求分析 & 任务拆解"),
    "research":  ("researcher",  "信息检索 & 知识查询"),
    "code":      ("coder",       "代码生成 & 技术实现"),
    "review":    ("reviewer",    "质量审查 & 反馈"),
    "summarize": ("summarizer",  "信息总结 & 报告生成"),
    "debate":    (None,          "多 Agent 辩论"),
    "pipeline":  (None,          "多 Agent 管道"),
    "status":    (None,          "系统状态"),
    "help":      (None,          "显示帮助"),
    "quit":      (None,          "退出"),
}


def print_help() -> None:
    print(f"\n{C.BOLD}Commands:{C.RESET}")
    for cmd, (agent, desc) in COMMANDS.items():
        agent_tag = f" {C.DIM}[{agent}]{C.RESET}" if agent else ""
        print(f"  {C.GREEN}{cmd:<12}{C.RESET}{agent_tag} {desc}")
    print()


async def handle_command(orch: Orchestrator, cmd: str, arg: str) -> None:
    """处理一条命令。"""
    # 单 Agent 命令
    if cmd in ("plan", "research", "code", "review", "summarize"):
        agent_name = COMMANDS[cmd][0]
        agent = orch.get_or_none(agent_name)
        if not agent:
            print(f"{C.RED}Agent '{agent_name}' not found{C.RESET}")
            return

        print(f"{C.DIM}→ {agent_name} processing...{C.RESET}")
        resp = await agent.ask(agent_name, arg, timeout=30)

        if resp:
            print(f"\n{C.CYAN}[{agent_name}]{C.RESET}")
            print(_format_payload(resp.payload, max_len=800))
        else:
            print(f"{C.RED}[timeout]{C.RESET}")

    # 多 Agent 命令
    elif cmd == "debate":
        print(f"{C.DIM}→ debate: researcher, coder, reviewer{C.RESET}")
        rounds = await orch.debate(arg, ["researcher", "coder", "reviewer"], rounds=2, timeout=30)
        for i, msgs in enumerate(rounds, 1):
            print(f"\n{C.YELLOW}--- Round {i} ---{C.RESET}")
            for m in msgs:
                print(f"  {C.CYAN}[{m.src}]{C.RESET} {_extract_summary(m.payload)}")

    elif cmd == "pipeline":
        agents = ["researcher", "planner", "coder", "reviewer", "summarizer"]
        print(f"{C.DIM}→ pipeline: {' → '.join(agents)}{C.RESET}")
        result = await orch.pipeline(arg, agents, timeout=30)
        print(f"\n{C.GREEN}[result]{C.RESET} {_extract_summary(result)}")

    elif cmd == "status":
        print(f"\n{orch.summary()}")
        print(f"Bus metrics: {orch.bus.metrics}")

    elif cmd == "help":
        print_help()

    else:
        print(f"{C.RED}Unknown command: {cmd}{C.RESET}")


async def interactive_loop(orch: Orchestrator) -> None:
    """交互式命令行。"""
    await orch.setup_all()

    print(f"\n{C.BOLD}{'=' * 50}")
    print(f"  Multi-Agent Interactive Mode")
    print(f"{'=' * 50}{C.RESET}")
    print(f"{C.DIM}Type 'help' for commands, 'quit' to exit{C.RESET}\n")

    while True:
        try:
            line = input(f"{C.GREEN}>{C.RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        parts = line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("quit", "exit", "q"):
            break

        if cmd not in COMMANDS:
            # 未知命令 → 当作发给 planner 的自然语言
            arg = line
            cmd = "plan"

        try:
            await handle_command(orch, cmd, arg)
        except Exception as e:
            print(f"{C.RED}Error: {e}{C.RESET}")

    await orch.teardown_all()
    print(f"{C.DIM}Bye!{C.RESET}")


# ── 入口 ────────────────────────────────────────────────

def main() -> None:
    C.init()

    parser = argparse.ArgumentParser(
        prog="multi-agent",
        description="Multi-Agent Collaboration Framework",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    parser.add_argument("--demo", action="store_true", help="运行内置演示")
    parser.add_argument("--api-key", default="", help="OpenAI 兼容 API key")
    parser.add_argument("--base-url", default="", help="API base URL")
    parser.add_argument("--model", default="gpt-4o-mini", help="模型名称")
    args = parser.parse_args()

    setup_logging(args.verbose)

    llm: LLM | None = None
    if args.api_key or args.base_url:
        llm = OpenAICompatible(
            api_key=args.api_key,
            base_url=args.base_url or "https://api.openai.com/v1",
            default_model=args.model,
        )

    orch = build_orchestrator(llm=llm, debug=args.verbose)

    if args.demo:
        from .demo import run_demo
        asyncio.run(run_demo(orch))
    else:
        asyncio.run(interactive_loop(orch))


if __name__ == "__main__":
    main()
