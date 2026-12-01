from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from rich.console import Console
from rich.text import Text


@dataclass(slots=True, frozen=True)
class TraceEvent:
    """一条结构化教学日志。

    dataclass 会根据字段自动生成初始化方法；``frozen=True`` 表示事件创建后不可
    修改，避免下游渲染器意外改变业务侧已经记录的事实。
    """

    run_id: str
    name: str
    fields: dict[str, Any] = field(default_factory=dict)


ColorMode = Literal["auto", "always", "never"]


class LearningTraceRenderer:
    """把 DeepRAG 领域事件渲染成带颜色、可按 run_id 串联的学习轨迹。"""

    _styles = {
        "config": ("⚙", "blue"),
        "parse": ("📄", "cyan"),
        "chunk": ("✂", "bright_cyan"),
        "embedding": ("◈", "magenta"),
        "milvus": ("▣", "bright_blue"),
        "retrieval": ("⌕", "yellow"),
        "query": ("?", "bright_cyan"),
        "fusion": ("⊕", "bright_yellow"),
        "rerank": ("⇅", "bright_green"),
        "strategy": ("◆", "blue"),
        "agent": ("◎", "bright_blue"),
        "evidence": ("＋", "bright_green"),
        "generation": ("🤖", "bright_magenta"),
        "evaluation": ("✓", "green"),
        "pipeline": ("▶", "white"),
    }

    def __init__(self, *, color: ColorMode = "auto", console: Console | None = None) -> None:
        if color not in {"auto", "always", "never"}:
            raise ValueError(f"unsupported color mode: {color}")
        # 日志写 stderr，最终 JSON 写 stdout。这样既适合人在终端学习，也不会破坏
        # `deeprag query | jq` 之类只消费标准输出的脚本。
        self.console = console or Console(
            stderr=True,
            force_terminal=True if color == "always" else None,
            no_color=True if color == "never" else False if color == "always" else None,
            highlight=False,
            soft_wrap=True,
        )

    def __call__(self, event: TraceEvent) -> None:
        domain = event.name.split(".", 1)[0]
        icon, style = self._styles.get(domain, ("•", "white"))
        if event.name.endswith(("error", "failed")) or event.fields.get("status") == "failed":
            icon, style = "✗", "red"
        elif event.name.endswith(("finish", "ready")):
            icon, style = "✓", "green"

        line = Text()
        line.append(f"{icon} {event.name:<24}", style=f"bold {style}")
        line.append(json.dumps(event.fields, ensure_ascii=False, default=str))
        line.append("  ")
        line.append(f"run={event.run_id}", style="dim")
        self.console.print(line)
