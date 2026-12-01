from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """解析后的完整文档；metadata 保存来源、标题和格式等扩展字段。"""

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", self.id))


@dataclass(slots=True)
class Chunk:
    """可独立索引的文本单元，document_id 保留到原文档的追溯关系。"""

    id: str
    content: str
    document_id: str
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Candidate:
    """一次检索候选；score 是当前阶段用于排序的统一分数。"""

    chunk: Chunk
    score: float
    dense_score: float = 0
    sparse_score: float = 0


@dataclass(slots=True)
class RetrievalTrace:
    query: str
    top_k: int
    score_threshold: float
    raw_count: int
    selected_ids: list[str]


@dataclass(slots=True)
class RAGAnswer:
    answer: str
    citations: list[str]
    candidates: list[Candidate]
    trace: list[str] = field(default_factory=list)
    latency_ms: float = 0
    hallucination_score: float | None = None
    supported: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GenerationResult:
    answer: str
    citations: list[str]
    context_ids: list[str]
    latency_ms: float = 0
    hallucination_score: float | None = None
    supported: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
