from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .models import Candidate


class RerankClient(Protocol):
    """Protocol 描述“需要哪些方法”，无需要求实现类继承某个基类。"""

    async def rerank(self, query: str, documents: list[str], model: str) -> list[float]: ...


@dataclass(slots=True)
class RerankTrace:
    strategy: str
    before_ids: list[str]
    after_ids: list[str]
    degraded: bool = False
    reason: str = ""


class CandidateReranker(Protocol):
    last_trace: RerankTrace | None

    async def rerank(
        self, query: str, candidates: list[Candidate], top_k: int
    ) -> list[Candidate]: ...


class NoOpReranker:
    def __init__(self) -> None:
        self.last_trace: RerankTrace | None = None

    async def rerank(self, query: str, candidates: list[Candidate], top_k: int) -> list[Candidate]:
        selected = candidates[:top_k]
        self.last_trace = RerankTrace(
            "none",
            [item.chunk.id for item in candidates],
            [item.chunk.id for item in selected],
        )
        return selected


class ModelReranker:
    def __init__(self, client: RerankClient, model: str, strategy: str = "llm"):
        self.client = client
        self.model = model
        self.strategy = strategy
        self.last_trace: RerankTrace | None = None

    async def rerank(self, query: str, candidates: list[Candidate], top_k: int) -> list[Candidate]:
        before = [item.chunk.id for item in candidates]
        if not candidates:
            self.last_trace = RerankTrace(self.strategy, [], [])
            return []
        try:
            scores = await self.client.rerank(
                query, [item.chunk.content for item in candidates], self.model
            )
            if len(scores) != len(candidates):
                raise ValueError("reranker score count mismatch")
            # zip 把候选与模型分数一一配对；strict=True 会在数量不一致时立即报错，
            # 防止某个分数悄悄配到错误文档。
            ranked = sorted(
                zip(candidates, scores, strict=True), key=lambda pair: pair[1], reverse=True
            )
            selected: list[Candidate] = []
            for candidate, score in ranked[:top_k]:
                candidate.score = float(score)
                selected.append(candidate)
            retrieval_guard = candidates[0]
            if len(candidates) > top_k:
                if retrieval_guard in selected:
                    selected.remove(retrieval_guard)
                elif selected:
                    selected.pop()
                selected.insert(0, retrieval_guard)
                selected = selected[:top_k]
            self.last_trace = RerankTrace(
                self.strategy, before, [item.chunk.id for item in selected]
            )
            return selected
        except Exception as exc:
            # 重排属于增强步骤。模型不可用时保留原检索顺序，让系统可降级回答；
            # degraded/reason 会同时进入返回 metadata 与彩色运行日志。
            selected = candidates[:top_k]
            self.last_trace = RerankTrace(
                self.strategy,
                before,
                [item.chunk.id for item in selected],
                degraded=True,
                reason=f"{type(exc).__name__}: {exc}",
            )
            return selected


def build_reranker(strategy: str, client: RerankClient, model: str) -> CandidateReranker:
    if strategy == "none":
        return NoOpReranker()
    if strategy in {"llm", "bge"}:
        return ModelReranker(client, model, strategy)
    raise ValueError(f"unknown reranker strategy: {strategy}")
