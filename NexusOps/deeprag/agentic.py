from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol
from uuid import uuid4

from .generation import SimpleGenerator
from .models import Candidate, Chunk, GenerationResult, RAGAnswer
from .observability import TraceEvent


class AgentLLM(Protocol):
    async def chat(self, system: str, user: str) -> str: ...


class AgentAction(StrEnum):
    GENERATE = "GENERATE"
    RETRIEVE = "RETRIEVE"
    REWRITE_AND_RETRIEVE = "REWRITE_AND_RETRIEVE"


@dataclass(frozen=True, slots=True)
class AgentDecision:
    action: AgentAction
    new_query: str = ""
    collections: tuple[str, ...] = ()
    reason: str = ""
    degraded: bool = False


@dataclass(frozen=True, slots=True)
class CollectionRetrieval:
    candidates: list[Candidate]
    searched: tuple[str, ...]
    failures: dict[str, str] = field(default_factory=dict)


ListCollections = Callable[[], Awaitable[list[str]]]
RetrieveCollection = Callable[[str, str], Awaitable[list[Candidate]]]
Generate = Callable[[str, list[Candidate]], Awaitable[GenerationResult]]
Rewrite = Callable[[str], Awaitable[str]]
TraceObserver = Callable[[TraceEvent], None]


class AgentDecisionEngine:
    def __init__(self, llm: AgentLLM):
        self.llm = llm

    async def decide(
        self,
        original_query: str,
        evidence: list[Candidate],
        iteration: int,
        collections: list[str],
    ) -> AgentDecision:
        summary = (
            "\n---\n".join(f"[{item.chunk.id}] {item.chunk.content[:120]}" for item in evidence[:5])
            or "（暂无证据）"
        )
        raw = ""
        try:
            raw = await self.llm.chat(
                "你是 Agentic RAG 动作路由器，不是问答助手。禁止回答原始问题。"
                "只能返回含 action/new_query/collections/reason 的一个 JSON 对象；"
                "action 只能是 GENERATE、RETRIEVE、REWRITE_AND_RETRIEVE。",
                f"原始问题：{original_query}\n当前轮次：{iteration}\n"
                f"可用集合：{collections}\n当前证据：\n{summary}\n"
                "选择 GENERATE、RETRIEVE 或 REWRITE_AND_RETRIEVE。"
                "RETRIEVE 必须给 new_query；可用 collections 数组限制检索集合。"
                '返回 {"action":"...","new_query":"...",'
                '"collections":[],"reason":"..."}。'
                "现在只选择下一步动作，禁止总结证据或回答原始问题。",
            )
            return self.parse(raw, collections)
        except Exception as exc:
            raw_summary = " ".join(raw.split())[:240]
            return AgentDecision(
                AgentAction.GENERATE,
                reason=f"decision-fallback:{type(exc).__name__}:{raw_summary}",
                degraded=True,
            )

    @staticmethod
    def parse(raw: str, available_collections: Iterable[str]) -> AgentDecision:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("agent decision contains no JSON object")
        value = json.loads(match.group())
        if not isinstance(value, dict):
            raise ValueError("agent decision must be an object")
        action = AgentAction(str(value.get("action", "")).strip().upper())
        new_query = str(value.get("new_query", "")).strip()
        if action is AgentAction.RETRIEVE and not new_query:
            raise ValueError("RETRIEVE decision requires new_query")
        available = set(available_collections)
        raw_collections = value.get("collections", [])
        if raw_collections is None:
            raw_collections = []
        if not isinstance(raw_collections, list) or not all(
            isinstance(item, str) for item in raw_collections
        ):
            raise ValueError("decision collections must be a string array")
        collections = tuple(dict.fromkeys(item for item in raw_collections if item in available))
        return AgentDecision(
            action,
            new_query,
            collections,
            str(value.get("reason", "")),
        )


class CrossCollectionRetriever:
    def __init__(
        self,
        list_collections: ListCollections,
        retrieve_collection: RetrieveCollection,
        collection_prefix: str,
        max_concurrency: int = 4,
    ):
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.list_collections = list_collections
        self.retrieve_collection = retrieve_collection
        self.collection_prefix = collection_prefix
        self.max_concurrency = max_concurrency

    async def retrieve(self, query: str, selected: Iterable[str] = ()) -> CollectionRetrieval:
        # 只接受统一前缀的 Collection，避免 Agent 误搜到同一个 Milvus 中的其他业务数据。
        available = [
            name
            for name in await self.list_collections()
            if name.startswith(self.collection_prefix)
        ]
        requested = list(dict.fromkeys(selected))
        collections = [name for name in available if not requested or name in requested]
        if not collections:
            raise ValueError("no matching knowledge collections are available")
        # Semaphore 控制并发上限；某个 Collection 失败会被收集，而不会取消其他检索。
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def run(name: str) -> tuple[str, list[Candidate] | Exception]:
            try:
                async with semaphore:
                    return name, await self.retrieve_collection(query, name)
            except Exception as exc:
                return name, exc

        outcomes = await asyncio.gather(*(run(name) for name in collections))
        candidates: list[Candidate] = []
        failures: dict[str, str] = {}
        for collection, result in outcomes:
            if isinstance(result, Exception):
                failures[collection] = f"{type(result).__name__}: {result}"
                continue
            for candidate in result:
                candidates.append(self._with_collection(candidate, collection))
        if not candidates and failures:
            raise RuntimeError(f"all collection searches failed: {failures}")
        return CollectionRetrieval(candidates, tuple(collections), failures)

    @staticmethod
    def _with_collection(candidate: Candidate, collection: str) -> Candidate:
        chunk = candidate.chunk
        return Candidate(
            Chunk(
                chunk.id,
                chunk.content,
                chunk.document_id,
                chunk.parent_id,
                {**chunk.metadata, "collection": collection},
            ),
            candidate.score,
            candidate.dense_score,
            candidate.sparse_score,
        )


class EvidenceAccumulator:
    """跨轮保存证据：用稳定 chunk id 去重，同时保留它来自哪些 Collection。"""

    def __init__(self) -> None:
        self._items: dict[str, Candidate] = {}
        self._order: list[str] = []

    def add(self, candidates: Iterable[Candidate], iteration: int, query: str) -> int:
        added = 0
        for candidate in candidates:
            key = candidate.chunk.id
            existing = self._items.get(key)
            collections = set(
                existing.chunk.metadata.get("source_collections", []) if existing else []
            )
            collection = candidate.chunk.metadata.get("collection")
            if collection:
                collections.add(str(collection))
            metadata = {
                **candidate.chunk.metadata,
                "source_collections": sorted(collections),
                "first_seen_iteration": (
                    existing.chunk.metadata.get("first_seen_iteration", iteration)
                    if existing
                    else iteration
                ),
                "last_seen_iteration": iteration,
                "retrieval_query": query,
            }
            enriched = Candidate(
                Chunk(
                    candidate.chunk.id,
                    candidate.chunk.content,
                    candidate.chunk.document_id,
                    candidate.chunk.parent_id,
                    metadata,
                ),
                candidate.score,
                candidate.dense_score,
                candidate.sparse_score,
            )
            if existing is None:
                self._order.append(key)
                self._items[key] = enriched
                added += 1
            elif enriched.score > existing.score:
                # 同一证据再次出现且分数更高时替换主体，但第一次发现的轮次不能被覆盖。
                metadata["first_seen_iteration"] = existing.chunk.metadata.get(
                    "first_seen_iteration", iteration
                )
                self._items[key] = enriched
            else:
                existing.chunk.metadata.update(
                    source_collections=sorted(collections),
                    last_seen_iteration=iteration,
                )
        return added

    @property
    def values(self) -> list[Candidate]:
        return sorted(
            (self._items[key] for key in self._order),
            key=lambda item: (-item.score, self._order.index(item.chunk.id)),
        )


class AgenticRAGStrategy:
    def __init__(
        self,
        retriever: CrossCollectionRetriever,
        decisions: AgentDecisionEngine,
        generate: Generate,
        rewrite: Rewrite,
        max_iterations: int = 2,
        trace_observer: TraceObserver | None = None,
    ):
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        self.retriever = retriever
        self.decisions = decisions
        self.generate = generate
        self.rewrite = rewrite
        self.max_iterations = max_iterations
        self.trace_observer = trace_observer

    def _emit(self, run_id: str, name: str, **fields: object) -> None:
        if self.trace_observer is not None:
            self.trace_observer(TraceEvent(run_id, name, fields))

    async def query(self, query: str) -> RAGAnswer:
        if not query.strip():
            raise ValueError("query must not be blank")
        run_id = f"agentic-{uuid4().hex[:8]}"
        started = time.perf_counter()
        self._emit(run_id, "pipeline.start", stage=4, strategy="agentic", query=query)
        accumulator = EvidenceAccumulator()
        used_queries = {self._normalize(query)}
        trace = ["strategy-decision=agentic"]
        collection_failures: dict[str, str] = {}
        self._emit(run_id, "retrieval.start", iteration=0, query=query)
        initial = await self.retriever.retrieve(query)
        collection_failures.update(initial.failures)
        initial_added = accumulator.add(initial.candidates, 0, query)
        self._emit(
            run_id,
            "evidence.updated",
            iteration=0,
            searched=initial.searched,
            failures=initial.failures,
            received=len(initial.candidates),
            added=initial_added,
            total=len(accumulator.values),
        )
        trace.extend(
            [
                f"initial-collections={len(initial.searched)}",
                f"initial-evidence={len(accumulator.values)}",
            ]
        )
        stop_reason = "max_iterations"
        decisions: list[dict[str, object]] = []
        retrieval_count = 1
        available = list(initial.searched)
        iteration = 0
        for iteration in range(1, self.max_iterations + 1):
            self._emit(
                run_id,
                "agent.decision_start",
                iteration=iteration,
                evidence=len(accumulator.values),
                collections=available,
            )
            decision = await self.decisions.decide(query, accumulator.values, iteration, available)
            self._emit(
                run_id,
                "agent.decision_finish",
                iteration=iteration,
                action=decision.action.value,
                new_query=decision.new_query,
                collections=decision.collections,
                reason=decision.reason,
                degraded=decision.degraded,
            )
            decisions.append(
                {
                    "iteration": iteration,
                    "action": decision.action.value,
                    "new_query": decision.new_query,
                    "collections": decision.collections,
                    "reason": decision.reason,
                    "degraded": decision.degraded,
                }
            )
            trace.append(f"iteration={iteration}:action={decision.action.value}")
            if decision.action is AgentAction.GENERATE:
                stop_reason = "generate"
                self._emit(run_id, "agent.stop", reason=stop_reason, iteration=iteration)
                break
            retrieval_query = decision.new_query
            if decision.action is AgentAction.REWRITE_AND_RETRIEVE:
                self._emit(run_id, "agent.rewrite_start", source=decision.new_query or query)
                retrieval_query = await self.rewrite(decision.new_query or query)
                self._emit(run_id, "agent.rewrite_finish", query=retrieval_query)
            normalized = self._normalize(retrieval_query)
            if not normalized or normalized in used_queries:
                trace.append("stop=duplicate-query")
                stop_reason = "duplicate_query"
                self._emit(run_id, "agent.stop", reason=stop_reason, query=retrieval_query)
                break
            used_queries.add(normalized)
            self._emit(
                run_id,
                "retrieval.start",
                iteration=iteration,
                query=retrieval_query,
                selected_collections=decision.collections,
            )
            result = await self.retriever.retrieve(retrieval_query, decision.collections)
            retrieval_count += 1
            collection_failures.update(result.failures)
            added = accumulator.add(result.candidates, iteration, retrieval_query)
            self._emit(
                run_id,
                "evidence.updated",
                iteration=iteration,
                searched=result.searched,
                failures=result.failures,
                received=len(result.candidates),
                added=added,
                total=len(accumulator.values),
            )
            trace.extend(
                [
                    f"retrieval-query={retrieval_query}",
                    f"retrieval-collections={len(result.searched)}",
                    f"new-evidence={added}",
                    f"total-evidence={len(accumulator.values)}",
                ]
            )
        candidates = accumulator.values
        self._emit(
            run_id,
            "generation.start",
            evidence=len(candidates),
            stop_reason=stop_reason,
        )
        result = (
            await self.generate(query, candidates)
            if candidates
            else GenerationResult(SimpleGenerator.ABSTENTION, [], [])
        )
        # 内部分支名使用下划线便于程序读取，trace 使用连字符便于终端阅读；若分支中
        # 已经记录过 stop，就不要在结尾重复追加同一事实。
        terminal_trace = f"stop={stop_reason.replace('_', '-')}"
        answer = RAGAnswer(
            answer=result.answer,
            citations=result.citations,
            candidates=candidates,
            trace=[*trace, *([] if terminal_trace in trace else [terminal_trace]), "generate"],
            latency_ms=result.latency_ms,
            hallucination_score=result.hallucination_score,
            supported=result.supported,
            metadata={
                **result.metadata,
                "strategy": "agentic",
                "branch": stop_reason,
                "iterations": iteration,
                "retrieval_count": retrieval_count,
                "decision_count": len(decisions),
                "used_queries": sorted(used_queries),
                "decisions": decisions,
                "collection_failures": collection_failures,
                "evidence_count": len(candidates),
            },
        )
        self._emit(
            run_id,
            "generation.finish",
            citations=result.citations,
            supported=result.supported,
            hallucination_score=result.hallucination_score,
        )
        self._emit(
            run_id,
            "pipeline.finish",
            stop_reason=stop_reason,
            iterations=iteration,
            retrieval_count=retrieval_count,
            evidence=len(candidates),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return answer

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join(query.lower().split())
