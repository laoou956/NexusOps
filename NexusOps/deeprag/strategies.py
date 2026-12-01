from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import uuid4

from .generation import SimpleGenerator
from .models import Candidate, GenerationResult, RAGAnswer
from .observability import TraceEvent


class QueryPipeline(Protocol):
    async def query(self, query: str) -> RAGAnswer: ...


class DecisionLLM(Protocol):
    async def chat(self, system: str, user: str) -> str: ...


Retrieve = Callable[[str], Awaitable[list[Candidate]]]
Generate = Callable[[str, list[Candidate]], Awaitable[GenerationResult]]
Transform = Callable[[str], Awaitable[str]]
Decompose = Callable[[str], Awaitable[list[str]]]
TraceObserver = Callable[[TraceEvent], None]


def _emit(observer: TraceObserver | None, run_id: str, name: str, **fields: object) -> None:
    """统一创建事件；observer=None 时，策略保持安静且不依赖终端。"""
    if observer is not None:
        observer(TraceEvent(run_id, name, fields))


class Complexity(StrEnum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


class CRAGBranch(StrEnum):
    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


def _answer(
    result: GenerationResult,
    candidates: list[Candidate],
    trace: list[str],
    **metadata: object,
) -> RAGAnswer:
    return RAGAnswer(
        answer=result.answer,
        citations=result.citations,
        candidates=candidates,
        trace=trace,
        latency_ms=result.latency_ms,
        hallucination_score=result.hallucination_score,
        supported=result.supported,
        metadata={**result.metadata, **metadata},
    )


def merge_candidates(*groups: Iterable[Candidate]) -> list[Candidate]:
    """Deduplicate candidates by stable chunk id and retain the strongest score."""
    merged: dict[str, Candidate] = {}
    order: list[str] = []
    for group in groups:
        for candidate in group:
            chunk_id = candidate.chunk.id
            if chunk_id not in merged:
                order.append(chunk_id)
                merged[chunk_id] = candidate
            elif candidate.score > merged[chunk_id].score:
                merged[chunk_id] = candidate
    return sorted(
        (merged[chunk_id] for chunk_id in order),
        key=lambda item: (-item.score, order.index(item.chunk.id)),
    )


class Stage3DecisionEngine:
    """Strict, observable LLM decisions with conservative fallbacks."""

    def __init__(self, llm: DecisionLLM):
        self.llm = llm

    async def should_retrieve(self, query: str) -> tuple[bool, str]:
        try:
            raw = await self.llm.chat(
                "你是 Self-RAG 检索决策器，只返回 JSON。",
                f'问题：{query}\n返回 {{"retrieve": true/false, "reason": "..."}}。'
                "具体事实、专业知识和知识库内容需要检索；纯寒暄不需要。",
            )
            data = self._object(raw)
            retrieve = self._boolean(data.get("retrieve"))
            reason = str(data.get("reason", "llm"))
            if not retrieve and not self._conversational(query):
                return True, f"guarded-knowledge-query:{reason}"
            return retrieve, reason
        except Exception as exc:
            return True, f"fallback-retrieve:{type(exc).__name__}"

    async def relevant(self, query: str, candidates: list[Candidate]) -> tuple[bool, str]:
        if not candidates:
            return False, "empty-candidates"
        context = "\n---\n".join(item.chunk.content for item in candidates[:3])
        try:
            raw = await self.llm.chat(
                "你是 Self-RAG 相关性评估器，只返回 JSON。",
                f"问题：{query}\n候选：{context}\n返回 "
                '{"relevant": true/false, "reason": "..."}。',
            )
            data = self._object(raw)
            relevant = self._boolean(data.get("relevant"))
            reason = str(data.get("reason", "llm"))
            contradiction_markers = (
                "未详细",
                "不够详细",
                "信息不足",
                "未提及",
                "无法回答",
                "不能回答",
                "not enough",
                "insufficient",
            )
            if relevant and any(marker in reason.lower() for marker in contradiction_markers):
                return False, f"contradiction:{reason}"
            return relevant, reason
        except Exception as exc:
            return True, f"fallback-relevant:{type(exc).__name__}"

    async def complexity(self, query: str) -> tuple[Complexity, str]:
        try:
            raw = await self.llm.chat(
                "你是 Adaptive RAG 复杂度分类器，只返回 JSON。",
                f"问题：{query}\n返回 complexity（simple/medium/complex）和 reason。"
                "单一事实为 simple，多关键词或少量推理为 medium，"
                "需要拆成多个独立问题并综合为 complex。",
            )
            data = self._object(raw)
            value = Complexity(str(data["complexity"]).strip().lower())
            return value, str(data.get("reason", "llm"))
        except Exception as exc:
            return Complexity.MEDIUM, f"fallback-medium:{type(exc).__name__}"

    @staticmethod
    def _object(raw: str) -> dict[str, object]:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("decision contains no JSON object")
        value = json.loads(match.group())
        if not isinstance(value, dict):
            raise ValueError("decision must be an object")
        return value

    @staticmethod
    def _boolean(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in {"true", "yes"}:
            return True
        if isinstance(value, str) and value.strip().lower() in {"false", "no"}:
            return False
        raise ValueError("decision boolean is invalid")

    @staticmethod
    def _conversational(query: str) -> bool:
        normalized = re.sub(r"[\s，。！？!?,.]", "", query).lower()
        markers = (
            "你好",
            "您好",
            "hello",
            "hi",
            "谢谢",
            "感谢",
            "再见",
            "你是谁",
            "介绍一下你自己",
            "打个招呼",
        )
        return any(marker in normalized for marker in markers) and len(normalized) <= 30


class SelfRAGStrategy:
    def __init__(
        self,
        retrieve: Retrieve,
        generate: Generate,
        decisions: Stage3DecisionEngine,
        rewrite: Transform,
        hyde: Transform,
        direct_answer: Transform,
        max_retries: int = 2,
        trace_observer: TraceObserver | None = None,
    ):
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        self.retrieve = retrieve
        self.generate = generate
        self.decisions = decisions
        self.rewrite = rewrite
        self.hyde = hyde
        self.direct_answer = direct_answer
        self.max_retries = max_retries
        self.trace_observer = trace_observer

    async def query(self, query: str) -> RAGAnswer:
        run_id = f"self-rag-{uuid4().hex[:8]}"
        started = time.perf_counter()
        _emit(self.trace_observer, run_id, "pipeline.start", strategy="self_rag", query=query)
        _emit(self.trace_observer, run_id, "strategy.decision_start", decision="retrieve")
        need_retrieval, reason = await self.decisions.should_retrieve(query)
        _emit(
            self.trace_observer,
            run_id,
            "strategy.decision_finish",
            decision="retrieve",
            retrieve=need_retrieval,
            reason=reason,
        )
        trace = ["strategy-decision=self_rag", f"retrieve={need_retrieval}:{reason}"]
        if not need_retrieval:
            _emit(self.trace_observer, run_id, "strategy.branch", branch="no_retrieval")
            text = (await self.direct_answer(query)).strip()
            result = GenerationResult(text or SimpleGenerator.ABSTENTION, [], [])
            answer = _answer(
                result,
                [],
                [*trace, "branch=no-retrieval", "generate"],
                strategy="self_rag",
                branch="no_retrieval",
                iterations=0,
                decision_reason=reason,
            )
            _emit(self.trace_observer, run_id, "pipeline.finish", iterations=0)
            return answer

        current = query
        candidates: list[Candidate] = []
        relevant = False
        relevance_reason = "not-evaluated"
        attempt = 0
        for attempt in range(self.max_retries + 1):
            _emit(
                self.trace_observer,
                run_id,
                "strategy.iteration_start",
                attempt=attempt,
                retrieval_query=current,
            )
            candidates = await self.retrieve(current)
            relevant, relevance_reason = await self.decisions.relevant(query, candidates)
            _emit(
                self.trace_observer,
                run_id,
                "strategy.relevance_finish",
                attempt=attempt,
                candidates=len(candidates),
                relevant=relevant,
                reason=relevance_reason,
            )
            trace.extend(
                [
                    f"attempt={attempt}",
                    f"retrieval-query={current}",
                    f"relevant={relevant}:{relevance_reason}",
                ]
            )
            if relevant or attempt == self.max_retries:
                break
            current = await (self.rewrite(query) if attempt == 0 else self.hyde(query))
            _emit(
                self.trace_observer,
                run_id,
                "strategy.retry",
                transform="rewrite" if attempt == 0 else "hyde",
                next_query=current,
            )
            trace.append("retry=rewrite" if attempt == 0 else "retry=hyde")

        result = await self.generate(query, candidates)
        branch = "relevant" if relevant else "max_retries"
        answer = _answer(
            result,
            candidates,
            [*trace, f"branch={branch}", "generate"],
            strategy="self_rag",
            branch=branch,
            iterations=attempt + 1,
            decision_reason=reason,
            relevance_reason=relevance_reason,
            final_retrieval_query=current,
        )
        _emit(
            self.trace_observer,
            run_id,
            "pipeline.finish",
            branch=branch,
            iterations=attempt + 1,
            candidates=len(candidates),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return answer


@dataclass(frozen=True, slots=True)
class ConfidenceAssessment:
    score: float
    top1: float
    average: float
    coverage: float


class CRAGStrategy:
    def __init__(
        self,
        retrieve: Retrieve,
        generate: Generate,
        supplemental_query: Transform,
        high_threshold: float = 0.7,
        low_threshold: float = 0.4,
        final_top_k: int = 5,
        trace_observer: TraceObserver | None = None,
    ):
        if not 0 <= low_threshold < high_threshold <= 1:
            raise ValueError("CRAG thresholds must satisfy 0 <= low < high <= 1")
        self.retrieve = retrieve
        self.generate = generate
        self.supplemental_query = supplemental_query
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.final_top_k = final_top_k
        self.trace_observer = trace_observer

    @staticmethod
    def confidence(candidates: list[Candidate]) -> ConfidenceAssessment:
        if not candidates:
            return ConfidenceAssessment(0, 0, 0, 0)
        scores = sorted((min(1.0, max(0.0, item.score)) for item in candidates), reverse=True)[:5]
        effective = len(scores)
        for index in range(1, len(scores)):
            if scores[index - 1] - scores[index] > 0.2:
                effective = index
                break
        top1 = scores[0]
        average = sum(scores) / len(scores)
        coverage = effective / len(scores)
        score = min(1.0, 0.4 * top1 + 0.3 * average + 0.3 * coverage)
        return ConfidenceAssessment(score, top1, average, coverage)

    async def query(self, query: str) -> RAGAnswer:
        run_id = f"crag-{uuid4().hex[:8]}"
        started = time.perf_counter()
        _emit(self.trace_observer, run_id, "pipeline.start", strategy="crag", query=query)
        _emit(self.trace_observer, run_id, "retrieval.start", round="initial")
        initial = await self.retrieve(query)
        assessment = self.confidence(initial)
        _emit(
            self.trace_observer,
            run_id,
            "strategy.confidence_finish",
            candidates=len(initial),
            score=round(assessment.score, 4),
            top1=round(assessment.top1, 4),
            average=round(assessment.average, 4),
            coverage=round(assessment.coverage, 4),
        )
        if assessment.score >= self.high_threshold:
            branch = CRAGBranch.CORRECT
            candidates = initial[: self.final_top_k]
        elif assessment.score >= self.low_threshold:
            branch = CRAGBranch.AMBIGUOUS
            rewritten = await self.supplemental_query(query)
            _emit(
                self.trace_observer,
                run_id,
                "strategy.supplemental_start",
                rewritten=rewritten,
            )
            supplemental = await self.retrieve(rewritten)
            candidates = merge_candidates(initial, supplemental)[: self.final_top_k]
        else:
            branch = CRAGBranch.INCORRECT
            candidates = initial[: self.final_top_k]

        _emit(
            self.trace_observer,
            run_id,
            "strategy.branch",
            branch=branch.value,
            selected=len(candidates),
        )

        trace = [
            "strategy-decision=crag",
            f"confidence={assessment.score:.4f}",
            f"branch={branch.value}",
        ]
        metadata = {
            "strategy": "crag",
            "branch": branch.value,
            "iterations": 1 if branch is not CRAGBranch.AMBIGUOUS else 2,
            "confidence": assessment.score,
            "confidence_components": {
                "top1": assessment.top1,
                "average": assessment.average,
                "coverage": assessment.coverage,
            },
        }
        if branch is CRAGBranch.INCORRECT:
            result = GenerationResult(SimpleGenerator.ABSTENTION, [], [])
            answer = _answer(result, candidates, [*trace, "reject"], **metadata)
            _emit(self.trace_observer, run_id, "pipeline.finish", branch="incorrect")
            return answer
        result = await self.generate(query, candidates)
        answer = _answer(result, candidates, [*trace, "generate"], **metadata)
        _emit(
            self.trace_observer,
            run_id,
            "pipeline.finish",
            branch=branch.value,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return answer


class AdaptiveRAGStrategy:
    def __init__(
        self,
        decisions: Stage3DecisionEngine,
        simple: QueryPipeline,
        medium: QueryPipeline,
        self_rag: QueryPipeline,
        decompose: Decompose,
        synthesize: Generate,
        max_concurrency: int = 4,
        trace_observer: TraceObserver | None = None,
    ):
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.decisions = decisions
        self.simple = simple
        self.medium = medium
        self.self_rag = self_rag
        self.decompose = decompose
        self.synthesize = synthesize
        self.max_concurrency = max_concurrency
        self.trace_observer = trace_observer

    async def query(self, query: str) -> RAGAnswer:
        run_id = f"adaptive-{uuid4().hex[:8]}"
        started = time.perf_counter()
        _emit(self.trace_observer, run_id, "pipeline.start", strategy="adaptive", query=query)
        _emit(self.trace_observer, run_id, "strategy.decision_start", decision="complexity")
        complexity, reason = await self.decisions.complexity(query)
        _emit(
            self.trace_observer,
            run_id,
            "strategy.decision_finish",
            decision="complexity",
            complexity=complexity.value,
            reason=reason,
        )
        prefix = [
            "strategy-decision=adaptive",
            f"complexity={complexity.value}:{reason}",
            f"branch={complexity.value}",
        ]
        if complexity is Complexity.SIMPLE:
            _emit(self.trace_observer, run_id, "strategy.branch", branch="simple")
            answer = await self.simple.query(query)
            answer.trace = [*prefix, *answer.trace]
            answer.metadata.update(
                strategy="adaptive", branch="simple", decision_reason=reason, iterations=1
            )
            _emit(self.trace_observer, run_id, "pipeline.finish", branch="simple")
            return answer
        if complexity is Complexity.MEDIUM:
            _emit(self.trace_observer, run_id, "strategy.branch", branch="medium")
            answer = await self.medium.query(query)
            answer.trace = [*prefix, *answer.trace]
            answer.metadata.update(
                strategy="adaptive", branch="medium", decision_reason=reason, iterations=1
            )
            _emit(self.trace_observer, run_id, "pipeline.finish", branch="medium")
            return answer

        sub_queries = list(dict.fromkeys(await self.decompose(query)))
        if not sub_queries:
            sub_queries = [query]
        _emit(
            self.trace_observer,
            run_id,
            "strategy.branch",
            branch="complex",
            sub_queries=sub_queries,
            max_concurrency=self.max_concurrency,
        )
        # Semaphore 是异步“限流闸门”：同时最多只有 max_concurrency 个子问题占用模型。
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def run(index: int, sub_query: str) -> tuple[int, RAGAnswer | Exception]:
            try:
                async with semaphore:
                    return index, await self.self_rag.query(sub_query)
            except Exception as exc:
                return index, exc

        outcomes = await asyncio.gather(
            *(run(index, value) for index, value in enumerate(sub_queries))
        )
        outcomes.sort(key=lambda item: item[0])
        successes = [value for _, value in outcomes if isinstance(value, RAGAnswer)]
        failures = [
            {"index": index, "query": sub_queries[index], "error": type(value).__name__}
            for index, value in outcomes
            if isinstance(value, Exception)
        ]
        _emit(
            self.trace_observer,
            run_id,
            "strategy.parallel_finish",
            successes=len(successes),
            failures=failures,
        )
        candidates = merge_candidates(*(item.candidates for item in successes))
        if candidates:
            result = await self.synthesize(query, candidates)
        else:
            result = GenerationResult(SimpleGenerator.ABSTENTION, [], [])
        trace = [
            *prefix,
            f"sub-queries={len(sub_queries)}",
            f"sub-success={len(successes)}",
            f"sub-failure={len(failures)}",
            "parallel-self-rag",
            "synthesize" if candidates else "reject",
        ]
        answer = _answer(
            result,
            candidates,
            trace,
            strategy="adaptive",
            branch="complex",
            decision_reason=reason,
            iterations=len(sub_queries),
            sub_queries=sub_queries,
            sub_results=[item.answer for item in successes],
            sub_failures=failures,
        )
        _emit(
            self.trace_observer,
            run_id,
            "pipeline.finish",
            branch="complex",
            candidates=len(candidates),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return answer


class StrategyRegistry:
    def __init__(self, strategies: Mapping[str, QueryPipeline], default: str = "adaptive"):
        if not strategies:
            raise ValueError("strategy registry must not be empty")
        self._strategies = dict(strategies)
        self.set_default(default)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._strategies)

    @property
    def default(self) -> str:
        return self._default

    def set_default(self, name: str) -> None:
        if name not in self._strategies:
            raise KeyError(f"unknown strategy: {name}")
        self._default = name

    def get(self, name: str | None = None) -> QueryPipeline:
        selected = name or self._default
        if selected not in self._strategies:
            raise KeyError(f"unknown strategy: {selected}")
        return self._strategies[selected]
