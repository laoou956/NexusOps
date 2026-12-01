from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .chunking import ChunkingService
from .embedding import EmbeddingService
from .generation import EnhancedGenerator, SimpleGenerator
from .models import Candidate, RAGAnswer
from .observability import TraceEvent
from .parsing import ParserRouter
from .pipeline import IngestSummary
from .query import Intent, ProcessedQuery, QueryEngine
from .reranking import CandidateReranker
from .retrieval import DenseRetriever, MilvusHybridRetriever, reciprocal_rank_fusion
from .store import MilvusVectorStore


class NaiveQueryPipeline:
    def __init__(
        self,
        retriever: DenseRetriever,
        generator: SimpleGenerator,
        trace_observer: Callable[[TraceEvent], None] | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.trace_observer = trace_observer

    def _emit(self, run_id: str, name: str, **fields: object) -> None:
        """观察器是可选依赖；关闭日志时业务流程不会多做任何输出。"""
        if self.trace_observer is not None:
            self.trace_observer(TraceEvent(run_id, name, fields))

    async def query(self, query: str) -> RAGAnswer:
        run_id = f"naive-{uuid4().hex[:8]}"
        started = time.perf_counter()
        self._emit(run_id, "pipeline.start", stage=2, strategy="naive", query=query)
        self._emit(run_id, "retrieval.start", mode="dense")
        candidates = await self.retriever.retrieve(query)
        self._emit(
            run_id,
            "retrieval.finish",
            mode="dense",
            candidates=len(candidates),
            chunk_ids=[item.chunk.id for item in candidates],
        )
        self._emit(run_id, "generation.start", context_candidates=len(candidates))
        result = await self.generator.generate(query, candidates)
        self._emit(
            run_id,
            "generation.finish",
            citations=result.citations,
            latency_ms=round(result.latency_ms, 2),
        )
        self._emit(
            run_id,
            "pipeline.finish",
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return RAGAnswer(
            result.answer,
            result.citations,
            candidates,
            ["dense", "generate"],
            result.latency_ms,
        )


class AdvancedRAGStrategy:
    def __init__(
        self,
        parser: ParserRouter,
        chunking: ChunkingService,
        embeddings: EmbeddingService,
        store: MilvusVectorStore,
        query_engine: QueryEngine,
        retriever: MilvusHybridRetriever,
        reranker: CandidateReranker,
        generator: EnhancedGenerator,
        chunking_strategy: str,
        chunking_options: dict[str, int | float],
        final_top_k: int = 5,
        trace_observer: Callable[[TraceEvent], None] | None = None,
        verbose: bool = False,
        max_content_length: int = 800,
        stage_number: int = 2,
    ):
        self.parser = parser
        self.chunking = chunking
        self.embeddings = embeddings
        self.store = store
        self.query_engine = query_engine
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.chunking_strategy = chunking_strategy
        self.chunking_options = chunking_options
        self.final_top_k = final_top_k
        self.trace_observer = trace_observer
        self.verbose = verbose
        self.max_content_length = max_content_length
        self.stage_number = stage_number

    def _emit(self, run_id: str, name: str, **fields: object) -> None:
        if self.trace_observer is not None:
            self.trace_observer(TraceEvent(run_id, name, fields))

    def _preview(self, value: str) -> str:
        """非 verbose 模式只展示短预览；完整值仍保留在最终 answer metadata。"""
        if self.verbose or len(value) <= self.max_content_length:
            return value
        return f"{value[: self.max_content_length]}… ({len(value)} chars)"

    async def ingest(self, path: Path, recreate: bool = False) -> IngestSummary:
        run_id = f"ingest-s{self.stage_number}-{uuid4().hex[:8]}"
        started = time.perf_counter()
        self._emit(
            run_id,
            "pipeline.start",
            stage=self.stage_number,
            operation="ingest",
            path=str(path),
            recreate=recreate,
        )
        self._emit(run_id, "parse.start", path=str(path))
        is_directory = await asyncio.to_thread(path.is_dir)
        parsed = (
            await self.parser.parse_directory(path)
            if is_directory
            else [await self.parser.parse(path)]
        )
        self._emit(
            run_id,
            "parse.finish",
            documents=len(parsed),
            sources=[item.document.source for item in parsed],
        )
        self._emit(run_id, "chunk.start", strategy=self.chunking_strategy)
        results = await asyncio.gather(
            *(
                self.chunking.split(item.document, self.chunking_strategy, **self.chunking_options)
                for item in parsed
            )
        )
        chunks = [chunk for result in results for chunk in result.index_chunks]
        if not chunks:
            self._emit(run_id, "pipeline.failed", error="chunking produced no indexable chunks")
            raise ValueError("chunking produced no indexable chunks")
        self._emit(
            run_id,
            "chunk.finish",
            strategy=self.chunking_strategy,
            index_chunks=len(chunks),
            context_chunks=sum(len(result.context_chunks) for result in results),
            parent_links=sum(chunk.parent_id is not None for chunk in chunks),
        )
        self._emit(run_id, "embedding.start", texts=len(chunks))
        vectors = await self.embeddings.embed([chunk.content for chunk in chunks])
        self._emit(
            run_id,
            "embedding.finish",
            vectors=len(vectors),
            dimension=len(vectors[0]) if vectors else 0,
        )
        self._emit(
            run_id,
            "milvus.collection_start",
            collection=getattr(self.store, "collection", "unknown"),
            recreate=recreate,
        )
        await self.store.ensure_collection(recreate=recreate)
        if not recreate:
            for item in parsed:
                await self.store.delete_by_source(item.document.source)
            self._emit(run_id, "milvus.sources_replaced", sources=len(parsed))
        await self.store.insert(chunks, vectors)
        self._emit(run_id, "milvus.insert_finish", chunks=len(chunks))
        summary = IngestSummary(
            len(parsed), len(chunks), tuple(item.document.source for item in parsed)
        )
        self._emit(
            run_id,
            "pipeline.finish",
            documents=summary.documents,
            chunks=summary.chunks,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return summary

    async def query(self, query: str) -> RAGAnswer:
        run_id = f"advanced-{uuid4().hex[:8]}"
        started = time.perf_counter()
        self._emit(
            run_id,
            "pipeline.start",
            stage=self.stage_number,
            strategy="advanced",
            query=query,
        )
        self._emit(run_id, "query.process_start")
        try:
            processed = await self.query_engine.process(query)
        except Exception as exc:
            self._emit(run_id, "pipeline.failed", error=f"{type(exc).__name__}: {exc}")
            raise
        self._emit(
            run_id,
            "query.process_finish",
            intent=processed.intent.value,
            rewritten=self._preview(processed.rewritten),
            hyde=processed.hyde if self.verbose else f"{len(processed.hyde)} chars",
            variants=[self._preview(value) for value in processed.variants],
            sub_queries=[self._preview(value) for value in processed.sub_queries],
            trace=processed.trace,
        )
        if processed.intent is Intent.CONVERSATIONAL:
            self._emit(run_id, "strategy.branch", branch="conversational")
            answer = await self.generator.base.client.chat(
                "你是友好的知识库助手。简短回应日常寒暄，不编造知识库事实。", query
            )
            self._emit(run_id, "pipeline.finish", candidates=0)
            return RAGAnswer(answer, [], [], [*processed.trace, "conversational-generate"])

        self._emit(run_id, "strategy.branch", branch="knowledge-retrieval")
        reranked, candidate_count = await self._retrieve_processed(query, processed, run_id)
        self._emit(run_id, "generation.start", context_candidates=len(reranked))
        generated = await self.generator.generate(query, reranked)
        self._emit(
            run_id,
            "generation.finish",
            citations=generated.citations,
            supported=generated.supported,
            hallucination_score=generated.hallucination_score,
            metadata=generated.metadata,
            latency_ms=round(generated.latency_ms, 2),
        )
        rerank_trace = self.reranker.last_trace
        trace = [
            *processed.trace,
            f"retrieval-queries={len(processed.retrieval_queries)}",
            f"hybrid-candidates={candidate_count}",
            "rerank-degraded" if rerank_trace and rerank_trace.degraded else "rerank",
            "context-compress",
            "citation-generate",
            "hallucination-detect",
        ]
        answer = RAGAnswer(
            answer=generated.answer,
            citations=generated.citations,
            candidates=reranked,
            trace=trace,
            latency_ms=generated.latency_ms,
            hallucination_score=generated.hallucination_score,
            supported=generated.supported,
            metadata={
                **generated.metadata,
                "intent": processed.intent.value,
                "rewritten": processed.rewritten,
                "hyde": processed.hyde,
                "variants": processed.variants,
                "sub_queries": processed.sub_queries,
                "rerank": asdict(rerank_trace) if rerank_trace else None,
            },
        )
        self._emit(
            run_id,
            "pipeline.finish",
            candidates=len(reranked),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return answer

    async def retrieve_candidates(self, query: str) -> list[Candidate]:
        """Run the Stage 2 retrieval stack without generating an answer."""
        processed = await self.query_engine.process(query)
        if processed.intent is Intent.CONVERSATIONAL:
            return []
        reranked, _ = await self._retrieve_processed(query, processed)
        return reranked

    async def _retrieve_processed(
        self, query: str, processed: ProcessedQuery, run_id: str | None = None
    ) -> tuple[list[Candidate], int]:
        active_run = run_id or f"retrieve-{uuid4().hex[:8]}"
        retrieval_queries = processed.retrieval_queries
        self._emit(
            active_run,
            "retrieval.start",
            mode="hybrid",
            query_count=len(retrieval_queries),
            queries=[self._preview(value) for value in retrieval_queries],
        )
        # 星号把生成器中的多个协程展开给 gather；它们会并发执行，而不是逐个等待。
        rankings = await asyncio.gather(
            *(self.retriever.retrieve(value) for value in retrieval_queries)
        )
        self._emit(
            active_run,
            "retrieval.finish",
            ranking_sizes=[len(ranking) for ranking in rankings],
        )
        weights = [2.0, *([1.0] * (len(rankings) - 1))]
        candidates = reciprocal_rank_fusion(rankings, weights=weights)
        self._emit(
            active_run,
            "fusion.finish",
            algorithm="rrf",
            weights=weights,
            candidates=len(candidates),
            chunk_ids=[item.chunk.id for item in candidates],
        )
        self._emit(active_run, "rerank.start", candidates=len(candidates))
        reranked = await self.reranker.rerank(query, candidates, self.final_top_k)
        rerank_trace = self.reranker.last_trace
        self._emit(
            active_run,
            "rerank.finish",
            selected=len(reranked),
            chunk_ids=[item.chunk.id for item in reranked],
            degraded=bool(rerank_trace and rerank_trace.degraded),
            detail=asdict(rerank_trace) if rerank_trace else None,
        )
        return reranked, len(candidates)
