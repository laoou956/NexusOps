from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .chunking import FixedSizeChunker
from .embedding import EmbeddingService
from .generation import SimpleGenerator
from .models import RAGAnswer
from .observability import TraceEvent
from .parsing import ParserRouter
from .retrieval import DenseRetriever
from .store import MilvusVectorStore


@dataclass(frozen=True, slots=True)
class IngestSummary:
    """入库结果值对象；tuple 让来源列表不可被调用者意外修改。"""

    documents: int
    chunks: int
    sources: tuple[str, ...]


class RAGPipeline:
    """Stage 1 的应用服务：编排解析、切块、向量化、存储、检索与生成。"""

    def __init__(
        self,
        parser: ParserRouter,
        chunker: FixedSizeChunker,
        embeddings: EmbeddingService,
        store: MilvusVectorStore,
        retriever: DenseRetriever,
        generator: SimpleGenerator,
        trace_observer: Callable[[TraceEvent], None] | None = None,
        verbose: bool = False,
        max_content_length: int = 800,
    ):
        self.parser = parser
        self.chunker = chunker
        self.embeddings = embeddings
        self.store = store
        self.retriever = retriever
        self.generator = generator
        self.trace_observer = trace_observer
        self.verbose = verbose
        self.max_content_length = max_content_length

    def _emit(self, run_id: str, name: str, **fields: object) -> None:
        """业务层只产生结构化事件，不依赖终端颜色或输出格式。"""
        if self.trace_observer is not None:
            self.trace_observer(TraceEvent(run_id, name, dict(fields)))

    def _preview(self, value: str) -> str:
        value = value.replace("\n", "\\n")
        return (
            value
            if len(value) <= self.max_content_length
            else value[: self.max_content_length] + "…"
        )

    async def ingest(
        self, path: Path, recreate: bool = False, run_id: str | None = None
    ) -> IngestSummary:
        run_id = run_id or f"ingest-{uuid4().hex[:12]}"
        started = time.perf_counter()
        self._emit(run_id, "pipeline.start", operation="ingest", path=str(path), recreate=recreate)
        try:
            # pathlib 的文件系统方法是同步阻塞 API。to_thread 把它放到工作线程，
            # 避免检查大目录时阻塞 asyncio 事件循环。
            is_directory = await asyncio.to_thread(path.is_dir)
            self._emit(run_id, "parse.start", path=str(path), directory=is_directory)
            parse_started = time.perf_counter()
            results = (
                await self.parser.parse_directory(path)
                if is_directory
                else [await self.parser.parse(path)]
            )
            self._emit(
                run_id,
                "parse.finish",
                documents=len(results),
                parsers=[result.parser for result in results],
                characters=sum(result.characters for result in results),
                duration_ms=round((time.perf_counter() - parse_started) * 1000, 2),
            )

            # 双层列表推导式等价于“逐文档切块，再把所有块摊平成一个列表”。
            chunks = [chunk for result in results for chunk in self.chunker.split(result.document)]
            if not chunks:
                raise ValueError("parsing produced no indexable chunks")
            self._emit(
                run_id,
                "chunk.finish",
                strategy=type(self.chunker).__name__,
                chunks=len(chunks),
                sample=self._preview(chunks[0].content) if self.verbose else "hidden",
            )

            self._emit(run_id, "embedding.start", texts=len(chunks))
            embedding_started = time.perf_counter()
            vectors = await self.embeddings.embed([chunk.content for chunk in chunks])
            self._emit(
                run_id,
                "embedding.finish",
                vectors=len(vectors),
                dimension=len(vectors[0]) if vectors else 0,
                duration_ms=round((time.perf_counter() - embedding_started) * 1000, 2),
            )

            self._emit(
                run_id,
                "milvus.collection_start",
                # getattr 让遵守存储方法契约的测试替身不必额外伪造展示字段。
                collection=getattr(self.store, "collection", "unknown"),
                recreate=recreate,
            )
            await self.store.ensure_collection(recreate=recreate)
            deleted = 0
            if not recreate:
                # 逐来源先删后写，使同一文档重复入库保持幂等，而不是产生重复 Chunk。
                for result in results:
                    deleted += await self.store.delete_by_source(result.document.source)
            self._emit(run_id, "milvus.sources_replaced", deleted=deleted)
            await self.store.insert(chunks, vectors)
            self._emit(
                run_id,
                "milvus.insert_finish",
                collection=getattr(self.store, "collection", "unknown"),
                rows=len(chunks),
            )
            summary = IngestSummary(
                documents=len(results),
                chunks=len(chunks),
                sources=tuple(result.document.source for result in results),
            )
            self._emit(
                run_id,
                "pipeline.finish",
                operation="ingest",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return summary
        except Exception as error:
            self._emit(
                run_id,
                "pipeline.failed",
                operation="ingest",
                error=f"{type(error).__name__}: {error}",
            )
            raise

    async def query(self, query: str, run_id: str | None = None) -> RAGAnswer:
        run_id = run_id or f"query-{uuid4().hex[:12]}"
        started = time.perf_counter()
        self._emit(
            run_id,
            "pipeline.start",
            operation="query",
            query=self._preview(query) if self.verbose else f"length:{len(query)}",
        )
        try:
            retrieval_started = time.perf_counter()
            self._emit(run_id, "retrieval.start", strategy="dense")
            candidates = await self.retriever.retrieve(query)
            self._emit(
                run_id,
                "retrieval.finish",
                strategy="dense",
                candidates=len(candidates),
                ids=[candidate.chunk.id for candidate in candidates],
                scores=[round(candidate.score, 4) for candidate in candidates],
                duration_ms=round((time.perf_counter() - retrieval_started) * 1000, 2),
            )
            self._emit(run_id, "generation.start", contexts=len(candidates))
            generated = await self.generator.generate(query, candidates)
            self._emit(
                run_id,
                "generation.finish",
                citations=generated.citations,
                latency_ms=round(generated.latency_ms, 2),
                answer=(
                    self._preview(generated.answer)
                    if self.verbose
                    else f"length:{len(generated.answer)}"
                ),
            )
            trace = ["dense", f"candidates={len(candidates)}", "generate"]
            answer = RAGAnswer(
                answer=generated.answer,
                citations=generated.citations,
                candidates=candidates,
                trace=trace,
                latency_ms=generated.latency_ms,
            )
            self._emit(
                run_id,
                "pipeline.finish",
                operation="query",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return answer
        except Exception as error:
            self._emit(
                run_id,
                "pipeline.failed",
                operation="query",
                error=f"{type(error).__name__}: {error}",
            )
            raise
