from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .advanced import AdvancedRAGStrategy, NaiveQueryPipeline
from .agentic import AgentDecisionEngine, AgenticRAGStrategy, CrossCollectionRetriever
from .chunking import ChunkingService, FixedSizeChunker
from .config import Stage1Config, Stage2Config, Stage3Config, Stage4Config
from .embedding import EmbeddingService
from .generation import (
    ContextCompressor,
    EnhancedGenerator,
    HallucinationDetector,
    SimpleGenerator,
)
from .observability import TraceEvent
from .ollama import OllamaModels
from .parsing import ParserRouter
from .pipeline import RAGPipeline
from .query import QueryEngine
from .reranking import build_reranker
from .retrieval import DenseRetriever, MilvusHybridRetriever
from .store import MilvusVectorStore
from .strategies import (
    AdaptiveRAGStrategy,
    CRAGStrategy,
    SelfRAGStrategy,
    Stage3DecisionEngine,
    StrategyRegistry,
)


@dataclass(slots=True)
class Stage1Application:
    """Stage 1 的组合根产物，集中持有需要协作和关闭的运行时对象。"""

    config: Stage1Config
    models: OllamaModels
    store: MilvusVectorStore
    pipeline: RAGPipeline

    @classmethod
    def build(
        cls,
        config: Stage1Config,
        trace_observer: Callable[[TraceEvent], None] | None = None,
    ) -> Stage1Application:
        """根据强类型配置装配 Stage 1，不在业务组件内部偷偷读取 YAML。"""
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    "stage1-build",
                    "config.loaded",
                    {
                        "chat_model": config.llm.model,
                        "embedding_model": config.embedding.model,
                        "dimension": config.embedding.dimension,
                        "collection": config.collection(),
                    },
                )
            )
        # 依赖注入：同一个 models 对象同时实现 Chat 与 Embedding 能力；测试可以
        # 传入 Fake，而正式运行使用 Ollama，不需要在 Pipeline 内硬编码客户端。
        models = OllamaModels(
            config.llm.base_url,
            config.llm.model,
            config.embedding.model,
            config.llm.timeout,
        )
        embeddings = EmbeddingService(models, config.embedding.dimension)
        store = MilvusVectorStore(
            config.vector_store.uri,
            config.collection(),
            config.embedding.dimension,
        )
        retriever = DenseRetriever(
            embeddings,
            store,
            config.retriever.top_k,
            config.retriever.score_threshold,
        )
        pipeline = RAGPipeline(
            ParserRouter(),
            FixedSizeChunker(config.chunker.max_size, config.chunker.overlap),
            embeddings,
            store,
            retriever,
            SimpleGenerator(models),
            trace_observer,
            config.observability.verbose,
            config.observability.max_content_length,
        )
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    "stage1-build",
                    "config.ready",
                    {"pipeline": "RAGPipeline", "strategy": "dense"},
                )
            )
        return cls(config, models, store, pipeline)

    async def close(self) -> None:
        # OllamaModels 持有异步 HTTP Client；await close 确保连接池在进程退出前释放。
        await self.models.close()


@dataclass(slots=True)
class Stage2Application:
    config: Stage2Config
    models: OllamaModels
    store: MilvusVectorStore
    naive: NaiveQueryPipeline
    advanced: AdvancedRAGStrategy

    @classmethod
    def build(
        cls,
        config: Stage2Config,
        trace_observer: Callable[[TraceEvent], None] | None = None,
    ) -> Stage2Application:
        """装配 Stage 2，并把同一个观察器注入朴素/高级两条可比较链路。"""
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    "stage2-build",
                    "config.loaded",
                    {
                        "collection": config.collection(),
                        "chunking": config.chunker.strategy,
                        "retrieval": config.retriever.strategy,
                        "reranker": config.reranker.strategy,
                    },
                )
            )
        models = OllamaModels(
            config.llm.base_url,
            config.llm.model,
            config.embedding.model,
            config.llm.timeout,
        )
        embeddings = EmbeddingService(models, config.embedding.dimension)
        store = MilvusVectorStore(
            config.vector_store.uri, config.collection(), config.embedding.dimension
        )
        dense = DenseRetriever(
            embeddings,
            store,
            config.retriever.candidate_k,
            config.retriever.score_threshold,
        )
        hybrid = MilvusHybridRetriever(
            dense,
            store,
            config.retriever.candidate_k,
            config.retriever.final_top_k,
            config.retriever.rrf_k,
            config.retriever.dynamic_weights,
        )
        query_engine = QueryEngine(
            models,
            rewrite=config.query_engine.rewrite,
            hyde=config.query_engine.hyde,
            multi_query=config.query_engine.multi_query,
            decomposition=config.query_engine.decomposition,
            multi_query_count=config.query_engine.multi_query_count,
            max_sub_queries=config.query_engine.max_sub_queries,
        )
        simple = SimpleGenerator(models)
        enhanced = EnhancedGenerator(
            simple,
            ContextCompressor(config.generator.max_context_chars),
            HallucinationDetector(models) if config.generator.hallucination_detection else None,
        )
        chunker = config.chunker
        options: dict[str, int | float] = {
            "max_size": chunker.max_size,
            "overlap": chunker.overlap,
            "min_size": chunker.min_size,
            "semantic_threshold": chunker.semantic_threshold,
            "parent_size": chunker.parent_size,
            "child_size": chunker.child_size,
            "child_overlap": chunker.child_overlap,
        }
        advanced = AdvancedRAGStrategy(
            ParserRouter(),
            ChunkingService(embeddings),
            embeddings,
            store,
            query_engine,
            hybrid,
            build_reranker(config.reranker.strategy, models, config.reranker.model),
            enhanced,
            chunker.strategy,
            options,
            config.retriever.final_top_k,
            trace_observer,
            config.observability.verbose,
            config.observability.max_content_length,
        )
        app = cls(
            config,
            models,
            store,
            NaiveQueryPipeline(dense, simple, trace_observer),
            advanced,
        )
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    "stage2-build",
                    "config.ready",
                    {"strategies": ["naive", "advanced"]},
                )
            )
        return app

    async def close(self) -> None:
        await self.models.close()


@dataclass(slots=True)
class Stage3Application:
    config: Stage3Config
    models: OllamaModels
    store: MilvusVectorStore
    advanced: AdvancedRAGStrategy
    strategies: StrategyRegistry

    @classmethod
    def build(
        cls,
        config: Stage3Config,
        trace_observer: Callable[[TraceEvent], None] | None = None,
    ) -> Stage3Application:
        build_run_id = "stage4-build" if isinstance(config, Stage4Config) else "stage3-build"
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    build_run_id,
                    "config.loaded",
                    {
                        "collection": config.collection(),
                        "default_strategy": config.strategy.name,
                    },
                )
            )
        models = OllamaModels(
            config.llm.base_url,
            config.llm.model,
            config.embedding.model,
            config.llm.timeout,
        )
        embeddings = EmbeddingService(models, config.embedding.dimension)
        store = MilvusVectorStore(
            config.vector_store.uri, config.collection(), config.embedding.dimension
        )
        dense = DenseRetriever(
            embeddings,
            store,
            config.retriever.candidate_k,
            config.retriever.score_threshold,
        )
        simple_dense = DenseRetriever(
            embeddings,
            store,
            config.retriever.final_top_k,
            config.retriever.score_threshold,
        )
        hybrid = MilvusHybridRetriever(
            dense,
            store,
            config.retriever.candidate_k,
            config.retriever.final_top_k,
            config.retriever.rrf_k,
            config.retriever.dynamic_weights,
        )
        query_engine = QueryEngine(
            models,
            rewrite=config.query_engine.rewrite,
            hyde=config.query_engine.hyde,
            multi_query=config.query_engine.multi_query,
            decomposition=config.query_engine.decomposition,
            multi_query_count=config.query_engine.multi_query_count,
            max_sub_queries=config.query_engine.max_sub_queries,
        )
        simple_generator = SimpleGenerator(models)
        enhanced = EnhancedGenerator(
            simple_generator,
            ContextCompressor(config.generator.max_context_chars),
            HallucinationDetector(models) if config.generator.hallucination_detection else None,
        )
        chunker = config.chunker
        options: dict[str, int | float] = {
            "max_size": chunker.max_size,
            "overlap": chunker.overlap,
            "min_size": chunker.min_size,
            "semantic_threshold": chunker.semantic_threshold,
            "parent_size": chunker.parent_size,
            "child_size": chunker.child_size,
            "child_overlap": chunker.child_overlap,
        }
        advanced = AdvancedRAGStrategy(
            ParserRouter(),
            ChunkingService(embeddings),
            embeddings,
            store,
            query_engine,
            hybrid,
            build_reranker(config.reranker.strategy, models, config.reranker.model),
            enhanced,
            chunker.strategy,
            options,
            config.retriever.final_top_k,
            trace_observer,
            config.observability.verbose,
            config.observability.max_content_length,
            4 if isinstance(config, Stage4Config) else 3,
        )
        naive = NaiveQueryPipeline(simple_dense, simple_generator, trace_observer)
        decisions = Stage3DecisionEngine(models)

        async def direct_answer(query: str) -> str:
            return await models.chat(
                "你是通用助手。只回答无需外部知识的寒暄或常识，不虚构知识库事实。",
                query,
            )

        self_rag = SelfRAGStrategy(
            advanced.retrieve_candidates,
            enhanced.generate,
            decisions,
            query_engine.rewriter.rewrite,
            query_engine.hyde_generator.generate,
            direct_answer,
            config.strategy.self_rag_max_retries,
            trace_observer,
        )
        crag = CRAGStrategy(
            advanced.retrieve_candidates,
            enhanced.generate,
            query_engine.rewriter.rewrite,
            config.strategy.crag_high,
            config.strategy.crag_low,
            config.retriever.final_top_k,
            trace_observer,
        )
        adaptive = AdaptiveRAGStrategy(
            decisions,
            naive,
            advanced,
            self_rag,
            query_engine.decomposer.decompose,
            enhanced.generate,
            config.strategy.adaptive_max_concurrency,
            trace_observer,
        )
        strategies = StrategyRegistry(
            {
                "naive": naive,
                "advanced": advanced,
                "self_rag": self_rag,
                "crag": crag,
                "adaptive": adaptive,
            },
            (
                config.strategy.name
                if config.strategy.name in {"naive", "advanced", "self_rag", "crag", "adaptive"}
                else "adaptive"
            ),
        )
        app = cls(config, models, store, advanced, strategies)
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    build_run_id,
                    "config.base_ready" if isinstance(config, Stage4Config) else "config.ready",
                    {"strategies": strategies.names},
                )
            )
        return app

    async def close(self) -> None:
        await self.models.close()


@dataclass(slots=True)
class Stage4Application:
    config: Stage4Config
    base: Stage3Application
    strategies: StrategyRegistry

    @property
    def models(self) -> OllamaModels:
        return self.base.models

    @property
    def store(self) -> MilvusVectorStore:
        return self.base.store

    @property
    def advanced(self) -> AdvancedRAGStrategy:
        return self.base.advanced

    @classmethod
    def build(
        cls,
        config: Stage4Config,
        trace_observer: Callable[[TraceEvent], None] | None = None,
    ) -> Stage4Application:
        # Stage4Config 继承了 Stage3Config，所以可复用前五种策略的装配，再追加 Agentic。
        base = Stage3Application.build(config, trace_observer)  # type: ignore[arg-type]
        embeddings = EmbeddingService(base.models, config.embedding.dimension)

        async def retrieve_collection(query: str, collection: str):
            store = MilvusVectorStore(
                config.vector_store.uri, collection, config.embedding.dimension
            )
            dense = DenseRetriever(
                embeddings,
                store,
                config.retriever.candidate_k,
                config.retriever.score_threshold,
            )
            hybrid = MilvusHybridRetriever(
                dense,
                store,
                config.retriever.candidate_k,
                config.retriever.final_top_k,
                config.retriever.rrf_k,
                config.retriever.dynamic_weights,
            )
            candidates = await hybrid.retrieve(query)
            reranker = build_reranker(config.reranker.strategy, base.models, config.reranker.model)
            return await reranker.rerank(query, candidates, config.retriever.final_top_k)

        cross_collection = CrossCollectionRetriever(
            base.store.list_collections,
            retrieve_collection,
            config.vector_store.collection_prefix,
            config.strategy.max_concurrency,
        )
        agentic = AgenticRAGStrategy(
            cross_collection,
            AgentDecisionEngine(base.models),
            base.advanced.generator.generate,
            base.advanced.query_engine.rewriter.rewrite,
            config.strategy.max_iterations,
            trace_observer,
        )
        strategies = StrategyRegistry(
            {
                **{name: base.strategies.get(name) for name in base.strategies.names},
                "agentic": agentic,
            },
            "agentic",
        )
        app = cls(config, base, strategies)
        if trace_observer is not None:
            trace_observer(
                TraceEvent(
                    "stage4-build",
                    "config.ready",
                    {"default_strategy": "agentic", "strategies": strategies.names},
                )
            )
        return app

    async def close(self) -> None:
        await self.base.close()
