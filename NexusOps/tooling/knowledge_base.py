"""
DeepRAG × EchoMind 融合知识库 —— 基于 Milvus 与 DeepRAG 四阶段检索引擎。

能力：
  1. 文档导入：支持 JSON / 文本批量写入与文件导入（.txt / .md / .pdf / .json），
     复用 DeepRAG 的 ParserRouter + 5 类分块策略（默认 parent_child）+ EmbeddingService
  2. 混合检索：Milvus Dense 向量检索 + BM25 稀疏检索 + RRF 融合 + 可选重排
  3. 多策略 RAG 问答：完整接入 DeepRAG 六大策略
     （naive / advanced / self_rag / crag / adaptive / agentic 跨 Collection 多轮检索）
  4. MCP 工具兼容：保持与 EchoMind 原有 knowledge_search / search_knowledge_base 100% 接口兼容
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from deeprag.advanced import AdvancedRAGStrategy, NaiveQueryPipeline
from deeprag.agentic import AgentDecisionEngine, AgenticRAGStrategy, CrossCollectionRetriever
from deeprag.chunking import ChunkingService
from deeprag.embedding import EmbeddingService
from deeprag.generation import (
    ContextCompressor,
    EnhancedGenerator,
    HallucinationDetector,
    SimpleGenerator,
)
from deeprag.models import Candidate, Document, RAGAnswer
from deeprag.parsing import ParserRouter
from deeprag.query import QueryEngine
from deeprag.reranking import build_reranker
from deeprag.retrieval import DenseRetriever, MilvusHybridRetriever
from deeprag.strategies import (
    AdaptiveRAGStrategy,
    CRAGStrategy,
    SelfRAGStrategy,
    Stage3DecisionEngine,
    StrategyRegistry,
)
from rag_bridge.milvus_backend import (
    InMemoryMilvusStore,
    MilvusStoreAdapter,
    build_vector_store,
    connect_milvus_client,
)
from rag_bridge.model_adapter import UnifiedRAGModels

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    基于 Milvus + DeepRAG Engine 的企业级 RAG 知识库。

    兼容原 EchoMind KnowledgeBase 的所有同步/异步接口，并扩展多策略 RAG 与文件解析能力。
    """

    DEFAULT_COLLECTION_SUFFIX = "knowledge"
    MEMORY_SUFFIXES = ("episodic", "user_profile")

    def __init__(
        self,
        milvus_uri: Optional[str] = None,
        collection_prefix: Optional[str] = None,
        collection_name: Optional[str] = None,
        models: Optional[UnifiedRAGModels] = None,
        milvus_client: Any | None = None,
        chunking_strategy: Optional[str] = None,
        reranker_strategy: Optional[str] = None,
        default_rag_strategy: Optional[str] = None,
        seed_demo: Optional[bool] = None,
    ):
        self.milvus_uri = (
            milvus_uri or os.getenv("MILVUS_URI", "http://localhost:19530")
        ).strip()
        self.collection_prefix = (
            collection_prefix or os.getenv("MILVUS_COLLECTION_PREFIX", "ragecho_")
        ).strip()
        self.collection_name = (
            collection_name or f"{self.collection_prefix}{self.DEFAULT_COLLECTION_SUFFIX}"
        )
        self.chunking_strategy = (
            chunking_strategy or os.getenv("DEEPRAG_CHUNKING_STRATEGY", "parent_child")
        ).strip()
        self.reranker_strategy = (
            reranker_strategy or os.getenv("DEEPRAG_RERANKER_STRATEGY", "none")
        ).strip()
        self.default_rag_strategy = (
            default_rag_strategy or os.getenv("DEEPRAG_DEFAULT_STRATEGY", "agentic")
        ).strip()

        self._owns_models = models is None
        self.models = models or UnifiedRAGModels.from_env()
        self.dimension = self.models.embedding_dimension
        self.embeddings = EmbeddingService(self.models, self.dimension)

        self._milvus_client = (
            milvus_client if milvus_client is not None else connect_milvus_client(self.milvus_uri)
        )
        self._use_server = self._milvus_client is not None
        self.store: MilvusStoreAdapter | InMemoryMilvusStore = build_vector_store(
            uri=self.milvus_uri,
            collection=self.collection_name,
            dimension=self.dimension,
            client=self._milvus_client,
        )

        self._write_lock = asyncio.Lock()
        self._initialized = False
        self._seed_demo = (
            seed_demo
            if seed_demo is not None
            else os.getenv("ECHOMIND_SEED_DEMO_DOCS", "true").lower() in {"1", "true", "yes"}
        )

        # 装配 DeepRAG 四阶段组件
        candidate_k = int(os.getenv("DEEPRAG_CANDIDATE_K", "20"))
        final_top_k = int(os.getenv("DEEPRAG_FINAL_TOP_K", "5"))
        score_threshold = float(os.getenv("DEEPRAG_SCORE_THRESHOLD", "0.0"))
        rrf_k = int(os.getenv("DEEPRAG_RRF_K", "60"))
        max_context_chars = int(os.getenv("DEEPRAG_MAX_CONTEXT_CHARS", "6000"))
        enable_hallucination = (
            os.getenv("DEEPRAG_HALLUCINATION_DETECTION", "true").lower() in {"1", "true", "yes"}
        )

        self._candidate_k = candidate_k
        self._final_top_k = final_top_k
        self._score_threshold = score_threshold
        self._rrf_k = rrf_k

        self._chunking_options: dict[str, int | float] = {
            "max_size": int(os.getenv("DEEPRAG_CHUNK_MAX_SIZE", "800")),
            "overlap": int(os.getenv("DEEPRAG_CHUNK_OVERLAP", "50")),
            "min_size": int(os.getenv("DEEPRAG_CHUNK_MIN_SIZE", "80")),
            "semantic_threshold": float(os.getenv("DEEPRAG_SEMANTIC_THRESHOLD", "0.55")),
            "parent_size": int(os.getenv("DEEPRAG_PARENT_SIZE", "1000")),
            "child_size": int(os.getenv("DEEPRAG_CHILD_SIZE", "250")),
            "child_overlap": int(os.getenv("DEEPRAG_CHILD_OVERLAP", "30")),
        }

        self._parser = ParserRouter()
        self._chunker = ChunkingService(self.embeddings)
        self._dense = DenseRetriever(
            self.embeddings, self.store, candidate_k, score_threshold
        )
        self._simple_dense = DenseRetriever(
            self.embeddings, self.store, final_top_k, score_threshold
        )
        self._hybrid = MilvusHybridRetriever(
            self._dense,
            self.store,
            candidate_k,
            final_top_k,
            rrf_k,
            dynamic_weights=True,
        )
        self._query_engine = QueryEngine(
            self.models,
            rewrite=True,
            hyde=os.getenv("DEEPRAG_QUERY_HYDE", "true").lower() in {"1", "true", "yes"},
            multi_query=True,
            decomposition=True,
            multi_query_count=3,
            max_sub_queries=4,
        )
        self._reranker = build_reranker(
            self.reranker_strategy,
            self.models,
            os.getenv("DEEPRAG_RERANKER_MODEL", self.models.embedding_model),
        )
        self._simple_generator = SimpleGenerator(self.models)
        self._enhanced_generator = EnhancedGenerator(
            self._simple_generator,
            ContextCompressor(max_context_chars),
            HallucinationDetector(self.models) if enable_hallucination else None,
        )

        self._advanced = AdvancedRAGStrategy(
            self._parser,
            self._chunker,
            self.embeddings,
            self.store,  # type: ignore[arg-type]
            self._query_engine,
            self._hybrid,
            self._reranker,
            self._enhanced_generator,
            self.chunking_strategy,
            self._chunking_options,
            final_top_k,
            stage_number=4,
        )
        self._naive = NaiveQueryPipeline(self._simple_dense, self._simple_generator)
        self._stage3_decisions = Stage3DecisionEngine(self.models)

        async def _direct_answer(q: str) -> str:
            return await self.models.chat(
                "你是通用助手。只回答无需外部知识的寒暄或常识，不虚构知识库事实。", q
            )

        self._self_rag = SelfRAGStrategy(
            self._advanced.retrieve_candidates,
            self._enhanced_generator.generate,
            self._stage3_decisions,
            self._query_engine.rewriter.rewrite,
            self._query_engine.hyde_generator.generate,
            _direct_answer,
            max_retries=int(os.getenv("DEEPRAG_SELF_RAG_RETRIES", "2")),
        )
        self._crag = CRAGStrategy(
            self._advanced.retrieve_candidates,
            self._enhanced_generator.generate,
            self._query_engine.rewriter.rewrite,
            float(os.getenv("DEEPRAG_CRAG_HIGH", "0.7")),
            float(os.getenv("DEEPRAG_CRAG_LOW", "0.4")),
            final_top_k,
        )
        self._adaptive = AdaptiveRAGStrategy(
            self._stage3_decisions,
            self._naive,
            self._advanced,
            self._self_rag,
            self._query_engine.decomposer.decompose,
            self._enhanced_generator.generate,
            max_concurrency=4,
        )

        async def _retrieve_collection(q: str, collection: str) -> list[Candidate]:
            col_store = build_vector_store(
                uri=self.milvus_uri,
                collection=collection,
                dimension=self.dimension,
                client=self._milvus_client,
            )
            col_dense = DenseRetriever(self.embeddings, col_store, candidate_k, score_threshold)
            col_hybrid = MilvusHybridRetriever(
                col_dense, col_store, candidate_k, final_top_k, rrf_k, dynamic_weights=True
            )
            cands = await col_hybrid.retrieve(q)
            return await self._reranker.rerank(q, cands, final_top_k)

        self._cross_collection = CrossCollectionRetriever(
            self.list_collections_async,
            _retrieve_collection,
            self.collection_prefix,
            max_concurrency=4,
        )
        self._agentic = AgenticRAGStrategy(
            self._cross_collection,
            AgentDecisionEngine(self.models),
            self._enhanced_generator.generate,
            self._query_engine.rewriter.rewrite,
            max_iterations=int(os.getenv("DEEPRAG_AGENTIC_MAX_ITERATIONS", "2")),
        )

        available_strategies = {
            "naive": self._naive,
            "advanced": self._advanced,
            "self_rag": self._self_rag,
            "crag": self._crag,
            "adaptive": self._adaptive,
            "agentic": self._agentic,
        }
        default_name = (
            self.default_rag_strategy
            if self.default_rag_strategy in available_strategies
            else "agentic"
        )
        self.strategies = StrategyRegistry(available_strategies, default_name)

    async def should_retrieve_async(self, query: str) -> tuple[bool, str]:
        """
        Self-RAG 检索决策门控（复用 DeepRAG Stage3DecisionEngine.should_retrieve）。
        用于替代多 Agent 编排器中原有的静态意图门控，统一由 Self-RAG 判断是否需要检索知识库。
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return False, "empty-query"
        return await self._stage3_decisions.should_retrieve(cleaned)

    async def initialize(self) -> None:
        """初始化 Milvus Collection，并在非生产空库时导入默认示例文档。"""
        if self._initialized:
            return
        await self.store.ensure_collection(recreate=False)
        self._initialized = True
        is_prod = os.getenv("ECHOMIND_ENV", "development").lower() == "production"
        if not is_prod and self._seed_demo and await self.doc_count_async() == 0:
            await self._load_default_docs_async()

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到 Milvus 知识库（使用 DeepRAG 分块与 EmbeddingService）。
        documents 格式: [{"title": "...", "content": "...", "document_id": "...(可选)"}, ...]
        """
        prepared: dict[str, tuple[str, str]] = {}
        for doc in documents:
            title, content = doc.get("title", ""), doc.get("content", "")
            if not isinstance(title, str) or not isinstance(content, str):
                raise ValueError("文档 title 和 content 必须是字符串")
            if not title.strip() or not content.strip():
                raise ValueError("文档标题和内容不能为空")
            explicit_id = doc.get("document_id")
            if explicit_id is not None and (
                not isinstance(explicit_id, str) or not explicit_id.strip()
            ):
                raise ValueError("document_id 必须是非空字符串")
            identity = json.dumps(
                ["explicit", explicit_id] if explicit_id else ["title", title],
                ensure_ascii=True,
            )
            prepared[identity] = (title.strip(), content.strip())

        await self.store.ensure_collection(recreate=False)
        self._initialized = True

        count = 0
        async with self._write_lock:
            for identity, (title, content) in prepared.items():
                document_id = hashlib.sha256(identity.encode()).hexdigest()
                version = hashlib.sha256(content.encode()).hexdigest()
                deeprag_doc = Document(
                    id=document_id,
                    content=content,
                    metadata={
                        "title": title,
                        "source": title,
                        "format": "text",
                        "version": version,
                    },
                )
                chunk_result = await self._chunker.split(
                    deeprag_doc, self.chunking_strategy, **self._chunking_options
                )
                chunks = chunk_result.index_chunks
                if not chunks:
                    continue
                for idx, chunk in enumerate(chunks):
                    chunk.metadata.setdefault("title", title)
                    chunk.metadata.setdefault("source", title)
                    chunk.metadata["version"] = version
                    chunk.metadata["chunk_index"] = idx
                    chunk.metadata["total_chunks"] = len(chunks)

                vectors = await self.embeddings.embed([c.content for c in chunks])
                await self.store.delete_by_document_id(document_id)
                await self.store.insert(chunks, vectors)
                count += len(chunks)

        logger.info("Milvus 知识库写入 %s 个文档片段 (collection=%s)", count, self.collection_name)
        return count

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """同步包装接口，兼容旧测试与脚本调用。"""
        return asyncio.run(self.add_documents_async(documents))

    async def ingest_path_async(self, path: Path, recreate: bool = False) -> Dict[str, Any]:
        """使用 DeepRAG 完整解析与分块链路导入文件或目录（支持 .pdf/.md/.txt/.json）。"""
        async with self._write_lock:
            summary = await self._advanced.ingest(path, recreate=recreate)
            self._initialized = True
        return {
            "documents": summary.documents,
            "chunks": summary.chunks,
            "sources": list(summary.sources),
            "collection": self.collection_name,
        }

    # ── 检索与多策略 RAG ──────────────────────────────────────────────────────

    async def search_async(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        混合检索：Milvus Dense 向量检索 + BM25 稀疏检索 + RRF 融合 + 可选重排。
        返回格式与原 EchoMind 完全兼容，同时附带 parent_content / dense_score / sparse_score。
        """
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k 必须是 1–20 的整数")
        await self.initialize()
        if self.strategies.default == "agentic":
            retrieved = await self._cross_collection.retrieve(query)
            candidates = sorted(retrieved.candidates, key=lambda item: item.score, reverse=True)
        elif await self.doc_count_async() == 0:
            return []
        else:
            candidates = await self._hybrid.retrieve(query)
        if not candidates:
            return []

        selected = await self._reranker.rerank(query, candidates, top_k)
        items: List[Dict[str, Any]] = []
        for idx, cand in enumerate(selected[:top_k]):
            meta = cand.chunk.metadata
            display_content = str(meta.get("parent_content") or cand.chunk.content)
            items.append(
                {
                    "title": str(meta.get("title") or meta.get("source") or cand.chunk.document_id),
                    "content": display_content,
                    "snippet": cand.chunk.content,
                    "score": round(float(cand.score), 4),
                    "dense_score": round(float(cand.dense_score), 4),
                    "sparse_score": round(float(cand.sparse_score), 4),
                    "chunk": int(meta.get("chunk_index", idx)),
                    "chunk_id": cand.chunk.id,
                    "document_id": cand.chunk.document_id,
                    "version": str(meta.get("version", "")),
                    "source": str(meta.get("source", "")),
                }
            )
        return items

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """同步检索包装。"""
        return asyncio.run(self.search_async(query, top_k=top_k))

    async def rag_query_async(
        self, query: str, strategy: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        执行完整 DeepRAG 策略链路（naive / advanced / self_rag / crag / adaptive / agentic），
        返回生成答案、引用、候选证据、幻觉检测与执行轨迹。
        """
        if not query or not query.strip():
            raise ValueError("query 不能为空")
        await self.initialize()
        chosen_name = (strategy or self.strategies.default).strip().lower()
        runner = self.strategies.get(chosen_name)
        answer: RAGAnswer = await runner.query(query.strip())
        return {
            "query": query.strip(),
            "strategy": chosen_name,
            "answer": answer.answer,
            "citations": answer.citations,
            "hallucination_score": answer.hallucination_score,
            "supported": answer.supported,
            "latency_ms": round(float(answer.latency_ms), 2),
            "trace": answer.trace,
            "metadata": answer.metadata,
            "candidates": [
                {
                    "chunk_id": c.chunk.id,
                    "document_id": c.chunk.document_id,
                    "title": str(c.chunk.metadata.get("title") or c.chunk.metadata.get("source") or ""),
                    "content": str(c.chunk.metadata.get("parent_content") or c.chunk.content),
                    "score": round(float(c.score), 4),
                    "collection": c.chunk.metadata.get("collection", self.collection_name),
                }
                for c in answer.candidates
            ],
        }

    # ── 状态与集合管理 ────────────────────────────────────────────────────────

    async def list_collections_async(self) -> List[str]:
        """列出业务知识集合，排除记忆和嵌套评测命名空间。"""
        all_cols = await self.store.list_collections()
        memory_names = {f"{self.collection_prefix}{s}" for s in self.MEMORY_SUFFIXES}
        return [
            name
            for name in all_cols
            if name.startswith(self.collection_prefix)
            and not name.startswith(f"{self.collection_prefix}eval_")
            and name not in memory_names
        ]

    @property
    def doc_count(self) -> int:
        return asyncio.run(self.doc_count_async())

    async def doc_count_async(self) -> int:
        return await self.store.count()

    async def status_async(self) -> Dict[str, Any]:
        collections = await self.list_collections_async()
        async def count_collection(name):
            if name == self.collection_name:
                return await self.doc_count_async()
            store = build_vector_store(uri=self.milvus_uri, collection=name,
                                       dimension=self.dimension, client=self._milvus_client)
            return await store.count()
        counts = await asyncio.gather(*(count_collection(name) for name in collections))
        collection_chunks = dict(zip(collections, counts))
        return {
            "vector_store": "milvus",
            "milvus_uri": self.milvus_uri,
            "milvus_connected": self._use_server,
            "collection": self.collection_name,
            "collections": collections,
            "total_chunks": sum(counts),
            "primary_collection_chunks": collection_chunks.get(self.collection_name, 0),
            "collection_chunks": collection_chunks,
            "embedding_source": self.models.active_embedding_source,
            "embedding_dimension": self.dimension,
            "chunking_strategy": self.chunking_strategy,
            "reranker_strategy": self.reranker_strategy,
            "default_strategy": self.strategies.default,
            "available_strategies": list(self.strategies.names),
        }

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict[str, Any]]:
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        return await self.search_async(query, top_k=top_k)

    async def deep_rag_handler(self, params: Dict[str, Any], context: Any) -> Dict[str, Any]:
        query = params.get("query", "")
        strategy = params.get("strategy")
        return await self.rag_query_async(query, strategy=strategy)

    async def close(self) -> None:
        if self._owns_models:
            await self.models.close()

    # ── 默认示例文档 ──────────────────────────────────────────────────────────

    async def _load_default_docs_async(self) -> None:
        default_docs = [
            {
                "title": "退款政策",
                "content": (
                    "退款政策说明。"
                    "用户在购买后 7 天内可以申请无理由退款。"
                    "退款申请提交后，系统会在 1-3 个工作日内审核。"
                    "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"
                    "如果商品已发货，需要先完成退货流程才能退款。"
                    "退货运费由用户承担，除非是商品质量问题。"
                    "超过 7 天但未超过 30 天的订单，需要提供商品质量问题的证据才能退款。"
                ),
            },
            {
                "title": "订单查询",
                "content": (
                    "订单查询指南。"
                    "用户可以通过订单号查询订单状态。"
                    "订单状态包括：待支付、已支付、已发货、运输中、已签收、已完成。"
                    "如果订单显示已发货但超过 7 天未收到，可以联系客服申请查件。"
                    "物流信息通常在发货后 24 小时内更新。"
                    "如果订单显示异常，请提供订单号联系客服处理。"
                ),
            },
            {
                "title": "账户安全",
                "content": (
                    "账户安全说明。"
                    "建议用户定期修改密码，密码长度至少 8 位，包含字母和数字。"
                    "如果忘记密码，可以通过绑定的手机号或邮箱重置。"
                    "发现账户异常登录时，系统会自动锁定账户并发送通知。"
                    "用户可以在安全设置中开启两步验证，提高账户安全性。"
                    "不要将密码分享给他人，客服人员不会索要用户密码。"
                ),
            },
            {
                "title": "技术故障排查",
                "content": (
                    "常见技术问题排查。"
                    "应用崩溃：请尝试清除缓存后重启应用，如果问题持续请更新到最新版本。"
                    "登录失败 401 错误：表示认证失败，请检查用户名密码是否正确，或尝试重置密码。"
                    "页面加载慢：检查网络连接，尝试切换 WiFi 或移动数据。"
                    "支付失败：确认银行卡余额充足，检查是否开启了网上支付功能。"
                    "500 服务器错误：这是服务端问题，请稍后重试，如果持续出现请联系技术支持。"
                ),
            },
            {
                "title": "会员与积分",
                "content": (
                    "会员积分规则。"
                    "每消费 1 元累积 1 积分。"
                    "积分可以在下次购物时抵扣，100 积分 = 1 元。"
                    "会员等级分为：普通会员、银卡会员（累计消费 1000 元）、金卡会员（累计消费 5000 元）。"
                    "银卡会员享受 95 折优惠，金卡会员享受 9 折优惠。"
                    "积分有效期为 1 年，过期自动清零。"
                    "生日当月消费可获得双倍积分。"
                ),
            },
            {
                "title": "配送说明",
                "content": (
                    "配送服务说明。"
                    "标准配送：3-5 个工作日送达，免运费（订单满 99 元）。"
                    "加急配送：1-2 个工作日送达，运费 15 元。"
                    "同城配送：当日达或次日达，运费 10 元。"
                    "偏远地区可能需要额外 2-3 天。"
                    "配送时间为每天 9:00-18:00，节假日可能延迟。"
                    "如果需要修改收货地址，请在发货前联系客服。"
                ),
            },
            {
                "title": "发票开具与抬头修改规范",
                "content": (
                    "发票开具与抬头修改规则。"
                    "支持开具电子增值税普通发票与企业增值税专用发票，订单完成后可在账务中心申请，通常 1-3 个工作日内开具并发送至预留邮箱。"
                    "开票前请核对发票类型、发票抬头、纳税人识别号（税号）、接收邮箱及开票金额。"
                    "若发票尚未开具，用户可直接提交新抬头修改申请；若电子发票已开具且需修改抬头或税号，需先申请红冲作废原发票后再重开，跨月发票或已入账报销发票需进入财务人工合规审核。"
                ),
            },
            {
                "title": "重复扣款与支付异常核验 SOP",
                "content": (
                    "重复扣款与支付异常核验规范。"
                    "当用户反馈重复扣款或多扣费时，需优先收集订单号、两笔交易的扣款时间、实付金额、支付渠道（微信/支付宝/银行卡/企业转账）及交易流水号。"
                    "请保留支付凭证截图摘要。若两笔流水属于同一订单的重复扣款，经账务与支付渠道核实后将在 3-5 个工作日原路退回重复扣款部分；在未完成支付流水比对前，系统不直接承诺自动退回。"
                ),
            },
        ]
        await self.add_documents_async(default_docs)
        logger.info("已导入默认知识库到 Milvus: %d 篇文档", len(default_docs))
