"""RAG-ECHO（EchoMind × DeepRAG × Milvus）端到端集成测试。"""

from __future__ import annotations

import asyncio
import pathlib
from unittest.mock import Mock

import pytest

from agents.agent_orchestrator import Request
from agents.tools import build_shared_rag_tools
from rag_bridge.milvus_backend import InMemoryMilvusStore, connect_milvus_client
from rag_bridge.milvus_memory import MilvusMemoryStore
from rag_bridge.model_adapter import UnifiedRAGModels, local_hash_embed
from tooling.knowledge_base import KnowledgeBase
from tooling.tool_manager import MCPToolManager, Tool


class FakeRAGModels(UnifiedRAGModels):
    """无需外部 API 的确定性模型替身，用于验证 DeepRAG × EchoMind 全链路。"""

    def __init__(self, dimension: int = 64):
        self.llm_provider = "local"
        self.embedding_provider = "local"
        self.embedding_model = "fake-local"
        self.embedding_dimension = dimension
        self._active_embedding_source = f"fake-local-{dimension}"
        self._anthropic = None

    async def chat(self, system: str, user: str) -> str:
        if "意图" in system or "intent" in system.lower():
            return "KNOWLEDGE"
        if "复杂度" in system or "SIMPLE" in system or "MULTI_HOP" in system:
            return "SIMPLE"
        if "动作路由器" in system:
            return '{"action":"GENERATE","new_query":"","collections":[],"reason":"evidence sufficient"}'
        if "相关性" in system or "重排" in system:
            return '{"score": 0.9}'
        if "幻觉" in system or "supported" in system.lower():
            return '{"supported": true, "score": 0.95, "reason": "grounded"}'
        if "改写" in system:
            return user.strip()
        return "根据知识库 [1]，购买后 7 天内可申请无理由退款，审核通过后 5-7 个工作日原路退回。"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [local_hash_embed(t, self.embedding_dimension) for t in texts]

    async def rerank(self, query: str, documents: list[str], model: str) -> list[float]:
        return [0.9 for _ in documents]

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def clear_in_memory_milvus():
    InMemoryMilvusStore._registry.clear()
    yield
    InMemoryMilvusStore._registry.clear()


def _disable_remote_milvus(monkeypatch):
    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.setattr("rag_bridge.milvus_backend.connect_milvus_client", lambda uri: None)
    monkeypatch.setattr("tooling.knowledge_base.connect_milvus_client", lambda uri: None)
    monkeypatch.setattr("rag_bridge.milvus_memory.connect_milvus_client", lambda uri: None)


def test_knowledge_base_hybrid_search_and_upsert(monkeypatch):
    async def _run():
        _disable_remote_milvus(monkeypatch)

        models = FakeRAGModels(dimension=64)
        kb = KnowledgeBase(
            milvus_uri="http://test-milvus:19530",
            collection_prefix="test_",
            models=models,
            milvus_client=None,
            chunking_strategy="parent_child",
            reranker_strategy="none",
            seed_demo=False,
        )
        await kb.initialize()
        assert await kb.doc_count_async() == 0

        added = await kb.add_documents_async([
            {"title": "退款政策", "content": "用户在购买后 7 天内可以申请无理由退款，5-7 个工作日原路退回。"},
            {"title": "配送说明", "content": "标准配送 3-5 个工作日送达，满 99 元免运费。"},
        ])
        assert added >= 2
        assert await kb.doc_count_async() == added

        # 覆盖同一文档不应留下旧碎片
        updated = await kb.add_documents_async([
            {"title": "退款政策", "content": "更新版退款政策：支持 7 天无理由退款。"},
        ])
        assert updated >= 1

        results = await kb.search_async("退款政策几天内可以退款", top_k=3)
        assert results
        assert results[0]["title"] == "退款政策"
        assert "score" in results[0] and "dense_score" in results[0] and "sparse_score" in results[0]

    asyncio.run(_run())


def test_deeprag_strategies_and_agentic_excludes_memory_collections(monkeypatch):
    async def _run():
        _disable_remote_milvus(monkeypatch)

        models = FakeRAGModels(dimension=64)
        uri = "http://test-milvus-s4:19530"

        # 预先写入一个记忆集合，验证 Agentic 跨集合检索不会扫到记忆集合
        InMemoryMilvusStore._registry.setdefault(uri, {})["ragecho_episodic"] = {}
        InMemoryMilvusStore._registry[uri]["ragecho_user_profile"] = {}
        InMemoryMilvusStore._registry[uri]["ragecho_eval_run_technical"] = {}

        kb = KnowledgeBase(
            milvus_uri=uri,
            collection_prefix="ragecho_",
            models=models,
            milvus_client=None,
            reranker_strategy="none",
            seed_demo=True,
        )
        await kb.initialize()

        cols = await kb.list_collections_async()
        assert cols == ["ragecho_knowledge"]

        for strategy in ("naive", "advanced", "adaptive", "agentic"):
            res = await kb.rag_query_async("7 天无理由退款怎么办理？", strategy=strategy)
            assert res["strategy"] == strategy
            assert res["answer"]
            assert isinstance(res["trace"], list)
            assert isinstance(res["candidates"], list)

    asyncio.run(_run())


def test_milvus_memory_store_isolation(monkeypatch):
    async def _run():
        monkeypatch.setenv("ECHOMIND_ENV", "development")
        monkeypatch.setattr("rag_bridge.milvus_memory.connect_milvus_client", lambda uri: None)

        models = FakeRAGModels(dimension=64)
        mem_store = MilvusMemoryStore(
            milvus_uri="http://test-milvus-mem:19530",
            collection_prefix="ragecho_",
            models=models,
            client=None,
        )
        await mem_store.store_episodic("e1", "u1", "c1", "用户反馈订单 1001 重复扣款", "full", "2026-11-22T10:00:00")
        await mem_store.store_episodic("e2", "u1", "c2", "用户咨询企业增值税发票抬头修改", "full", "2026-11-22T11:00:00")
        await mem_store.store_episodic("e3", "u2", "c9", "其他用户 u2 的私密订单信息", "full", "2026-11-22T12:00:00")

        hits = await mem_store.search_episodic("u1", "c1", "重复扣款与发票", top_k=5)
        assert any("1001" in h for h in hits)
        assert any("发票" in h for h in hits)
        assert all("u2" not in h for h in hits)

        await mem_store.upsert_profile("user_profile:u1", "u1", "c1", '{"preferences": ["优先退款"]}', "2026-11-22T12:00:00")
        profile = await mem_store.get_profile("user_profile:u1", "u1")
        assert profile == {"preferences": ["优先退款"]}

    asyncio.run(_run())


def test_shared_agent_tools_expose_hybrid_and_deeprag(monkeypatch):
    async def _run():
        _disable_remote_milvus(monkeypatch)

        models = FakeRAGModels(dimension=64)
        kb = KnowledgeBase(
            milvus_uri="http://test-milvus-tools:19530",
            collection_prefix="ragecho_",
            models=models,
            milvus_client=None,
            reranker_strategy="none",
            seed_demo=True,
        )
        await kb.initialize()

        manager = MCPToolManager(api_key="test-key")
        async def _no_rewrite(q: str, n: int = 3):
            return [q]
        async def _no_rerank(q: str, results, top_k: int = 5):
            return results[:top_k]
        manager.rewrite_query = _no_rewrite  # type: ignore[method-assign]
        manager.rerank_results = _no_rerank  # type: ignore[method-assign]
        manager.register(Tool(
            name="knowledge_search",
            description="hybrid",
            handler=kb.search_handler,
            schema={"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]},
        ))
        manager.register(Tool(
            name="deep_rag_query",
            description="deeprag",
            handler=kb.deep_rag_handler,
            schema={"type": "object", "properties": {"query": {"type": "string"}, "strategy": {"type": "string"}}, "required": ["query"]},
        ))

        tools = build_shared_rag_tools(manager)
        assert "search_knowledge_base" in tools
        assert "deep_rag_query" in tools

        req = Request(message="退款政策是什么？", user_id="u1", conv_id="c1")
        search_res = await tools["search_knowledge_base"].handler(req, {"query": "退款政策", "top_k": 3})
        assert search_res["success"] is True
        assert len(search_res["results"]) >= 1

        rag_res = await tools["deep_rag_query"].handler(req, {"query": "退款政策是什么？", "strategy": "agentic"})
        assert rag_res["success"] is True
        assert rag_res["strategy"] == "agentic"
        assert rag_res["answer"]

    asyncio.run(_run())


def test_production_milvus_fail_fast(monkeypatch):
    monkeypatch.setenv("ECHOMIND_ENV", "production")
    with pytest.raises(RuntimeError, match="生产环境 Milvus"):
        connect_milvus_client("http://127.0.0.1:19999")


def test_no_chromadb_imports_in_production_code():
    root = pathlib.Path(__file__).resolve().parent.parent
    for folder in ("api", "agents", "core", "memory", "tooling", "rag_bridge", "deeprag"):
        for py_file in (root / folder).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "import chromadb" not in content, f"发现残留 chromadb 导入: {py_file}"


def test_self_rag_gate_overrides_static_intent_gating(monkeypatch):
    """验证 Self-RAG 检索决策优先于编排器中原有的静态 NON_RAG_INTENTS 门控。"""
    from agents.agent_orchestrator import AgentOrchestrator, AgentResponse, AgentType, RAG_TOOL_NAMES
    from core.intent_recognizer import IntentCategory, UrgencyLevel

    async def _run():
        _disable_remote_milvus(monkeypatch)

        # 1) 模拟场景 A：旧静态规则会把 OTHER 拦截（NON_RAG_INTENTS），但 Self-RAG 判定需要检索
        async def self_rag_allow(query: str):
            return True, "self-rag:knowledge-query"

        orch = AgentOrchestrator(api_key="test-key", rag_gate=self_rag_allow)
        req_other = Request(
            message="DeepRAG 有几个演进阶段？",
            user_id="u1",
            conv_id="c1",
            intent=IntentCategory.OTHER,
            intent_group="other",
            urgency=UrgencyLevel.LOW,
            intent_confidence=0.3,  # 低置信度 OTHER：旧逻辑会直接拦截追问并关闭 RAG
        )

        captured_tools = {}

        async def fake_execute(req: Request, agent_type: AgentType) -> AgentResponse:
            agent = orch._pool[agent_type][0]
            rag_enabled = req.rag_eligible
            tools = agent.get_tools()
            if not rag_enabled:
                tools = {k: v for k, v in tools.items() if k not in RAG_TOOL_NAMES}
            captured_tools["allow"] = set(tools.keys())
            return AgentResponse(agent_type=agent_type, content="DeepRAG 有 4 个演进阶段。", success=True)

        orch._execute = fake_execute  # type: ignore[method-assign]
        res_allow = await orch.run(req_other)
        assert res_allow.rag_eligible is True
        assert res_allow.rag_gated is False
        assert res_allow.rag_decision_source == "self_rag"
        assert res_allow.rag_decision_reason == "self-rag:knowledge-query"
        assert "search_knowledge_base" in captured_tools["allow"]
        assert "deep_rag_query" in captured_tools["allow"]

        # 2) 模拟场景 B：旧静态规则会放行 TECHNICAL，但 Self-RAG 判定为纯寒暄无需检索
        async def self_rag_block(query: str):
            return False, "self-rag:conversational"

        orch.set_rag_gate(self_rag_block)
        req_chat = Request(
            message="你好，谢谢！",
            user_id="u1",
            conv_id="c1",
            intent=IntentCategory.TECHNICAL,
            intent_group="technical",
            urgency=UrgencyLevel.LOW,
            intent_confidence=0.9,
        )

        async def fake_execute_block(req: Request, agent_type: AgentType) -> AgentResponse:
            agent = orch._pool[agent_type][0]
            tools = agent.get_tools()
            if not req.rag_eligible:
                tools = {k: v for k, v in tools.items() if k not in RAG_TOOL_NAMES}
            captured_tools["block"] = set(tools.keys())
            return AgentResponse(agent_type=agent_type, content="不客气！", success=True)

        orch._execute = fake_execute_block  # type: ignore[method-assign]
        res_block = await orch.run(req_chat)
        assert res_block.rag_eligible is False
        assert res_block.rag_gated is True
        assert res_block.rag_decision_source == "self_rag"
        assert "search_knowledge_base" not in captured_tools["block"]
        assert "deep_rag_query" not in captured_tools["block"]

    asyncio.run(_run())


def test_knowledge_base_self_rag_should_retrieve(monkeypatch):
    """验证 KnowledgeBase.should_retrieve_async 直接复用 DeepRAG Stage3DecisionEngine。"""

    class SelfRAGFakeModels(FakeRAGModels):
        async def chat(self, system: str, user: str) -> str:
            if "Self-RAG 检索决策器" in system:
                if "你好" in user:
                    return '{"retrieve": false, "reason": "纯寒暄无需检索"}'
                return '{"retrieve": true, "reason": "涉及具体退款政策"}'
            return await super().chat(system, user)

    async def _run():
        _disable_remote_milvus(monkeypatch)
        kb = KnowledgeBase(
            milvus_uri="http://test-self-rag:19530",
            collection_prefix="ragecho_",
            models=SelfRAGFakeModels(dimension=64),
            milvus_client=None,
            reranker_strategy="none",
            seed_demo=False,
        )
        assert kb.strategies.default == "agentic"
        status = await kb.status_async()
        assert status["default_strategy"] == "agentic"

        need_hi, reason_hi = await kb.should_retrieve_async("你好")
        assert need_hi is False
        assert "寒暄" in reason_hi

        need_policy, reason_policy = await kb.should_retrieve_async("7 天无理由退款怎么申请？")
        assert need_policy is True
        assert "退款" in reason_policy

    asyncio.run(_run())
