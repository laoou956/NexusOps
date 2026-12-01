"""Cross-collection status must count only business knowledge."""
import asyncio

from tooling.knowledge_base import KnowledgeBase


def test_status_sums_business_collections_and_excludes_eval_and_memory(monkeypatch):
    async def exercise():
        kb = KnowledgeBase.__new__(KnowledgeBase)
        kb.collection_prefix, kb.collection_name = 'nexusops_', 'nexusops_knowledge'
        kb.milvus_uri, kb.dimension, kb._milvus_client = 'test', 64, None
        kb._use_server = False
        kb.chunking_strategy, kb.reranker_strategy = 'parent_child', 'none'
        from types import SimpleNamespace
        kb.models = SimpleNamespace(active_embedding_source='fake')
        kb.strategies = SimpleNamespace(default='agentic', names=['agentic'])
        class Store:
            async def list_collections(self):
                return ['nexusops_knowledge','nexusops_billing','nexusops_episodic',
                        'nexusops_user_profile','nexusops_eval_run_billing','other_collection']
            async def count(self):
                return 7
        class OtherStore:
            async def count(self):
                return 12
        kb.store = Store()
        monkeypatch.setattr('tooling.knowledge_base.build_vector_store',lambda **kw: OtherStore())
        result = await kb.status_async()
        assert result['total_chunks'] == 19
        assert result['primary_collection_chunks'] == 7
        assert result['collection_chunks'] == {'nexusops_knowledge':7,'nexusops_billing':12}
    asyncio.run(exercise())
