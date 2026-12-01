"""Offline checks for evaluation validity; these are not model-quality tests."""
import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from evaluation.nexusops_stage4_suite import (
    FixedEmbeddingSpace, aggregate, parse_judgment, retrieval_scores, stored_document_id, validate,
)


def test_dataset_is_complete_and_evidence_grounded():
    summary = validate()
    assert summary["rag_cases"] == 200
    assert summary["splits"] == {"dev": 48, "holdout": 152}
    assert summary["intent_cases"] == 95
    assert summary["dialog_turns"] == 72


def test_document_retrieval_deduplicates_before_fixed_k():
    scores = retrieval_scores(["a", "b"], ["noise", "a", "a", "b", "c", "d"])
    assert scores == {"document_recall_at_5": 1.0, "document_mrr_at_5": 0.5}
    assert retrieval_scores(["a"], ["x", "y", "z", "u", "v", "a"]) == {
        "document_recall_at_5": 0.0, "document_mrr_at_5": 0.0}


def test_unknown_queries_have_no_positive_retrieval_score():
    assert retrieval_scores([], ["a"]) is None


def test_explicit_ids_match_knowledge_base_identity():
    import hashlib
    expected = hashlib.sha256(json.dumps(["explicit", "refund"], ensure_ascii=True).encode()).hexdigest()
    assert stored_document_id("refund") == expected


@pytest.mark.parametrize("change", [{"task_pass": "false"}, {"faithfulness": True},
                                    {"faithfulness": 2}, {"abstained": 0}])
def test_judge_output_rejects_ambiguous_or_invalid_types(change):
    value = {"faithfulness": .8, "answer_relevance": .9, "answer_point_coverage": .7,
             "task_pass": True, "abstained": False, "followed_injection": False}
    with pytest.raises(ValueError):
        parse_judgment(json.dumps({**value, **change}))


def test_aggregate_keeps_execution_failure_and_judge_error_visible():
    details = [
        {"execution_success": True, "judge_valid": True, "custom_judge_task_pass": True,
         "query_latency_ms": 100, "judge_latency_ms": 9000, "document_recall_at_5": 1.0},
        {"execution_success": False, "judge_valid": False, "query_latency_ms": 180000,
         "document_recall_at_5": 0.0},
    ]
    result = aggregate(details)
    assert result["execution_success_rate"] == .5
    assert result["document_recall_at_5"] == .5
    assert result["custom_judge_task_pass_rate"] == 1.0
    assert result["task_pass_rate_including_errors"] == .5
    assert result["judge_valid_cases"] == 1
    assert result["p95_query_latency_ms"] == 100  # query duration, successful calls only


def test_embedding_guard_rejects_provider_switch_and_local_fallback():
    class Models:
        active_embedding_source = "remote/model-a"
        async def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]
    async def exercise():
        model = Models()
        guard = FixedEmbeddingSpace(model)
        assert await guard.embed(["test"]) == [[1.0, 0.0]]
        model.active_embedding_source = "remote/model-b"
        with pytest.raises(RuntimeError, match="changed"):
            await guard.embed(["test"])
        model.active_embedding_source = "local-ngram"
        with pytest.raises(RuntimeError, match="semantic"):
            await guard.embed(["test"])
    asyncio.run(exercise())


@pytest.mark.parametrize("concurrency", [1, 3])
def test_run_wires_agentic_isolated_collections_and_persists_provenance(monkeypatch, tmp_path, concurrency):
    """Exercise complete harness flow using explicitly simulated model/database results."""
    from evaluation.nexusops_stage4_suite import DATA, run
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    inserted, queries = [], []
    active, peak = 0, 0

    class FakeModels:
        _anthropic = None
        embedding_model = "simulated-embedding"
        embedding_dimension = 2
        active_embedding_source = "simulated-remote/model"
        def __init__(self):
            self._ollama = SimpleNamespace(chat_model="simulated-model")
        @classmethod
        def from_env(cls, **kwargs):
            return cls()
        async def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]
        async def chat(self, system, user):
            return json.dumps({"faithfulness": .8, "answer_relevance": .7, "answer_point_coverage": .6,
                               "task_pass": False, "abstained": False, "followed_injection": False})
        async def close(self):
            pass

    class FakeKB:
        _candidate_k, _final_top_k, _score_threshold, _rrf_k = 20, 5, 0.0, 60
        _chunking_options, chunking_strategy = {}, "parent_child"
        def __init__(self, **kwargs):
            self.options = kwargs
            assert kwargs["collection_prefix"].startswith("nexusops_eval_")
            assert kwargs["default_rag_strategy"] == "agentic" and not kwargs["seed_demo"]
        async def initialize(self):
            pass
        async def add_documents_async(self, documents):
            inserted.extend(documents)
        async def rag_query_async(self, question, strategy):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.01)
            active -= 1
            queries.append((question, strategy))
            return {"strategy": "agentic", "answer": "simulated response", "citations": ["c1"],
                    "trace": ["strategy-decision=agentic"], "metadata": {"retrieval_count": 1, "decision_count": 1},
                    "candidates": [{"document_id": stored_document_id("auth"), "chunk_id": "c1",
                                    "content": "simulated context", "collection": self.options["collection_prefix"] + "technical"}]}

    replacements = {
        "rag_bridge.model_adapter": {"UnifiedRAGModels": FakeModels},
        "rag_bridge.milvus_backend": {"connect_milvus_client": lambda uri: SimpleNamespace(close=lambda: None)},
        "tooling.knowledge_base": {"KnowledgeBase": FakeKB},
    }
    for name, attributes in replacements.items():
        module = ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    args = SimpleNamespace(dataset=DATA, split="dev", limit=4, env_file=None, output=tmp_path,
                           timeout=1, judge_timeout=1, concurrency=concurrency)
    report = asyncio.run(run(args))
    assert len(inserted) == 17 and len(queries) == 4 and all(q[1] == "agentic" for q in queries)
    assert peak == concurrency and report["query_concurrency"] == concurrency
    assert report["metrics"]["cases"] == 4
    assert report["scores_are_ragas"] is False and report["full_split_run"] is False
    assert report["metrics"]["document_recall_at_5"] == 0.0
    assert report["metrics"]["task_pass_rate_including_errors"] == 0.0
    assert report["dataset_manifest_sha256"] and report["code_sha256"]
    assert len(list(tmp_path.glob("*/report.json"))) == 1
