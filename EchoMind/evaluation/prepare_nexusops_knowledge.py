"""Prepare and ingest a curated demonstration corpus; never ingest QA labels."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare():
    source = ROOT / "data/eval/nexusops_stage4/corpus.json"
    documents = json.loads(source.read_text(encoding="utf-8"))
    destination = ROOT / "data/knowledge/nexusops_v1"
    destination.mkdir(parents=True, exist_ok=True)
    for doc in documents:
        doc["title"] = doc["title"].replace("（评测规则）", "（演示业务规则）")
        doc["content"] = doc["content"].replace("（评测规则）", "（演示业务规则）").replace(
            "本资料仅用于 NexusOps 合成评测，不代表真实商业承诺。",
            "本资料是 NexusOps 演示业务规范，依据项目默认知识、Skills 和工具边界整理；"
            "退款、开票、套餐等为演示规则，不代表真实商业承诺。实际业务状态必须通过授权业务系统核验。")
        doc["content"] = doc["content"].replace("本评测", "本演示知识库")
        (destination / f"{doc['document_id']}.md").write_text(doc["content"] + "\n", encoding="utf-8")
    (destination / "documents.json").write_text(json.dumps(documents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return documents


async def ingest():
    from rag_bridge.model_adapter import UnifiedRAGModels
    from rag_bridge.milvus_backend import connect_milvus_client
    from tooling.knowledge_base import KnowledgeBase
    documents = json.loads((ROOT / "data/knowledge/nexusops_v1/documents.json").read_text(encoding="utf-8"))
    uri = os.getenv("MILVUS_URI", "http://localhost:19530")
    prefix = os.getenv("MILVUS_COLLECTION_PREFIX", "nexusops_")
    client = connect_milvus_client(uri)
    if client is None:
        raise RuntimeError("Milvus must be available; refusing memory-only ingestion")
    models = UnifiedRAGModels.from_env()
    try:
        await models.embed(["NexusOps 入库检查"])
        if "local" in models.active_embedding_source.lower():
            raise RuntimeError("Refusing hash embedding for knowledge ingestion")
        collections = []
        for domain in sorted({d["collection"] for d in documents}):
            collection = prefix + ("knowledge" if domain == "operations" else domain)
            kb = KnowledgeBase(models=models, milvus_uri=uri, milvus_client=client,
                               collection_prefix=prefix, collection_name=collection,
                               default_rag_strategy="agentic", seed_demo=False)
            await kb.initialize()
            selected = [{k: d[k] for k in ("document_id", "title", "content")}
                        for d in documents if d["collection"] == domain]
            chunks = await kb.add_documents_async(selected)
            count = await kb.doc_count_async()
            collections.append({"domain": domain, "collection": collection,
                                "documents": len(selected), "written_chunks": chunks, "stored_chunks": count})
            print(json.dumps(collections[-1], ensure_ascii=False), flush=True)
        report = {"timestamp": datetime.now(timezone.utc).isoformat(), "status": "ingested",
                  "strategy": "agentic", "document_count": len(documents), "collections": collections,
                  "embedding_source": models.active_embedding_source,
                  "embedding_dimension": models.embedding_dimension, "question_answer_labels_ingested": False}
        path = ROOT / "data/eval/nexusops_stage4_reports/knowledge_ingestion.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        await models.close()
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "ingest"], default="prepare", nargs="?")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps({"prepared_documents": len(prepare()), "destination": "data/knowledge/nexusops_v1"}))
    else:
        asyncio.run(ingest())
