"""基于 Milvus 的对话长期记忆存储（情景记忆 Episodic + 用户画像 User Profile）。"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import Any, Dict, List, Optional

from .milvus_backend import connect_milvus_client
from .model_adapter import UnifiedRAGModels

logger = logging.getLogger(__name__)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class MilvusMemoryStore:
    """
    使用 Milvus 替代原 ChromaDB，存储 EchoMind 的二级（情景记忆）与三级（用户画像）记忆。
    开发模式下 Milvus 不可达时自动降级为内存存储；生产模式下 fail-fast。
    """

    def __init__(
        self,
        *,
        milvus_uri: str,
        collection_prefix: str = "ragecho_",
        models: UnifiedRAGModels,
        client: Any | None = None,
    ):
        self.milvus_uri = milvus_uri
        self.collection_prefix = collection_prefix
        self.episodic_collection = f"{collection_prefix}episodic"
        self.profile_collection = f"{collection_prefix}user_profile"
        self._models = models
        self.dimension = models.embedding_dimension

        self._client = client if client is not None else connect_milvus_client(milvus_uri)
        self._use_server = self._client is not None
        self._collections_ready = False

        # 开发模式内存降级存储
        self._mem_episodic: dict[str, dict[str, Any]] = {}
        self._mem_profile: dict[str, dict[str, Any]] = {}

    @property
    def use_server(self) -> bool:
        return self._use_server

    async def ensure_collections(self) -> None:
        if not self._use_server or self._collections_ready:
            return

        def _op() -> None:
            from pymilvus import DataType, MilvusClient

            if not self._client.has_collection(self.episodic_collection):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
                schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=256)
                schema.add_field("user_id", DataType.VARCHAR, max_length=256)
                schema.add_field("conv_id", DataType.VARCHAR, max_length=256)
                schema.add_field("summary", DataType.VARCHAR, max_length=8192)
                schema.add_field("full_text", DataType.VARCHAR, max_length=8192)
                schema.add_field("ts", DataType.VARCHAR, max_length=64)
                schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dimension)
                index = self._client.prepare_index_params()
                index.add_index("embedding", index_type="AUTOINDEX", metric_type="COSINE")
                self._client.create_collection(
                    self.episodic_collection, schema=schema, index_params=index
                )

            if not self._client.has_collection(self.profile_collection):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
                schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=256)
                schema.add_field("user_id", DataType.VARCHAR, max_length=256)
                schema.add_field("conv_id", DataType.VARCHAR, max_length=256)
                schema.add_field("profile_json", DataType.VARCHAR, max_length=16384)
                schema.add_field("updated_at", DataType.VARCHAR, max_length=64)
                schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dimension)
                index = self._client.prepare_index_params()
                index.add_index("embedding", index_type="AUTOINDEX", metric_type="COSINE")
                self._client.create_collection(
                    self.profile_collection, schema=schema, index_params=index
                )

        await asyncio.to_thread(_op)
        self._collections_ready = True

    async def store_episodic(
        self,
        doc_id: str,
        user_id: str,
        conv_id: str,
        summary: str,
        full_text: str,
        ts: str,
    ) -> None:
        vector = (await self._models.embed([summary]))[0]
        if not self._use_server:
            self._mem_episodic[doc_id] = {
                "id": doc_id,
                "user_id": user_id,
                "conv_id": conv_id,
                "summary": summary,
                "full_text": full_text[:500],
                "ts": ts,
                "embedding": vector,
            }
            return

        await self.ensure_collections()
        row = {
            "id": doc_id,
            "user_id": user_id,
            "conv_id": conv_id,
            "summary": summary[:8000],
            "full_text": full_text[:500],
            "ts": ts,
            "embedding": vector,
        }
        await asyncio.to_thread(self._client.upsert, self.episodic_collection, [row])
        await asyncio.to_thread(self._client.flush, self.episodic_collection)

    async def search_episodic(
        self, user_id: str, conv_id: str, query: str, top_k: int = 5
    ) -> List[str]:
        vector = (await self._models.embed([query]))[0]

        if not self._use_server:
            same_conv = [
                (item["summary"], _cosine(vector, item["embedding"]))
                for item in self._mem_episodic.values()
                if item["user_id"] == user_id and item["conv_id"] == conv_id
            ]
            same_conv.sort(key=lambda x: x[1], reverse=True)
            docs = [s for s, _ in same_conv[:top_k]]
            if len(docs) < top_k:
                same_user = [
                    (item["summary"], _cosine(vector, item["embedding"]))
                    for item in self._mem_episodic.values()
                    if item["user_id"] == user_id
                ]
                same_user.sort(key=lambda x: x[1], reverse=True)
                docs.extend(s for s, _ in same_user[:top_k])
            return self._dedupe(docs)[:top_k]

        await self.ensure_collections()
        u = _escape(user_id)
        c = _escape(conv_id)

        def _search(expr: str) -> List[str]:
            res = self._client.search(
                self.episodic_collection,
                [vector],
                limit=top_k,
                filter=expr,
                output_fields=["summary"],
            )
            if not res or not res[0]:
                return []
            out = []
            for hit in res[0]:
                summary = (hit.get("entity") or {}).get("summary", "")
                if isinstance(summary, str) and summary.strip():
                    out.append(summary)
            return out

        docs = await asyncio.to_thread(_search, f'user_id == "{u}" and conv_id == "{c}"')
        if len(docs) < top_k:
            fallback = await asyncio.to_thread(_search, f'user_id == "{u}"')
            docs.extend(fallback)
        return self._dedupe(docs)[:top_k]

    async def upsert_profile(
        self,
        doc_id: str,
        user_id: str,
        conv_id: str,
        profile_json: str,
        updated_at: str,
    ) -> None:
        vector = (await self._models.embed([profile_json]))[0]
        if not self._use_server:
            self._mem_profile[doc_id] = {
                "id": doc_id,
                "user_id": user_id,
                "conv_id": conv_id,
                "profile_json": profile_json,
                "updated_at": updated_at,
                "embedding": vector,
            }
            return

        await self.ensure_collections()
        row = {
            "id": doc_id,
            "user_id": user_id,
            "conv_id": conv_id,
            "profile_json": profile_json[:16000],
            "updated_at": updated_at,
            "embedding": vector,
        }
        await asyncio.to_thread(self._client.upsert, self.profile_collection, [row])
        await asyncio.to_thread(self._client.flush, self.profile_collection)

    async def get_profile(self, doc_id: str, user_id: str) -> Dict[str, Any]:
        if not self._use_server:
            direct = self._mem_profile.get(doc_id)
            if direct:
                return json.loads(direct["profile_json"])
            candidates = [
                item for item in self._mem_profile.values() if item["user_id"] == user_id
            ]
            if not candidates:
                return {}
            candidates.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
            return json.loads(candidates[0]["profile_json"])

        await self.ensure_collections()
        escaped_id = _escape(doc_id)
        escaped_user = _escape(user_id)

        def _query() -> Dict[str, Any]:
            rows = self._client.query(
                self.profile_collection,
                filter=f'id == "{escaped_id}"',
                output_fields=["profile_json", "updated_at"],
                limit=1,
            )
            if rows:
                return json.loads(rows[0]["profile_json"])
            rows = self._client.query(
                self.profile_collection,
                filter=f'user_id == "{escaped_user}"',
                output_fields=["profile_json", "updated_at"],
                limit=10,
            )
            if not rows:
                return {}
            rows.sort(key=lambda r: str(r.get("updated_at", "")), reverse=True)
            return json.loads(rows[0]["profile_json"])

        try:
            return await asyncio.to_thread(_query)
        except Exception:
            return {}

    @staticmethod
    def _dedupe(values: List[str]) -> List[str]:
        seen: set[str] = set()
        out: List[str] = []
        for v in values:
            t = v.strip()
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out
