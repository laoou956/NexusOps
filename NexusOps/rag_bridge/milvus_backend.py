"""Milvus 向量存储适配器与开发模式内存降级实现。"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any, Optional

from deeprag.models import Candidate, Chunk
from deeprag.store import MilvusVectorStore

logger = logging.getLogger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class InMemoryMilvusStore:
    """
    开发/测试环境在未启动 Milvus 时的内存降级实现。
    完整兼容 deeprag.store.MilvusVectorStore 的异步协议及扩展方法。
    """

    # 按 uri + collection 共享，便于跨实例/跨集合检索
    _registry: dict[str, dict[str, dict[str, tuple[Chunk, list[float]]]]] = {}

    def __init__(self, uri: str, collection: str, dimension: int):
        self.uri = uri
        self.collection = collection
        self.dimension = dimension
        self.is_memory_fallback = True
        self._ns = self._registry.setdefault(uri, {})

    def _bucket(self) -> dict[str, tuple[Chunk, list[float]]]:
        return self._ns.setdefault(self.collection, {})

    async def ensure_collection(self, recreate: bool = False) -> None:
        if recreate:
            self._ns[self.collection] = {}
        else:
            self._ns.setdefault(self.collection, {})

    async def exists(self) -> bool:
        return self.collection in self._ns

    async def list_collections(self) -> list[str]:
        return sorted(self._ns.keys())

    async def drop_collection(self) -> bool:
        return self._ns.pop(self.collection, None) is not None

    async def delete_by_source(self, source: str) -> int:
        bucket = self._ns.get(self.collection)
        if not bucket:
            return 0
        to_delete = [
            cid for cid, (chunk, _) in bucket.items() if chunk.metadata.get("source") == source
        ]
        for cid in to_delete:
            del bucket[cid]
        return len(to_delete)

    async def delete_by_document_id(self, document_id: str) -> int:
        bucket = self._ns.get(self.collection)
        if not bucket:
            return 0
        to_delete = [
            cid for cid, (chunk, _) in bucket.items() if chunk.document_id == document_id
        ]
        for cid in to_delete:
            del bucket[cid]
        return len(to_delete)

    async def insert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunk and embedding counts differ")
        for vector in embeddings:
            if len(vector) != self.dimension:
                raise ValueError("embedding dimension does not match collection")
        bucket = self._bucket()
        for chunk, vector in zip(chunks, embeddings, strict=True):
            bucket[chunk.id] = (chunk, list(vector))

    async def search(self, vector: list[float], top_k: int = 5) -> list[Candidate]:
        bucket = self._ns.get(self.collection, {})
        scored = [
            (chunk, _cosine_similarity(vector, emb)) for chunk, emb in bucket.values()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            Candidate(chunk, float(score), dense_score=float(score))
            for chunk, score in scored[:top_k]
        ]

    async def list_chunks(self, limit: int = 10000) -> list[Chunk]:
        bucket = self._ns.get(self.collection, {})
        return [chunk for chunk, _ in list(bucket.values())[:limit]]

    async def count(self) -> int:
        return len(self._ns.get(self.collection, {}))


class MilvusStoreAdapter(MilvusVectorStore):
    """在 DeepRAG 的 MilvusVectorStore 基础上补充 count / delete_by_document_id。"""

    is_memory_fallback = False

    def __init__(self, uri: str, collection: str, dimension: int, client: Any | None = None):
        super().__init__(uri=uri, collection=collection, dimension=dimension, client=client)
        self.uri = uri

    async def delete_by_document_id(self, document_id: str) -> int:
        if not await self.exists():
            return 0
        escaped = document_id.replace("\\", "\\\\").replace('"', '\\"')
        result = await asyncio.to_thread(
            self.client.delete, self.collection, filter=f'document_id == "{escaped}"'
        )
        await asyncio.to_thread(self.client.flush, self.collection)
        return int(result.get("delete_count", 0))

    async def count(self) -> int:
        if not await self.exists():
            return 0

        def _op() -> int:
            stats = self.client.get_collection_stats(self.collection)
            return int(stats.get("row_count", 0))

        return await asyncio.to_thread(_op)


def connect_milvus_client(uri: str) -> Optional[Any]:
    """
    尝试连接 Milvus 服务。
    - 生产环境（ECHOMIND_ENV=production）连不上时直接抛异常（fail-fast）。
    - 非生产环境连不上时返回 None，由调用方降级为内存存储。
    """
    try:
        from pymilvus import MilvusClient

        timeout = float(os.getenv("MILVUS_CONNECT_TIMEOUT_S", "5"))
        client = MilvusClient(uri=uri, timeout=timeout)
        client.list_collections()
        logger.info("Milvus 已连接: %s", uri)
        return client
    except Exception as exc:
        if os.getenv("ECHOMIND_ENV", "development").lower() == "production":
            raise RuntimeError(f"生产环境 Milvus ({uri}) 不可用，禁止降级为内存存储") from exc
        logger.warning("Milvus (%s) 暂不可用，开发模式降级为内存向量存储: %s", uri, exc)
        return None


def build_vector_store(
    uri: str,
    collection: str,
    dimension: int,
    client: Any | None = None,
) -> MilvusStoreAdapter | InMemoryMilvusStore:
    """根据 Milvus 连接状态构造正式 MilvusStoreAdapter 或开发降级 InMemoryMilvusStore。"""
    resolved = client if client is not None else connect_milvus_client(uri)
    if resolved is not None:
        return MilvusStoreAdapter(uri=uri, collection=collection, dimension=dimension, client=resolved)
    return InMemoryMilvusStore(uri=uri, collection=collection, dimension=dimension)
