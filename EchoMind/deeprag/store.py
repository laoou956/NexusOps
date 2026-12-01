from __future__ import annotations

import asyncio
from typing import Any

from pymilvus import DataType, MilvusClient

from .models import Candidate, Chunk


class MilvusVectorStore:
    """把同步 pymilvus API 包装成不阻塞事件循环的异步存储边界。"""

    def __init__(self, uri: str, collection: str, dimension: int, client: Any | None = None):
        self.client: Any = client or MilvusClient(uri=uri)
        self.collection = collection
        self.dimension = dimension

    async def ensure_collection(self, recreate: bool = False) -> None:
        def operation() -> None:
            # recreate 是显式破坏性选项；默认路径只在 Collection 不存在时创建。
            if recreate and self.client.has_collection(self.collection):
                self.client.drop_collection(self.collection)
            if self.client.has_collection(self.collection):
                return
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=256)
            schema.add_field("document_id", DataType.VARCHAR, max_length=256)
            schema.add_field("content", DataType.VARCHAR, max_length=65535)
            schema.add_field("parent_id", DataType.VARCHAR, max_length=256)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dimension)
            index = self.client.prepare_index_params()
            index.add_index("embedding", index_type="AUTOINDEX", metric_type="COSINE")
            self.client.create_collection(self.collection, schema=schema, index_params=index)

        # pymilvus 2.x 客户端是同步 API，统一放到工作线程，调用方仍可使用 await。
        await asyncio.to_thread(operation)

    async def exists(self) -> bool:
        def operation() -> bool:
            return bool(self.client.has_collection(self.collection))

        return await asyncio.to_thread(operation)

    async def list_collections(self) -> list[str]:
        def operation() -> list[str]:
            result: Any = self.client.list_collections()
            return list(result)

        return await asyncio.to_thread(operation)

    async def drop_collection(self) -> bool:
        if not await self.exists():
            return False
        await asyncio.to_thread(self.client.drop_collection, self.collection)
        return True

    async def delete_by_source(self, source: str) -> int:
        if not await self.exists():
            return 0
        escaped = source.replace("\\", "\\\\").replace('"', '\\"')
        # Milvus filter 是字符串表达式，路径中的反斜杠和双引号必须先转义。
        result = await asyncio.to_thread(
            self.client.delete, self.collection, filter=f'source == "{escaped}"'
        )
        await asyncio.to_thread(self.client.flush, self.collection)
        return int(result.get("delete_count", 0))

    async def insert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunk and embedding counts differ")
        for vector in embeddings:
            if len(vector) != self.dimension:
                raise ValueError("embedding dimension does not match collection")
        # zip(strict=True) 要求两个列表等长；即使前面的显式校验被重构，也不会静默截断。
        rows = [
            {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "content": chunk.content,
                "parent_id": chunk.parent_id or "",
                "embedding": vector,
                **chunk.metadata,
            }
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        if rows:
            await asyncio.to_thread(self.client.upsert, self.collection, rows)
            await asyncio.to_thread(self.client.flush, self.collection)

    async def search(self, vector: list[float], top_k: int = 5) -> list[Candidate]:
        result = await asyncio.to_thread(
            self.client.search,
            self.collection,
            [vector],
            limit=top_k,
            output_fields=[
                "document_id",
                "content",
                "parent_id",
                "source",
                "title",
                "format",
                "parent_content",
            ],
        )
        candidates = []
        for hit in result[0]:
            entity: dict[str, Any] = hit["entity"]
            chunk = Chunk(
                str(hit["id"]),
                entity["content"],
                entity["document_id"],
                entity.get("parent_id") or None,
                metadata={
                    key: value
                    for key in ("source", "title", "format", "parent_content")
                    if (value := entity.get(key)) is not None
                },
            )
            candidates.append(
                Candidate(chunk, float(hit["distance"]), dense_score=float(hit["distance"]))
            )
        return candidates

    async def list_chunks(self, limit: int = 10000) -> list[Chunk]:
        rows = await asyncio.to_thread(
            self.client.query,
            self.collection,
            filter="",
            output_fields=[
                "id",
                "document_id",
                "content",
                "parent_id",
                "source",
                "title",
                "format",
                "parent_content",
            ],
            limit=limit,
        )
        return [
            Chunk(
                str(row["id"]),
                str(row["content"]),
                str(row["document_id"]),
                str(row.get("parent_id") or "") or None,
                {
                    key: value
                    for key in ("source", "title", "format", "parent_content")
                    if (value := row.get(key)) is not None
                },
            )
            for row in rows
        ]
