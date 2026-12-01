from __future__ import annotations

from typing import Protocol


class EmbeddingClient(Protocol):
    """Embedding 能力接口；正式实现和测试替身都只需提供 embed。"""

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class EmbeddingService:
    """在模型客户端外增加输入、数量和向量维度三层 fail-fast 校验。"""

    def __init__(self, client: EmbeddingClient, dimension: int):
        if dimension <= 0:
            raise ValueError("embedding dimension must be positive")
        self.client = client
        self.dimension = dimension

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("embedding input must not be blank")
        vectors = await self.client.embed(texts)
        # 一个文本必须严格对应一个向量；错位会让 Chunk 与向量永久绑定错误。
        if len(vectors) != len(texts):
            raise ValueError(f"embedding count mismatch: expected {len(texts)}, got {len(vectors)}")
        for index, vector in enumerate(vectors):
            # enumerate 同时取得从 0 开始的位置和向量，错误信息可准确指出第几个。
            if len(vector) != self.dimension:
                raise ValueError(
                    "embedding dimension mismatch at "
                    f"{index}: expected {self.dimension}, got {len(vector)}"
                )
        return vectors

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]
