from __future__ import annotations

import asyncio
import math
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .embedding import EmbeddingService
from .models import Candidate, Chunk, RetrievalTrace
from .store import MilvusVectorStore


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for value in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", value):
            chinese = (
                [value]
                if len(value) == 1
                else [value, *[value[i : i + 2] for i in range(len(value) - 1)]]
            )
            tokens.extend(chinese)
        else:
            tokens.append(value)
    return tokens


class SparseRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.documents = [tokenize(chunk.content) for chunk in chunks]
        self.df: defaultdict[str, int] = defaultdict(int)
        for terms in self.documents:
            for term in set(terms):
                self.df[term] += 1

    async def retrieve(self, query: str, top_k: int) -> list[Candidate]:
        query_terms = tokenize(query)
        average = sum(map(len, self.documents)) / max(len(self.documents), 1)
        results = []
        for chunk, terms in zip(self.chunks, self.documents, strict=True):
            score = 0.0
            for term in query_terms:
                frequency = terms.count(term)
                if not frequency:
                    continue
                inverse = math.log(
                    1 + (len(self.documents) - self.df[term] + 0.5) / (self.df[term] + 0.5)
                )
                score += (
                    inverse
                    * frequency
                    * 2.5
                    / (frequency + 1.5 * (1 - 0.75 + 0.75 * len(terms) / average))
                )
            if score:
                results.append(Candidate(chunk, score, sparse_score=score))
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]


def reciprocal_rank_fusion(
    rankings: list[list[Candidate]], k: int = 60, weights: list[float] | None = None
) -> list[Candidate]:
    if k <= 0:
        raise ValueError("RRF k must be positive")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("RRF weights must match rankings")
    fused: dict[str, Candidate] = {}
    scores: defaultdict[str, float] = defaultdict(float)
    for ranking_index, ranking in enumerate(rankings):
        weight = weights[ranking_index] if weights else 1.0
        for rank, candidate in enumerate(ranking, start=1):
            current = fused.get(candidate.chunk.id)
            if current is None:
                current = Candidate(
                    candidate.chunk,
                    0,
                    candidate.dense_score,
                    candidate.sparse_score,
                )
                fused[candidate.chunk.id] = current
            else:
                current.dense_score = max(current.dense_score, candidate.dense_score)
                current.sparse_score = max(current.sparse_score, candidate.sparse_score)
                current.chunk.metadata.update(candidate.chunk.metadata)
            scores[candidate.chunk.id] += weight / (k + rank)
    for chunk_id, candidate in fused.items():
        candidate.score = scores[chunk_id]
    return sorted(fused.values(), key=lambda item: item.score, reverse=True)


class HybridRetriever:
    def __init__(
        self, dense: Callable[[str, int], Awaitable[list[Candidate]]], sparse: SparseRetriever
    ):
        self.dense = dense
        self.sparse = sparse

    async def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        dense = await self.dense(query, top_k * 4)
        sparse = await self.sparse.retrieve(query, top_k * 4)
        return reciprocal_rank_fusion([dense, sparse])[:top_k]


@dataclass(slots=True)
class HybridTrace:
    query: str
    dense_weight: float
    sparse_weight: float
    dense_ids: list[str]
    sparse_ids: list[str]
    fused_ids: list[str]


class MilvusHybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        store: MilvusVectorStore,
        candidate_k: int = 20,
        final_top_k: int = 5,
        rrf_k: int = 60,
        dynamic_weights: bool = True,
    ):
        self.dense = dense
        self.store = store
        self.candidate_k = candidate_k
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k
        self.dynamic_weights = dynamic_weights
        self.last_trace: HybridTrace | None = None

    def weights(self, query: str) -> tuple[float, float]:
        if not self.dynamic_weights:
            return 0.5, 0.5
        length = len(query.strip())
        if length < 10:
            return 0.7, 0.3
        if length > 30:
            return 0.4, 0.6
        return 0.5, 0.5

    async def retrieve(self, query: str, top_k: int | None = None) -> list[Candidate]:
        limit = top_k or self.final_top_k
        dense_results, chunks = await asyncio.gather(
            self.dense.retrieve(query, self.candidate_k), self.store.list_chunks()
        )
        sparse_results = await SparseRetriever(chunks).retrieve(query, self.candidate_k)
        dense_weight, sparse_weight = self.weights(query)
        fused = reciprocal_rank_fusion(
            [dense_results, sparse_results], self.rrf_k, [dense_weight, sparse_weight]
        )[:limit]
        self.last_trace = HybridTrace(
            query,
            dense_weight,
            sparse_weight,
            [item.chunk.id for item in dense_results],
            [item.chunk.id for item in sparse_results],
            [item.chunk.id for item in fused],
        )
        return fused


class DenseRetriever:
    """把查询向量化后从 Milvus 召回，并应用课程设定的相似度阈值。"""

    def __init__(
        self,
        embeddings: EmbeddingService,
        store: MilvusVectorStore,
        top_k: int = 5,
        score_threshold: float = 0.3,
    ):
        self.embeddings = embeddings
        self.store = store
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.last_trace: RetrievalTrace | None = None

    async def retrieve(self, query: str, top_k: int | None = None) -> list[Candidate]:
        if not query.strip():
            raise ValueError("query must not be blank")
        limit = top_k or self.top_k
        vector = await self.embeddings.embed_one(query)
        raw = await self.store.search(vector, limit)
        # Milvus 返回原始 TopK；应用层阈值再次过滤低相关候选。
        selected = [candidate for candidate in raw if candidate.score >= self.score_threshold]
        self.last_trace = RetrievalTrace(
            query=query,
            top_k=limit,
            score_threshold=self.score_threshold,
            raw_count=len(raw),
            selected_ids=[candidate.chunk.id for candidate in selected],
        )
        return selected
