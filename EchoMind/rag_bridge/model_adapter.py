"""统一模型适配器：让 DeepRAG Engine 同时兼容 EchoMind 的 Anthropic/DeepSeek LLM 与 Ollama/SiliconFlow/本地 Embedding。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from typing import Any, Optional

import httpx
from anthropic import AsyncAnthropic

from core.llm_utils import anthropic_client_kwargs, extract_text_content
from deeprag.ollama import OllamaModels

logger = logging.getLogger(__name__)


def local_hash_embed(text: str, dimension: int = 768) -> list[float]:
    """确定性本地字符 n-gram 向量（L2 归一化），用于无外部 Embedding 服务时的开发/测试兜底。"""
    vec = [0.0] * dimension
    cleaned = " ".join(text.lower().split())
    if not cleaned:
        vec[0] = 1.0
        return vec

    tokens: list[str] = []
    # 字符 2-gram / 3-gram 兼顾中英文语义重叠
    for n in (2, 3):
        if len(cleaned) >= n:
            tokens.extend(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))
    # 加上词级 token
    tokens.extend(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", cleaned))

    if not tokens:
        tokens = [cleaned]

    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dimension
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


class UnifiedRAGModels:
    """
    同时满足 DeepRAG 的 ChatModel / EmbeddingClient / RerankClient 协议。

    - Chat:
        * anthropic: 复用 EchoMind 的 ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL / ANTHROPIC_MODEL
        * ollama: 调用本地或远程 Ollama OpenAI 兼容接口
        * auto: 优先 Anthropic（配置了 API Key 时），否则 Ollama
    - Embedding:
        * ollama: 调用 Ollama /api/embed（如 nomic-embed-text，768 维）
        * siliconflow: 调用 OpenAI 兼容 /v1/embeddings（如 BAAI/bge-m3，1024 维）
        * local: 本地确定性 n-gram 向量（默认 768 维，仅开发/离线推荐）
        * auto: 依次尝试 ollama -> siliconflow -> local（production 环境禁止回退到 local）
    """

    def __init__(
        self,
        *,
        llm_provider: str = "auto",
        anthropic_api_key: str = "",
        anthropic_base_url: Optional[str] = None,
        anthropic_model: str = "claude-3-5-sonnet-20241022",
        ollama_base_url: str = "http://localhost:11434",
        ollama_chat_model: str = "qwen2.5",
        embedding_provider: str = "auto",
        embedding_model: str = "nomic-embed-text",
        embedding_dimension: int = 768,
        embedding_api_url: str = "https://api.siliconflow.cn/v1/embeddings",
        embedding_api_key: str = "",
        timeout: float = 60.0,
    ):
        self.llm_provider = (llm_provider or "auto").strip().lower()
        self.embedding_provider = (embedding_provider or "auto").strip().lower()
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self.embedding_api_url = embedding_api_url
        self.embedding_api_key = embedding_api_key.strip()
        self.timeout = timeout

        self._anthropic_model = anthropic_model
        self._anthropic: Optional[AsyncAnthropic] = None
        if anthropic_api_key:
            kwargs: dict[str, Any] = anthropic_client_kwargs(anthropic_api_key, anthropic_base_url)
            self._anthropic = AsyncAnthropic(**kwargs)

        self._ollama = OllamaModels(
            base_url=ollama_base_url,
            chat_model=ollama_chat_model,
            embedding_model=embedding_model,
            timeout=timeout,
        )
        self._http = httpx.AsyncClient(timeout=timeout)
        self._active_embedding_source: str = self.embedding_provider

    @classmethod
    def from_env(
        cls,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> UnifiedRAGModels:
        emb_provider = os.getenv("DEEPRAG_EMBEDDING_PROVIDER", "auto").strip().lower()
        default_dim = 1024 if emb_provider == "siliconflow" else 768
        dim = int(os.getenv("DEEPRAG_EMBEDDING_DIM", str(default_dim)))
        default_emb_model = (
            "BAAI/bge-m3" if emb_provider == "siliconflow" else "nomic-embed-text"
        )
        return cls(
            llm_provider=os.getenv("DEEPRAG_LLM_PROVIDER", "auto"),
            anthropic_api_key=api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", ""),
            anthropic_base_url=base_url if base_url is not None else (os.getenv("ANTHROPIC_BASE_URL", "").strip() or None),
            anthropic_model=model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5").strip(),
            embedding_provider=emb_provider,
            embedding_model=os.getenv("DEEPRAG_EMBEDDING_MODEL", default_emb_model).strip(),
            embedding_dimension=dim,
            embedding_api_url=os.getenv(
                "DEEPRAG_EMBEDDING_URL", "https://api.siliconflow.cn/v1/embeddings"
            ).strip(),
            embedding_api_key=os.getenv(
                "DEEPRAG_EMBEDDING_API_KEY", os.getenv("SILICONFLOW_API_KEY", "")
            ),
            timeout=float(os.getenv("DEEPRAG_TIMEOUT_S", "45")),
        )

    @property
    def active_embedding_source(self) -> str:
        return self._active_embedding_source

    async def chat(self, system: str, user: str) -> str:
        system = OllamaModels._valid_unicode(system)
        user = OllamaModels._valid_unicode(user)

        use_anthropic = (
            self.llm_provider == "anthropic"
            or (self.llm_provider == "auto" and self._anthropic is not None)
        )
        if use_anthropic and self._anthropic is not None:
            # Reasoning providers can exhaust the budget before producing text.
            # Retry truncation once with a bounded larger budget; never accept
            # partial JSON or silently turn an empty response into an answer.
            budget = int(os.getenv("DEEPRAG_LLM_MAX_TOKENS", "8192"))
            if not 1 <= budget <= 16384:
                raise ValueError("DEEPRAG_LLM_MAX_TOKENS must be between 1 and 16384")
            for attempt in range(2):
                resp = await self._anthropic.messages.create(
                    model=self._anthropic_model,
                    max_tokens=budget,
                    temperature=0.0,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                text = extract_text_content(resp.content)
                if getattr(resp, "stop_reason", None) == "max_tokens":
                    if attempt == 0 and budget < 16384:
                        budget = min(budget * 2, 16384)
                        logger.warning("RAG model output truncated; retrying once with budget=%s", budget)
                        continue
                    raise RuntimeError("RAG language model output truncated after bounded retry")
                if not text.strip():
                    raise RuntimeError("RAG language model returned no text")
                return text

        return await self._ollama.chat(system, user)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [OllamaModels._valid_unicode(t) for t in texts]
        is_prod = os.getenv("ECHOMIND_ENV", "development").lower() == "production"

        if self.embedding_provider == "local":
            self._active_embedding_source = f"local-ngram-{self.embedding_dimension}"
            return [local_hash_embed(t, self.embedding_dimension) for t in cleaned]

        if self.embedding_provider == "ollama":
            self._active_embedding_source = f"ollama/{self.embedding_model}"
            return await self._ollama.embed(cleaned)

        if self.embedding_provider in {"siliconflow", "openai"}:
            self._active_embedding_source = f"{self.embedding_provider}/{self.embedding_model}"
            return await self._embed_openai_compatible(cleaned)

        # auto 模式：优先 Ollama -> SiliconFlow -> 本地兜底（非生产）
        try:
            vectors = await self._ollama.embed(cleaned)
            if vectors and len(vectors[0]) == self.embedding_dimension:
                self._active_embedding_source = f"ollama/{self.embedding_model}"
                return vectors
        except Exception as exc:
            logger.debug("Ollama embedding 不可用，尝试下一方案: %s", type(exc).__name__)

        if self.embedding_api_key:
            try:
                vectors = await self._embed_openai_compatible(cleaned)
                if vectors and len(vectors[0]) == self.embedding_dimension:
                    self._active_embedding_source = f"remote/{self.embedding_model}"
                    return vectors
            except Exception as exc:
                logger.warning("远程 Embedding 调用失败: %s", type(exc).__name__)

        if is_prod:
            raise RuntimeError(
                "生产环境未配置可用的 Embedding 服务（Ollama / SiliconFlow 均不可用）"
            )

        self._active_embedding_source = f"local-ngram-{self.embedding_dimension}"
        return [local_hash_embed(t, self.embedding_dimension) for t in cleaned]

    async def _embed_openai_compatible(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.embedding_api_key}"
        resp = await self._http.post(
            self.embedding_api_url,
            headers=headers,
            json={"model": self.embedding_model, "input": texts, "encoding_format": "float"},
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        data.sort(key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in data]

    async def rerank(self, query: str, documents: list[str], model: str) -> list[float]:
        if not documents:
            return []
        if self.llm_provider == "ollama" or self._anthropic is None:
            return await self._ollama.rerank(query, documents, model)

        # 使用当前配置的 Anthropic/DeepSeek Chat 模型做分批重排
        scores: list[float] = []
        for start in range(0, len(documents), 4):
            batch = documents[start : start + 4]
            batch_scores = await self._llm_rerank_batch(query, batch)
            if len(batch_scores) != len(batch):
                batch_scores = []
                for doc in batch:
                    single = await self._llm_rerank_batch(query, [doc])
                    if len(single) != 1:
                        raise ValueError("LLM reranker could not score one document")
                    batch_scores.extend(single)
            scores.extend(batch_scores)
        return scores

    async def _llm_rerank_batch(self, query: str, documents: list[str]) -> list[float]:
        single = len(documents) == 1
        prompt = (
            f"查询：{query}\n候选数量：{len(documents)}\n"
            "严格按候选编号顺序分别给 0 到 1 的相关性分数。"
            + (
                '只返回 {"score": 0.0} 形式的 JSON 对象。\n'
                if single
                else "返回长度与候选数量完全相同的 JSON 数组。\n"
            )
            + "\n".join(f"候选 {i}: {text}" for i, text in enumerate(documents))
        )
        raw = await self.chat("你是检索重排器。只返回纯 JSON，不使用代码围栏。", prompt)
        values = OllamaModels._parse_rerank_scores(raw)
        scores: list[float] = []
        for value in values:
            raw_score = (
                value.get("score", value.get("relevance_score"))
                if isinstance(value, dict)
                else value
            )
            if raw_score is None:
                raise ValueError("LLM reranker item contains no score")
            if not isinstance(raw_score, (int, float, str)):
                raise ValueError("LLM reranker score is not numeric")
            scores.append(float(raw_score))
        return scores

    async def close(self) -> None:
        await self._http.aclose()
        await self._ollama.close()
        if self._anthropic is not None:
            await self._anthropic.close()
