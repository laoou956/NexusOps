from __future__ import annotations

import json
import re

import httpx
from openai import AsyncOpenAI


class OllamaModels:
    def __init__(self, base_url: str, chat_model: str, embedding_model: str, timeout: float = 60):
        root = base_url.rstrip("/").removesuffix("/v1")
        self._root = root
        self._chat = AsyncOpenAI(base_url=root + "/v1", api_key="ollama", timeout=timeout)
        self._http = httpx.AsyncClient(base_url=root, timeout=timeout)
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    @staticmethod
    def _valid_unicode(text: str) -> str:
        """Repair surrogate code points before an HTTP client encodes JSON as UTF-8.

        A Python ``str`` can contain UTF-16 surrogate code points even though those
        code points are illegal in UTF-8. This can happen after terminal paste or
        when text crosses a UTF-16 based integration boundary. The round trip joins
        a valid high/low pair into its real Unicode character and replaces an
        unpaired surrogate with U+FFFD, so JSON serialization is always safe.
        """
        if not any(0xD800 <= ord(character) <= 0xDFFF for character in text):
            return text
        return text.encode("utf-16-le", errors="surrogatepass").decode(
            "utf-16-le", errors="replace"
        )

    async def chat(self, system: str, user: str) -> str:
        system = self._valid_unicode(system)
        user = self._valid_unicode(user)
        response = await self._chat.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
        )
        return response.choices[0].message.content or ""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        texts = [self._valid_unicode(text) for text in texts]
        response = await self._http.post(
            "/api/embed", json={"model": self.embedding_model, "input": texts}
        )
        response.raise_for_status()
        return response.json()["embeddings"]

    async def rerank(self, query: str, documents: list[str], model: str) -> list[float]:
        query = self._valid_unicode(query)
        documents = [self._valid_unicode(document) for document in documents]
        response = await self._http.post(
            "/api/rerank", json={"model": model, "query": query, "documents": documents}
        )
        if response.is_success:
            indexed = {
                item["index"]: item["relevance_score"] for item in response.json()["results"]
            }
            return [indexed.get(i, 0.0) for i in range(len(documents))]
        scores: list[float] = []
        for start in range(0, len(documents), 4):
            batch = documents[start : start + 4]
            batch_scores = await self._llm_rerank_batch(query, batch)
            if len(batch_scores) != len(batch):
                batch_scores = []
                for document in batch:
                    single = await self._llm_rerank_batch(query, [document])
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
        values = self._parse_rerank_scores(raw)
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

    @staticmethod
    def _parse_rerank_scores(raw: str) -> list[object]:
        array = re.search(r"\[.*\]", raw, re.DOTALL)
        if array:
            parsed = json.loads(array.group())
            if not isinstance(parsed, list):
                raise ValueError("LLM reranker result is not a JSON array")
            flattened: list[object] = []
            for item in parsed:
                if isinstance(item, str) and item.strip().startswith("["):
                    nested = json.loads(item)
                    if not isinstance(nested, list):
                        raise ValueError("LLM reranker nested result is not an array")
                    flattened.extend(nested)
                else:
                    flattened.append(item)
            return flattened
        obj = re.search(r"\{.*\}", raw, re.DOTALL)
        if obj:
            parsed = json.loads(obj.group())
            if isinstance(parsed, dict) and ("score" in parsed or "relevance_score" in parsed):
                return [parsed]
        stripped = raw.strip()
        if re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", stripped):
            return [float(stripped)]
        raise ValueError("LLM reranker returned no supported JSON score")

    async def close(self) -> None:
        await self._http.aclose()
        await self._chat.close()
