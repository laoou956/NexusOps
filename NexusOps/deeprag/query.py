from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol


class QueryLLM(Protocol):
    async def chat(self, system: str, user: str) -> str: ...


class Intent(StrEnum):
    FACTUAL = "factual"
    PROCEDURAL = "procedural"
    COMPARISON = "comparison"
    ANALYTICAL = "analytical"
    CONVERSATIONAL = "conversational"


@dataclass(slots=True)
class ProcessedQuery:
    original: str
    intent: Intent
    rewritten: str
    hyde: str
    variants: list[str]
    sub_queries: list[str]
    trace: list[str] = field(default_factory=list)

    @property
    def retrieval_queries(self) -> list[str]:
        values = [
            self.original,
            self.rewritten,
            self.hyde,
            *self.variants,
            *self.sub_queries,
        ]
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def _json_value(text: str) -> object:
    match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("LLM response contains no JSON")
    return json.loads(match.group())


def _clean_list(values: object, maximum: int) -> list[str]:
    cleaned: list[str] = []

    def visit(value: object) -> None:
        if isinstance(value, str):
            if value.strip():
                cleaned.append(value.strip())
            return
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        if isinstance(value, dict):
            for key in ("query", "question", "text", "queries", "sub_queries"):
                if key in value:
                    visit(value[key])
                    return
            raise ValueError("query object contains no recognized field")
        raise ValueError("query list contains an unsupported value")

    visit(values)
    return list(dict.fromkeys(cleaned))[:maximum]


class IntentClassifier:
    def __init__(self, llm: QueryLLM):
        self.llm = llm

    async def classify(self, query: str) -> Intent:
        response = await self.llm.chat(
            "你是查询意图分类器，只返回 JSON。",
            "将问题分类为 factual、procedural、comparison、analytical 或 conversational。"
            f"返回对象的 intent 字段。问题：{query}",
        )
        raw = _json_value(response)
        if not isinstance(raw, dict):
            raise ValueError("intent response must be an object")
        return Intent(str(raw["intent"]).lower())


class QueryRewriter:
    def __init__(self, llm: QueryLLM):
        self.llm = llm

    async def rewrite(self, query: str) -> str:
        result = (
            await self.llm.chat(
                "你是检索查询改写器。只返回改写后的一个查询，不解释。",
                f"消除口语和歧义但保留原意：{query}",
            )
        ).strip()
        if not result:
            raise ValueError("query rewrite returned empty text")
        return result


class HyDEGenerator:
    def __init__(self, llm: QueryLLM):
        self.llm = llm

    async def generate(self, query: str) -> str:
        result = (
            await self.llm.chat(
                "你生成用于向量检索的假设性文档，不要声明它是真实答案。",
                f"围绕问题写一段约 100 字、像知识库资料的文本：{query}",
            )
        ).strip()
        if not result:
            raise ValueError("HyDE returned empty text")
        return result


class MultiQueryGenerator:
    def __init__(self, llm: QueryLLM, count: int = 3):
        self.llm = llm
        self.count = count

    async def generate(self, query: str) -> list[str]:
        response = await self.llm.chat(
            "你是多查询生成器，只返回 JSON 数组。",
            f"从不同角度生成 {self.count} 个检索查询，保留原意：{query}",
        )
        return _clean_list(_json_value(response), self.count)


class QueryDecomposer:
    def __init__(self, llm: QueryLLM, maximum: int = 4):
        self.llm = llm
        self.maximum = maximum

    async def decompose(self, query: str) -> list[str]:
        response = await self.llm.chat(
            "你是复杂问题分解器，只返回 JSON 数组。",
            f"拆成最多 {self.maximum} 个可独立检索的子问题；简单问题返回原问题：{query}",
        )
        return _clean_list(_json_value(response), self.maximum)


class QueryEngine:
    def __init__(
        self,
        llm: QueryLLM,
        *,
        rewrite: bool = True,
        hyde: bool = True,
        multi_query: bool = True,
        decomposition: bool = True,
        multi_query_count: int = 3,
        max_sub_queries: int = 4,
    ):
        self.classifier = IntentClassifier(llm)
        self.rewriter = QueryRewriter(llm)
        self.hyde_generator = HyDEGenerator(llm)
        self.multi_generator = MultiQueryGenerator(llm, multi_query_count)
        self.decomposer = QueryDecomposer(llm, max_sub_queries)
        self.enabled = (rewrite, hyde, multi_query, decomposition)

    async def process(self, query: str) -> ProcessedQuery:
        if not query.strip():
            raise ValueError("query must not be blank")
        trace: list[str] = []
        try:
            intent = await self.classifier.classify(query)
            trace.append(f"intent={intent.value}")
        except Exception as exc:
            intent = Intent.FACTUAL
            trace.append(f"intent-fallback={type(exc).__name__}")

        async def safe(label: str, call: object, fallback: object) -> object:
            """把单项模型能力的失败限制在本步骤，避免一次 HyDE 失败拖垮整条查询。"""
            try:
                result = await call  # type: ignore[misc]
                trace.append(label)
                return result
            except Exception as exc:
                trace.append(f"{label}-fallback={type(exc).__name__}")
                return fallback

        rewrite_on, hyde_on, multi_on, decompose_on = self.enabled
        # 下面四项彼此没有依赖，因此先构造协程，再用 gather 并发等待。若改成四次
        # 连续 await，总耗时会接近四次模型调用之和，对初学者来说这是 async 最直观的收益。
        tasks = [
            safe("rewrite", self.rewriter.rewrite(query), query)
            if rewrite_on
            else asyncio.sleep(0, result=query),
            safe("hyde", self.hyde_generator.generate(query), "")
            if hyde_on
            else asyncio.sleep(0, result=""),
            safe("multi-query", self.multi_generator.generate(query), [])
            if multi_on
            else asyncio.sleep(0, result=[]),
            safe("decompose", self.decomposer.decompose(query), [query])
            if decompose_on
            else asyncio.sleep(0, result=[query]),
        ]
        rewritten, hyde, variants, sub_queries = await asyncio.gather(*tasks)
        return ProcessedQuery(
            original=query,
            intent=intent,
            rewritten=str(rewritten),
            hyde=str(hyde),
            variants=list(variants),  # type: ignore[arg-type]
            sub_queries=list(sub_queries),  # type: ignore[arg-type]
            trace=trace,
        )
