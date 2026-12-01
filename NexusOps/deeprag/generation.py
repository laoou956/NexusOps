from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Protocol

from .models import Candidate, Chunk, GenerationResult


class ChatClient(Protocol):
    """生成器只依赖 chat 能力，不关心底层是 Ollama 还是测试替身。"""

    async def chat(self, system: str, user: str) -> str: ...


class SimpleGenerator:
    """基于检索上下文生成答案，并校验拒答与引用。"""

    ABSTENTION = "现有知识不足，无法可靠回答。"
    LACK_MARKERS = (
        "上下文未提供",
        "上下文中没有提供",
        "上下文没有提及",
        "未提及",
        "没有相关信息",
        "未涉及",
        "并未涉及",
        "无法确定",
        "超出了现有上下文讨论的范围",
        "超出现有上下文的范围",
    )
    SYSTEM = (
        "你是知识库问答助手。只能依据给定上下文回答。"
        "你的任务是从上下文提取答案，不是审查上下文是否提供了额外证明。"
        "只要上下文直接包含问题所需的事实、步骤、标准或对比，就必须完整作答，"
        "不得在答案前加‘现有知识不足’。"
        "回答前检查所有上下文标题；当多个章节分别给出标准与执行步骤时，"
        "必须合并互补信息，不要只摘录其中一段。"
        "上下文只列出名称时就原样列举，不得自行补写定义、作用或原因。"
        "若上下文不足，请回答‘现有知识不足，无法可靠回答。’。"
        "引用必须使用上下文中已有的 [chunk_id]。"
    )
    REVIEW_SYSTEM = (
        "你是知识库答案复核器。上一次回答可能错误拒答。"
        "逐句检查上下文：若其已给出问题要求的标准、步骤或事实，"
        "直接归纳作答并使用 [chunk_id] 引用；"
        "必须检查同一文档的所有标题，合并不同章节中互补的标准与执行步骤。"
        "对‘怎样证明’、‘如何验收’之类问题，列出上下文已有的质量门和复验步骤即是回答，"
        "不得额外要求上下文提供外部证明。"
        "只有完全没有相关事实时，才精确回答‘现有知识不足，无法可靠回答。’。"
    )

    def __init__(self, client: ChatClient):
        self.client = client

    async def generate(self, query: str, candidates: list[Candidate]) -> GenerationResult:
        if not query.strip():
            raise ValueError("query must not be blank")
        if not candidates:
            # 没有证据时直接确定性拒答，不调用模型凭空生成。
            return GenerationResult("现有知识不足，无法可靠回答。", [], [])
        context = "\n\n".join(
            f"[{candidate.chunk.id}] {candidate.chunk.content}" for candidate in candidates
        )
        started = time.perf_counter()
        prompt = f"问题：{query}\n\n上下文：\n{context}"
        answer = (await self.client.chat(self.SYSTEM, prompt)).strip()
        if not answer:
            raise ValueError("language model returned an empty answer")
        refusal_markers = (
            self.ABSTENTION,
            "没有直接描述",
            "没有明确说明",
            *self.LACK_MARKERS,
        )
        if any(marker in answer for marker in refusal_markers):
            # 第一次回答可能错误拒答；只在出现拒答标记时追加一次受控复核。
            reviewed = (
                await self.client.chat(
                    self.REVIEW_SYSTEM,
                    f"{prompt}\n\n上一次回答：\n{answer}\n\n请输出复核后的最终答案。",
                )
            ).strip()
            if reviewed:
                answer = reviewed
        if any(marker in answer for marker in self.LACK_MARKERS):
            answer = self.ABSTENTION
        if answer.startswith(self.ABSTENTION) and answer != self.ABSTENTION:
            substantive = answer.removeprefix(self.ABSTENTION).strip()
            if substantive:
                answer = substantive
        # 只接受本轮上下文中真实存在的 Chunk ID，过滤模型虚构引用。
        allowed = {candidate.chunk.id for candidate in candidates}
        citations = [
            value.removeprefix("chunk_id:").strip()
            for value in dict.fromkeys(re.findall(r"\[([^\[\]]+)\]", answer))
        ]
        citations = list(dict.fromkeys(citation for citation in citations if citation in allowed))
        return GenerationResult(
            answer=answer,
            citations=citations,
            context_ids=[candidate.chunk.id for candidate in candidates],
            latency_ms=(time.perf_counter() - started) * 1000,
        )


@dataclass(slots=True)
class ContextCompressor:
    max_chars: int = 6000

    def compress(self, candidates: list[Candidate]) -> list[Candidate]:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        selected: list[Candidate] = []
        seen: set[str] = set()
        used = 0
        for candidate in candidates:
            parent_content = candidate.chunk.metadata.get("parent_content")
            content = str(parent_content or candidate.chunk.content).strip()
            dedupe_key = candidate.chunk.parent_id or candidate.chunk.id
            if not content or dedupe_key in seen:
                continue
            remaining = self.max_chars - used
            if remaining <= 0:
                break
            clipped = content[:remaining]
            expanded = Candidate(
                Chunk(
                    candidate.chunk.id,
                    clipped,
                    candidate.chunk.document_id,
                    candidate.chunk.parent_id,
                    {**candidate.chunk.metadata, "context_expanded": bool(parent_content)},
                ),
                candidate.score,
                candidate.dense_score,
                candidate.sparse_score,
            )
            selected.append(expanded)
            seen.add(dedupe_key)
            used += len(clipped)
        return selected


@dataclass(frozen=True, slots=True)
class HallucinationAssessment:
    supported: bool
    score: float
    reason: str


class HallucinationDetector:
    def __init__(self, client: ChatClient):
        self.client = client

    async def assess(
        self, query: str, answer: str, candidates: list[Candidate]
    ) -> HallucinationAssessment:
        context = "\n\n".join(candidate.chunk.content for candidate in candidates)
        response = await self.client.chat(
            "你是答案忠实度检查器，只返回 JSON。",
            f"问题：{query}\n上下文：{context}\n回答：{answer}\n"
            "返回 supported 布尔值、score（0到1）和 reason。",
        )
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if not match:
            raise ValueError("hallucination detector returned no JSON")
        raw = json.loads(match.group())
        supported = bool(raw.get("supported", raw.get("is_supported", False)))
        score_value = raw.get("score", raw.get("faithfulness_score"))
        if score_value is None:
            score_value = 1.0 if supported else 0.0
        score = float(score_value)
        if not 0 <= score <= 1:
            raise ValueError("hallucination score must be between 0 and 1")
        return HallucinationAssessment(supported, score, str(raw.get("reason", "")))


class EnhancedGenerator:
    def __init__(
        self,
        base: SimpleGenerator,
        compressor: ContextCompressor,
        detector: HallucinationDetector | None = None,
    ):
        self.base = base
        self.compressor = compressor
        self.detector = detector

    async def generate(self, query: str, candidates: list[Candidate]) -> GenerationResult:
        # 压缩器可能把多个 child chunk 展开成同一个 parent，再去重和控制字符预算。
        # 这样既给模型更完整的上下文，也避免重复内容挤占上下文窗口。
        compressed = self.compressor.compress(candidates)
        result = await self.base.generate(query, compressed)
        if compressed and not result.citations and not result.answer.startswith("现有知识不足"):
            # 模型给出了答案却漏掉引用时，只补已检索到的真实 chunk id；知识不足时
            # 绝不强行挂来源，否则会制造“看起来有依据”的假引用。
            citation = compressed[0].chunk.id
            result.answer = f"{result.answer}\n\n来源：[{citation}]"
            result.citations = [citation]
            result.metadata["citation_fallback"] = True
        result.metadata.update(
            {
                "input_candidates": len(candidates),
                "context_candidates": len(compressed),
                "context_chars": sum(len(item.chunk.content) for item in compressed),
            }
        )
        if self.detector is None:
            return result
        try:
            assessment = await self.detector.assess(query, result.answer, compressed)
            result.hallucination_score = assessment.score
            result.supported = assessment.supported
            result.metadata["hallucination_reason"] = assessment.reason
        except Exception as exc:
            # 忠实度检查失败不应吞掉已经生成的答案，但必须显式记录降级原因。
            result.metadata["hallucination_degraded"] = f"{type(exc).__name__}: {exc}"
        return result
