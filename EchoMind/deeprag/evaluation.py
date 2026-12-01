from __future__ import annotations

import asyncio
import json
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .models import RAGAnswer


@dataclass(slots=True)
class RetrievalMetrics:
    hit_rate: float
    mrr: float
    recall: float = 0


def retrieval_metrics(expected_ids: set[str], ranked_ids: list[str]) -> RetrievalMetrics:
    if not expected_ids:
        return RetrievalMetrics(0, 0, 0)
    unique = list(dict.fromkeys(ranked_ids))
    first = next((rank for rank, value in enumerate(unique, 1) if value in expected_ids), None)
    found = expected_ids.intersection(unique)
    return RetrievalMetrics(
        float(bool(found)), 1 / first if first else 0, len(found) / len(expected_ids)
    )


def aggregate(metrics: list[RetrievalMetrics]) -> RetrievalMetrics:
    if not metrics:
        return RetrievalMetrics(0, 0, 0)
    return RetrievalMetrics(
        sum(m.hit_rate for m in metrics) / len(metrics),
        sum(m.mrr for m in metrics) / len(metrics),
        sum(m.recall for m in metrics) / len(metrics),
    )


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    reference_answer: str
    relevant_document_ids: list[str] = Field(min_length=1)
    relevant_section_ids: list[str] = []
    category: str
    should_answer: bool = True
    expected_branches: dict[str, list[str]] = Field(default_factory=dict)


class JudgeClient(Protocol):
    async def chat(self, system: str, user: str) -> str: ...


class QueryPipeline(Protocol):
    async def query(self, query: str) -> RAGAnswer: ...


@dataclass(slots=True)
class EvaluationDetail:
    id: str
    category: str
    success: bool
    hit_rate: float
    mrr: float
    recall: float
    faithfulness: float
    answer_relevance: float
    citation_correctness: float
    abstention_correct: bool
    latency_ms: float
    answer: str
    retrieved_document_ids: list[str]
    decision: str | None = None
    iterations: int | None = None
    retrieval_count: int | None = None
    decision_count: int | None = None
    branch_hit: bool | None = None
    error: str | None = None


@dataclass(slots=True)
class EvaluationReport:
    strategy: str
    total: int
    successful: int
    metrics: dict[str, float]
    details: list[EvaluationDetail]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_judge_scores(text: str) -> tuple[float, float]:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        raise ValueError("judge response contains no JSON object")
    raw = json.loads(match.group())
    faithfulness = float(raw["faithfulness"])
    relevance = float(raw["answer_relevance"])
    if not 1 <= faithfulness <= 5 or not 1 <= relevance <= 5:
        raise ValueError("judge scores must be between 1 and 5")
    return faithfulness / 5, relevance / 5


class Evaluator:
    SYSTEM = "你是严格的 RAG 评测员，只按要求返回 JSON，不补充说明。"

    def __init__(self, judge: JudgeClient):
        self.judge = judge

    @staticmethod
    async def load_cases(path: Path) -> list[EvaluationCase]:
        raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
        cases = [EvaluationCase.model_validate(item) for item in json.loads(raw)]
        if not cases:
            raise ValueError("evaluation dataset must not be empty")
        if len({case.id for case in cases}) != len(cases):
            raise ValueError("evaluation case ids must be unique")
        return cases

    async def judge_answer(self, case: EvaluationCase, answer: RAGAnswer) -> tuple[float, float]:
        context = "\n\n".join(candidate.chunk.content for candidate in answer.candidates)
        prompt = (
            f"问题：{case.question}\n参考答案：{case.reference_answer}\n"
            f"检索上下文：{context or '（无）'}\n系统回答：{answer.answer}\n"
            "分别以 1-5 分评价忠实度和答案相关性：1 表示完全不满足，"
            "3 表示部分满足，5 表示完全满足。只输出一个 JSON 对象，"
            "键名必须是 faithfulness 和 answer_relevance，值必须是你评出的数字。"
        )
        raw = await self.judge.chat(self.SYSTEM, prompt)
        try:
            return parse_judge_scores(raw)
        except (KeyError, TypeError, ValueError) as first_error:
            repaired = await self.judge.chat(
                self.SYSTEM,
                f"{prompt}\n\n上一次输出无法解析：{raw}\n"
                "重新评分，只返回一行合法 JSON，不使用代码围栏。",
            )
            try:
                return parse_judge_scores(repaired)
            except Exception as second_error:
                try:
                    faithfulness = await self._single_score(
                        "只评价回答是否忠于检索上下文，返回 1 到 5 的一个整数。",
                        prompt,
                    )
                    relevance = await self._single_score(
                        "只评价回答是否切题且覆盖参考答案，返回 1 到 5 的一个整数。",
                        prompt,
                    )
                    return faithfulness / 5, relevance / 5
                except Exception as final_error:
                    raise ValueError(
                        "judge returned invalid combined and single scores: "
                        f"{type(first_error).__name__}, "
                        f"{type(second_error).__name__}, {type(final_error).__name__}"
                    ) from final_error

    async def _single_score(self, system: str, prompt: str) -> int:
        raw = (await self.judge.chat(system, prompt)).strip()
        match = re.search(r"(?<!\d)([1-5])(?!\d)", raw)
        if not match:
            raise ValueError("judge single score is invalid")
        return int(match.group(1))

    async def evaluate(
        self,
        strategy: str,
        cases: list[EvaluationCase],
        query: QueryPipeline,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> EvaluationReport:
        details: list[EvaluationDetail] = []
        for case in cases:
            started = time.perf_counter()
            try:
                answer = await query.query(case.question)
                ranked = [candidate.chunk.document_id for candidate in answer.candidates]
                metric = retrieval_metrics(set(case.relevant_document_ids), ranked)
                abstained = answer.answer.startswith("现有知识不足")
                if not case.should_answer and abstained:
                    faithfulness, relevance = 1.0, 1.0
                else:
                    faithfulness, relevance = await self.judge_answer(case, answer)
                candidate_ids = {candidate.chunk.id for candidate in answer.candidates}
                valid_citations = set(answer.citations).issubset(candidate_ids)
                citation_correctness = float(
                    valid_citations
                    and (
                        (not case.should_answer and not answer.citations) or bool(answer.citations)
                    )
                )
                decision = str(answer.metadata.get("branch", "")) or None
                raw_iterations = answer.metadata.get("iterations")
                iterations = raw_iterations if isinstance(raw_iterations, int) else None
                raw_retrievals = answer.metadata.get("retrieval_count")
                retrieval_count = raw_retrievals if isinstance(raw_retrievals, int) else None
                raw_decisions = answer.metadata.get("decision_count")
                decision_count = raw_decisions if isinstance(raw_decisions, int) else None
                expected = case.expected_branches.get(strategy, [])
                branch_hit = decision in expected if expected else None
                details.append(
                    EvaluationDetail(
                        id=case.id,
                        category=case.category,
                        success=True,
                        hit_rate=metric.hit_rate,
                        mrr=metric.mrr,
                        recall=metric.recall,
                        faithfulness=faithfulness,
                        answer_relevance=relevance,
                        citation_correctness=citation_correctness,
                        abstention_correct=abstained is not case.should_answer,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        answer=answer.answer,
                        retrieved_document_ids=ranked,
                        decision=decision,
                        iterations=iterations,
                        retrieval_count=retrieval_count,
                        decision_count=decision_count,
                        branch_hit=branch_hit,
                    )
                )
            except Exception as exc:
                details.append(
                    EvaluationDetail(
                        id=case.id,
                        category=case.category,
                        success=False,
                        hit_rate=0,
                        mrr=0,
                        recall=0,
                        faithfulness=0,
                        answer_relevance=0,
                        citation_correctness=0,
                        abstention_correct=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        answer="",
                        retrieved_document_ids=[],
                        branch_hit=False if case.expected_branches.get(strategy) else None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            if progress is not None:
                progress(len(details), len(cases), case.id)
        count = len(details)
        branch_details = [item for item in details if item.branch_hit is not None]
        iteration_details = [item for item in details if item.iterations is not None]
        retrieval_details = [item for item in details if item.retrieval_count is not None]
        decision_details = [item for item in details if item.decision_count is not None]
        metrics = {
            "hit_rate": sum(item.hit_rate for item in details) / count,
            "mrr": sum(item.mrr for item in details) / count,
            "recall": sum(item.recall for item in details) / count,
            "faithfulness": sum(item.faithfulness for item in details) / count,
            "answer_relevance": sum(item.answer_relevance for item in details) / count,
            "citation_correctness": sum(item.citation_correctness for item in details) / count,
            "abstention_accuracy": sum(item.abstention_correct for item in details) / count,
            "mean_latency_ms": statistics.fmean(item.latency_ms for item in details),
            "branch_hit_rate": (
                sum(bool(item.branch_hit) for item in branch_details) / len(branch_details)
                if branch_details
                else 0.0
            ),
            "mean_iterations": (
                statistics.fmean(item.iterations or 0 for item in iteration_details)
                if iteration_details
                else 0.0
            ),
            "mean_retrievals": (
                statistics.fmean(item.retrieval_count or 0 for item in retrieval_details)
                if retrieval_details
                else 0.0
            ),
            "mean_decisions": (
                statistics.fmean(item.decision_count or 0 for item in decision_details)
                if decision_details
                else 0.0
            ),
        }
        return EvaluationReport(
            strategy, count, sum(item.success for item in details), metrics, details
        )

    @staticmethod
    async def write_report(
        report: EvaluationReport,
        directory: Path,
        artifact_name: str | None = None,
    ) -> tuple[Path, Path]:
        await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
        stem = artifact_name or report.strategy
        json_path = directory / f"{stem}-baseline.json"
        markdown_path = directory / f"{stem}-baseline.md"
        payload = json.dumps(report.as_dict(), ensure_ascii=False, indent=2)
        rows = "\n".join(
            f"| {item.id} | {'PASS' if item.success else 'FAIL'} | {item.hit_rate:.3f} | "
            f"{item.mrr:.3f} | {item.faithfulness:.3f} | {item.answer_relevance:.3f} | "
            f"{item.decision or '-'} | {item.iterations or '-'} | "
            f"{'PASS' if item.branch_hit else ('FAIL' if item.branch_hit is False else '-')} |"
            for item in report.details
        )
        markdown = (
            f"# {report.strategy} Evaluation Run\n\n"
            f"- Cases: {report.total}\n- Successful: {report.successful}\n"
            + "\n".join(f"- {key}: {value:.3f}" for key, value in report.metrics.items())
            + "\n\n| Case | Status | HitRate | MRR | Faithfulness | Relevance | "
            "Decision | Iterations | Branch |\n"
            "|---|---:|---:|---:|---:|---:|---|---:|---:|\n"
            f"{rows}\n"
        )
        await asyncio.gather(
            asyncio.to_thread(json_path.write_text, payload + "\n", encoding="utf-8"),
            asyncio.to_thread(markdown_path.write_text, markdown, encoding="utf-8"),
        )
        return json_path, markdown_path
