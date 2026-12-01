from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from .application import (
    Stage1Application,
    Stage2Application,
    Stage3Application,
    Stage4Application,
)
from .config import Stage1Config, Stage2Config, Stage3Config, Stage4Config
from .evaluation import EvaluationReport, Evaluator, QueryPipeline
from .models import RAGAnswer
from .observability import LearningTraceRenderer, TraceEvent
from .pipeline import IngestSummary


def load_config(
    stage: int, path: Path | None = None
) -> Stage1Config | Stage2Config | Stage3Config | Stage4Config:
    if stage == 1:
        return Stage1Config.from_yaml(path or Path("config/stage1.yaml"))
    if stage == 2:
        return Stage2Config.from_yaml(path or Path("config/stage2.yaml"))
    if stage == 3:
        return Stage3Config.from_yaml(path or Path("config/stage3.yaml"))
    if stage == 4:
        return Stage4Config.from_yaml(path or Path("config/stage4.yaml"))
    raise ValueError(f"Stage {stage} is not available; use --stage 1, 2, 3 or 4")


def _answer_payload(answer: RAGAnswer) -> str:
    return json.dumps(
        {
            "answer": answer.answer,
            "citations": answer.citations,
            "retrieved": [
                {
                    "chunk_id": item.chunk.id,
                    "document_id": item.chunk.document_id,
                    "parent_id": item.chunk.parent_id,
                    "score": round(item.score, 6),
                    "dense_score": round(item.dense_score, 6),
                    "sparse_score": round(item.sparse_score, 6),
                    "source": item.chunk.metadata.get("source"),
                    "collection": item.chunk.metadata.get("collection"),
                    "source_collections": item.chunk.metadata.get("source_collections"),
                    "first_seen_iteration": item.chunk.metadata.get("first_seen_iteration"),
                }
                for item in answer.candidates
            ],
            "trace": answer.trace,
            "hallucination_score": answer.hallucination_score,
            "supported": answer.supported,
            "metadata": answer.metadata,
        },
        ensure_ascii=False,
        indent=2,
    )


def _ingest_payload(summary: IngestSummary, collection: str) -> str:
    return json.dumps(
        {
            "documents": summary.documents,
            "chunks": summary.chunks,
            "sources": summary.sources,
            "collection": collection,
        },
        ensure_ascii=False,
        indent=2,
    )


async def _evaluate(
    evaluator: Evaluator,
    strategy: str,
    pipeline: QueryPipeline,
    config: Stage1Config | Stage2Config | Stage3Config | Stage4Config,
    trace_observer: Callable[[TraceEvent], None] | None = None,
) -> EvaluationReport:
    run_id = f"evaluation-{uuid4().hex[:12]}"

    def emit(name: str, **fields: object) -> None:
        if trace_observer is not None:
            trace_observer(TraceEvent(run_id, name, dict(fields)))

    cases = await evaluator.load_cases(config.evaluation.dataset_path)
    emit(
        "evaluation.start",
        strategy=strategy,
        cases=len(cases),
        dataset=str(config.evaluation.dataset_path),
    )

    def progress(completed: int, total: int, case_id: str) -> None:
        # 回调是普通 def，因为 Evaluator 在每题完成后同步通知进度，不需要 await。
        emit("evaluation.case_finish", completed=completed, total=total, case_id=case_id)
        if trace_observer is None:
            print(f"[{strategy}] {completed}/{total} completed: {case_id}", flush=True)

    report = await evaluator.evaluate(
        strategy,
        cases,
        pipeline,
        progress,
    )
    paths = await evaluator.write_report(report, config.evaluation.report_path)
    stage = (
        4
        if isinstance(config, Stage4Config)
        else 3
        if isinstance(config, Stage3Config)
        else 2
        if isinstance(config, Stage2Config)
        else 1
    )
    snapshot_paths = await evaluator.write_report(
        report,
        config.evaluation.report_path,
        f"stage{stage}-{strategy}",
    )
    emit(
        "evaluation.finish",
        strategy=strategy,
        successful=report.successful,
        total=report.total,
        reports=[str(path) for path in (*paths, *snapshot_paths)],
    )
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    print(f"reports: {paths[0]}, {paths[1]}")
    print(f"stage snapshots: {snapshot_paths[0]}, {snapshot_paths[1]}")
    return report


async def execute_stage1(args: argparse.Namespace, config: Stage1Config) -> None:
    renderer = (
        LearningTraceRenderer(color=config.observability.color)
        if config.observability.enabled
        else None
    )
    app = Stage1Application.build(config, renderer)
    try:
        if args.command == "ingest":
            print(
                _ingest_payload(
                    await app.pipeline.ingest(args.path, recreate=args.recreate),
                    config.collection(),
                )
            )
        elif args.command in {"query", "chat"}:
            query = args.question or (await asyncio.to_thread(input, "问题> ")).strip()
            print(_answer_payload(await app.pipeline.query(query)))
        elif args.command == "evaluate":
            await _evaluate(Evaluator(app.models), "naive", app.pipeline, config, renderer)
        elif args.command == "status":
            print(
                json.dumps(
                    {
                        "stage": 1,
                        "strategy": "naive",
                        "collection": config.collection(),
                        "collection_exists": await app.store.exists(),
                        "collections": await app.store.list_collections(),
                        "chat_model": config.llm.model,
                        "embedding_model": config.embedding.model,
                        "embedding_dimension": config.embedding.dimension,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "drop":
            print(json.dumps({"dropped": await app.store.drop_collection()}))
        elif args.command == "compare":
            raise ValueError("compare is available from Stage 2")
    finally:
        await app.close()


async def execute_stage2(args: argparse.Namespace, config: Stage2Config) -> None:
    # Renderer 只负责显示。业务组件发出结构化事件，因此测试也能直接断言事件内容。
    renderer = (
        LearningTraceRenderer(color=config.observability.color)
        if config.observability.enabled
        else None
    )
    app = Stage2Application.build(config, renderer)
    try:
        if args.command == "ingest":
            print(
                _ingest_payload(
                    await app.advanced.ingest(args.path, recreate=args.recreate),
                    config.collection(),
                )
            )
        elif args.command in {"query", "chat"}:
            query = args.question or (await asyncio.to_thread(input, "问题> ")).strip()
            selected = args.strategy or "advanced"
            if selected not in {"naive", "advanced"}:
                raise ValueError(f"strategy {selected} is not available in Stage 2")
            pipeline = app.naive if selected == "naive" else app.advanced
            print(_answer_payload(await pipeline.query(query)))
        elif args.command == "evaluate":
            selected = args.strategy or "advanced"
            if selected not in {"naive", "advanced"}:
                raise ValueError(f"strategy {selected} is not available in Stage 2")
            pipeline = app.naive if selected == "naive" else app.advanced
            await _evaluate(Evaluator(app.models), selected, pipeline, config, renderer)
        elif args.command == "compare":
            evaluator = Evaluator(app.models)
            naive = await _evaluate(evaluator, "naive-stage2-index", app.naive, config, renderer)
            advanced = await _evaluate(evaluator, "advanced", app.advanced, config, renderer)
            comparison = {
                "baseline": naive.metrics,
                "advanced": advanced.metrics,
                "delta": {
                    key: advanced.metrics[key] - naive.metrics[key]
                    for key in naive.metrics.keys() & advanced.metrics.keys()
                },
            }
            path = config.evaluation.report_path / "stage2-comparison.json"
            await asyncio.to_thread(
                path.write_text,
                json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(comparison, ensure_ascii=False, indent=2))
            print(f"comparison: {path}")
        elif args.command == "status":
            print(
                json.dumps(
                    {
                        "stage": 2,
                        "strategy": "advanced",
                        "available_strategies": ["naive", "advanced"],
                        "chunking": config.chunker.strategy,
                        "retrieval": config.retriever.strategy,
                        "reranker": config.reranker.strategy,
                        "collection": config.collection(),
                        "collection_exists": await app.store.exists(),
                        "collections": await app.store.list_collections(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "drop":
            print(json.dumps({"dropped": await app.store.drop_collection()}))
    finally:
        await app.close()


async def execute_stage3(args: argparse.Namespace, config: Stage3Config) -> None:
    renderer = (
        LearningTraceRenderer(color=config.observability.color)
        if config.observability.enabled
        else None
    )
    app = Stage3Application.build(config, renderer)
    try:
        if args.command == "ingest":
            print(
                _ingest_payload(
                    await app.advanced.ingest(args.path, recreate=args.recreate),
                    config.collection(),
                )
            )
        elif args.command in {"query", "chat"}:
            query = args.question or (await asyncio.to_thread(input, "问题> ")).strip()
            print(_answer_payload(await app.strategies.get(args.strategy).query(query)))
        elif args.command == "evaluate":
            selected = args.strategy or app.strategies.default
            await _evaluate(
                Evaluator(app.models),
                selected,
                app.strategies.get(selected),
                config,
                renderer,
            )
        elif args.command == "compare":
            evaluator = Evaluator(app.models)
            reports: dict[str, dict[str, float]] = {}
            for name in app.strategies.names:
                report = await _evaluate(
                    evaluator, name, app.strategies.get(name), config, renderer
                )
                reports[name] = report.metrics
            path = config.evaluation.report_path / "stage3-comparison.json"
            await asyncio.to_thread(
                path.write_text,
                json.dumps(reports, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(reports, ensure_ascii=False, indent=2))
            print(f"comparison: {path}")
        elif args.command == "status":
            print(
                json.dumps(
                    {
                        "stage": 3,
                        "strategy": app.strategies.default,
                        "available_strategies": app.strategies.names,
                        "collection": config.collection(),
                        "collection_exists": await app.store.exists(),
                        "collections": await app.store.list_collections(),
                        "self_rag_max_retries": config.strategy.self_rag_max_retries,
                        "crag_thresholds": {
                            "high": config.strategy.crag_high,
                            "low": config.strategy.crag_low,
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "drop":
            print(json.dumps({"dropped": await app.store.drop_collection()}))
    finally:
        await app.close()


async def execute_stage4(args: argparse.Namespace, config: Stage4Config) -> None:
    renderer = (
        LearningTraceRenderer(color=config.observability.color)
        if config.observability.enabled
        else None
    )
    app = Stage4Application.build(config, renderer)
    try:
        if args.command == "ingest":
            print(
                _ingest_payload(
                    await app.advanced.ingest(args.path, recreate=args.recreate),
                    config.collection(),
                )
            )
        elif args.command in {"query", "chat"}:
            query = args.question or (await asyncio.to_thread(input, "问题> ")).strip()
            print(_answer_payload(await app.strategies.get(args.strategy).query(query)))
        elif args.command == "evaluate":
            selected = args.strategy or app.strategies.default
            await _evaluate(
                Evaluator(app.models),
                selected,
                app.strategies.get(selected),
                config,
                renderer,
            )
        elif args.command == "compare":
            evaluator = Evaluator(app.models)
            reports: dict[str, dict[str, float]] = {}
            for name in ("adaptive", "agentic"):
                report = await _evaluate(
                    evaluator, name, app.strategies.get(name), config, renderer
                )
                reports[name] = report.metrics
            path = config.evaluation.report_path / "stage4-comparison.json"
            await asyncio.to_thread(
                path.write_text,
                json.dumps(reports, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(reports, ensure_ascii=False, indent=2))
            print(f"comparison: {path}")
        elif args.command == "status":
            print(
                json.dumps(
                    {
                        "stage": 4,
                        "strategy": app.strategies.default,
                        "available_strategies": app.strategies.names,
                        "collection": config.collection(),
                        "collection_exists": await app.store.exists(),
                        "collections": await app.store.list_collections(),
                        "max_iterations": config.strategy.max_iterations,
                        "max_concurrency": config.strategy.max_concurrency,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.command == "drop":
            print(json.dumps({"dropped": await app.store.drop_collection()}))
    finally:
        await app.close()


async def execute(args: argparse.Namespace) -> None:
    config = load_config(args.stage, args.config)
    if isinstance(config, Stage4Config):
        await execute_stage4(args, config)
    elif isinstance(config, Stage3Config):
        await execute_stage3(args, config)
    elif isinstance(config, Stage1Config):
        await execute_stage1(args, config)
    else:
        await execute_stage2(args, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DeepRAG Engine Python")
    parser.add_argument("--stage", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="parse, chunk, embed and index documents")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--recreate", action="store_true")
    for name in ("query", "chat"):
        query = sub.add_parser(name, help="query the knowledge collection")
        query.add_argument("question", nargs="?")
        query.add_argument(
            "--strategy",
            choices=("naive", "advanced", "self_rag", "crag", "adaptive", "agentic"),
            default=None,
        )
    evaluate = sub.add_parser("evaluate", help="run the fixed evaluation dataset")
    evaluate.add_argument(
        "--strategy",
        choices=("naive", "advanced", "self_rag", "crag", "adaptive", "agentic"),
        default=None,
    )
    sub.add_parser("compare", help="compare Naive and Advanced on the same dataset")
    sub.add_parser("status", help="show effective stage status")
    sub.add_parser("drop", help="drop the stage knowledge collection")
    return parser


def main() -> None:
    asyncio.run(execute(build_parser().parse_args()))
