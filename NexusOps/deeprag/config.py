from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """所有配置拒绝未知字段，避免 YAML 拼写错误被静默忽略。"""

    model_config = ConfigDict(extra="forbid")


class LLMConfig(StrictModel):
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5"
    timeout: float = Field(default=120, gt=0)


class EmbeddingConfig(StrictModel):
    base_url: str = "http://localhost:11434"
    model: str = "nomic-embed-text"
    dimension: int = Field(default=768, gt=0)


class VectorStoreConfig(StrictModel):
    uri: str = "http://localhost:19530"
    collection_prefix: str = "deeprag_py_"


class ChunkerConfig(StrictModel):
    strategy: str = "fixed_size"
    max_size: int = Field(default=500, gt=0)
    overlap: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkerConfig:
        if self.overlap >= self.max_size:
            raise ValueError("chunker.overlap must be smaller than max_size")
        return self


class RetrieverConfig(StrictModel):
    top_k: int = Field(default=5, gt=0)
    score_threshold: float = Field(default=0.3, ge=-1, le=1)


class EvaluationConfig(StrictModel):
    dataset_path: Path = Path("evaluation/eval_set.json")
    report_path: Path = Path("evaluation/reports")


class ObservabilityConfig(StrictModel):
    """控制教学日志；默认关闭可保持库调用与旧测试安静。"""

    enabled: bool = False
    color: Literal["auto", "always", "never"] = "auto"
    verbose: bool = False
    max_content_length: int = Field(default=800, gt=0)


class Stage1Config(StrictModel):
    llm: LLMConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    chunker: ChunkerConfig
    retriever: RetrieverConfig
    evaluation: EvaluationConfig
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> Stage1Config:
        # safe_load 不构造任意 Python 对象；随后由 Pydantic 完成类型和范围校验。
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        return cls.model_validate(raw)

    def collection(self, suffix: str = "knowledge") -> str:
        return f"{self.vector_store.collection_prefix}{suffix}"


class Stage2ChunkerConfig(StrictModel):
    strategy: str = "parent_child"
    max_size: int = Field(default=800, gt=0)
    overlap: int = Field(default=50, ge=0)
    min_size: int = Field(default=80, gt=0)
    semantic_threshold: float = Field(default=0.55, ge=-1, le=1)
    parent_size: int = Field(default=1000, gt=0)
    child_size: int = Field(default=250, gt=0)
    child_overlap: int = Field(default=30, ge=0)

    @model_validator(mode="after")
    def validate_sizes(self) -> Stage2ChunkerConfig:
        if self.overlap >= self.max_size:
            raise ValueError("chunker.overlap must be smaller than max_size")
        if self.child_overlap >= self.child_size:
            raise ValueError("chunker.child_overlap must be smaller than child_size")
        if self.child_size > self.parent_size:
            raise ValueError("chunker.child_size must not exceed parent_size")
        return self


class Stage2RetrieverConfig(StrictModel):
    strategy: str = "hybrid"
    candidate_k: int = Field(default=20, gt=0)
    final_top_k: int = Field(default=5, gt=0)
    score_threshold: float = Field(default=0.3, ge=-1, le=1)
    rrf_k: int = Field(default=60, gt=0)
    dynamic_weights: bool = True


class QueryEngineConfig(StrictModel):
    rewrite: bool = True
    hyde: bool = True
    multi_query: bool = True
    decomposition: bool = True
    multi_query_count: int = Field(default=3, ge=1, le=8)
    max_sub_queries: int = Field(default=4, ge=1, le=8)


class RerankerConfig(StrictModel):
    strategy: str = "llm"
    model: str = "qwen2.5"


class GeneratorConfig(StrictModel):
    citation: bool = True
    hallucination_detection: bool = True
    max_context_chars: int = Field(default=6000, gt=0)


class Stage2Config(StrictModel):
    llm: LLMConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    chunker: Stage2ChunkerConfig
    retriever: Stage2RetrieverConfig
    query_engine: QueryEngineConfig
    reranker: RerankerConfig
    generator: GeneratorConfig
    evaluation: EvaluationConfig
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> Stage2Config:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        return cls.model_validate(raw)

    def collection(self, suffix: str = "knowledge_s2") -> str:
        return f"{self.vector_store.collection_prefix}{suffix}"


class Stage3StrategyConfig(StrictModel):
    name: str = "adaptive"
    self_rag_max_retries: int = Field(default=2, ge=0, le=5)
    crag_high: float = Field(default=0.7, ge=0, le=1)
    crag_low: float = Field(default=0.4, ge=0, le=1)
    adaptive_max_concurrency: int = Field(default=4, ge=1, le=16)

    @model_validator(mode="after")
    def validate_strategy(self) -> Stage3StrategyConfig:
        available = {"naive", "advanced", "self_rag", "crag", "adaptive"}
        if self.name not in available:
            raise ValueError(f"strategy.name must be one of {sorted(available)}")
        if self.crag_low >= self.crag_high:
            raise ValueError("strategy.crag_low must be smaller than crag_high")
        return self


class Stage3Config(Stage2Config):
    strategy: Stage3StrategyConfig

    @classmethod
    def from_yaml(cls, path: Path) -> Stage3Config:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        return cls.model_validate(raw)

    def collection(self, suffix: str = "knowledge_s3") -> str:
        return f"{self.vector_store.collection_prefix}{suffix}"


class Stage4AgenticConfig(StrictModel):
    name: str = "agentic"
    self_rag_max_retries: int = Field(default=2, ge=0, le=5)
    crag_high: float = Field(default=0.7, ge=0, le=1)
    crag_low: float = Field(default=0.4, ge=0, le=1)
    adaptive_max_concurrency: int = Field(default=4, ge=1, le=16)
    max_iterations: int = Field(default=2, ge=1, le=10)
    max_concurrency: int = Field(default=4, ge=1, le=16)

    @model_validator(mode="after")
    def validate_strategy(self) -> Stage4AgenticConfig:
        if self.name != "agentic":
            raise ValueError("Stage 4 strategy.name must be agentic")
        if self.crag_low >= self.crag_high:
            raise ValueError("strategy.crag_low must be smaller than crag_high")
        return self


class Stage4Config(Stage2Config):
    strategy: Stage4AgenticConfig

    @classmethod
    def from_yaml(cls, path: Path) -> Stage4Config:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        return cls.model_validate(raw)

    def collection(self, suffix: str = "knowledge_s4") -> str:
        return f"{self.vector_store.collection_prefix}{suffix}"
