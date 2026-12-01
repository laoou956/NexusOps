from __future__ import annotations

import asyncio
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Protocol

from .models import Chunk, Document


@dataclass(slots=True)
class FixedSizeChunker:
    """按固定字符窗口切块，相邻块用 overlap 保留上下文连接。"""

    size: int = 500
    overlap: int = 50

    def split(self, document: Document) -> list[Chunk]:
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.overlap < 0:
            raise ValueError("overlap must be non-negative")
        if self.size <= self.overlap:
            raise ValueError("size must be greater than overlap")
        chunks: list[Chunk] = []
        # range 的步长是 size-overlap，例如 500/50 会从 0、450、900…开始。
        for index, start in enumerate(range(0, len(document.content), self.size - self.overlap)):
            content = document.content[start : start + self.size].strip()
            if content:
                digest = hashlib.sha1(f"{document.id}:{start}:{content}".encode()).hexdigest()[:12]
                # ** 展开原文档元数据，再追加 Chunk 自己的位置字段。
                metadata = {**document.metadata, "chunk_index": index, "start": start}
                chunks.append(
                    Chunk(f"{document.id}-{digest}", content, document.id, metadata=metadata)
                )
        return chunks


@dataclass(slots=True)
class RecursiveChunker:
    size: int = 500
    separators: tuple[str, ...] = ("\n\n", "\n", "。", "；", "，", " ")

    def split(self, document: Document) -> list[Chunk]:
        if self.size <= 0:
            raise ValueError("size must be positive")

        def divide(text: str, separators: tuple[str, ...]) -> list[str]:
            if len(text) <= self.size:
                return [text]
            if not separators:
                return [text[i : i + self.size] for i in range(0, len(text), self.size)]
            separator, *rest = separators
            parts = text.split(separator)
            if len(parts) == 1:
                return divide(text, tuple(rest))
            pieces: list[str] = []
            for index, part in enumerate(parts):
                value = part + (separator if index < len(parts) - 1 else "")
                pieces.extend(divide(value, tuple(rest)))
            return pieces

        pieces = divide(document.content, self.separators)
        texts: list[str] = []
        buffer = ""
        for piece in pieces:
            if buffer and len(buffer) + len(piece) > self.size:
                texts.append(buffer.strip())
                buffer = ""
            buffer += piece
        if buffer.strip():
            texts.append(buffer.strip())
        chunks: list[Chunk] = []
        for index, text in enumerate(texts):
            digest = hashlib.sha1(f"{document.id}:{index}:{text}".encode()).hexdigest()[:12]
            chunks.append(
                Chunk(
                    f"{document.id}-{digest}",
                    text,
                    document.id,
                    metadata={**document.metadata, "chunk_index": index, "strategy": "recursive"},
                )
            )
        return chunks


@dataclass(slots=True)
class ParentChildChunker:
    parent_size: int = 1000
    child_size: int = 250
    overlap: int = 30

    def split(self, document: Document) -> tuple[list[Chunk], list[Chunk]]:
        parents = FixedSizeChunker(self.parent_size, 0).split(document)
        children: list[Chunk] = []
        for parent in parents:
            for child in FixedSizeChunker(self.child_size, self.overlap).split(
                Document(parent.id, parent.content, parent.metadata)
            ):
                child.document_id = document.id
                child.parent_id = parent.id
                child.metadata.update(
                    {
                        **document.metadata,
                        "parent_content": parent.content,
                        "strategy": "parent_child",
                    }
                )
                children.append(child)
        return parents, children


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


class SentenceEmbedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(slots=True)
class SemanticChunker:
    embeddings: SentenceEmbedder
    threshold: float = 0.55
    max_size: int = 800
    min_size: int = 80

    async def split(self, document: Document) -> list[Chunk]:
        if not -1 <= self.threshold <= 1:
            raise ValueError("semantic threshold must be between -1 and 1")
        if self.min_size <= 0 or self.max_size < self.min_size:
            raise ValueError("semantic size bounds are invalid")
        sentences = [
            value.strip()
            for value in re.split(r"(?<=[。！？.!?])\s*|\n+", document.content)
            if value.strip()
        ]
        if not sentences:
            return []
        vectors = await self.embeddings.embed(sentences)
        groups: list[list[str]] = [[sentences[0]]]
        current_size = len(sentences[0])
        for index, sentence in enumerate(sentences[1:], start=1):
            similarity = _cosine(vectors[index - 1], vectors[index])
            should_break = (
                current_size >= self.min_size and similarity < self.threshold
            ) or current_size + len(sentence) > self.max_size
            if should_break:
                groups.append([])
                current_size = 0
            groups[-1].append(sentence)
            current_size += len(sentence)
        chunks: list[Chunk] = []
        for index, group in enumerate(groups):
            content = "".join(group)
            digest = hashlib.sha1(f"{document.id}:{index}:{content}".encode()).hexdigest()[:12]
            chunks.append(
                Chunk(
                    f"{document.id}-{digest}",
                    content,
                    document.id,
                    metadata={**document.metadata, "chunk_index": index, "strategy": "semantic"},
                )
            )
        return chunks


@dataclass(slots=True)
class StructureAwareChunker:
    max_size: int = 800

    def split(self, document: Document) -> list[Chunk]:
        if self.max_size <= 0:
            raise ValueError("max_size must be positive")
        heading_path: list[str] = []
        sections: list[tuple[str, str]] = []
        buffer: list[str] = []
        current_path = ""

        def emit() -> None:
            text = "\n".join(buffer).strip()
            if text:
                sections.append((current_path, text))
            buffer.clear()

        for line in document.content.splitlines():
            heading = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading:
                emit()
                level = len(heading.group(1))
                heading_path[level - 1 :] = [heading.group(2).strip()]
                current_path = " > ".join(heading_path)
            buffer.append(line)
        emit()

        chunks: list[Chunk] = []
        for path, section in sections:
            parts = RecursiveChunker(self.max_size).split(
                Document(document.id, section, document.metadata)
            )
            for part in parts:
                index = len(chunks)
                digest = hashlib.sha1(
                    f"{document.id}:{path}:{index}:{part.content}".encode()
                ).hexdigest()[:12]
                chunks.append(
                    Chunk(
                        f"{document.id}-{digest}",
                        part.content,
                        document.id,
                        metadata={
                            **document.metadata,
                            "chunk_index": index,
                            "heading_path": path,
                            "strategy": "structure_aware",
                        },
                    )
                )
        return chunks


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    index_chunks: list[Chunk]
    context_chunks: list[Chunk]


class ChunkingService:
    def __init__(self, embeddings: SentenceEmbedder):
        self.embeddings = embeddings

    @staticmethod
    def _number(options: dict[str, object], key: str, default: int | float) -> int | float:
        value = options.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"chunking option {key} must be numeric")
        return value

    async def split(self, document: Document, strategy: str, **options: object) -> ChunkingResult:
        if strategy == "fixed_size":
            chunks = FixedSizeChunker(
                int(self._number(options, "max_size", 500)),
                int(self._number(options, "overlap", 50)),
            ).split(document)
            return ChunkingResult(chunks, chunks)
        if strategy == "recursive":
            chunks = RecursiveChunker(int(self._number(options, "max_size", 500))).split(document)
            return ChunkingResult(chunks, chunks)
        if strategy == "semantic":
            chunks = await SemanticChunker(
                self.embeddings,
                float(self._number(options, "semantic_threshold", 0.55)),
                int(self._number(options, "max_size", 800)),
                int(self._number(options, "min_size", 80)),
            ).split(document)
            return ChunkingResult(chunks, chunks)
        if strategy == "parent_child":
            parents, children = ParentChildChunker(
                int(self._number(options, "parent_size", 1000)),
                int(self._number(options, "child_size", 250)),
                int(self._number(options, "child_overlap", 30)),
            ).split(document)
            return ChunkingResult(children, parents)
        if strategy == "structure_aware":
            chunks = await asyncio.to_thread(
                StructureAwareChunker(int(self._number(options, "max_size", 800))).split,
                document,
            )
            return ChunkingResult(chunks, chunks)
        raise ValueError(f"unknown chunking strategy: {strategy}")
