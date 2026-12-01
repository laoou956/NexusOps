from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pypdf import PdfReader

from .models import Document


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Parser 的统一返回值，同时保留文档、解析器名称和字符统计。"""

    document: Document
    parser: str
    characters: int


class Parser(Protocol):
    """结构化接口：实现类拥有 parse 方法即可使用，不要求继承共同父类。"""

    async def parse(self, path: Path) -> ParseResult: ...


def _document_id(path: Path) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", path.stem).strip("-").lower()
    if not value:
        raise ValueError(f"document filename cannot form a stable id: {path.name}")
    return value


class TextParser:
    async def parse(self, path: Path) -> ParseResult:
        # Path.read_text 是同步磁盘 I/O；to_thread 避免它阻塞其他异步任务。
        content = await asyncio.to_thread(path.read_text, encoding="utf-8")
        content = content.strip()
        if not content:
            raise ValueError(f"document is empty: {path}")
        document = Document(
            _document_id(path), content, {"source": str(path), "title": path.stem, "format": "text"}
        )
        return ParseResult(document, type(self).__name__, len(content))


class MarkdownParser(TextParser):
    async def parse(self, path: Path) -> ParseResult:
        result = await super().parse(path)
        # super() 复用父类文本读取和空文档校验，只覆盖 Markdown 元数据。
        result.document.metadata["format"] = "markdown"
        return ParseResult(result.document, type(self).__name__, result.characters)


class PdfParser:
    async def parse(self, path: Path) -> ParseResult:
        def read() -> tuple[str, int]:
            # 内部普通函数完整包住同步 pypdf 调用，随后整体交给工作线程执行。
            reader = PdfReader(path)
            content = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
            return content, len(reader.pages)

        content, pages = await asyncio.to_thread(read)
        if not content:
            raise ValueError(f"PDF contains no extractable text: {path}")
        document = Document(
            _document_id(path),
            content,
            {"source": str(path), "title": path.stem, "format": "pdf", "pages": pages},
        )
        return ParseResult(document, type(self).__name__, len(content))


class ParserRouter:
    """按扩展名选择 Parser，并为目录解析提供并发入口。"""

    def __init__(self) -> None:
        text = TextParser()
        self._parsers: dict[str, Parser] = {
            ".md": MarkdownParser(),
            ".markdown": MarkdownParser(),
            ".txt": text,
            ".pdf": PdfParser(),
        }

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset(self._parsers)

    async def parse(self, path: Path) -> ParseResult:
        if not await asyncio.to_thread(path.is_file):
            raise FileNotFoundError(path)
        parser = self._parsers.get(path.suffix.lower())
        if parser is None:
            raise ValueError(f"unsupported document type: {path.suffix or '<none>'}")
        return await parser.parse(path)

    async def parse_directory(self, root: Path) -> list[ParseResult]:
        if not await asyncio.to_thread(root.is_dir):
            raise NotADirectoryError(root)
        paths = await asyncio.to_thread(
            lambda: [p for p in sorted(root.rglob("*")) if p.suffix.lower() in self._parsers]
        )
        if not paths:
            raise ValueError(f"no supported documents found in {root}")
        # 星号把多个 parse 协程展开给 gather；结果顺序与 paths 顺序保持一致。
        return list(await asyncio.gather(*(self.parse(path) for path in paths)))
