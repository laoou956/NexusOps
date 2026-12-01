"""Regression checks for reasoning-provider truncation and empty text."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rag_bridge.model_adapter import UnifiedRAGModels


def model_with(*responses):
    model = UnifiedRAGModels.__new__(UnifiedRAGModels)
    model.llm_provider = "anthropic"
    model._anthropic_model = "test-model"
    create = AsyncMock(side_effect=list(responses))
    model._anthropic = SimpleNamespace(messages=SimpleNamespace(create=create))
    return model, create


def response(text, reason="end_turn"):
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=reason)


@pytest.mark.parametrize("partial", ["", '{"unfinished":'])
def test_truncation_retries_once_with_larger_budget(monkeypatch, partial):
    monkeypatch.setenv("DEEPRAG_LLM_MAX_TOKENS", "8192")
    model, create = model_with(response(partial, "max_tokens"), response("complete"))
    assert asyncio.run(model.chat("system", "question")) == "complete"
    assert [c.kwargs["max_tokens"] for c in create.call_args_list] == [8192, 16384]


def test_exhausted_retry_raises_instead_of_returning_partial(monkeypatch):
    monkeypatch.setenv("DEEPRAG_LLM_MAX_TOKENS", "8192")
    model, create = model_with(response("", "max_tokens"), response("partial", "max_tokens"))
    with pytest.raises(RuntimeError, match="truncated"):
        asyncio.run(model.chat("system", "question"))
    assert create.await_count == 2


def test_unexplained_empty_text_is_explicit_failure(monkeypatch):
    monkeypatch.setenv("DEEPRAG_LLM_MAX_TOKENS", "8192")
    model, create = model_with(response("  "))
    with pytest.raises(RuntimeError, match="no text"):
        asyncio.run(model.chat("system", "question"))
    assert create.await_count == 1
