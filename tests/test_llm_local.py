"""Tests for LLM helper utilities (no network calls)."""

from __future__ import annotations

import pytest

from beatspy.llm_local import parse_json_loose


class TestParseJsonLoose:
    def test_plain_json(self):
        assert parse_json_loose('{"sentiment": 0.5}') == {"sentiment": 0.5}

    def test_json_with_whitespace(self):
        raw = '  \n {"key": "value"}  \n '
        assert parse_json_loose(raw) == {"key": "value"}

    def test_markdown_json_fence(self):
        raw = '```json\n{"a": 1}\n```'
        assert parse_json_loose(raw) == {"a": 1}

    def test_markdown_fence_no_lang(self):
        raw = '```\n{"a": 1}\n```'
        assert parse_json_loose(raw) == {"a": 1}

    def test_returns_none_for_array(self):
        assert parse_json_loose("[1, 2, 3]") is None

    def test_returns_none_for_garbage(self):
        assert parse_json_loose("not json at all") is None

    def test_returns_none_for_empty(self):
        assert parse_json_loose("") is None

    def test_nested_object(self):
        raw = '{"outer": {"inner": true}}'
        result = parse_json_loose(raw)
        assert result == {"outer": {"inner": True}}

    def test_markdown_fence_with_extra_text(self):
        raw = '```json\n{"sentiment": -0.3}\n```\nSome trailing text'
        result = parse_json_loose(raw)
        assert result == {"sentiment": -0.3}
