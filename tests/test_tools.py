"""Tests for the search tools and structured response.

These run without an API key or network access by faking the search
backends and the language model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main
import tools
from tools import Source, format_sources, gather_sources


def test_format_sources_numbers_each_source():
    sources = [
        Source(title="Wind power", url="https://example.com/a",
               snippet="About wind.", origin="Wikipedia"),
        Source(title="A paper", url="https://example.com/b",
               snippet="About forecasting.", origin="Web"),
    ]
    text = format_sources(sources)
    assert "[1] Wind power (Wikipedia)" in text
    assert "[2] A paper (Web)" in text
    assert "https://example.com/b" in text


def test_format_sources_empty():
    assert format_sources([]) == "No external sources were found."


def test_gather_sources_reports_tools_used(monkeypatch):
    monkeypatch.setattr(
        tools, "wikipedia_search",
        lambda q: [Source("T", "https://example.com", "s", "Wikipedia")],
    )
    monkeypatch.setattr(tools, "web_search", lambda q: [])
    sources, tools_used = gather_sources("wind power")
    assert len(sources) == 1
    assert tools_used == ["Wikipedia"]


class FakeStructuredLLM:
    def invoke(self, prompt):
        assert "Background material:" in prompt
        return main.ResearchResponse(
            topic="",
            summary="A summary.",
            key_points=["Point one"],
            sources=["https://invented.example.com"],
            tools_used=["Invented Tool"],
        )


class FakeLLM:
    def with_structured_output(self, schema):
        assert schema is main.ResearchResponse
        return FakeStructuredLLM()


def test_research_uses_real_sources_and_tools(monkeypatch):
    monkeypatch.setattr(
        main, "gather_sources",
        lambda q: (
            [Source("Real", "https://real.example.com", "text", "Wikipedia")],
            ["Wikipedia"],
        ),
    )
    response = main.research("What is wind power forecasting?", llm=FakeLLM())
    assert response.topic == "What is wind power forecasting?"
    assert response.summary == "A summary."
    # Sources/tools come from the agent's records, not the model.
    assert response.sources == ["https://real.example.com"]
    assert response.tools_used == ["Wikipedia"]
