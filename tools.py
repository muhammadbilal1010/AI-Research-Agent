"""Search tools for the AI Research Agent.

The agent gathers background material from two free sources before asking
the language model to write an answer:

- Wikipedia, for encyclopaedic background on a topic, book or concept.
- DuckDuckGo web search, for research papers, articles and recent sources.

Each tool returns a list of ``Source`` objects so the final answer can cite
where its information came from. A failing source never crashes the agent;
it simply contributes no results.
"""

from dataclasses import dataclass


@dataclass
class Source:
    """One piece of background material found by a search tool."""

    title: str
    url: str
    snippet: str
    origin: str  # "Wikipedia" or "Web"

    def format(self, index: int) -> str:
        return (
            f"[{index}] {self.title} ({self.origin})\n"
            f"URL: {self.url}\n"
            f"{self.snippet.strip()}"
        )


def wikipedia_search(query: str, max_results: int = 3) -> list[Source]:
    """Search Wikipedia and return summaries of the best-matching pages."""
    try:
        import wikipedia
    except ImportError:
        return []

    sources: list[Source] = []
    try:
        titles = wikipedia.search(query, results=max_results)
    except Exception:
        return []

    for title in titles:
        try:
            page = wikipedia.page(title, auto_suggest=False)
            summary = wikipedia.summary(title, sentences=5, auto_suggest=False)
        except Exception:
            continue
        sources.append(
            Source(title=page.title, url=page.url, snippet=summary, origin="Wikipedia")
        )
    return sources


def web_search(query: str, max_results: int = 5) -> list[Source]:
    """Search the web with DuckDuckGo for papers and articles on the query."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        return []

    sources: list[Source] = []
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
            for result in results or []:
                sources.append(
                    Source(
                        title=result.get("title", "Untitled"),
                        url=result.get("href", ""),
                        snippet=result.get("body", ""),
                        origin="Web",
                    )
                )
    except Exception:
        return sources
    return sources


def gather_sources(question: str) -> tuple[list[Source], list[str]]:
    """Run every search tool for a question.

    Returns the combined sources and the names of the tools that actually
    returned something, so the answer can report which tools were used.
    """
    sources: list[Source] = []
    tools_used: list[str] = []

    wiki_results = wikipedia_search(question)
    if wiki_results:
        sources.extend(wiki_results)
        tools_used.append("Wikipedia")

    # Bias the web search towards academic material.
    web_results = web_search(f"{question} research paper")
    if web_results:
        sources.extend(web_results)
        tools_used.append("DuckDuckGo Web Search")

    return sources, tools_used


def format_sources(sources: list[Source]) -> str:
    """Format sources as numbered context for the language model."""
    if not sources:
        return "No external sources were found."
    return "\n\n".join(source.format(i + 1) for i, source in enumerate(sources))
