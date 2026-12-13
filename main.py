"""
AI Research Agent

Ask a question about any book, research paper or topic. The agent first
searches Wikipedia and the web for background material, then uses a
Google Gemini model (through LangChain) to write a structured research
answer with sources.

Usage:
    python main.py "What is wind power forecasting?"
    python main.py            # interactive mode, ask questions in a loop

Setup:
    Copy .env.example to .env and add your GOOGLE_API_KEY.
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from tools import format_sources, gather_sources

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


class ResearchResponse(BaseModel):
    """Structured answer returned by the research agent."""

    topic: str = Field(description="The topic or question that was researched")
    summary: str = Field(
        description="A clear, detailed research summary answering the question"
    )
    key_points: list[str] = Field(
        description="The most important points, as short bullet statements"
    )
    sources: list[str] = Field(
        description="URLs of the sources used to write the answer"
    )
    tools_used: list[str] = Field(
        description="Names of the search tools that returned results"
    )


def build_llm():
    """Create the Gemini chat model, checking the API key first."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add "
            "your Google AI API key, or set it in your environment."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=DEFAULT_MODEL, temperature=0.3)


def research(question: str, llm=None) -> ResearchResponse:
    """Research a question: search for sources, then synthesise an answer."""
    sources, tools_used = gather_sources(question)
    context = format_sources(sources)
    source_urls = [source.url for source in sources if source.url]

    if llm is None:
        llm = build_llm()

    prompt = f"""You are a research assistant. Answer the user's question using
the background material below. Base your answer on these sources, explain the
topic clearly, and do not invent facts that are not supported by the material.
If the material is not enough to answer fully, say what is missing.

Question: {question}

Background material:
{context}
"""

    structured_llm = llm.with_structured_output(ResearchResponse)
    response = structured_llm.invoke(prompt)

    # Trust our own records for sources/tools rather than the model's memory.
    response.sources = source_urls
    response.tools_used = tools_used
    if not response.topic:
        response.topic = question
    return response


def print_response(response: ResearchResponse) -> None:
    print(f"\nTopic: {response.topic}\n")
    print(response.summary)
    if response.key_points:
        print("\nKey points:")
        for point in response.key_points:
            print(f"- {point}")
    if response.sources:
        print("\nSources:")
        for url in response.sources:
            print(f"- {url}")
    if response.tools_used:
        print(f"\nTools used: {', '.join(response.tools_used)}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Research Agent")
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to research. Leave empty for interactive mode.",
    )
    args = parser.parse_args()

    try:
        llm = build_llm()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.question:
        print_response(research(" ".join(args.question), llm=llm))
        return 0

    print("AI Research Agent — ask about any book, paper or topic.")
    print("Type 'exit' to quit.\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        print("\nResearching...")
        print_response(research(question, llm=llm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
