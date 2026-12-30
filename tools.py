"""Research tools. A failing tool returns a message so the agent can carry on."""

from datetime import datetime
from pathlib import Path

import arxiv
import wikipedia
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import WikipediaAPIWrapper

from sources import registry


def unavailable(service: str, error: Exception) -> str:
    return (
        f"{service} is temporarily unavailable ({type(error).__name__}). "
        "Try another research tool. Do not invent sources or facts."
    )


@tool
def save_text_to_file(data: str) -> str:
    """Save research findings to research_output.txt. Use only if the user asks."""
    filename = Path(__file__).resolve().parent / "research_output.txt"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(filename, "a", encoding="utf-8") as f:
            f.write(f"\n--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n")
    except OSError as error:
        return f"Could not save the file ({type(error).__name__})."
    return f"Research saved to {filename}"


ddg_client = DuckDuckGoSearchResults(
    max_results=5,
    backend="duckduckgo",
    output_format="list",
)


def cite(title: str, url: str, text: str) -> str:
    """Register a source and label its text with the citation number."""
    return f"[{registry.add(title, url)}] {title}\n{text}"


@tool
def web_search(query: str) -> str:
    """Search the internet for research information and sources."""
    try:
        results = ddg_client.invoke(query)
        found = [cite(r["title"], r["link"], r["snippet"]) for r in results]
    except Exception as error:
        return unavailable("Web search", error)
    return "\n\n".join(found) or "No web results found. Do not invent sources."


wikipedia.set_user_agent(
    "RaaviResearchAgent/1.1 (https://github.com/quadratic1518/AI-Research-Agent)"
)
wiki_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for definitions and background information."""
    try:
        found = [
            cite(doc.metadata["title"], doc.metadata["source"], doc.page_content)
            for doc in wiki_wrapper.load(query)
        ]
    except Exception as error:
        return unavailable("Wikipedia", error)
    return "\n\n".join(found) or "No Wikipedia results found."


arxiv_client = arxiv.Client(page_size=3, num_retries=2)


@tool
def arxiv_research(query: str) -> str:
    """Search scientific papers on arXiv (AI, computer science, maths, science)."""
    try:
        search = arxiv.Search(query=query[:300], max_results=3)
        papers = [
            cite(
                paper.title,
                paper.entry_id,
                f"Published: {paper.published.date()}\n{paper.summary[:900]}",
            )
            for paper in arxiv_client.results(search)
        ]
    except Exception as error:
        return unavailable("arXiv", error)
    return "\n\n".join(papers) or "No arXiv results found."


@tool
def count_words(text: str) -> str:
    """Count the number of words in research text."""
    return f"Total words: {len(text.split())}"


research_tools = [
    web_search,
    wikipedia_search,
    arxiv_research,
    save_text_to_file,
    count_words,
]

# The web app offers a download button, so it must not write files on the server.
web_tools = [t for t in research_tools if t is not save_text_to_file]
