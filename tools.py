import wikipedia
from requests.exceptions import RequestException, JSONDecodeError
from langchain_community.tools import (
    WikipediaQueryRun,
    DuckDuckGoSearchResults,
    ArxivQueryRun
)

from langchain_community.utilities import (
    WikipediaAPIWrapper,
    ArxivAPIWrapper
)

from langchain.tools import tool
from datetime import datetime
from pathlib import Path


# --------------------------------
# 1. SAVE RESEARCH TOOL
# --------------------------------

@tool
def save_text_to_file(data: str) -> str:
    """Save research findings to the local research_output.txt file."""

    filename = Path(__file__).resolve().parent / "research_output.txt"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    formatted_text = f"""
--- Research Output ---

Timestamp: {timestamp}

{data}

--------------------------------

"""

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Research successfully saved to {filename}"


save_tool = save_text_to_file


# --------------------------------
# 2. WEB SEARCH TOOL
# --------------------------------

from ddgs.exceptions import DDGSException

# Initialize search engine
ddg_client = DuckDuckGoSearchResults(
    max_results=5,
    backend="duckduckgo",
    output_format="string"
)

@tool
def web_search(query: str) -> str:
    """Search the internet for research information and sources."""

    try:
        return ddg_client.invoke(query)

    except DDGSException as e:
        return (
            "Web search is temporarily unavailable due to "
            f"a search service error: {type(e).__name__}. "
            "Try another available research tool. "
            "Do not invent sources or unsupported facts."
        )

search_tool = web_search


# --------------------------------
# 3. WIKIPEDIA TOOL
# --------------------------------

# Configure Wikipedia User-Agent
wikipedia.set_user_agent(
    "RaaviResearchAgent/1.0 (contact: your-email@example.com)"
)

wiki_wrapper = WikipediaAPIWrapper(
    top_k_results=2,
    doc_content_chars_max=1500
)

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for definitions and background information."""

    try:
        return wiki_wrapper.run(query)

    except (JSONDecodeError, RequestException) as e:
        return (
            f"Wikipedia search is temporarily unavailable: {type(e).__name__}. "
            "Try another available research tool."
        )

wiki_tool = wikipedia_search



# --------------------------------
# 4. ARXIV RESEARCH TOOL
# --------------------------------

arxiv_wrapper = ArxivAPIWrapper(
    top_k_results=3,
    doc_content_chars_max=3000
)

arxiv_tool = ArxivQueryRun(
    api_wrapper=arxiv_wrapper,
    name="arxiv_research",
    description=(
        "Search scientific research papers on arXiv. "
        "Useful for AI, machine learning, computer science, "
        "mathematics and scientific research."
    )
)


# --------------------------------
# 5. WORD COUNT TOOL
# --------------------------------

@tool
def count_words(text: str) -> str:
    """Count the number of words in research text."""

    word_count = len(text.split())

    return f"Total words: {word_count}"


word_count_tool = count_words


# --------------------------------
# ALL AVAILABLE TOOLS
# --------------------------------

research_tools = [
    search_tool,
    wiki_tool,
    arxiv_tool,
    save_tool,
    word_count_tool
]