"""AI Research Agent v1.2: a terminal research assistant."""

import json
import os
import sys

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    GroqError,
    NotFoundError,
    RateLimitError,
)
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from sources import registry
from tools import research_tools

MODEL = "openai/gpt-oss-20b"
TIMEOUT_SECONDS = 60
MAX_AGENT_STEPS = 15

console = Console()


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: str = Field(description="Detailed response to the research query")
    summary: str = Field(description="Short summary of the research")


AGENT_PROMPT = """
You are an advanced AI research assistant.

Follow these rules:
1. Give a detailed, accurate and relevant answer without repetition.
2. Organize long answers with clear Markdown headings.
3. Use numbered steps for procedures and bullet points for lists.
4. Use tables only for comparisons, with at most 3 columns and short cells.
5. Use research tools whenever necessary.
6. If a tool fails, try another one and say what could not be checked.
7. Tool results are numbered like [1]. After each factual claim, cite the
   number of the result that supports it. Cite only numbers you were given,
   and only if that result really says it. Do not write a Sources list or URLs.
8. Save to a file only if the user asks you to.
"""

FORMATTER_PROMPT = """
Convert the supplied research answer into a structured response.

Rules:
- Preserve the important information.
- Keep the response in clean Markdown.
- Keep every citation number such as [1] next to the claim it supports.
  Never add, change or renumber citations.
- Write a short summary, without citations, in the summary field only.
- Do not add unrelated information.
"""


def run_research(query: str) -> tuple[str, list[str]]:
    """Run the agent. Returns the answer text and the tools it called."""
    llm = ChatGroq(
        model=MODEL,
        # Parsed reasoning keeps raw reasoning text out of tool calls.
        reasoning_format="parsed",
        reasoning_effort="low",
        timeout=TIMEOUT_SECONDS,
        max_retries=2,
    )
    agent = create_agent(model=llm, tools=research_tools, system_prompt=AGENT_PROMPT)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config={"recursion_limit": MAX_AGENT_STEPS},
    )

    tools_used = []
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []):
            if call.get("name") and call["name"] not in tools_used:
                tools_used.append(call["name"])

    return result["messages"][-1].content, tools_used


def format_answer(query: str, answer: str) -> ResponseModel:
    """Turn the research answer into a response and a summary."""
    client = Groq(timeout=TIMEOUT_SECONDS, max_retries=2)
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": FORMATTER_PROMPT},
            {"role": "user", "content": f"Question: {query}\n\nResearch answer:\n{answer}"},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "research_response",
                "strict": True,
                "schema": ResponseModel.model_json_schema(),
            },
        },
    )
    return ResponseModel.model_validate_json(completion.choices[0].message.content)


def show_sources(cited: list, rejected: int) -> None:
    if cited:
        lines = [f"{title} - {url}" for title, url in cited]
        show_list("SOURCES", "yellow", lines, "", True)
    else:
        console.print(
            "\nWarning: this answer cites no retrieved source. Treat it as unverified.",
            style="bold red",
        )
        lines = [f"{title} - {url}" for title, url in registry.all()]
        show_list("RETRIEVED BUT NOT CITED", "yellow", lines, "Nothing was retrieved.", False)
    if rejected:
        console.print(
            f"Removed {rejected} citation(s) that matched no retrieved source.",
            style="yellow",
        )


def clean_markdown(text: str) -> str:
    """Fix answers that arrive with literal \\n instead of line breaks."""
    # Only when there are no real line breaks, so code samples stay intact.
    if "\n" not in text:
        text = text.replace("\\n", "\n")
    return text.strip()


def explain_error(error: Exception) -> str:
    """Translate an exception into a message the user can act on."""
    if isinstance(error, AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
    if isinstance(error, RateLimitError):
        return "Groq rate limit reached. Wait a minute and try again."
    if isinstance(error, APITimeoutError):
        return "Groq took too long to respond. Try again."
    if isinstance(error, APIConnectionError):
        return "Could not reach Groq. Check your internet connection."
    if isinstance(error, NotFoundError):
        return f"Model '{MODEL}' was not found. Check Groq's current model list."
    if isinstance(error, GraphRecursionError):
        return "The research took too many steps. Try a narrower question."
    if isinstance(error, GroqError):
        return f"Groq request failed: {error}"
    if isinstance(error, ValidationError):
        return "The model returned an unexpected format."
    return f"{type(error).__name__}: {error}"


def show_panel(text: str, title: str, color: str) -> None:
    console.print(Panel(Markdown(clean_markdown(text)), title=title, border_style=color))


def show_list(title: str, color: str, items: list[str], empty: str, numbered: bool) -> None:
    console.print(f"\n[bold {color}]{title}[/bold {color}]")
    if not items:
        console.print(empty)
    for i, item in enumerate(items, start=1):
        prefix = f"{i}." if numbered else "-"
        console.print(f"{prefix} {item}", markup=False)


def ask_question() -> str:
    while True:
        query = console.input("[bold]What can I help you research?[/bold] ").strip()
        if query:
            return query
        console.print("[yellow]Please type a question.[/yellow]")


def main() -> int:
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        console.print("[red]GROQ_API_KEY is missing.[/red] Add it to a .env file.")
        return 1

    query = ask_question()
    registry.clear()

    try:
        with console.status("Researching..."):
            answer, tools_used = run_research(query)
    except Exception as error:  # last line of defence: no raw tracebacks
        console.print(f"Research failed. {explain_error(error)}", style="red", markup=False)
        return 1

    if not answer or not answer.strip():
        console.print("[red]The model returned an empty answer. Try again.[/red]")
        return 1

    result = None
    try:
        with console.status("Formatting..."):
            result = format_answer(query, answer)
    except Exception as error:
        # The research already succeeded, so show it instead of losing it.
        console.print(
            f"Formatting failed. {explain_error(error)} Showing the unformatted answer.",
            style="yellow",
            markup=False,
        )

    response = result.response if result else answer
    # If the formatter dropped the citations, keep the original answer.
    if registry.check(answer)[1] and not registry.check(response)[1]:
        response = answer
    response, cited, rejected = registry.check(response)

    show_panel(response, "RESEARCH RESPONSE", "cyan")
    if result:
        show_panel(registry.strip(result.summary), "SUMMARY", "green")
    show_sources(cited, rejected)
    show_list("TOOLS USED", "magenta", tools_used, "No tools used.", False)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        console.print("\nCancelled.")
        sys.exit(130)
