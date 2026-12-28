"""AI Research Agent v1.1: a terminal research assistant."""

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

from tools import research_tools

MODEL = "openai/gpt-oss-20b"
TIMEOUT_SECONDS = 60
MAX_AGENT_STEPS = 15

console = Console()


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: str = Field(description="Detailed response to the research query")
    summary: str = Field(description="Short summary of the research")
    source: list[str] = Field(description="Sources or URLs supporting the research")
    tools_used: list[str] = Field(description="Names of tools used during research")


AGENT_PROMPT = """
You are an advanced AI research assistant.

Follow these rules:
1. Give a detailed, accurate and relevant answer without repetition.
2. Organize long answers with clear Markdown headings.
3. Use numbered steps for procedures and bullet points for lists.
4. Use tables only for comparisons, with at most 3 columns and short cells.
5. Use research tools whenever necessary.
6. If a tool fails, try another one and say what could not be checked.
7. End with a "Sources" list of the exact URLs returned by the tools.
   Never invent a source.
8. Save to a file only if the user asks you to.
"""

FORMATTER_PROMPT = """
Convert the supplied research answer into a structured response.

Rules:
- Preserve the important information.
- Keep the response in clean Markdown.
- Move source URLs into the source field and remove the Sources list
  from the response field.
- Write a short summary in the summary field only.
- Include only URLs that appear in the research answer. Never invent URLs.
- Use the supplied tool names for tools_used.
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


def format_answer(query: str, answer: str, tools_used: list[str]) -> ResponseModel:
    """Turn the research answer into the four-field structure."""
    client = Groq(timeout=TIMEOUT_SECONDS, max_retries=2)
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": FORMATTER_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n\n"
                    f"Research answer:\n{answer}\n\n"
                    f"Actual tools used: {json.dumps(tools_used)}"
                ),
            },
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
    result = ResponseModel.model_validate_json(completion.choices[0].message.content)
    result.tools_used = tools_used
    return result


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

    try:
        with console.status("Researching..."):
            answer, tools_used = run_research(query)
    except Exception as error:  # last line of defence: no raw tracebacks
        console.print(f"Research failed. {explain_error(error)}", style="red", markup=False)
        return 1

    if not answer or not answer.strip():
        console.print("[red]The model returned an empty answer. Try again.[/red]")
        return 1

    try:
        with console.status("Formatting..."):
            result = format_answer(query, answer, tools_used)
    except Exception as error:
        # The research already succeeded, so show it instead of losing it.
        console.print(
            f"Formatting failed. {explain_error(error)} Showing the unformatted answer.",
            style="yellow",
            markup=False,
        )
        show_panel(answer, "RESEARCH RESPONSE", "cyan")
        show_list("TOOLS USED", "magenta", tools_used, "No tools used.", False)
        return 0

    show_panel(result.response, "RESEARCH RESPONSE", "cyan")
    show_panel(result.summary, "SUMMARY", "green")
    show_list("SOURCES", "yellow", result.source, "No sources available.", True)
    show_list("TOOLS USED", "magenta", result.tools_used, "No tools used.", False)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        console.print("\nCancelled.")
        sys.exit(130)
