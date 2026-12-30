"""The research pipeline, shared by the terminal app and the web app."""

import json
from dataclasses import dataclass, field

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

from sources import registry
from tools import research_tools

MODEL = "openai/gpt-oss-20b"
TIMEOUT_SECONDS = 60
MAX_AGENT_STEPS = 15


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: str = Field(description="Detailed response to the research query")
    summary: str = Field(description="Short summary of the research")
    is_report: bool = Field(
        description=(
            "False if the user asked for no report or a short or direct answer, "
            "or the message is a greeting, small talk or a simple question. "
            "True otherwise."
        )
    )


AGENT_PROMPT = """
You are an advanced AI research assistant.

What the user asks about length and format overrides the rules below.
If they want a short answer or no report, reply in a few plain sentences
without headings or tables. Reply to greetings briefly, without tools.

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
- Set is_report from what the user asked for in the question.
"""


def run_research(query: str, tools: list) -> tuple[str, list[str]]:
    """Run the agent. Returns the answer text and the tools it called."""
    llm = ChatGroq(
        model=MODEL,
        # Parsed reasoning keeps raw reasoning text out of tool calls.
        reasoning_format="parsed",
        reasoning_effort="low",
        timeout=TIMEOUT_SECONDS,
        max_retries=2,
    )
    agent = create_agent(model=llm, tools=tools, system_prompt=AGENT_PROMPT)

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


@dataclass
class Report:
    response: str
    summary: str = ""
    cited: list = field(default_factory=list)  # (title, url) pairs
    retrieved: list = field(default_factory=list)
    rejected: int = 0
    tools_used: list = field(default_factory=list)
    warning: str = ""
    is_report: bool = True


class ResearchError(Exception):
    """A failure with a message that is safe to show to the user."""


def research(query: str, tools: list = research_tools, on_stage=lambda text: None) -> Report:
    """Research a question and return a checked report."""
    registry.clear()

    on_stage("Researching...")
    try:
        answer, tools_used = run_research(query, tools)
    except Exception as error:  # last line of defence: no raw tracebacks
        raise ResearchError(f"Research failed. {explain_error(error)}") from error
    if not answer or not answer.strip():
        raise ResearchError("The model returned an empty answer. Try again.")

    on_stage("Formatting...")
    result, warning = None, ""
    try:
        result = format_answer(query, answer)
    except Exception as error:
        # The research already succeeded, so keep it instead of losing it.
        warning = f"Formatting failed. {explain_error(error)} Showing the unformatted answer."

    is_report = result.is_report if result else True
    # A plain answer is shown as written, so it is not expanded or restyled.
    response = result.response if result and is_report else answer
    # If the formatter dropped the citations, keep the original answer.
    if registry.check(answer)[1] and not registry.check(response)[1]:
        response = answer
    response, cited, rejected = registry.check(response)

    return Report(
        response=clean_markdown(response),
        summary=(
            clean_markdown(registry.strip(result.summary)) if result and is_report else ""
        ),
        is_report=is_report,
        cited=cited,
        retrieved=registry.all(),
        rejected=rejected,
        tools_used=tools_used,
        warning=warning,
    )
