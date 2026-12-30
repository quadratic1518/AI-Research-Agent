"""AI Research Agent v2.0: terminal app. For the web app, run app.py."""

import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from agent import ResearchError, research

console = Console()


def show_panel(text: str, title: str, color: str) -> None:
    console.print(Panel(Markdown(text), title=title, border_style=color))


def show_list(title: str, color: str, items: list[str], empty: str, numbered: bool) -> None:
    console.print(f"\n[bold {color}]{title}[/bold {color}]")
    if not items:
        console.print(empty)
    for i, item in enumerate(items, start=1):
        prefix = f"{i}." if numbered else "-"
        console.print(f"{prefix} {item}", markup=False)


def show_sources(cited: list, retrieved: list, rejected: int) -> None:
    if cited:
        lines = [f"{title} - {url}" for title, url in cited]
        show_list("SOURCES", "yellow", lines, "", True)
    else:
        console.print(
            "\nWarning: this answer cites no retrieved source. Treat it as unverified.",
            style="bold red",
        )
        lines = [f"{title} - {url}" for title, url in retrieved]
        show_list("RETRIEVED BUT NOT CITED", "yellow", lines, "Nothing was retrieved.", False)
    if rejected:
        console.print(
            f"Removed {rejected} citation(s) that matched no retrieved source.",
            style="yellow",
        )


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
        with console.status("Working...") as status:
            report = research(query, on_stage=status.update)
    except ResearchError as error:
        console.print(str(error), style="red", markup=False)
        return 1

    if report.warning:
        console.print(report.warning, style="yellow", markup=False)
    if not report.is_report:
        console.print(Markdown(report.response))
        if report.cited:
            show_sources(report.cited, report.retrieved, report.rejected)
        elif report.tools_used:
            console.print("No retrieved source is cited, so treat this as unverified.")
        return 0
    show_panel(report.response, "RESEARCH RESPONSE", "cyan")
    if report.summary:
        show_panel(report.summary, "SUMMARY", "green")
    show_sources(report.cited, report.retrieved, report.rejected)
    show_list("TOOLS USED", "magenta", report.tools_used, "No tools used.", False)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        console.print("\nCancelled.")
        sys.exit(130)
