"""AI Research Agent v2.1: web app. Run with: streamlit run app.py"""

import os
import re

import streamlit as st
from dotenv import load_dotenv

from agent import Report, ResearchError, research
from pdf_summary import MAX_FILE_MB, summarize_pdf
from tools import web_tools


def source_list(sources: list) -> str:
    lines = []
    for number, (title, url) in enumerate(sources, start=1):
        # Titles come from web pages, so stop them being read as Markdown.
        safe_title = re.sub(r"([\\`*_\[\]<>$])", r"\\\1", " ".join(title.split()))
        lines.append(f"{number}. [{safe_title}](<{url}>)")
    return "\n".join(lines)


def to_markdown(question: str, report: Report) -> str:
    parts = [f"# {question}", report.response]
    if report.summary:
        parts += ["## Summary", report.summary]
    if report.cited:
        parts += ["## Sources", source_list(report.cited)]
    else:
        parts.append("**Unverified: this answer cites no retrieved source.**")
    return "\n\n".join(parts) + "\n"


def show_report(question: str, report: Report, key: int) -> None:
    if report.warning:
        st.warning(report.warning)
    st.markdown(report.response)
    if not report.is_report:
        if report.cited:
            st.caption("Sources")
            st.markdown(source_list(report.cited))
        elif report.tools_used:
            st.caption("No retrieved source is cited, so treat this as unverified.")
        return
    if report.summary:
        st.info(f"**Summary**\n\n{report.summary}")

    if report.cited:
        st.subheader("Sources")
        st.markdown(source_list(report.cited))
    else:
        st.error("This answer cites no retrieved source. Treat it as unverified.")
        if report.retrieved:
            with st.expander("Retrieved but not cited"):
                st.markdown(source_list(report.retrieved))
    if report.rejected:
        st.warning(f"Removed {report.rejected} citation(s) that matched no retrieved source.")

    st.caption(f"Tools used: {', '.join(report.tools_used) or 'none'}")
    st.download_button(
        "Download report",
        to_markdown(question, report),
        file_name=f"research_report_{key + 1}.md",
        mime="text/markdown",
        key=f"download_{key}",
        on_click="ignore",
    )


def show_pdf_summary(result) -> None:
    with st.container(border=True):
        st.subheader("PDF summary")
        st.text(result.name)
        if result.pages_read < result.total_pages:
            st.warning(
                f"The document is long, so this covers only the first "
                f"{result.pages_read} of {result.total_pages} pages (the last one "
                f"may be partly read)."
            )
        st.markdown(result.text)
        st.download_button(
            "Download summary",
            result.text,
            file_name="pdf_summary.md",
            mime="text/markdown",
            on_click="ignore",
        )


load_dotenv()
st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("AI Research Agent")
st.caption("Searches the web, Wikipedia and arXiv. Each question is researched on its own.")

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to a .env file, then restart the app.")
    st.stop()

history = st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("Summarize a PDF")
    upload = st.file_uploader(f"PDF up to {MAX_FILE_MB} MB", type="pdf")
    summarize = st.button("Summarize", disabled=upload is None, width="stretch")
    st.caption("The document's text is sent to Groq.")
    st.divider()
    if st.button("Clear history", width="stretch"):
        history.clear()
        st.session_state.pop("pdf", None)

if summarize and upload is not None:
    st.session_state.pop("pdf", None)
    try:
        with st.status("Working...") as status:
            st.session_state["pdf"] = summarize_pdf(
                upload.name, upload.getvalue(), lambda text: status.update(label=text)
            )
            status.update(label="Done", state="complete")
    except ResearchError as error:
        status.update(label="Failed", state="error")
        st.error(str(error))

if "pdf" in st.session_state:
    show_pdf_summary(st.session_state["pdf"])

for index, (question, report) in enumerate(history):
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        show_report(question, report, index)

question = st.chat_input("What can I help you research?", max_chars=1000)
if question and question.strip():
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        try:
            with st.status("Working...") as status:
                report = research(
                    question, web_tools, lambda text: status.update(label=text)
                )
                status.update(label="Done", state="complete")
        except ResearchError as error:
            status.update(label="Failed", state="error")
            st.error(str(error))
        else:
            history.append((question, report))
            show_report(question, report, len(history) - 1)
