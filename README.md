# AI Research Agent: From Zero to a Working Python Assistant

> A hands-on beginner tutorial for building a **tool-using AI research agent**, not training a foundation model from scratch.

## What you'll build

A terminal assistant that accepts a question, optionally calls research tools, asks a hosted language model to write an answer, formats it into a predictable structure, and displays it with readable panels.

**Typical output sections:** Research Response, Summary, Sources, Tools Used.

**Stack used in this project:** Python, Groq (`openai/gpt-oss-20b`), LangChain `create_agent`, Pydantic, Rich, python-dotenv, and research tools for web search, Wikipedia, and arXiv. The project also has optional save-to-file and word-count utilities.

> **Project-specific note:** This guide is based on the `main.py` design and tools discussed during development. The full current `tools.py` was not provided, so its exact function bodies may differ. The examples below explain the interface and provide a minimal working starter, rather than claiming to reproduce your repository verbatim.

## 1. Understand the architecture

```text
Question typed in terminal
       |
       v
main.py -> LangChain agent -> Groq-hosted language model
                    |                 ^
                    v                 |
                 tools.py ------ tool results
       |
       v
Final research text + actual tool-call names
       |
       v
Second Groq call: strict JSON schema formatting
       |
       v
Pydantic validation -> Rich terminal panels
```

**Why two model calls?** The first is free to decide which tools to use. The second has no tools and only converts the answer into the four required fields. This separates research from presentation and avoids the malformed `ResponseModel` tool-call JSON encountered in this project. Trade-off: more API usage and latency; schema correctness does **not** guarantee factual correctness.

## 2. Prerequisites

- Python installed and available as `python` (this project was developed in Windows PowerShell).
- A Groq API key from [Groq Console](https://console.groq.com/).
- Internet connectivity for hosted models and online search tools.
- VS Code or another editor.

Create a project folder:

```powershell
mkdir AI-Research-Agent
cd AI-Research-Agent
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, consult your system's execution policy rather than disabling security protections globally. On macOS/Linux, activate with `source venv/bin/activate`.

Install dependencies:

```powershell
python -m pip install -U langchain langchain-groq langchain-community groq pydantic python-dotenv rich ddgs wikipedia arxiv requests
```

These are starter installation commands, **not pinned tested versions**. For reproducible deployment, freeze a tested environment with `python -m pip freeze > requirements.txt` and commit that file.

## 3. Files and secrets

```text
AI-Research-Agent/
  main.py          # orchestration, model, formatting, terminal UI
  tools.py         # callable tools used by the agent
  .env             # private API key; never commit
  .gitignore       # excludes secrets and virtual environment
  README.md        # this tutorial
```

`.env`:

```dotenv
GROQ_API_KEY=your_real_groq_api_key_here
```

`.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
```

**Why `load_dotenv()`?** It loads local environment variables so code can use the API key without embedding it in source. Never paste a real key into GitHub, logs, screenshots, or issue reports.

## 4. Why each library is here

| Component | Job | Why this choice | Alternative / trade-off |
|---|---|---|---|
| Python | Application language | Simple syntax, broad AI ecosystem | JavaScript/TypeScript for web-first apps |
| Groq API | Hosts and runs the LLM | No local model weights required | Ollama for local inference; another hosted provider |
| `openai/gpt-oss-20b` | Language model identifier | Selected for this project and compatible with the chosen Groq workflow | Switch to another supported model; verify structured-output features first |
| `ChatGroq` | LangChain model adapter | Fits LangChain agent APIs | Call Groq SDK directly and implement your own tool loop |
| `create_agent` | Orchestrates model/tool interactions | Avoids writing the tool-calling loop yourself | LangGraph for customized workflows; direct SDK for simpler tasks |
| `tools.py` | External lookups and actions | Keeps tool logic separate from orchestration | MCP tools, custom APIs, databases |
| Pydantic | Defines and validates response shape | Catches missing/wrong fields | `dataclasses`, JSON Schema/manual checks |
| Groq strict JSON Schema | Predictable final structure | Constrains the formatter output | LangChain structured output if provider/model combination works |
| Rich | Terminal display | Panels, Markdown, colors | Plain `print`, `rich.table.Table`, Textual, web UI |
| `python-dotenv` | Loads `.env` locally | Convenient during development | OS environment variables or a secrets manager |

**Important:** An LLM is not the same as an agent. The model generates text and tool requests; the *agent* adds instructions, a tool loop, and application behavior. This project uses a pretrained hosted model, so there is no dataset preparation, GPU training, or model-weight optimization.

## 5. Define the response contract (`main.py`)

```python
from pydantic import BaseModel, ConfigDict, Field

class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: str = Field(description="Detailed answer in clean Markdown")
    summary: str = Field(description="Brief summary")
    source: list[str] = Field(description="Source URLs; empty if unavailable")
    tools_used: list[str] = Field(description="Tools actually called")
```

- `BaseModel` describes the shape of a valid answer.
- `Field(description=...)` gives semantic hints to the formatter.
- `list[str]` enforces a list of strings rather than a single unstructured blob.
- `extra="forbid"` rejects unexpected keys and produces `additionalProperties: false` in the schema.
- `model_json_schema()` supplies the schema for Groq; `model_validate_json()` checks the returned JSON.

**Why not just ask the model to print a neat answer?** Prompts influence style but cannot reliably enforce field types. A schema enforces *structure*, while Rich controls *presentation*.

## 6. Research tools (`tools.py`)

The current project uses a `research_tools` list imported into `main.py`. Each tool needs a clear name, description, inputs, and a meaningful return value. A simple **minimal working example**:

```python
from langchain.tools import tool

@tool
def word_counter(text: str) -> str:
    """Count whitespace-separated words in supplied text."""
    return str(len(text.split()))

research_tools = [word_counter]
```

To reproduce the fuller research agent, register your existing web-search, Wikipedia, arXiv, and save-to-file tools in that same list. The exact names and constructors depend on your installed versions. **Don't register a save/write tool unless you want the agent to be able to write files.** If you do, restrict it to a designated output folder and validate paths.

### Tool responsibilities

| Tool | Purpose | Caveat |
|---|---|---|
| Web search | Find current public pages | Search engine/network errors; snippets are not proof |
| Wikipedia | General encyclopedic background | Can fail on API/JSON responses; not ideal as sole source for high-stakes facts |
| arXiv | Find scholarly preprints | Preprints are not necessarily peer reviewed |
| Save text | Persist user-requested results | Needs explicit permission and safe paths |
| Word count | Simple deterministic utility | Counts tokens separated by whitespace, not linguistic words |

### Make online tools fault tolerant

A web tool can raise DNS, timeout, HTTP, or JSON parsing errors. Wrap each external call at the boundary and return a clear failure message so the agent can continue. Example pattern:

```python
@tool
def safe_lookup(query: str) -> str:
    """Look up a query using a configured external service."""
    try:
        return external_search_client(query)  # replace with your actual client
    except Exception as exc:
        return f"Search unavailable ({type(exc).__name__}); do not invent results."
```

This is **illustrative**, not runnable until `external_search_client` is defined. In production, catch specific expected exceptions, log diagnostics privately, use timeouts and bounded retries, and distinguish a failed lookup from zero search results. Never let a fallback imply that unverified data was found.

## 7. The agent and its system prompt

```python
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from tools import research_tools

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b")

agent = create_agent(
    model=llm,
    tools=research_tools,
    system_prompt=(
        "You are a careful research assistant. "
        "Use tools when current evidence is needed. "
        "Cite only sources actually retrieved. "
        "If evidence is missing, say so. "
        "Use Markdown headings and concise lists. "
        "Never save files unless explicitly requested."
    ),
)
```

**Line by line:**

1. `load_dotenv()` loads `GROQ_API_KEY` from `.env`.
2. `ChatGroq(...)` configures the hosted language model.
3. `create_agent(model=..., tools=..., system_prompt=...)` creates a model/tool interaction loop.
4. The prompt guides the model's behavior; it does not guarantee that its factual claims are correct.

**Why `create_agent`?** It is an approachable default for a basic tool-using assistant. You can change the prompt, model, and tools independently. If you need conditional branches, approvals, memory, or precise state transitions, explore LangGraph.

## 8. Invoke research and record actual tools

```python
query = input("What can I help you research? ")
raw_response = agent.invoke({
    "messages": [{"role": "user", "content": query}]
})

research_answer = raw_response["messages"][-1].content
actual_tools = []

for message in raw_response["messages"]:
    for call in getattr(message, "tool_calls", []):
        name = call.get("name")
        if name and name not in actual_tools:
            actual_tools.append(name)
```

`raw_response["messages"]` is the conversation history returned by the agent. The last message contains the final answer in this design. Reading `tool_calls` from the history is better than asking the model to guess which tools it used. **This records requested calls, not necessarily successful calls**; inspect tool-result messages if you need success/failure auditing.

## 9. Second stage: enforce the four-section format

```python
import json
from groq import Groq

client = Groq()
formatted_response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": (
                "Convert the research answer into a structured report. "
                "Preserve factual meaning. Use clean Markdown. "
                "Put URLs only in source, not in response. "
                "Never invent sources. Use only the supplied tool names. "
                "If a table is too wide, use bullets instead."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Research answer:\n{research_answer}\n\n"
                f"Actual tools used: {json.dumps(actual_tools)}"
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

result = ResponseModel.model_validate_json(
    formatted_response.choices[0].message.content
)
result.tools_used = actual_tools
```

**Significance:** Groq strict structured output constrains the returned JSON shape, and Pydantic validates it. The formatter is not a fact-checker. Verify citations separately and consider extracting URLs from actual tool results instead of trusting the model to reproduce them. Keep in mind strict mode and model support can change; check provider docs.

### Why we stopped using `ToolStrategy(ResponseModel)` here

An earlier attempt asked the same model call to use research tools and emit the final `ResponseModel` as a tool call. It failed with `tool_use_failed` / malformed JSON. Splitting the tasks is a practical workaround for this project, **not a universal rule**. Other model/provider combinations can support agent-level structured output successfully.

## 10. Display with Rich

```python
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()

def clean_markdown(text: str) -> str:
    # Handles literal backslash-n sequences seen in earlier output.
    # Prefer fixing the model prompt if normal text contains such sequences.
    return text.replace("\\n", "\n")

console.print(Panel(Markdown(clean_markdown(result.response)),
                    title="RESEARCH RESPONSE", border_style="cyan"))
console.print(Panel(Markdown(result.summary),
                    title="SUMMARY", border_style="green"))

console.print("\n[bold yellow]SOURCES[/bold yellow]")
for i, url in enumerate(result.source, 1):
    console.print(f"{i}. {url}", markup=False)
if not result.source:
    console.print("No verified sources available.")

console.print("\n[bold magenta]TOOLS USED[/bold magenta]")
for name in result.tools_used:
    console.print(f"- {name}", markup=False)
if not result.tools_used:
    console.print("No tools called.")
```

**Why Rich?** It renders headings and lists more readably than raw JSON. However, long Markdown tables may wrap badly in a narrow terminal. For reliable tables, use `rich.table.Table` with explicit columns or instruct the model to prefer bullets. Avoid blindly applying `replace("\\n", "\n")` to code samples or JSON snippets, where literal escapes may be intentional.

## 11. Put it all together

For a minimal executable demonstration, use the `tools.py` word-counter example in §6, then combine the code blocks from §§5, 7, 8, 9, and 10 in `main.py` in that order. Include their imports at the top. For the **full research experience**, replace the minimal `research_tools` list with your existing configured research tools.

Run:

```powershell
python .\main.py
```

Try:

```text
Explain how old Earth is and how scientists determined its age.
```

The program should print the four sections. Exact text, tool calls, and sources will vary. A response without sources should explicitly say that verification is unavailable, not present invented links.

## 12. Common errors encountered during development

| Symptom | Root cause | Fix |
|---|---|---|
| `NameError: ToolStrategy is not defined` | Old `response_format=ToolStrategy(...)` remained after removing import | Remove that argument for the two-stage design |
| `KeyError: 'structured_response'` | Code still expected LangChain's former structured result | Use the second Groq call and `ResponseModel.model_validate_json(...)` |
| Groq `400 tool_use_failed` | Generated tool-call arguments were malformed JSON | Separate research and strict-schema formatting |
| Wikipedia `JSONDecodeError` | Search API returned a non-JSON response | Configure appropriate client identification and handle request/parsing failures |
| DDGS `DNSError` | Search backend could not resolve a host | Catch DDGS errors; consider an explicit supported backend; check connectivity |
| Raw `\n` in panels | Literal escaped newlines in response text | Correct prompt or carefully normalize before Markdown rendering |
| Broken Markdown tables | Invalid Markdown or terminal width constraints | Prefer short cells, bullets, or native `rich.table.Table` |
| `No sources available` | Sources absent or lost during research/formatting | Capture source URLs from actual retrieval; never fabricate |
| Missing API key | `.env` absent or not loaded | Set `GROQ_API_KEY` and call `load_dotenv()` before clients initialize |

## 13. What can you change next?

### Easy upgrades

1. **Change the model:** Replace `openai/gpt-oss-20b` with another provider-supported model; verify JSON-schema/tool support and update both calls.
2. **Change the answer style:** Edit the agent and formatter prompts; preserve the Pydantic field names.
3. **Add a tool:** Define a typed, documented `@tool` function in `tools.py`, then append it to `research_tools`.
4. **Make tables readable:** Parse simple tables and render them using `rich.table.Table`, or request bullets for long timelines.
5. **Add history:** Maintain conversation messages between questions; control token growth and protect private information.
6. **Save reports:** Offer explicit export to `.md` or `.txt`, with path validation.

### Advanced upgrades

- **Source grounding:** Store URLs and snippets from tool outputs; match claims to evidence; attach citations beside claims.
- **Quality tests:** Test arithmetic, citations, tool outages, malformed output, and ambiguous place names.
- **Retries/timeouts:** Use bounded retries with backoff for transient API errors; avoid infinite loops.
- **Logging:** Record error types and tool success/failure without exposing API keys.
- **Web UI:** Wrap the agent with Streamlit or FastAPI, but keep tool logic separate.
- **RAG:** Search a private document collection with embeddings and a vector index, then cite retrieved passages.
- **Local models:** Explore Ollama if you want local inference and accept hardware/performance trade-offs.
- **Safety:** Require user confirmation for writes or external actions; sandbox filesystem operations.

## 14. Design trade-offs and what this project does *not* guarantee

- **Fast development vs. control:** LangChain saves orchestration code but adds dependencies.
- **Hosted API vs. local model:** Hosted inference simplifies setup but requires network access and has provider limits/costs.
- **Two stages vs. one:** Two stages improve output consistency here but cost an extra request.
- **Structured output vs. truth:** A perfect JSON schema can contain inaccurate dates or unsupported claims.
- **Search results vs. verification:** A snippet or URL is not proof; verify primary sources for finance, law, medicine, and current facts.
- **Tool call vs. tool success:** A listed tool may have failed. Track outcome separately if reliability matters.
- **This is not model training:** Fine-tuning or training weights requires a different workflow, data, compute, and evaluation.

## 15. Learning checklist

- [ ] Can explain the difference between an LLM and an agent.
- [ ] Can create a virtual environment and safely load API keys.
- [ ] Can explain what `create_agent` does.
- [ ] Can add and test a tool independently.
- [ ] Can distinguish a tool failure from a missing answer.
- [ ] Can explain Pydantic validation and Groq JSON schema.
- [ ] Can explain why the project uses two model calls.
- [ ] Can render readable terminal output and handle long tables.
- [ ] Can identify unverified claims and avoid fabricated sources.

## References and further reading

- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain `create_agent` API](https://reference.langchain.com/python/langchain/agents/factory/create_agent)
- [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs)
- [Pydantic Configuration](https://docs.pydantic.dev/latest/api/config/)
- [Rich Panels](https://rich.readthedocs.io/en/latest/panel.html)

---

**Suggested next milestone:** Turn the current agent into a small, tested research application with verified citations, resilient tools, and a README screenshot. Start with one reliable search provider and expand only after its failure cases are handled.
