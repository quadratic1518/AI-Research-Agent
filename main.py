import json
import re
from groq import Groq
from pydantic import ConfigDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from tools import research_tools
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()



load_dotenv()




from pydantic import BaseModel, Field, ConfigDict

class ResponseModel(BaseModel):

    model_config = ConfigDict(extra="forbid")

    response: str = Field(
        description="Detailed response to the research query"
    )

    summary: str = Field(
        description="Short summary of the research"
    )

    source: list[str] = Field(
        description="Sources or URLs supporting the research"
    )

    tools_used: list[str] = Field(
        description="Names of tools used during research"
    )


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    # Groq requires parsed or hidden reasoning when GPT-OSS uses tools.
    # Explicitly setting it avoids raw reasoning text being mixed into
    # the tool-call response that LangChain needs to parse.
    reasoning_format="parsed",
    reasoning_effort="low",
)




agent = create_agent(

    model=llm,

    tools=research_tools,

    system_prompt="""
    
      You are an advanced AI research assistant.

      Answer all user questions clearly and professionally.

     Follow these rules:

     1. Give a detailed and accurate answer.
     2. Organize long answers with clear Markdown headings.
     3. Use numbered steps for instructions and procedures.
     4. Use bullet points for lists.
     5. Use tables only when comparing information.
     6. Avoid unnecessary repetition.
     7. Do not include a separate summary inside the response field.
     8. Do not include a Sources or Tools Used section inside the response field.
     9. Put the summary only in the summary field.
     10. Put source URLs only in the source field.
     11. List tool names only in the tools_used field.
     12. Never invent sources.
     13. Use research tools whenever necessary.
     14. Keep the answer relevant to the user's question.
     """,

   

)
def clean_markdown(text):
    # Convert escaped newlines into actual newlines
    text = text.replace("\\n", "\n")

    # Remove unnecessary spaces around table separators
    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = line.strip()

        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            line = "| " + " | ".join(cells) + " |"

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)



query = input("What can I help you research? ")




raw_response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": query
        }
    ]
})

# Extract the agent's final research answer
research_answer = raw_response["messages"][-1].content

# Collect names of tools actually called
actual_tools = []

for message in raw_response["messages"]:
    for call in getattr(message, "tool_calls", []):
        name = call.get("name")
        if name and name not in actual_tools:
            actual_tools.append(name)

# Format the answer using strict JSON Schema
client = Groq()

formatted_response = client.chat.completions.create(
    model="openai/gpt-oss-20b",

    messages=[
        {
            "role": "system",
            "content": """
            Convert the supplied research answer into a structured response.

            Rules:
            - Preserve the important information.
            - Keep the response in clean Markdown.
            - Do not repeat sources inside the response field.
            - Write a short summary.
            - Include source URLs only if provided in the research.
            - Never invent URLs.
            - Use the supplied actual tool names for tools_used.
            - Do not add unrelated information.
            """
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Research answer:\n{research_answer}\n\n"
                f"Actual tools used: {json.dumps(actual_tools)}"
            )
        }
    ],

    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "research_response",
            "strict": True,
            "schema": ResponseModel.model_json_schema()
        }
    }
)

result = ResponseModel.model_validate_json(
    formatted_response.choices[0].message.content
)

# Use the actual tool history rather than model-generated names
result.tools_used = actual_tools







console.print(
    Panel(
        Markdown(clean_markdown(result.response)),
        title="RESEARCH RESPONSE",
        border_style="cyan",
        expand=False
    )
)


console.print(
    Panel(
        Markdown(result.summary),
        title="SUMMARY",
        border_style="green"
    )
)


console.print("\n[bold yellow]SOURCES[/bold yellow]")

if result.source:
    for i, source in enumerate(result.source, start=1):
        console.print(f"{i}. {source}", markup=False)
else:
    console.print("No sources available.")


console.print("\n[bold magenta]TOOLS USED[/bold magenta]")

if result.tools_used:
    for tool_name in result.tools_used:
        console.print(f"- {tool_name}", markup=False)
else:
    console.print("No tools used.")
