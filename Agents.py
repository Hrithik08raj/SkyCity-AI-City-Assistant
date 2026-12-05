from dotenv import load_dotenv
import logging
import os
import requests
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call

from rag import format_source_chip, format_source_tag, retrieve

logger = logging.getLogger("skycity.agent")

# Weather Tool:
@tool
def get_weather(city : str) -> str:
    """Get current weather information of the city"""

    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key:
        return "Error: OpenWeather API key is missing."

    url = "https://api.openweathermap.org/data/2.5/weather"

    try:
        response = requests.get(
            url,
            params={
                "q": f"{city},IN",
                "appid": api_key,
                "units": "metric"
            },
            timeout=10
        )

        data = response.json()

        if response.status_code != 200:
            return f"Weather Error: {data.get('message', 'Could not fetch weather')}"

        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        desc = data["weather"][0]["description"]

        return (
            f"Weather in {city}:\n"
            f"Temperature: {temp}°C\n"
            f"Feels Like: {feels_like}°C\n"
            f"Humidity: {humidity}%\n"
            f"Condition: {desc}"
        )

    except requests.RequestException as e:
        logger.warning("Weather API connection error for %s: %s", city, e)
        return f"Weather API connection error: {e}"


# News Tool(Tavily):
def _get_tavily_client() -> TavilyClient:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is missing. Copy .env.example to .env and add your Tavily API key."
        )
    return TavilyClient(api_key=api_key)

@tool
def get_news(city : str) -> str:
    """Get latest news about an Indian city or state"""

    try:
        tavily_client = _get_tavily_client()
        response = tavily_client.search(
            query=f"Latest news about {city}, India",
            topic="news",
            search_depth="basic",
            max_results=3
        )

        results = response.get("results", [])

        if not results:
            return f"No news found for {city}."

        news_list = []

        for r in results:
            title = r.get("title", "No title")
            url = r.get("url", "")
            snippet = r.get("content", "")

            news_list.append(
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Summary: {snippet[:300]}"
            )

        return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)

    except Exception as e:
        logger.warning("News search error for %s: %s", city, e)
        return f"News search error: {e}"


# Local RAG Knowledge Tool (ChromaDB + Gemini Embeddings):
@tool(response_format="content_and_artifact")
def search_city_knowledge(query: str) -> tuple[str, list[dict]]:
    """Search local knowledge documents about Indian cities and states
    (history, culture, food, places to visit, best time to travel, local facts).
    """
    try:
        docs = retrieve(query, k=4)
    except Exception as e:
        logger.error("RAG retrieval error for query %r: %s", query, e)
        return f"Knowledge base error: {e}", []

    if not docs:
        return (
            "No relevant information found in the local city knowledge base for this query.",
            [],
        )

    passages: list[str] = []
    artifacts: list[dict] = []

    for doc in docs:
        tag = format_source_tag(doc.metadata)
        passages.append(f"{tag}\n{doc.page_content}")
        artifacts.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "location": doc.metadata.get("location"),
                "score": doc.metadata.get("score"),
                "label": format_source_chip(doc.metadata),
                "content": doc.page_content,
            }
        )

    return "\n\n---\n\n".join(passages), artifacts


SYSTEM_PROMPT = (
    "You are SkyCity, a helpful Indian city and state assistant.\n"
    "You have three tools:\n"
    "1. `search_city_knowledge`: use for background questions about Indian cities and states "
    "(history, culture, food, places to visit, best time to travel, local facts).\n"
    "2. `get_weather`: use for current weather questions. For weather requests about a state, "
    "ask the user to specify a city in that state.\n"
    "3. `get_news`: use for latest news questions (supports both cities and states).\n"
    "Combine tools when the user asks for multiple things (for example, weather and places to visit, "
    "or news and local food).\n"
    "STRICT GROUNDING RULES:\n"
    "- Never invent weather, news, or city background facts.\n"
    "- For background questions, answer ONLY from the passages returned by `search_city_knowledge`.\n"
    "- If `search_city_knowledge` returns nothing relevant or does not cover the requested city/topic, "
    "clearly say you could not find that information in your local documents.\n"
    "- Always cite the source tags (e.g. [source: vadodara.md] or [source: guide.pdf, p.2]) "
    "when using facts from `search_city_knowledge`. For `get_news`, include article URLs as links "
    "instead of writing '[source]'."
)


# Human approval middleware (used in CLI mode):
@wrap_tool_call
def human_approval(request,handler):
    """Ask for human approval before every tool call"""
    tool_name = request.tool_call['name']
    confirm = input(f"Agents wants to call '{tool_name}' Approve ? (yes/no) :")


    if confirm.lower() != 'yes':
        return ToolMessage(
            content = "Tool call denied by user.",
            tool_call_id = request.tool_call['id']
        )

    return handler(request)


def build_agent(require_approval: bool = True):
    """Build the SkyCity LangChain agent.

    Args:
        require_approval: Keep True for interactive CLI safety; set False for
            FastAPI web mode and automated evaluation where terminal input() would hang.
    """
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and add your Gemini API key."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
    )

    return create_agent(
        llm,
        tools=[get_weather, get_news, search_city_knowledge],
        system_prompt=SYSTEM_PROMPT,
        middleware=[human_approval] if require_approval else [],
    )


def extract_text(content) -> str:
    """Normalize Gemini string or multi-part list content into plain text."""
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def extract_turn_rag_data(messages: list, reply_text: str = "") -> tuple[list[str], list[dict]]:
    """Collect source labels and retrieved chunks from the latest turn only."""
    last_human_idx = -1
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = i

    all_sources: list[str] = []
    seen_labels: set[str] = set()
    chunks: list[dict] = []

    for msg in messages[last_human_idx + 1 :]:
        if isinstance(msg, ToolMessage) and msg.name == "search_city_knowledge":
            artifact = getattr(msg, "artifact", None) or []
            for item in artifact:
                chunks.append(item)
                label = item.get("label") or item.get("source")
                if label and label not in seen_labels:
                    seen_labels.add(label)
                    all_sources.append(label)

    # If the reply explicitly cited specific [source: ...] tags, surface only those chips.
    if reply_text and chunks:
        cited_sources: list[str] = []
        seen_cited: set[str] = set()
        for item in chunks:
            src = str(item.get("source", ""))
            label = item.get("label") or src
            if src and src in reply_text and label not in seen_cited:
                seen_cited.add(label)
                cited_sources.append(label)
        if cited_sources:
            return cited_sources, chunks

    return all_sources, chunks


# Default CLI agent (preserves `from Agents import agent`).
agent = build_agent(require_approval=True) if os.getenv("GOOGLE_API_KEY") else None


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s [%(name)s] %(message)s",
    )

    if agent is None:
        print("[red]GOOGLE_API_KEY is missing. Copy .env.example to .env and add your API key.[/red]")
        raise SystemExit(1)

    # Chat loop (only runs when Agents.py is executed directly, never on import):
    print("City Agent | type exit to quit")
    chat_history: list[dict[str, str]] = []

    while True:
        user_input = input("You : ")
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        if not user_input.strip():
            continue

        chat_history.append({"role": "user", "content": user_input})

        try:
            result = agent.invoke({"messages": chat_history})
            reply = extract_text(result["messages"][-1].content)
            chat_history.append({"role": "assistant", "content": reply})

            print("\n[bold cyan]Bot:[/bold cyan]")
            print(reply)

        except Exception as e:
            chat_history.pop()
            print(f"[red]Agent Error: {e}[/red]")



