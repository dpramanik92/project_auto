import os
import asyncio
import threading
import queue
import streamlit as st
from datetime import datetime
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, END, START, MessagesState
from langgraph.prebuilt import ToolNode

from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "test_project"
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY", "")


class AgentState(MessagesState):
    next_agent: str


async def stream_graph(query: str, output_queue: queue.Queue):
    """Run the graph and push writer token chunks into output_queue.
    Puts None as a sentinel when done, or an Exception on error."""
    try:
        llm = init_chat_model("gpt-4o-mini", model_provider="openai")

        client = MultiServerMCPClient(
            {
                "search_web": {
                    "url": "http://localhost:8000/mcp",
                    "transport": "streamable_http",
                }
            }
        )
        tools = await client.get_tools()
        tool_node = ToolNode(tools)

        def researcher_agent(state: AgentState):
            messages = state["messages"]
            today = datetime.now().strftime("%d/%b/%y")
            system_msg = SystemMessage(
                content=f"""Today is {today}. You are a research assistant. Use the search_web tool to find information about the user's request.
                           If the user specifies the day such as specific date or today, then only search links from that date"""
            )
            researcher_llm = llm.bind_tools(tools)
            response = researcher_llm.invoke([system_msg] + messages)
            return {"messages": [response], "next_agent": "writer"}

        def writer_agent(state: AgentState):
            messages = state["messages"]
            system_msg = SystemMessage(content="""Write a summary of the messages in 100 words.
                                       Below this add a dashed line. And then put the links of the sources""")
            response = llm.invoke([system_msg] + messages)
            return {"messages": [response], "next_agent": "end"}

        def route_researcher(state: AgentState):
            last_message = state["messages"][-1]
            if getattr(last_message, "tool_calls", None):
                return "tools"
            return "writer"

        graph_builder = StateGraph(AgentState)
        graph_builder.add_node("researcher", researcher_agent)
        graph_builder.add_node("tools", tool_node)
        graph_builder.add_node("writer", writer_agent)
        graph_builder.add_edge(START, "researcher")
        graph_builder.add_conditional_edges("researcher", route_researcher)
        graph_builder.add_edge("tools", "researcher")
        graph_builder.add_edge("writer", END)

        graph = graph_builder.compile()

        async for event in graph.astream_events(
            {"messages": [HumanMessage(content=query)]}, version="v2"
        ):
            if (
                event["event"] == "on_chat_model_stream"
                and event.get("metadata", {}).get("langgraph_node") == "writer"
            ):
                chunk = event["data"]["chunk"]
                if chunk.content:
                    output_queue.put(chunk.content)

    except Exception as e:
        output_queue.put(e)
    finally:
        output_queue.put(None)  # sentinel


def run_in_thread(query: str, output_queue: queue.Queue):
    asyncio.run(stream_graph(query, output_queue))


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="News Summarizer", page_icon="🔍", layout="wide")
st.title("🔍 News Researcher")
st.caption("Powered by GPT-4o-mini · LangGraph · MCP search")

prompt = st.text_area("Enter your research query", height=100, placeholder="e.g. Enter your Query")
submit = st.button("Submit", type="primary")

output_area = st.empty()

if submit and prompt.strip():
    q: queue.Queue = queue.Queue()
    thread = threading.Thread(target=run_in_thread, args=(prompt.strip(), q), daemon=True)
    thread.start()

    full_text = ""
    output_area.markdown("_Researching…_")

    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, Exception):
            output_area.error(f"Error: {item}")
            break
        full_text += item
        output_area.markdown(full_text)

    thread.join()
elif submit:
    st.warning("Please enter a query before submitting.")
