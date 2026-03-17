import os
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END, START, MessagesState
from langgraph.prebuilt import create_react_agent
from rich.console import Console
from rich.markdown import Markdown
from datetime import datetime

console = Console()

from dotenv import load_dotenv
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "test_project"
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")


@tool
def search_web(query: str) -> str:
    """Search the web for information"""
    search = TavilySearch(max_results=3)
    results = search.invoke(query)
    return str(results)


from langchain.chat_models import init_chat_model
llm = init_chat_model("gpt-4o-mini", model_provider="openai")

tools = [search_web]

today = datetime.now().strftime("%d/%b/%y")
researcher = create_react_agent(
    llm,
    tools=tools,
    prompt=f"Today is {today}. You are a research assistant. Use the search_web tool to find information about the user's request.",
)


def researcher_node(state: MessagesState):
    return researcher.invoke(state)


def writer_node(state: MessagesState):
    messages = state["messages"]
    system_msg = SystemMessage(content="Write a summary of the messages in 100 words in a single paragraph")
    response = llm.invoke([system_msg] + messages)
    return {"messages": [response]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("researcher", researcher_node)
graph_builder.add_node("writer", writer_node)

graph_builder.add_edge(START, "researcher")
graph_builder.add_edge("researcher", "writer")
graph_builder.add_edge("writer", END)

graph = graph_builder.compile()

graph.get_graph().draw_png("workflow_react.png")

response = graph.invoke({
    "messages": [HumanMessage(content="Research about the latest news on Reliance Industries as of today and get financial metrics")]
})

console.print(Markdown(response["messages"][-1].content))
