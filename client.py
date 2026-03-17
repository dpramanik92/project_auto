import os
from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END,START, MessagesState
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from rich.console import Console
from rich.markdown import Markdown
from datetime import datetime
from langchain_mcp_adapters.client import MultiServerMCPClient

import asyncio

console = Console()


from dotenv import load_dotenv
load_dotenv()
os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_KEY"]=os.getenv("OPENAI_API_KEY")
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_PROJECT"]="test_project"
os.environ["TAVILY_API_KEY"]=os.getenv("TAVILY_API_KEY")




## Define the state
class AgentState(MessagesState):
    next_agent:str #which agent should go next 



## Initialize the LLM
from langchain.chat_models import init_chat_model
llm = init_chat_model("gpt-4o-mini", model_provider="openai")

async def main():
    client = MultiServerMCPClient(
        {
            "search_web":{
                "url":"http://localhost:8000/mcp",
                "transport":"streamable_http",
            }
        }
    )
    tools = await client.get_tools()

    tool_node = ToolNode(tools)


    ## Define the Agent
    def researcher_agent(state: AgentState):
        messages = state["messages"]

        today = datetime.now().strftime("%d/%b/%y")
        system_msg = SystemMessage(content=f"""Today is {today}. You are a research assistant. Use the search_web tool to find information about the user's request.
                                   If the user specifies the day such as specific date or today, then only search links from that date""")

        researcher_llm = llm.bind_tools(tools)
        response = researcher_llm.invoke([system_msg]+messages)

        return {
            "messages":[response],
            "next_agent":"writer"
        }

    ## Define the Writer Agent
    def writer_agent(state: AgentState):
        messages = state["messages"]
        system_msg = SystemMessage(content="Write a summary of the messages in 100 words. ")

        # researcher_llm = llm.bind_tools(tools)
        response = llm.invoke([system_msg]+messages)

        return {
            "messages":[response],
            "next_agent":"end"
        }


    ## Build the graph
    graph_builder = StateGraph(AgentState)

    graph_builder.add_node("researcher",researcher_agent)
    graph_builder.add_node("tools",tool_node)
    graph_builder.add_node("writer",writer_agent)


    def route_researcher(state: AgentState):
        last_message = state["messages"][-1]

        if getattr(last_message, "tool_calls", None):
            return "tools"

        return "writer"

    graph_builder.add_edge(START,"researcher")
    graph_builder.add_conditional_edges("researcher", route_researcher)
    graph_builder.add_edge("tools","researcher")
    graph_builder.add_edge("writer",END)

    graph = graph_builder.compile()

    # with open("graph.md", "w") as f:
    #     f.write(graph.get_graph().draw_mermaid())

    graph.get_graph().draw_png("workflow.png")

    # Run the Ai
    response = await graph.ainvoke({
        "messages": [HumanMessage(content="Research about the latest news on Reliance Industries as of today.")]
    })

    console.print(Markdown(response["messages"][-1].content))

asyncio.run(main())






