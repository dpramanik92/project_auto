from mcp.server.fastmcp import FastMCP
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
load_dotenv()

mcp = FastMCP("Web Search")

@mcp.tool()
async def search_web(query: str) -> str:
    """Search the web for information"""
    search = TavilySearch(max_results=3)
    results = await search.ainvoke(query)
    return str(results)
if __name__ == "__main__":
    mcp.run(transport="streamable-http")
    