import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

tavily_api_key = os.getenv("TAVILY_API_KEY")

if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY is missing from .env")

tavily_client = TavilyClient(
    api_key=tavily_api_key
)


def calculator(operation: str, a: float, b: float) -> float:
    """
    Perform basic arithmetic calculations.
    """

    if operation == "add":
        return a + b

    elif operation == "subtract":
        return a - b

    elif operation == "multiply":
        return a * b

    elif operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by zero")

        return a / b

    else:
        raise ValueError("Unsupported operation")




import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


def search_web(query: str):
    """
    Search the web using Tavily.
    """

    response = tavily_client.search(
        query=query,
        search_depth="basic",
        max_results=5,
        include_answer=True
    )

    results = []

    # Include Tavily's generated answer, if available
    answer = response.get("answer")

    if answer:
        results.append(f"Search summary: {answer}")

    # Extract individual search results
    for item in response.get("results", []):
        results.append(
            f"""
            Title: {item.get('title')}
            URL: {item.get('url')}
            Content: {item.get('content')}
            """
        )

    return "\n\n".join(results)


tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform basic arithmetic calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"]
                    },
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["operation", "a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the internet for current information and recent developments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for Tavily"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

