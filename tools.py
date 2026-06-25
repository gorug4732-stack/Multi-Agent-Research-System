from langchain.tools import tool  # create custom tools for agents
import requests  # send HTTP requests (APIs/web pages)
import os  # access environment variables like API keys
from bs4 import BeautifulSoup  # parse and extract data from HTML
from tavily import TavilyClient  # perform web search for research agents
from rich import print  # enhanced, styled console output (better than default print)
from dotenv import load_dotenv  # load .env file variables into environment
load_dotenv()


tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query : str) -> str:
    """Search the Web for recent and reliable information on a topic . Returns Titels , URLs and snippets."""

    results = tavily.search(query=query , max_results=2)

    out = []

    for r in results['results']:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )

    return "\n----\n".join(out)   


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:500]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"
      