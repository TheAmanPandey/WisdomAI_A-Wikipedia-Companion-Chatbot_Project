"""Wikipedia article retrieval using the MediaWiki API."""
from __future__ import annotations

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "WisdomAI/2.0 (Wikipedia companion chatbot; educational project)"
}

class WikipediaError(RuntimeError):
    pass

def search_wikipedia(topic: str) -> dict:
    topic = (topic or "").strip()
    if not topic:
        raise WikipediaError("Please enter a Wikipedia topic.")

    params = {
        "action": "query",
        "list": "search",
        "srsearch": topic,
        "srlimit": 1,
        "format": "json",
    }
    try:
        response = requests.get(API_URL, params=params, headers=HEADERS, timeout=20)
        response.raise_for_status()
        results = response.json().get("query", {}).get("search", [])
    except requests.RequestException as exc:
        raise WikipediaError(f"Could not contact Wikipedia: {exc}") from exc
    except ValueError as exc:
        raise WikipediaError("Wikipedia returned an invalid response.") from exc

    if not results:
        raise WikipediaError(f"No Wikipedia article was found for '{topic}'.")

    return results[0]

def get_wiki(topic: str) -> dict:
    """Return article title, plain text, and canonical URL."""
    result = search_wikipedia(topic)
    page_title = result["title"]

    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "redirects": 1,
        "titles": page_title,
        "format": "json",
    }
    try:
        response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
    except requests.RequestException as exc:
        raise WikipediaError(f"Could not download the article: {exc}") from exc
    except ValueError as exc:
        raise WikipediaError("Wikipedia returned an invalid article response.") from exc

    page = next(iter(pages.values()), {})
    content = page.get("extract", "").strip()
    if not content:
        raise WikipediaError("The selected Wikipedia page contains no extractable text.")

    canonical_title = page.get("title", page_title)
    url = "https://en.wikipedia.org/wiki/" + requests.utils.quote(
        canonical_title.replace(" ", "_"), safe="()_"
    )
    # Remove excessive blank lines while retaining section headings.
    content = "\n".join(line.strip() for line in content.splitlines() if line.strip())
    return {"title": canonical_title, "content": content, "url": url}
