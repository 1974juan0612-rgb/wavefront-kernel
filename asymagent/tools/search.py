import asyncio
import sys
from typing import List, Optional


class WebSearchTool:
    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self._search_fn = None

    def _lazy_init(self):
        if self._search_fn is not None:
            return
        try:
            from duckduckgo_search import DDGS
            self._search_fn = lambda q: list(DDGS().text(q, max_results=self.max_results))
        except Exception as e:
            print(f"  [Search] duckduckgo_search not available: {e}", file=sys.stderr)
            self._search_fn = lambda q: []

    def search(self, query: str) -> List[dict]:
        self._lazy_init()
        try:
            results = self._search_fn(query)
            return [
                {
                    "title": r.get("title", ""),
                    "body": r.get("body", ""),
                    "href": r.get("href", ""),
                }
                for r in results
            ]
        except Exception as e:
            print(f"  [Search Error] {e}", file=sys.stderr)
            return []

    def format_context(self, query: str, max_chars: int = 3000) -> str:
        results = self.search(query)
        if not results:
            return ""
        parts = []
        total = 0
        for r in results:
            snippet = f"--- {r['title']} ---\n{r['body']}\n"
            if total + len(snippet) > max_chars:
                break
            parts.append(snippet)
            total += len(snippet)
        return "\n".join(parts)
