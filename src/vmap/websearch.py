"""Web search APIs (Serper, Tavily, Brave) behind one interface, with a daily query budget.

Used by the press search (sources/press.py) and by the YouTube video matching (youtube/match.py).
Every query goes through the cached HTTP client: cached queries are free, real ones spend the budget
stored in data/processed/press_quota.json (per UTC day, plus an optional lifetime cap).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Protocol

from vmap import config
from vmap.http import Client

QUOTA_FILE = config.PROCESSED / "press_quota.json"


class BudgetExceeded(RuntimeError):
    pass


class SearchProvider(Protocol):
    name: str

    def is_cached(self, query: str) -> bool: ...
    def search(self, query: str) -> list[dict]: ...   # [{url, title, snippet}]


class TavilyProvider:
    name = "tavily"
    URL = "https://api.tavily.com/search"

    def __init__(self, client: Client, key: str, n: int):
        self.client, self.key, self.n = client, key, min(n, 20)

    def _payload(self, query: str) -> dict:
        return {"query": query, "max_results": self.n, "search_depth": "basic", "topic": "general",
                "country": "spain"}

    def is_cached(self, query: str) -> bool:
        return self.client.is_cached_post(self.URL, self._payload(query))

    def search(self, query: str) -> list[dict]:
        d = self.client.post_json(self.URL, self._payload(query),
                                  headers={"Authorization": f"Bearer {self.key}"})
        return [{"url": r["url"], "title": r.get("title"), "snippet": r.get("content")}
                for r in d.get("results", [])]


class BraveProvider:
    name = "brave"
    URL = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, client: Client, key: str, n: int):
        self.client, self.key, self.n = client, key, min(n, 20)

    def _params(self, query: str) -> dict:
        return {"q": query, "count": self.n, "country": "ES", "search_lang": "es"}

    def is_cached(self, query: str) -> bool:
        return self.client.cached(self.URL, self._params(query)) is not None

    def search(self, query: str) -> list[dict]:
        d = self.client.get_json(self.URL, self._params(query),
                                 headers={"X-Subscription-Token": self.key, "Accept": "application/json"})
        return [{"url": r["url"], "title": r.get("title"), "snippet": r.get("description")}
                for r in d.get("web", {}).get("results", [])]


class SerperProvider:
    """Google results via serper.dev. Endpoint and body fields as used by its public integrations;
    confirmed on the first real call (see docs/sources.md)."""
    name = "serper"
    URL = "https://google.serper.dev/search"

    def __init__(self, client: Client, key: str, n: int):
        self.client, self.key, self.n = client, key, min(n, 10)

    def _payload(self, query: str) -> dict:
        return {"q": query, "gl": "es", "hl": "es", "num": self.n}

    def is_cached(self, query: str) -> bool:
        return self.client.is_cached_post(self.URL, self._payload(query))

    def search(self, query: str) -> list[dict]:
        d = self.client.post_json(self.URL, self._payload(query),
                                  headers={"X-API-KEY": self.key, "Content-Type": "application/json"})
        return [{"url": r["link"], "title": r.get("title"), "snippet": r.get("snippet"), "date": r.get("date")}
                for r in d.get("organic", [])]


PROVIDERS = {"serper": SerperProvider, "tavily": TavilyProvider, "brave": BraveProvider}


def make_provider(client: Client, cfg: dict) -> SearchProvider:
    name = (os.environ.get("SEARCH_PROVIDER") or cfg.get("provider", "serper")).split("#")[0].strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown SEARCH_PROVIDER {name!r}; choose one of {sorted(PROVIDERS)}")
    key = config.secret("SEARCH_API_KEY", required=not client.offline) or ""
    return PROVIDERS[name](client, key, cfg.get("results_per_query", 20))


class DailyBudget:
    """Real (non-cached) queries per UTC day, plus an optional lifetime cap (e.g. one-time free credit)."""

    def __init__(self, limit: int, total_limit: int | None = None, path=QUOTA_FILE):
        self.limit, self.total_limit, self.path = limit, total_limit, path

    def _state(self) -> dict:
        today = datetime.now(timezone.utc).date().isoformat()
        st = json.loads(self.path.read_text()) if self.path.exists() else {}
        total = st.get("total", 0)
        return st if st.get("date") == today else {"date": today, "queries": 0, "total": total}

    def remaining(self) -> int:
        st = self._state()
        left = self.limit - st["queries"]
        if self.total_limit is not None:
            left = min(left, self.total_limit - st.get("total", 0))
        return left

    def spend(self) -> None:
        st = self._state()
        if self.remaining() <= 0:
            raise BudgetExceeded(f"press search budget used up: {st['queries']}/{self.limit} today, "
                                 f"{st.get('total', 0)}/{self.total_limit} in total")
        st["queries"] += 1
        st["total"] = st.get("total", 0) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(st))
        with open(config.RUN_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "kind": "quota", "api": "press", "used_today": st["queries"],
                                "used_total": st["total"]}) + "\n")
