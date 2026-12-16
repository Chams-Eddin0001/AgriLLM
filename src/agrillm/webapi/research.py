"""Web research pipeline: SearXNG/Tavily/Brave providers, ranking, caching, and claim verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from agrillm.webapi.db import get_conn
from agrillm.webapi.ssrf import safe_fetch_html, validate_safe_url

OFFICIAL_DOMAIN_BOOSTS: dict[str, float] = {
    "agriculture.tn": 3.0,
    "onagri.nat.tn": 3.0,
    "ins.tn": 2.8,
    "tap.info.tn": 2.6,
    "iort.tn": 2.8,
    "fao.org": 2.5,
    "iresa.agrinet.tn": 2.5,
    "atlas-agricole.tn": 2.2,
}

CACHE_TTL_HOURS = 6


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _domain_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


def _domain_score(url: str, published_at: Optional[str]) -> float:
    dom = _domain_of(url)
    score = 1.0
    for official, boost in OFFICIAL_DOMAIN_BOOSTS.items():
        if dom == official or dom.endswith("." + official):
            score += boost
            break
    if published_at:
        try:
            year = int(published_at[:4])
            if year >= _now_utc().year - 1:
                score += 0.8
        except ValueError:
            pass
    return score


def build_research_queries(user_query: str, lang: str = "ar", deep: bool = False) -> list[str]:
    """Build 2-3 multilingual agricultural search queries using templates."""
    q = " ".join(user_query.strip().split())[:160]
    if not q:
        return []
    queries = [q]
    if lang == "ar":
        queries.append(f"{q} تونس الفلاحة")
        if deep:
            queries.append(f"{q} Tunisie agriculture ONAGRI")
    elif lang == "fr":
        queries.append(f"{q} Tunisie agriculture")
        if deep:
            queries.append(f"{q} تونس الفلاحة")
    else:
        queries.append(f"{q} Tunisia agriculture")
        if deep:
            queries.append(f"{q} Tunisie agriculture ONAGRI")
    return queries[: (3 if deep else 2)]


class SearchProvider:
    name = "base"

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        raise NotImplementedError


class SearXNGProvider(SearchProvider):
    name = "searxng"

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or os.environ.get("SEARXNG_URL", "http://127.0.0.1:8080")).rstrip("/")

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        resp = httpx.get(
            f"{self.base_url}/search",
            params={"q": query, "format": "json"},
            timeout=8.0,
        )
        resp.raise_for_status()
        data = resp.json()
        out: list[dict[str, str]] = []
        for r in (data.get("results") or [])[:max_results]:
            url = r.get("url") or ""
            if url:
                out.append({
                    "title": (r.get("title") or url)[:180],
                    "url": url,
                    "snippet": (r.get("content") or "")[:400],
                })
        return out


class TavilyProvider(SearchProvider):
    name = "tavily"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={"api_key": self.api_key, "query": query, "max_results": max_results},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "title": (r.get("title") or r.get("url") or "")[:180],
                "url": r.get("url") or "",
                "snippet": (r.get("content") or "")[:400],
            }
            for r in (data.get("results") or [])[:max_results]
            if r.get("url")
        ]


class BraveProvider(SearchProvider):
    name = "brave"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        resp = httpx.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
            params={"q": query, "count": max_results},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        results = (data.get("web") or {}).get("results") or []
        return [
            {
                "title": (r.get("title") or r.get("url") or "")[:180],
                "url": r.get("url") or "",
                "snippet": (r.get("description") or "")[:400],
            }
            for r in results[:max_results]
            if r.get("url")
        ]


def get_search_provider() -> SearchProvider:
    pref = os.environ.get("AGRILLM_SEARCH_PROVIDER", "searxng").strip().lower()
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    brave_key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if pref == "tavily" and tavily_key:
        return TavilyProvider(tavily_key)
    if pref == "brave" and brave_key:
        return BraveProvider(brave_key)
    return SearXNGProvider()


def _extract_page_content(url: str, html_text: str) -> tuple[str, Optional[str]]:
    import trafilatura
    from htmldate import find_date

    extracted = trafilatura.extract(html_text, include_comments=False, include_tables=True) or ""
    pub_date: Optional[str] = None
    try:
        pub_date = find_date(html_text)
    except Exception:
        pub_date = None
    return extracted[:1200], pub_date


def run_web_research(
    query: str,
    lang: str = "ar",
    deep: bool = False,
    provider: Optional[SearchProvider] = None,
    fetcher: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """
    Execute budgeted web research with caching, SSRF protection,
    deduplication, and official-domain + recency ranking.
    """
    cache_key = hashlib.sha256(f"{lang}:{deep}:{query.strip().lower()}".encode("utf-8")).hexdigest()
    now_iso = _now_utc().isoformat()
    with get_conn() as conn:
        cached = conn.execute(
            "SELECT results_json, expires_at FROM research_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if cached and cached["expires_at"] > now_iso:
            try:
                return json.loads(cached["results_json"])
            except json.JSONDecodeError:
                pass

    prov = provider or get_search_provider()
    queries = build_research_queries(query, lang=lang, deep=deep)
    max_pages = 5 if deep else 3

    seen_urls: set[str] = set()
    candidates: list[dict[str, str]] = []
    for q in queries:
        try:
            hits = prov.search(q, max_results=4)
        except Exception:
            hits = []
        for h in hits:
            u = h.get("url", "").strip()
            if not u or u in seen_urls:
                continue
            try:
                validate_safe_url(u)
            except Exception:
                continue
            seen_urls.add(u)
            candidates.append(h)

    fetched_items: list[dict[str, Any]] = []
    fetch_fn = fetcher or safe_fetch_html
    for cand in candidates[: max_pages + 2]:
        if len(fetched_items) >= max_pages:
            break
        u = cand["url"]
        fetched_at = _now_utc().isoformat()
        snippet = cand.get("snippet", "")
        pub_date: Optional[str] = None
        try:
            final_url, html_text = fetch_fn(u)
            text, pub_date = _extract_page_content(final_url, html_text)
            if text.strip():
                snippet = text.strip()[:600]
            u = final_url
        except Exception:
            # Keep search snippet if page fetch failed, unless SSRF blocked
            if not snippet:
                continue

        fetched_items.append({
            "title": cand.get("title") or u,
            "url": u,
            "domain": _domain_of(u),
            "published_at": pub_date,
            "fetched_at": fetched_at,
            "snippet": snippet,
            "_rank": _domain_score(u, pub_date),
        })

    fetched_items.sort(key=lambda x: x["_rank"], reverse=True)
    for item in fetched_items:
        item.pop("_rank", None)

    if fetched_items:
        exp = (_now_utc() + timedelta(hours=CACHE_TTL_HOURS)).isoformat()
        with get_conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO research_cache (cache_key, query, results_json, expires_at, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (cache_key, query[:200], json.dumps(fetched_items, ensure_ascii=False), exp, now_iso),
            )

    return fetched_items


_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s*(?:%|t|tonnes?|tons?|kg|ha|dt|dinars?|tnd|millimes?|طن|هكتار|دينار))?\b", re.IGNORECASE)


def verify_claims_against_sources(answer_text: str, web_sources: list[dict[str, Any]]) -> list[str]:
    """
    Check every number/date/tonnage in `answer_text` against cited `web_sources` snippets.
    Returns a list of numeric claims NOT found in any source snippet (to flag as 'unverified').
    """
    if not web_sources or not answer_text:
        return []
    corpus = " ".join(
        f"{s.get('title', '')} {s.get('snippet', '')} {s.get('published_at', '') or ''}"
        for s in web_sources
    ).lower().replace(",", "")

    unverified: list[str] = []
    seen: set[str] = set()
    for m in _NUM_RE.finditer(answer_text):
        raw = m.group(0).strip()
        # Ignore small citation-like numbers [1], [2]
        start = m.start()
        if start > 0 and answer_text[start - 1] == "[":
            continue
        num_only = re.match(r"\d+(?:[.,]\d+)?", raw).group(0).replace(",", "")
        if len(num_only) <= 1:
            continue
        if num_only not in corpus and raw.lower() not in seen:
            seen.add(raw.lower())
            unverified.append(raw)
    return unverified[:12]
