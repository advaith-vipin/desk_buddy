"""Web search via a local SearXNG instance (no API key needed)."""
import json
import time
import urllib.parse
import urllib.request
from typing import Optional, List, Dict, Any
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


# Repeat questions skip HTTP entirely for this long.
_CACHE_TTL_SEC = 600
_CACHE_MAX_ENTRIES = 32


class SearxngSearch:
    """Thin client for SearXNG's JSON API (``GET /search?q=...&format=json``)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        max_results: Optional[int] = None,
    ):
        raw = (base_url or config.get('search', 'base_url', 'http://localhost:8080')).rstrip('/')
        # Accept a full /search URL too; normalize to the instance root.
        if raw.endswith('/search'):
            raw = raw[: -len('/search')]
        self.base_url = raw
        self.timeout = timeout or config.get('search', 'timeout_sec', 10)
        self.max_results = max_results or config.get('search', 'max_results', 2)
        self._cache: Dict[str, tuple] = {}

    def is_configured(self) -> bool:
        """Whether search is enabled (provider set to searxng)."""
        provider = str(config.get('search', 'provider', 'searxng')).lower()
        return provider == 'searxng' and bool(self.base_url)

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Return up to ``max_results`` structured results, or None on failure.

        Each result contains ``title``, ``snippet``, ``url`` and, when the
        search engine provides them, ``engine`` and ``published``.
        """
        query = (query or '').strip()
        if not query or not self.is_configured():
            return None
        try:
            limit = int(max_results if max_results is not None else self.max_results)
        except (TypeError, ValueError):
            limit = self.max_results
        limit = max(1, min(10, limit))
        key = f"{limit}:" + ' '.join(query.lower().split())
        now = time.monotonic()
        hit = self._cache.get(key)
        if hit and now - hit[0] < _CACHE_TTL_SEC:
            return hit[1]
        params = urllib.parse.urlencode({
            'q': query,
            'format': 'json',
            'language': config.get('search', 'language', 'en'),
        })
        url = f"{self.base_url}/search?{params}"
        try:
            req = urllib.request.Request(url, method='GET',
                                         headers={'User-Agent': 'DeskBuddy/1.0'})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read() or b'{}')
        except Exception as e:
            logger.warning(f"SearXNG search failed: {e}")
            return None
        results = []
        for item in (data.get('results') or [])[:limit]:
            title = (item.get('title') or '').strip()
            snippet = (item.get('content') or '').strip()
            link = (item.get('url') or '').strip()
            if not (title or snippet):
                continue
            result = {'title': title, 'snippet': snippet, 'url': link}
            engine = (item.get('engine') or '').strip()
            published = (item.get('publishedDate') or item.get('published_date') or '').strip()
            if engine:
                result['engine'] = engine
            if published:
                result['published'] = published
            results.append(result)
        if not results:
            return None
        if len(self._cache) >= _CACHE_MAX_ENTRIES:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (now, results)
        return results


# Shared instance (tests construct their own with explicit base_url).
_search_instance: Optional[SearxngSearch] = None


def get_search() -> SearxngSearch:
    """Get or create the shared SearXNG client."""
    global _search_instance
    if _search_instance is None:
        _search_instance = SearxngSearch()
    return _search_instance
