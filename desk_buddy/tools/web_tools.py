"""Structured web tools the LLM can call.

Two tools are exposed:

``web_search``
    Query the configured local SearXNG instance and return structured results
    (title, URL, snippet, engine, publication date).

``fetch_webpage``
    Fetch one public http(s) page and return its title plus extracted text, so
    the model can answer from the actual source instead of a short snippet.

Both tools return plain dictionaries. The tool loop serialises them to JSON
for the model and can also summarise them when the model produces no prose.

Security notes:
  * ``fetch_webpage`` only accepts http/https URLs.
  * Private, loopback, link-local and reserved addresses are rejected, and
    redirects are checked before they are followed.
  * Downloads are size-limited and only text/html, text/plain and JSON
    responses are accepted. There is no shell, filesystem or arbitrary code
    access.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from desk_buddy.tools.websearch import get_search
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger

_USER_AGENT = "DeskBuddy/1.0 (+local assistant)"
_MAX_BYTES = 2_000_000
_DEFAULT_RESULTS = 5


def _object_schema(
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


WEB_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web through the local SearXNG instance. Use "
                "this for current events, facts that may have changed, or "
                "anything you are unsure about. Returns structured results "
                "with title, URL and snippet. Prefer fetching a promising "
                "result with fetch_webpage when details matter."
            ),
            "parameters": _object_schema(
                {
                    "query": {
                        "type": "string",
                        "description": "The search query, in natural language.",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "Maximum number of results to return (default 5).",
                    },
                },
                ["query"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "Fetch the readable text of a public web page returned by "
                "web_search. Use this when a snippet is not enough to answer "
                "accurately. Only http and https URLs are allowed."
            ),
            "parameters": _object_schema(
                {
                    "url": {
                        "type": "string",
                        "description": "Public http:// or https:// URL to read.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "minimum": 500,
                        "maximum": 12000,
                        "description": "Maximum characters of page text to return.",
                    },
                },
                ["url"],
            ),
        },
    },
]

_TOOL_NAMES = {"web_search", "fetch_webpage"}


class _ExtractedPage(HTMLParser):
    """Small, dependency-free readable-text extractor."""

    _SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "canvas"}
    _BLOCK_TAGS = {
        "p", "div", "section", "article", "main", "header", "footer",
        "li", "ul", "ol", "table", "tr", "h1", "h2", "h3", "h4", "h5",
        "h6", "blockquote", "pre", "br",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: List[str] = []
        self.text_parts: List[str] = []
        self._in_title = False
        self._skip_depth = 0
        self._title_done = False

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title" and not self._title_done:
            self._in_title = True
            return
        if tag in self._BLOCK_TAGS and not self._skip_depth:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
            self._title_done = True
            return
        if tag in self._BLOCK_TAGS and not self._skip_depth:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        cleaned = " ".join((data or "").split())
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned)

    def title(self) -> str:
        return " ".join(" ".join(self.title_parts).split())

    def text(self) -> str:
        raw = " ".join(self.text_parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line).strip()


def _validate_public_url(url: str) -> str:
    """Validate an http(s) URL and reject non-public destinations."""
    value = str(url or "").strip()
    if not value:
        raise ValueError("A URL is required.")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        raise ValueError("The URL has no host name.")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not allowed.")
    host = parsed.hostname.strip().lower().rstrip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError("Local network addresses are not allowed.")
    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except ValueError as exc:
        raise ValueError("The URL has an invalid port.") from exc

    try:
        infos = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise ValueError("The host name could not be resolved.") from exc
    if not infos:
        raise ValueError("The host name could not be resolved.")
    for info in infos:
        address = str(info[4][0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            raise ValueError("The host did not resolve to a valid address.")
        if not ip.is_global:
            raise ValueError("Private, local and reserved addresses are not allowed.")
    return value


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects to private/local addresses before following them."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_webpage(url: str, max_chars: Optional[int] = None) -> Dict[str, Any]:
    """Fetch one public page and return structured title/text metadata.

    Raises ``ValueError`` for unsafe URLs or unsupported content types.
    """
    safe_url = _validate_public_url(url)
    try:
        limit = int(max_chars if max_chars is not None else config.get(
            "search", "fetch_max_chars", 4000
        ))
    except (TypeError, ValueError):
        limit = 4000
    limit = max(500, min(12000, limit))
    timeout = float(config.get("search", "fetch_timeout_sec", 10) or 10)

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    request = urllib.request.Request(
        safe_url,
        method="GET",
        headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain,*/*;q=0.5"},
    )
    with opener.open(request, timeout=timeout) as response:
        final_url = response.geturl()
        # Guard the final URL as well (covers handlers that skip redirect_request).
        _validate_public_url(final_url)
        content_type = (response.headers.get_content_type() or "").lower()
        allowed = (
            content_type.startswith("text/")
            or content_type in ("application/xhtml+xml", "application/xml")
            or content_type == "application/json"
        )
        if not allowed:
            raise ValueError(f"Unsupported content type: {content_type or 'unknown'}.")
        charset = response.headers.get_content_charset() or "utf-8"
        raw = response.read(_MAX_BYTES + 1)
    truncated_bytes = len(raw) > _MAX_BYTES
    raw = raw[:_MAX_BYTES]
    try:
        html = raw.decode(charset, errors="replace")
    except LookupError:
        html = raw.decode("utf-8", errors="replace")

    if content_type == "application/json":
        title = ""
        text = html
    elif content_type == "text/plain":
        title = ""
        text = html.strip()
    else:
        parser = _ExtractedPage()
        try:
            parser.feed(html)
            parser.close()
        except Exception as exc:  # malformed HTML should never crash a turn
            logger.debug("HTML extraction failed for %s: %s", final_url, exc)
        title = parser.title()
        text = parser.text()
    text = text[:limit].strip()
    return {
        "ok": True,
        "url": final_url,
        "title": title,
        "text": text,
        "char_count": len(text),
        "truncated": bool(truncated_bytes or len(text) >= limit),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


class WebToolExecutor:
    """Validated executor for the LLM's web tools."""

    def __init__(self, search=None):
        self.search = search or get_search()
        self._current_user_text = ""

    def begin_turn(self, user_message: str = "") -> None:
        self._current_user_text = str(user_message or "")

    @staticmethod
    def handles(name: str) -> bool:
        return name in _TOOL_NAMES

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [json.loads(json.dumps(definition)) for definition in WEB_TOOL_DEFINITIONS]

    def execute(
        self,
        name: str,
        arguments: Optional[dict] = None,
        user_message: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if user_message is not None:
            self._current_user_text = str(user_message)
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None or not self.handles(name):
            return self._error(f"Unknown web tool '{name}'.")
        try:
            result = handler(args)
        except ValueError as exc:
            result = self._error(str(exc))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Web tool %s failed: %s", name, exc)
            result = self._error("The web request failed (network or timeout).")
        except Exception as exc:  # never let a tool crash the conversation
            logger.error("Web tool %s failed: %s", name, exc)
            result = self._error(f"The {name} tool failed.")
        logger.info(
            "Web tool %s -> %s%s",
            name,
            "ok" if result.get("ok") else "error",
            f" ({result.get('error')})" if result.get("error") else "",
        )
        return result

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        return {"ok": False, "error": message}

    def _tool_web_search(self, args: dict) -> Dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return self._error("A search query is required.")
        query = query[:400]
        try:
            limit = int(args.get("max_results", _DEFAULT_RESULTS))
        except (TypeError, ValueError):
            limit = _DEFAULT_RESULTS
        limit = max(1, min(10, limit))
        if not self.search.is_configured():
            return self._error(
                "Web search is not configured. Set search.provider to "
                "'searxng' and point search.base_url at a running SearXNG."
            )
        results = self.search.search(query, max_results=limit)
        if not results:
            return self._error(
                "No web results were returned. The search engine may be "
                "unreachable or have no matches."
            )
        return {
            "ok": True,
            "query": query,
            "count": len(results),
            "source": "searxng",
            "results": results,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def _tool_fetch_webpage(self, args: dict) -> Dict[str, Any]:
        url = str(args.get("url") or "").strip()
        if not url:
            return self._error("A URL is required.")
        return fetch_webpage(url, max_chars=args.get("max_chars"))
