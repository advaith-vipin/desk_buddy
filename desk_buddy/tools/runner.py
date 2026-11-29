"""Conversation + tool-call loop shared by every LLM provider.

The runner keeps one message list for the whole turn.  If a provider fails
mid-turn, the next provider receives the same conversation *including* any
tool results already produced, so completed actions are never repeated.  The
executor also deduplicates expensive/destructive operations by tool name and
normalised arguments for the current user turn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from desk_buddy.photos.tools import PhotoToolExecutor
from desk_buddy.tools.car_tools import get_car_tools
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-neutral tool definition with optional local handler."""
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Optional[Callable[..., Dict[str, Any]]] = None

    def to_openai(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolRunResult:
    ok: bool
    text: str = ""
    error: str = ""
    used_tools: bool = False
    tool_names: List[str] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    requires_confirmation: bool = False


def _parse_arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _clean_tool_calls(calls: List[dict]) -> List[dict]:
    cleaned = []
    for call in calls:
        cleaned.append({
            "id": call.get("id"),
            "type": "function",
            "function": {
                "name": (call.get("function") or {}).get("name"),
                "arguments": (call.get("function") or {}).get("arguments", "{}"),
            },
        })
    return cleaned


def _photo_names(photos: List[dict], limit: int = 8) -> str:
    names = [str(p.get("filename") or "") for p in photos[:limit]]
    text = ", ".join(name for name in names if name)
    if len(photos) > limit:
        text += f" and {len(photos) - limit} more"
    return text


def summarize_tool_result(name: str, result: Dict[str, Any]) -> str:
    """Turn a structured tool result into a natural fallback sentence."""
    if not result:
        return ""
    if not result.get("ok"):
        return str(result.get("error") or "")

    if name == "take_picture":
        photo = result.get("photo") or {}
        return (
            f"Photo saved as {result.get('filename')} at "
            f"{result.get('capture_time')} in {result.get('location')}."
        )
    if name == "get_photo_count":
        count = int(result.get("count", 0) or 0)
        return f"You have {count} captured photo{'s' if count != 1 else ''}."
    if name == "get_latest_photo":
        photo = result.get("photo") or {}
        return (
            f"Your latest photo is {photo.get('filename')} "
            f"(taken {photo.get('capture_time')})."
        )
    if name == "list_photos":
        photos = result.get("photos") or []
        if not photos:
            return "There are no captured photos yet."
        total = result.get("total_count", len(photos))
        return f"You have {total} photos: {_photo_names(photos)}."
    if name == "search_photos":
        photos = result.get("photos") or []
        if not photos:
            return "I couldn't find any photos matching that."
        return f"I found {len(photos)} photos: {_photo_names(photos)}."
    if name == "show_photo":
        photo = result.get("photo") or {}
        if result.get("shown"):
            return f"Here's {photo.get('filename')}."
        return str(
            result.get("message")
            or f"I found {photo.get('filename')}, but I couldn't open a viewer."
        )
    if name in ("delete_photo", "delete_photos_by_date", "delete_all_photos"):
        return str(
            result.get("message")
            or f"Deleted {result.get('deleted_count', 0)} photos."
        )
    if name == "request_delete_all_photos_confirmation":
        return str(result.get("message") or "Please confirm the deletion.")
    if name == "get_camera_status":
        return str(result.get("message")
                   or f"The camera is {result.get('state', 'unknown')}.")
    if name in (
        "get_camera_snapshot",
        "find_objects_in_camera",
        "open_camera",
        "close_camera",
    ):
        return str(result.get("message") or "")
    if name == "get_active_ai_provider":
        return (
            f"I'm using {result.get('provider', 'an unknown provider')} "
            f"with the {result.get('model', 'unknown')} model."
        )
    if name == "get_current_time":
        return str(result.get("display") or result.get("iso") or "")
    if name == "get_application_status":
        camera = (result.get("camera") or {}).get("state", "unknown")
        return f"Camera is {camera}; the rest of Desk Buddy is running."
    if name == "web_search":
        results = result.get("results") or []
        if not results:
            return "I didn't find any web results."
        top = results[0]
        title = str(top.get("title") or "").strip()
        snippet = str(top.get("snippet") or "").strip()[:240]
        url = str(top.get("url") or "").strip()
        text = f"{title}: {snippet}" if title and snippet else (title or snippet)
        if url:
            text += f" Source: {url}"
        if len(results) > 1:
            text += f" I also found {len(results) - 1} more result"
            text += "" if len(results) == 2 else "s"
            text += "."
        return text.strip()
    if name == "fetch_webpage":
        title = str(result.get("title") or "the page").strip()
        page_text = str(result.get("text") or "").strip()
        if page_text:
            return f"{title}: {page_text[:400]}"
        return f"I read {title}, but it had no readable text."
    return str(result.get("message") or "")


class ToolRunner:
    """Runs the LLM <-> tool loop for one user turn."""

    MAX_ROUNDS = 6

    def __init__(self, llm, executor: Optional[PhotoToolExecutor] = None,
                 web_executor=None, camera_executor=None):
        self.llm = llm
        self.executor = executor
        if web_executor is None:
            try:
                from desk_buddy.tools.web_tools import WebToolExecutor

                web_executor = WebToolExecutor()
            except Exception as exc:  # web tools are optional
                logger.warning("Web tools unavailable: %s", exc)
                web_executor = None
        self.web_executor = web_executor
        if camera_executor is None:
            try:
                from desk_buddy.tools.camera_tools import get_camera_tools

                camera_executor = get_camera_tools()
            except Exception as exc:  # camera tools are optional
                logger.warning("Camera tools unavailable: %s", exc)
                camera_executor = None
        self.camera_executor = camera_executor
        # Car executor (always available if enabled in config)
        try:
            if config.get("car", "enabled", True):
                self.car_executor = get_car_tools()
            else:
                self.car_executor = None
        except Exception as exc:
            logger.warning("Car tools unavailable: %s", exc)
            self.car_executor = None
        # Settings executor (always available)
        try:
            from desk_buddy.tools.settings_tools import SettingsToolExecutor
            self.settings_executor = SettingsToolExecutor()
        except Exception as exc:
            logger.warning("Settings tools unavailable: %s", exc)
            self.settings_executor = None

    def _tool_definitions(
        self, include_photos: bool, include_web: bool, include_camera: bool
    ) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        seen: set[str] = set()

        def add(definitions: List[Dict[str, Any]]) -> None:
            for definition in definitions:
                name = str(
                    (definition.get("function") or {}).get("name") or ""
                )
                if name and name not in seen:
                    seen.add(name)
                    tools.append(definition)

        # Car tools first (safety priority)
        if hasattr(self, 'car_executor') and self.car_executor is not None:
            add(self.car_executor.tool_definitions())
        # Camera first: its open/close/status definitions carry detection
        # state, and duplicate names from the photo tool set are skipped.
        if include_camera and self.camera_executor is not None:
            add(self.camera_executor.tool_definitions())
        if include_photos and self.executor is not None:
            add(self.executor.tool_definitions())
        if include_web and self.web_executor is not None:
            add(self.web_executor.tool_definitions())
        # Settings tools always available
        if self.settings_executor is not None:
            add(self.settings_executor.tool_definitions())
        return tools

    def _execute_tool(
        self,
        name: str,
        args: Dict[str, Any],
        user_text: str,
        call_id: Optional[str],
        include_photos: bool,
        include_web: bool,
        include_camera: bool,
    ) -> Dict[str, Any]:
        # Car tools always available (safety priority)
        if hasattr(self, 'car_executor') and self.car_executor is not None and self.car_executor.handles(name):
            return self.car_executor.execute(
                name, args, user_message=user_text, call_id=call_id
            )
        if (
            include_camera
            and self.camera_executor is not None
            and self.camera_executor.handles(name)
        ):
            return self.camera_executor.execute(
                name, args, user_message=user_text, call_id=call_id
            )
        if include_web and self.web_executor is not None and self.web_executor.handles(name):
            return self.web_executor.execute(
                name, args, user_message=user_text, call_id=call_id
            )
        if include_photos and self.executor is not None:
            return self.executor.execute(
                name, args, user_message=user_text, call_id=call_id
            )
        # Settings tools always available
        if self.settings_executor is not None and self.settings_executor.handles(name):
            return self.settings_executor.execute(name, args)
        return {"ok": False, "error": f"Tool '{name}' is not available for this request."}

    @staticmethod
    def _tool_message(name: str, call_id: str,
                      result: Dict[str, Any]) -> Dict[str, Any]:
        """Build a tool message, keeping image payloads out of the JSON.

        Providers that understand images receive them separately (the engine
        converts ``images`` for Ollama or OpenAI vision models); text-only
        providers still get the full structured result.
        """
        clean = {
            key: value for key, value in result.items()
            if not str(key).startswith("_")
        }
        message: Dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call_id or name,
            "name": name,
            "content": json.dumps(clean, default=str),
        }
        image = result.get("_image_base64")
        if image:
            message["images"] = [str(image)]
        return message

    def run(
        self,
        user_text: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        include_photos: bool = True,
        include_web: bool = True,
        include_camera: bool = True,
    ) -> ToolRunResult:
        if include_photos and self.executor is not None:
            self.executor.begin_turn(user_text)
        if include_web and self.web_executor is not None:
            self.web_executor.begin_turn(user_text)
        conversation = list(messages)
        tools = self._tool_definitions(include_photos, include_web, include_camera)
        if not tools:
            return ToolRunResult(
                ok=False,
                error="No tools are available for this request.",
            )
        used_tools = False
        tool_names: List[str] = []
        tool_results: List[Dict[str, Any]] = []
        requires_confirmation = False
        last_provider = ""
        last_model = ""

        for round_index in range(self.MAX_ROUNDS):
            response = self.llm.chat_with_tools(
                conversation, tools, system_prompt=system_prompt
            )
            if not isinstance(response, dict):
                error = (
                    "The model returned an invalid tool-loop response."
                    if response is not None
                    else getattr(self.llm, "last_error_summary", "")
                    or "All AI providers are currently unavailable."
                )
                return ToolRunResult(
                    ok=False,
                    error=error,
                    used_tools=used_tools,
                    tool_names=tool_names,
                    tool_results=tool_results,
                    provider=last_provider,
                    model=last_model,
                    requires_confirmation=requires_confirmation,
                )

            last_provider = str(response.get("provider") or "")
            last_model = str(response.get("model") or "")
            message = response.get("message") or {}
            content = str(message.get("content") or "").strip()
            calls = list(message.get("tool_calls") or [])

            if not calls:
                text = content
                if not text and tool_results:
                    # The model performed the action but produced no prose.
                    # Use the real tool output rather than pretending.
                    text = summarize_tool_result(
                        str(tool_results[-1].get("name") or ""),
                        tool_results[-1].get("result") or {},
                    )
                return ToolRunResult(
                    ok=True,
                    text=text,
                    used_tools=used_tools,
                    tool_names=tool_names,
                    tool_results=tool_results,
                    provider=last_provider,
                    model=last_model,
                    requires_confirmation=requires_confirmation,
                )

            used_tools = True
            assistant_message = {
                "role": "assistant",
                "content": content,
                "tool_calls": _clean_tool_calls(calls),
            }
            conversation.append(assistant_message)

            for call in calls:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                args = _parse_arguments(function.get("arguments"))
                if name:
                    tool_names.append(name)
                result = self._execute_tool(
                    name,
                    args,
                    user_text,
                    call.get("id"),
                    include_photos,
                    include_web,
                    include_camera,
                )
                tool_results.append({"name": name, "result": result})
                if result.get("requires_confirmation"):
                    requires_confirmation = True
                conversation.append(
                    self._tool_message(name, call.get("id") or name, result)
                )

            logger.info(
                "Tool round %d via %s/%s: %s",
                round_index + 1, last_provider, last_model,
                ", ".join(tool_names[-len(calls):]) or "(none)",
            )

        return ToolRunResult(
            ok=False,
            text="",
            error="I completed some steps but couldn't finish the request safely.",
            used_tools=used_tools,
            tool_names=tool_names,
            tool_results=tool_results,
            provider=last_provider,
            model=last_model,
            requires_confirmation=requires_confirmation,
        )
