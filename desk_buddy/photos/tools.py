"""Application-owned tools the LLM can call for camera/photo operations.

The LLM never receives a shell, Python execution, or unrestricted filesystem
access.  It gets a fixed set of JSON-schema tools; every call is validated and
dispatched through :class:`PhotoToolExecutor`, which only talks to
:class:`~desk_buddy.photos.store.PhotoStore`.

The tool definitions are provider-neutral.  ``to_openai()`` is also the
format accepted by Ollama's ``/api/chat`` endpoint, so the same definitions
work across every configured provider that supports function calling.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from desk_buddy.photos.confirmation import (
    PhotoConfirmationManager,
    is_affirmative,
    is_negative,
)
from desk_buddy.photos.store import (
    DeleteResult,
    PhotoInfo,
    PhotoStorageError,
    PhotoStore,
    get_photo_store,
    parse_date_reference,
)
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: Dict[str, Any]

    def to_openai(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _object_schema(properties: Dict[str, Any], required: Sequence[str] = ()) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


TOOL_DEFINITIONS: List[ToolDefinition] = [
    ToolDefinition(
        "take_picture",
        "Capture a new photo with the Desk Buddy camera and save it in the "
        "captured_photos folder. Use this whenever the user asks to take, "
        "snap, capture or click a picture/photo.",
        _object_schema({}),
    ),
    ToolDefinition(
        "open_camera",
        "Start the Desk Buddy camera if it is currently closed.",
        _object_schema({}),
    ),
    ToolDefinition(
        "close_camera",
        "Stop the Desk Buddy camera safely.",
        _object_schema({}),
    ),
    ToolDefinition(
        "get_camera_status",
        "Return whether the camera is running, closed, starting or in error.",
        _object_schema({}),
    ),
    ToolDefinition(
        "list_photos",
        "List saved captured photos, newest first, with filename and capture time.",
        _object_schema({
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200,
                "description": "Maximum number of photos to return (default 50).",
            },
        }),
    ),
    ToolDefinition(
        "get_latest_photo",
        "Return the newest saved captured photo.",
        _object_schema({}),
    ),
    ToolDefinition(
        "get_photo_count",
        "Return the total number of photos stored in the captured-photo folder.",
        _object_schema({}),
    ),
    ToolDefinition(
        "search_photos",
        "Find saved photos by filename, a single local date, or an inclusive "
        "date range. Dates may be ISO (2026-11-07), today, yesterday, "
        "tomorrow, last week, or a weekday name.",
        _object_schema({
            "filename": {"type": "string", "description": "Filename or filename fragment."},
            "date": {"type": "string", "description": "A single local date."},
            "start_date": {"type": "string", "description": "Start of an inclusive date range."},
            "end_date": {"type": "string", "description": "End of an inclusive date range."},
        }),
    ),
    ToolDefinition(
        "show_photo",
        "Display a selected photo in the Desk Buddy UI. Select it by filename "
        "or by its 1-based position in the most recent photo list.",
        _object_schema({
            "filename": {"type": "string", "description": "Photo filename inside captured_photos."},
            "index": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based position in the most recent photo list.",
            },
        }),
    ),
    ToolDefinition(
        "delete_photo",
        "Delete exactly one clearly identified captured photo. Select it by "
        "filename or by its 1-based position in the most recent photo list.",
        _object_schema({
            "filename": {"type": "string", "description": "Photo filename inside captured_photos."},
            "index": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based position in the most recent photo list.",
            },
        }),
    ),
    ToolDefinition(
        "delete_photos_by_date",
        "Delete captured photos from one local date or an inclusive date range. "
        "If more than one photo matches, this starts a confirmation flow and "
        "deletes nothing until the user confirms with the returned token.",
        _object_schema({
            "date": {"type": "string", "description": "A single local date."},
            "start_date": {"type": "string", "description": "Start of an inclusive date range."},
            "end_date": {"type": "string", "description": "End of an inclusive date range."},
            "confirmation_id": {
                "type": "string",
                "description": "Token from a previous confirmation request.",
            },
        }),
    ),
    ToolDefinition(
        "request_delete_all_photos_confirmation",
        "Start the required confirmation flow before deleting every captured "
        "photo. Nothing is deleted by this tool.",
        _object_schema({}),
    ),
    ToolDefinition(
        "delete_all_photos",
        "Delete every captured photo. This only succeeds after a matching, "
        "unexpired confirmation from a new explicit user message.",
        _object_schema({
            "confirmation_id": {
                "type": "string",
                "description": "Token returned by request_delete_all_photos_confirmation.",
            },
        }, required=["confirmation_id"]),
    ),
    ToolDefinition(
        "get_active_ai_provider",
        "Return the currently active LLM provider and model.",
        _object_schema({}),
    ),
    ToolDefinition(
        "get_application_status",
        "Return Desk Buddy statuses such as camera, microphone, face "
        "detection and object detection.",
        _object_schema({}),
    ),
    ToolDefinition(
        "get_current_time",
        "Return the current local date and time. Use this to interpret "
        "requests such as yesterday or last week.",
        _object_schema({}),
    ),
]

_TOOL_BY_NAME = {definition.name: definition for definition in TOOL_DEFINITIONS}

# Tools that must never run twice for the same request during one user turn.
_DEDUPLICATED_TOOLS = {
    "take_picture",
    "delete_photo",
    "delete_photos_by_date",
    "request_delete_all_photos_confirmation",
    "delete_all_photos",
}


class DefaultPhotoAdapter:
    """Headless adapter used by the CLI and by tests.

    The GUI replaces this with an adapter that can open the preview window and
    show photos.  Camera access is imported lazily so importing the tool
    module never requires picamera2.
    """

    def __init__(self, store: Optional[PhotoStore] = None):
        self.store = store or get_photo_store()

    def capture(self) -> PhotoInfo:
        from desk_buddy.camera_service import camera_service

        svc = camera_service()
        if not svc.is_open:
            svc.start()
        deadline = time.monotonic() + 5.0
        frame = None
        while time.monotonic() < deadline:
            frame = svc.get_frame()
            if frame is not None:
                break
            time.sleep(0.1)
        if frame is None:
            raise PhotoStorageError(
                "The camera is not producing frames yet, so no photo was taken."
            )
        return self.store.save_frame(frame)

    def open_camera(self) -> dict:
        from desk_buddy.camera_service import camera_service

        opened = camera_service().start()
        return {"opened": bool(opened)}

    def close_camera(self) -> dict:
        from desk_buddy.camera_service import camera_service

        camera_service().stop()
        return {"closed": True}

    def camera_status(self) -> dict:
        from desk_buddy.camera_service import camera_service

        svc = camera_service()
        if svc.is_open:
            state = "running"
        elif svc.is_active:
            state = "starting"
        elif svc.last_error:
            state = "error"
        else:
            state = "closed"
        return {
            "state": state,
            "running": svc.is_open,
            "detail": svc.last_error or "",
        }

    def show_photo(self, path: str) -> dict:
        return {
            "shown": False,
            "reason": "No graphical photo viewer is available in this session.",
        }

    def application_status(self) -> dict:
        return {
            "camera": self.camera_status(),
            "microphone": "unknown",
            "face_detection": "unknown",
            "object_detection": "unknown",
        }

    def active_provider(self) -> dict:
        try:
            from desk_buddy.llm.engine import get_llm

            llm = get_llm()
            return llm.active_provider_info()
        except Exception:
            return {"provider": "unknown", "model": "unknown"}


class PhotoToolExecutor:
    """Validates and executes the fixed photo/camera tool set."""

    def __init__(
        self,
        store: Optional[PhotoStore] = None,
        adapter: Optional[Any] = None,
        confirmations: Optional[PhotoConfirmationManager] = None,
    ):
        self.store = store or get_photo_store()
        self.adapter = adapter or DefaultPhotoAdapter(self.store)
        self.confirmations = confirmations or PhotoConfirmationManager()
        self._lock = threading.RLock()
        self._turn = 0
        self._current_user_text = ""
        self._last_results: List[PhotoInfo] = []
        self._turn_executed: Dict[str, dict] = {}
        self.confirm_delete_threshold = int(
            config.get("photos", "confirm_delete_threshold", 2)
        )

    # ------------------------------------------------------------ turn state ---
    def begin_turn(self, user_message: str = "") -> int:
        with self._lock:
            self._turn += 1
            self._current_user_text = str(user_message or "")
            self._turn_executed = {}
            return self._turn

    @property
    def turn(self) -> int:
        return self._turn

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [definition.to_openai() for definition in TOOL_DEFINITIONS]

    @property
    def last_results(self) -> List[PhotoInfo]:
        with self._lock:
            return list(self._last_results)

    def _remember(self, photos: Sequence[PhotoInfo]) -> None:
        with self._lock:
            self._last_results = list(photos)

    # -------------------------------------------------------------- helpers ---
    @staticmethod
    def _ok(**data: Any) -> dict:
        result = {"ok": True}
        result.update(data)
        return result

    @staticmethod
    def _error(message: str, **data: Any) -> dict:
        result = {"ok": False, "error": message}
        result.update(data)
        return result

    @staticmethod
    def _info(photo: Optional[PhotoInfo]) -> Optional[dict]:
        return photo.to_dict() if photo is not None else None

    def _resolve_photo(self, args: dict) -> Tuple[Optional[PhotoInfo], str]:
        """Resolve a filename/index/reference to one photo, or explain ambiguity."""
        filename = args.get("filename")
        index = args.get("index")
        if filename is not None:
            if not isinstance(filename, str) or not filename.strip():
                return None, "The photo filename is not valid."
            photo = self.store.get_photo(filename.strip())
            if photo is None:
                return None, f"I couldn't find a photo named {filename.strip()}."
            return photo, ""

        photos = self.last_results
        if index is not None:
            try:
                position = int(index)
            except (TypeError, ValueError):
                return None, "The photo number must be a whole number."
            if position < 1:
                return None, "The photo number must be 1 or higher."
            if not photos:
                photos = self.store.list_photos()
            if position > len(photos):
                return None, f"There are only {len(photos)} photos in that list."
            return photos[position - 1], ""

        # Pronoun/reference with no explicit target: only safe when exactly one
        # photo is in the current context or the folder contains one photo.
        if len(photos) == 1:
            return photos[0], ""
        if not photos:
            all_photos = self.store.list_photos()
            if len(all_photos) == 1:
                return all_photos[0], ""
            if not all_photos:
                return None, "There are no captured photos yet."
        return None, "Which photo do you mean? Please name it or give its number."

    @staticmethod
    def _dedup_key(name: str, args: dict) -> str:
        try:
            serialized = json.dumps(args or {}, sort_keys=True, separators=(",", ":"))
        except TypeError:
            serialized = str(args)
        return f"{name}:{serialized}"

    def _date_criteria(self, args: dict) -> dict:
        return {
            "date": args.get("date"),
            "start_date": args.get("start_date"),
            "end_date": args.get("end_date"),
        }

    def _photos_for_criteria(self, criteria: dict) -> List[PhotoInfo]:
        return self.store.search(
            date_value=criteria.get("date"),
            start_date=criteria.get("start_date"),
            end_date=criteria.get("end_date"),
        )

    # ------------------------------------------------------------- execution ---
    def execute(
        self,
        name: str,
        arguments: Optional[dict] = None,
        user_message: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> dict:
        """Validate and execute one tool call. Always returns a structured dict."""
        args = arguments if isinstance(arguments, dict) else {}
        if user_message is not None:
            self._current_user_text = str(user_message)

        definition = _TOOL_BY_NAME.get(name)
        if definition is None:
            logger.warning("Rejected unknown tool call: %s", name)
            return self._error(f"Unknown tool '{name}'.")

        dedup_key = self._dedup_key(name, args)
        if name in _DEDUPLICATED_TOOLS:
            with self._lock:
                cached = self._turn_executed.get(dedup_key)
            if cached is not None:
                result = dict(cached)
                result["deduplicated"] = True
                logger.info("Skipped duplicate tool call: %s", name)
                return result

        try:
            handler = getattr(self, f"_tool_{name}")
            result = handler(args)
            if not isinstance(result, dict):
                result = self._error(f"The {name} tool returned an invalid result.")
        except PhotoStorageError as exc:
            result = self._error(str(exc))
        except (ValueError, TypeError, KeyError) as exc:
            result = self._error(f"Invalid arguments for {name}: {exc}")
        except Exception as exc:  # never let a tool crash the conversation
            logger.error("Tool %s failed: %s", name, exc)
            result = self._error(f"The {name} tool failed: {exc}")

        if name in _DEDUPLICATED_TOOLS:
            with self._lock:
                self._turn_executed[dedup_key] = dict(result)
        logger.info(
            "Tool %s -> %s%s",
            name,
            "ok" if result.get("ok") else "error",
            f" ({result.get('error')})" if result.get("error") else "",
        )
        return result

    # ---------------------------------------------------------- camera tools ---
    def _tool_take_picture(self, args: dict) -> dict:
        photo = self.adapter.capture()
        if isinstance(photo, dict):
            info = photo
            photo_obj = None
        else:
            photo_obj = photo
            info = photo.to_dict() if isinstance(photo, PhotoInfo) else None
        if not info:
            return self._error("The camera did not return a saved photo.")
        if photo_obj is None and info.get("filename"):
            photo_obj = self.store.get_photo(info["filename"])
        if photo_obj is not None:
            self._remember([photo_obj])
        return self._ok(
            photo=info,
            filename=info.get("filename"),
            capture_time=info.get("capture_time"),
            location=info.get("location"),
            message=f"Photo saved as {info.get('filename')}.",
        )

    def _tool_open_camera(self, args: dict) -> dict:
        result = self.adapter.open_camera() or {}
        return self._ok(**result, message="Camera start requested.")

    def _tool_close_camera(self, args: dict) -> dict:
        result = self.adapter.close_camera() or {}
        return self._ok(**result, message="Camera closed.")

    def _tool_get_camera_status(self, args: dict) -> dict:
        status = dict(self.adapter.camera_status() or {})
        state = str(status.pop("state", None) or "unknown")
        return self._ok(state=state, **status)

    # ----------------------------------------------------------- photo tools ---
    def _tool_list_photos(self, args: dict) -> dict:
        limit = args.get("limit", 50)
        try:
            limit = max(1, min(200, int(limit)))
        except (TypeError, ValueError):
            limit = 50
        photos = self.store.list_photos(limit=limit)
        self._remember(photos)
        return self._ok(
            count=len(photos),
            total_count=self.store.count(),
            photos=[photo.to_dict() for photo in photos],
        )

    def _tool_get_latest_photo(self, args: dict) -> dict:
        photo = self.store.get_latest()
        if photo is None:
            return self._error("There are no captured photos yet.")
        self._remember([photo])
        return self._ok(photo=photo.to_dict())

    def _tool_get_photo_count(self, args: dict) -> dict:
        count = self.store.count()
        return self._ok(count=count)

    def _tool_search_photos(self, args: dict) -> dict:
        try:
            photos = self.store.search(
                filename=args.get("filename"),
                date_value=args.get("date"),
                start_date=args.get("start_date"),
                end_date=args.get("end_date"),
            )
        except ValueError as exc:
            return self._error(str(exc))
        self._remember(photos)
        return self._ok(
            count=len(photos),
            photos=[photo.to_dict() for photo in photos],
        )

    def _tool_show_photo(self, args: dict) -> dict:
        photo, error = self._resolve_photo(args)
        if photo is None:
            return self._error(error)
        shown = self.adapter.show_photo(photo.path) or {}
        if isinstance(shown, bool):
            shown = {"shown": shown}
        if not shown.get("shown"):
            return self._ok(
                photo=photo.to_dict(),
                shown=False,
                message=shown.get("reason")
                or "I found the photo, but there is no viewer available.",
            )
        return self._ok(photo=photo.to_dict(), shown=True)

    def _tool_delete_photo(self, args: dict) -> dict:
        photo, error = self._resolve_photo(args)
        if photo is None:
            return self._error(error)
        result = self.store.delete_photo(photo.filename)
        if not result.ok:
            return self._error(result.error or "The photo could not be deleted.")
        return self._ok(
            deleted_count=result.deleted_count,
            deleted=list(result.deleted),
            message=f"Deleted {photo.filename}.",
        )

    def _tool_delete_photos_by_date(self, args: dict) -> dict:
        criteria = self._date_criteria(args)
        if not any(criteria.values()):
            return self._error("Please give a date or date range to delete.")
        try:
            photos = self._photos_for_criteria(criteria)
        except ValueError as exc:
            return self._error(str(exc))
        if not photos:
            return self._error("No captured photos matched that date.")

        filenames = [photo.filename for photo in photos]
        token = args.get("confirmation_id")
        if len(photos) >= self.confirm_delete_threshold:
            if not token:
                prompt = (
                    f"Are you sure you want to permanently delete "
                    f"{len(photos)} captured photos from that date?"
                )
                pending = self.confirmations.request(
                    "delete_photos_by_date",
                    filenames,
                    prompt,
                    self._turn,
                    criteria=criteria,
                )
                self._remember(photos)
                return self._ok(
                    requires_confirmation=True,
                    confirmation_id=pending.token,
                    count=len(photos),
                    filenames=filenames,
                    message=prompt,
                )
            ok, reason, pending = self.confirmations.validate(
                token, filenames, self._turn, self._current_user_text
            )
            if not ok:
                return self._error(reason, requires_confirmation=True)

        result = self.store.delete_photos(filenames)
        self._remember([])
        return self._ok(
            deleted_count=result.deleted_count,
            deleted=list(result.deleted),
            failed=list(result.failed),
            message=(
                f"Deleted {result.deleted_count} captured photos."
                if not result.failed
                else f"Deleted {result.deleted_count} photos; {len(result.failed)} failed."
            ),
        )

    def _tool_request_delete_all_photos_confirmation(self, args: dict) -> dict:
        photos = self.store.list_photos()
        if not photos:
            return self._ok(
                requires_confirmation=False,
                count=0,
                message="There are no captured photos to delete.",
            )
        prompt = (
            f"Are you sure you want to permanently delete all "
            f"{len(photos)} captured photos?"
        )
        pending = self.confirmations.request(
            "delete_all_photos",
            [photo.filename for photo in photos],
            prompt,
            self._turn,
        )
        self._remember(photos)
        return self._ok(
            requires_confirmation=True,
            confirmation_id=pending.token,
            count=len(photos),
            message=prompt,
        )

    def _tool_delete_all_photos(self, args: dict) -> dict:
        token = args.get("confirmation_id")
        if not token:
            return self._error(
                "Deleting all photos needs a confirmation token from "
                "request_delete_all_photos_confirmation."
            )
        current = [photo.filename for photo in self.store.list_photos()]
        ok, reason, pending = self.confirmations.validate(
            str(token), current, self._turn, self._current_user_text
        )
        if not ok:
            return self._error(reason, requires_confirmation=True)
        result = self.store.delete_all()
        self._remember([])
        return self._ok(
            deleted_count=result.deleted_count,
            deleted=list(result.deleted),
            failed=list(result.failed),
            message=f"Deleted {result.deleted_count} captured photos.",
        )

    # --------------------------------------------------------- status tools ---
    def _tool_get_active_ai_provider(self, args: dict) -> dict:
        info = self.adapter.active_provider() or {}
        return self._ok(**info)

    def _tool_get_application_status(self, args: dict) -> dict:
        return self._ok(**self.adapter.application_status())

    def _tool_get_current_time(self, args: dict) -> dict:
        now = datetime.now()
        return self._ok(
            iso=now.isoformat(timespec="seconds"),
            date=now.strftime("%Y-%m-%d"),
            time=now.strftime("%H:%M:%S"),
            display=now.strftime("%A, %B %d, %Y at %I:%M %p"),
        )

    # -------------------------------------------------------- confirmation ---
    def handle_confirmation_text(self, text: str) -> Optional[str]:
        """Handle a new user message while a destructive operation is pending.

        Returns a natural-language response, or ``None`` when there is no
        pending operation or the message is unrelated.
        """
        pending = self.confirmations.current()
        if pending is None:
            return None
        if is_negative(text):
            self.confirmations.cancel()
            return "Okay, I cancelled the deletion. Nothing was deleted."
        if not is_affirmative(text):
            return None

        if pending.operation == "delete_all_photos":
            current = [photo.filename for photo in self.store.list_photos()]
            ok, reason, _ = self.confirmations.validate(
                pending.token, current, self._turn, text
            )
            if not ok:
                return reason
            result = self.store.delete_all()
            self._remember([])
            if result.failed:
                return (
                    f"Deleted {result.deleted_count} captured photos; "
                    f"{len(result.failed)} could not be deleted."
                )
            return f"Deleted all {result.deleted_count} captured photos."

        if pending.operation == "delete_photos_by_date":
            criteria = pending.criteria
            try:
                photos = self._photos_for_criteria(criteria)
            except ValueError:
                photos = []
            current = [photo.filename for photo in photos]
            ok, reason, _ = self.confirmations.validate(
                pending.token, current, self._turn, text
            )
            if not ok:
                return reason
            result = self.store.delete_photos(current)
            self._remember([])
            if result.failed:
                return (
                    f"Deleted {result.deleted_count} photos; "
                    f"{len(result.failed)} could not be deleted."
                )
            return f"Deleted {result.deleted_count} captured photos from that date."

        return None
