"""Deterministic fallback router for photo/camera requests.

The LLM is the primary way photo requests are understood.  This router keeps
the same features working when no tool-capable provider is available (for
example, the local model is down or a provider does not support function
calling).  It only calls the same safe :class:`PhotoToolExecutor` functions;
it never touches the filesystem or shell directly.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from desk_buddy.photos.tools import PhotoToolExecutor
from desk_buddy.utils.logging import logger

_ORDINALS = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}

_FILENAME_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*\.(?:jpe?g|png))", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b")

_PHOTO_WORD_RE = re.compile(
    r"\b(photo|photos|picture|pictures|pic|pics|image|images|gallery)\b",
    re.IGNORECASE,
)
_CAMERA_ACTION_RE = re.compile(
    r"\b(open|close|start|stop|turn\s+on|turn\s+off|enable|disable|"
    r"status|running|take|capture|snap|click|grab|save)\b.*\bcamera\b"
    r"|\bcamera\b.*\b(open|close|start|stop|status|running|on|off)\b",
    re.IGNORECASE,
)


def looks_like_photo_request(text: str) -> bool:
    lowered = (text or "").lower()
    if not lowered.strip():
        return False
    if _PHOTO_WORD_RE.search(lowered):
        return True
    if _CAMERA_ACTION_RE.search(lowered):
        return True
    return bool(re.search(
        r"\b(delete|show|find|list|how many)\b.*\b(that one|the second|the first)\b",
        lowered,
    ))


def _date_args(text: str) -> dict:
    lowered = text.lower()
    if re.search(r"\b(yesterday|last day)\b", lowered):
        return {"date": "yesterday"}
    if re.search(r"\btoday\b", lowered):
        return {"date": "today"}
    if re.search(r"\b(last|past|previous) week\b", lowered):
        return {"start_date": "last week", "end_date": "today"}
    match = _ISO_DATE_RE.search(text)
    if match:
        return {"date": match.group(1)}
    for day in (
        "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday",
    ):
        if re.search(rf"\b{day}\b", lowered):
            return {"date": day}
    return {}


def _ordinal(text: str) -> Optional[int]:
    lowered = text.lower()
    for word, number in _ORDINALS.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return number
    match = re.search(r"\b(?:number|photo|picture|pic|image)\s+(\d{1,3})\b", lowered)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def _describe(photo: dict) -> str:
    return (
        f"{photo.get('filename')} (taken {photo.get('capture_time')}) "
        f"in {photo.get('location')}"
    )


class PhotoCommandRouter:
    """Small natural-language fallback built on the same safe tools."""

    def __init__(self, tools: PhotoToolExecutor):
        self.tools = tools

    def handle(self, text: str) -> Optional[str]:
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        self.tools.begin_turn(cleaned)
        lowered = cleaned.lower().rstrip(".!?")

        # A new user message is the only thing that can confirm a destructive
        # operation.  Handle that before anything else.
        pending_response = self.tools.handle_confirmation_text(cleaned)
        if pending_response is not None:
            return pending_response

        if not looks_like_photo_request(cleaned):
            # "which AI model are you using" and camera status are also useful
            # without mentioning a photo word.
            if re.search(r"\b(which|what)\b.*\b(ai|model|provider)\b", lowered):
                result = self.tools.execute("get_active_ai_provider", {})
                if result.get("ok"):
                    return (
                        f"I'm using {result.get('provider', 'an unknown provider')} "
                        f"with the {result.get('model', 'unknown')} model."
                    )
                return result.get("error", "I couldn't check the AI provider.")
            if re.search(r"\bcamera\b", lowered) and re.search(
                r"\b(on|off|open|closed|running|status)\b", lowered
            ):
                result = self.tools.execute("get_camera_status", {})
                state = result.get("state", "unknown")
                return f"The camera is {state}."
            return None

        # Delete operations (most specific first).
        wants_delete = bool(re.search(
            r"\b(delete|remove|erase|clear|trash)\b", lowered
        ))
        if wants_delete:
            filename_match = _FILENAME_RE.search(cleaned)
            if filename_match:
                result = self.tools.execute(
                    "delete_photo", {"filename": filename_match.group(1)}
                )
                return result.get("message") or result.get("error")

            date_args = _date_args(cleaned)
            if date_args:
                result = self.tools.execute("delete_photos_by_date", date_args)
                if result.get("ok") and result.get("requires_confirmation"):
                    return result.get("message")
                if result.get("ok"):
                    return result.get("message")
                return result.get("error")

            if re.search(r"\b(all|every|everything)\b", lowered):
                result = self.tools.execute(
                    "request_delete_all_photos_confirmation", {}
                )
                return result.get("message") or result.get("error")

            index = _ordinal(cleaned)
            if index is not None:
                result = self.tools.execute("delete_photo", {"index": index})
                return result.get("message") or result.get("error")
            if re.search(r"\b(that|this|it|one|last)\b", lowered):
                result = self.tools.execute("delete_photo", {})
                return result.get("message") or result.get("error")

        # Take a picture, optionally also showing it.
        if re.search(r"\b(take|capture|snap|click|grab)\b", lowered) and re.search(
            r"\b(photo|picture|pic|image)\b", lowered
        ):
            result = self.tools.execute("take_picture", {})
            if not result.get("ok"):
                return result.get("error", "The photo could not be taken.")
            message = result.get("message", "Photo saved.")
            photo = result.get("photo") or {}
            if photo:
                message = f"{message} It was taken at {photo.get('capture_time')} and saved in {photo.get('location')}."
            if re.search(r"\b(show|display|see|look)\b", lowered):
                shown = self.tools.execute(
                    "show_photo", {"filename": result.get("filename")}
                )
                if shown.get("ok") and shown.get("shown"):
                    message += " I've opened it for you."
                elif not shown.get("ok"):
                    message += f" I couldn't show it: {shown.get('error')}"
            return message

        # How many?
        if re.search(r"\b(how many|count|number of)\b", lowered):
            result = self.tools.execute("get_photo_count", {})
            count = result.get("count", 0)
            if count == 0:
                return "You haven't taken any pictures yet."
            return f"You have {count} captured photo{'s' if count != 1 else ''}."

        # Latest.
        if re.search(r"\b(latest|last|newest|most recent)\b", lowered):
            result = self.tools.execute("get_latest_photo", {})
            if not result.get("ok"):
                return result.get("error", "There are no captured photos yet.")
            photo = result.get("photo") or {}
            message = f"Your latest photo is {_describe(photo)}."
            if re.search(r"\b(show|display|see|open)\b", lowered):
                shown = self.tools.execute(
                    "show_photo", {"filename": photo.get("filename")}
                )
                if shown.get("ok") and shown.get("shown"):
                    message += " I've opened it."
                elif not shown.get("ok"):
                    message += f" I couldn't show it: {shown.get('error')}"
            return message

        # Search by date / filename.
        date_args = _date_args(cleaned)
        filename_match = _FILENAME_RE.search(cleaned)
        if date_args or filename_match or re.search(
            r"\b(find|search|show|list)\b", lowered
        ):
            search_args = dict(date_args)
            if filename_match:
                search_args["filename"] = filename_match.group(1)
            if not search_args and not re.search(r"\b(photos?|pictures?|images?)\b", lowered):
                return None
            result = self.tools.execute("search_photos", search_args)
            if not result.get("ok"):
                return result.get("error", "I couldn't search your photos.")
            photos = result.get("photos") or []
            if not photos:
                return "I couldn't find any photos matching that."
            if len(photos) == 1:
                message = f"I found one photo: {_describe(photos[0])}."
                if re.search(r"\b(show|display|see|open)\b", lowered):
                    shown = self.tools.execute(
                        "show_photo", {"filename": photos[0].get("filename")}
                    )
                    if shown.get("ok") and shown.get("shown"):
                        message += " I've opened it."
                return message
            lines = ", ".join(photo.get("filename", "") for photo in photos[:8])
            more = "" if len(photos) <= 8 else f" and {len(photos) - 8} more"
            return f"I found {len(photos)} photos: {lines}{more}."

        # Show/list all.
        if re.search(r"\b(show|list|view)\b", lowered):
            result = self.tools.execute("list_photos", {"limit": 50})
            photos = result.get("photos") or []
            if not photos:
                return "There are no captured photos yet."
            lines = ", ".join(photo.get("filename", "") for photo in photos[:8])
            more = "" if len(photos) <= 8 else f" and {len(photos) - 8} more"
            return f"You have {len(photos)} photos: {lines}{more}."

        # Camera control/status.
        if re.search(r"\b(open|start|turn on)\b.*\bcamera\b", lowered):
            result = self.tools.execute("open_camera", {})
            return "Opening the camera." if result.get("ok") else result.get("error")
        if re.search(r"\b(close|stop|turn off)\b.*\bcamera\b", lowered):
            result = self.tools.execute("close_camera", {})
            return "Closing the camera." if result.get("ok") else result.get("error")
        if re.search(r"\bcamera\b", lowered):
            result = self.tools.execute("get_camera_status", {})
            return f"The camera is {result.get('state', 'unknown')}."

        return None
