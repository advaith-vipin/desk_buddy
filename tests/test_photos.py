"""Tests for safe photo storage, tool execution and natural-language routing."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.photos.commands import PhotoCommandRouter
from desk_buddy.photos.store import (
    PhotoStorageError,
    PhotoStore,
    parse_date_reference,
)
from desk_buddy.photos.tools import PhotoToolExecutor


def _frame() -> np.ndarray:
    return np.zeros((48, 64, 3), dtype=np.uint8)


@pytest.fixture
def store(tmp_path):
    return PhotoStore(root=str(tmp_path / "captured_photos"))


class FakeAdapter:
    """In-memory adapter so tests never touch a real camera."""

    def __init__(self, store: PhotoStore):
        self.store = store
        self.captures = 0
        self.shown = []
        self.opened = 0
        self.closed = 0

    def capture(self):
        self.captures += 1
        return self.store.save_frame(_frame())

    def open_camera(self):
        self.opened += 1
        return {"opened": True}

    def close_camera(self):
        self.closed += 1
        return {"closed": True}

    def camera_status(self):
        return {"state": "running", "running": True}

    def show_photo(self, path):
        self.shown.append(path)
        return {"shown": True}

    def application_status(self):
        return {"camera": self.camera_status(), "microphone": "idle"}

    def active_provider(self):
        return {"provider": "Fake", "model": "fake-model"}


def _executor(store: PhotoStore):
    adapter = FakeAdapter(store)
    return PhotoToolExecutor(store=store, adapter=adapter), adapter


class TestPhotoStore:
    def test_saves_unique_files_and_lists_newest_first(self, store):
        first = store.save_frame(_frame())
        second = store.save_frame(_frame())

        assert Path(first.path).is_file()
        assert Path(second.path).is_file()
        assert first.filename != second.filename
        assert first.filename.endswith(".jpg")
        assert store.count() == 2
        assert store.get_latest().filename == second.filename
        assert [p.filename for p in store.list_photos()] == [
            second.filename,
            first.filename,
        ]

    def test_folder_is_created_automatically(self, tmp_path):
        target = tmp_path / "nested" / "photos"
        store = PhotoStore(root=str(target))
        assert target.is_dir()
        assert store.folder() == str(target)

    def test_search_and_delete_by_date(self, store):
        today_photo = store.save_frame(_frame())
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        yesterday_path = store.root / f"{yesterday}_10-00-00.jpg"
        Image.fromarray(_frame()).save(yesterday_path, "JPEG")

        found_today = store.search(date_value="today")
        found_yesterday = store.search(date_value="yesterday")
        assert [p.filename for p in found_today] == [today_photo.filename]
        assert [p.filename for p in found_yesterday] == [yesterday_path.name]

        result = store.delete_by_date(date_value="yesterday")
        assert result.ok and result.deleted_count == 1
        assert not yesterday_path.exists()
        assert store.count() == 1

    def test_rejects_traversal_absolute_and_symlinks(self, store, tmp_path):
        with pytest.raises(PhotoStorageError):
            store._safe_path("../outside.jpg")
        with pytest.raises(PhotoStorageError):
            store._safe_path(str(tmp_path / "outside.jpg"))
        with pytest.raises(PhotoStorageError):
            store._safe_path("subdir/photo.jpg")

        assert store.get_photo("../outside.jpg") is None
        assert store.delete_photo("../outside.jpg").ok is False

        outside = tmp_path / "secret.jpg"
        outside.write_bytes(b"not a photo")
        link = store.root / "link.jpg"
        link.symlink_to(outside)

        assert store.get_photo("link.jpg") is None
        result = store.delete_photo("link.jpg")
        assert result.ok is False
        assert outside.exists()

    def test_thumbnail_is_small(self, store):
        photo = store.save_frame(_frame())
        image = store.thumbnail(photo.filename, (40, 30))
        assert image.width <= 40 and image.height <= 30

    def test_date_reference_parsing(self):
        now = datetime(2026, 11, 7, 12, 0, 0)
        assert parse_date_reference("today", now).isoformat() == "2026-11-07"
        assert parse_date_reference("yesterday", now).isoformat() == "2026-11-06"
        assert parse_date_reference("2026-11-05", now).isoformat() == "2026-11-05"
        with pytest.raises(ValueError):
            parse_date_reference("not-a-date", now)


class TestPhotoTools:
    def test_all_required_tools_are_defined(self, store):
        executor, _ = _executor(store)
        names = {d["function"]["name"] for d in executor.tool_definitions()}
        required = {
            "take_picture", "open_camera", "close_camera", "get_camera_status",
            "list_photos", "get_latest_photo", "get_photo_count",
            "search_photos", "show_photo", "delete_photo",
            "delete_photos_by_date", "request_delete_all_photos_confirmation",
            "delete_all_photos", "get_active_ai_provider",
            "get_application_status", "get_current_time",
        }
        assert required <= names

    def test_take_picture_is_deduplicated_per_turn(self, store):
        executor, adapter = _executor(store)
        executor.begin_turn("take a picture")

        first = executor.execute("take_picture", {})
        second = executor.execute("take_picture", {})

        assert first["ok"] is True
        assert second["ok"] is True
        assert second.get("deduplicated") is True
        assert adapter.captures == 1
        assert store.count() == 1

    def test_delete_all_requires_a_new_explicit_confirmation(self, store):
        store.save_frame(_frame())
        store.save_frame(_frame())
        executor, _ = _executor(store)

        executor.begin_turn("delete all photos")
        request = executor.execute("request_delete_all_photos_confirmation", {})
        token = request["confirmation_id"]
        assert request["count"] == 2

        # Same turn cannot confirm.
        same_turn = executor.execute(
            "delete_all_photos", {"confirmation_id": token}
        )
        assert same_turn["ok"] is False
        assert store.count() == 2

        # A later explicit "yes" can.
        executor.begin_turn("yes")
        confirmed = executor.execute(
            "delete_all_photos", {"confirmation_id": token}
        )
        assert confirmed["ok"] is True
        assert confirmed["deleted_count"] == 2
        assert store.count() == 0

    def test_changed_photo_list_invalidates_confirmation(self, store):
        store.save_frame(_frame())
        store.save_frame(_frame())
        executor, _ = _executor(store)

        executor.begin_turn("delete all photos")
        token = executor.execute(
            "request_delete_all_photos_confirmation", {}
        )["confirmation_id"]

        store.save_frame(_frame())
        executor.begin_turn("yes")
        result = executor.execute("delete_all_photos", {"confirmation_id": token})

        assert result["ok"] is False
        assert store.count() == 3

    def test_cancel_keeps_photos(self, store):
        store.save_frame(_frame())
        executor, _ = _executor(store)

        executor.begin_turn("delete all photos")
        executor.execute("request_delete_all_photos_confirmation", {})
        executor.begin_turn("no")

        response = executor.handle_confirmation_text("no")
        assert "cancel" in response.lower()
        assert store.count() == 1

    def test_delete_by_date_confirms_large_groups(self, store):
        store.save_frame(_frame())
        store.save_frame(_frame())
        executor, _ = _executor(store)

        executor.begin_turn("delete today's photos")
        request = executor.execute("delete_photos_by_date", {"date": "today"})
        assert request["ok"] is True
        assert request["requires_confirmation"] is True
        token = request["confirmation_id"]
        assert store.count() == 2

        executor.begin_turn("yes")
        result = executor.execute(
            "delete_photos_by_date", {"date": "today", "confirmation_id": token}
        )
        assert result["ok"] is True
        assert result["deleted_count"] == 2
        assert store.count() == 0

    def test_ambiguous_delete_asks_which_photo(self, store):
        store.save_frame(_frame())
        store.save_frame(_frame())
        executor, _ = _executor(store)

        executor.begin_turn("delete that photo")
        result = executor.execute("delete_photo", {})

        assert result["ok"] is False
        assert "which photo" in result["error"].lower()
        assert store.count() == 2

    def test_show_photo_uses_adapter(self, store):
        photo = store.save_frame(_frame())
        executor, adapter = _executor(store)

        executor.begin_turn("show the latest photo")
        result = executor.execute("show_photo", {"filename": photo.filename})

        assert result["ok"] is True and result["shown"] is True
        assert adapter.shown == [photo.path]


class TestPhotoCommandRouter:
    def test_take_picture_and_show(self, store):
        executor, adapter = _executor(store)
        router = PhotoCommandRouter(executor)

        response = router.handle("take a picture and show it to me")

        assert "saved" in response.lower()
        assert adapter.captures == 1
        assert len(adapter.shown) == 1
        assert store.count() == 1

    def test_count_and_latest(self, store):
        executor, _ = _executor(store)
        router = PhotoCommandRouter(executor)
        store.save_frame(_frame())

        count = router.handle("how many photos do I have?")
        latest = router.handle("show my latest photo")

        assert "1" in count
        assert "latest" in latest.lower() or "photo" in latest.lower()

    def test_find_yesterday_and_delete_all_confirmation(self, store):
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        Image.fromarray(_frame()).save(
            store.root / f"{yesterday}_09-30-00.jpg", "JPEG"
        )
        executor, _ = _executor(store)
        router = PhotoCommandRouter(executor)

        found = router.handle("find yesterday's photos")
        assert yesterday in found

        prompt = router.handle("delete all photos")
        assert "confirm" in prompt.lower() or "sure" in prompt.lower()
        assert store.count() == 1

        confirmed = router.handle("yes")
        assert "deleted" in confirmed.lower()
        assert store.count() == 0

    def test_camera_status_and_provider_question(self, store):
        executor, _ = _executor(store)
        router = PhotoCommandRouter(executor)

        assert "running" in router.handle("is the camera running?").lower()
        assert "fake" in router.handle("which ai model are you using?").lower()
