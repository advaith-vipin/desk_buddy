"""Captured-photo storage and safe photo-management helpers."""

from desk_buddy.photos.store import (
    DeleteResult,
    PhotoInfo,
    PhotoStorageError,
    PhotoStore,
    get_photo_store,
)

__all__ = [
    "DeleteResult",
    "PhotoInfo",
    "PhotoStorageError",
    "PhotoStore",
    "get_photo_store",
]
