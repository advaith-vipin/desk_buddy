"""Label matching for YOLO26n object search.

Desk Buddy uses YOLO26n as its only object detector.  This module provides a
lightweight label-matching helper so that a detection like "cell phone" matches
a user request like "phone", without needing any other model.
"""

from __future__ import annotations

from typing import Optional

from desk_buddy.vision.yolo_detector import COCO_NAMES


def _same_label(a: str, b: str) -> bool:
    """True when two detection labels refer to the same kind of object."""
    return str(a or "").strip().lower() == str(b or "").strip().lower()


def _normalise_label(label: str) -> str:
    """Normalise a YOLO26n label to the name Desk Buddy speaks.

    Looks up the label in the COCO class map (by name, case-insensitive) and
    returns the canonical name.  Falls back to the input lower-cased.
    """
    cleaned = str(label or "").strip().lower()
    if not cleaned:
        return "object"
    # Direct match against COCO names (values).
    for name in COCO_NAMES.values():
        if name == cleaned:
            return name
    # Match against common aliases.
    alias_map = {
        "phone": "cell phone",
        "mobile": "cell phone",
        "mobile phone": "cell phone",
        "smartphone": "cell phone",
        "cellphone": "cell phone",
        "iphone": "cell phone",
        "android": "cell phone",
        "tv": "tv",
        "television": "tv",
        "telly": "tv",
        "monitor": "tv",
        "screen": "tv",
        "couch": "couch",
        "sofa": "couch",
        "settee": "couch",
        "plant": "potted plant",
        "potted plant": "potted plant",
        "table": "dining table",
        "dining table": "dining table",
        "bike": "bicycle",
        "motorbike": "motorcycle",
        "motorcycle": "motorcycle",
        "aeroplane": "airplane",
        "airplane": "airplane",
        "plane": "airplane",
        "car": "car",
        "automobile": "car",
        "mug": "cup",
        "glass": "wine glass",
        "bottle": "bottle",
        "laptop": "laptop",
        "computer": "laptop",
        "notebook": "laptop",
        "mouse": "mouse",
        "remote": "remote",
        "remote control": "remote",
        "keyboard": "keyboard",
        "book": "book",
        "clock": "clock",
        "watch": "clock",
        "backpack": "backpack",
        "bag": "handbag",
        "handbag": "handbag",
        "purse": "handbag",
        "umbrella": "umbrella",
        "camera": "cell phone",
        "person": "person",
        "people": "person",
        "human": "person",
        "someone": "person",
        "man": "person",
        "woman": "person",
        "cat": "cat",
        "dog": "dog",
        "chair": "chair",
        "bed": "bed",
        "headphones": "headphones",
        "earphones": "headphones",
        "earbuds": "headphones",
        "headset": "headphones",
        "wallet": "wallet",
        "keys": "keys",
        "key": "keys",
        "glasses": "glasses",
        "spectacles": "glasses",
        "sunglasses": "glasses",
        "watch": "clock",
        "smartwatch": "clock",
        "tablet": "tablet",
        "ipad": "tablet",
        "pen": "pen",
        "pencil": "pen",
        "notebook": "book",
        "paper": "book",
        "scissors": "scissors",
        "screwdriver": "screwdriver",
        "tool": "screwdriver",
        "charger": "charger",
        "power bank": "charger",
        "battery": "battery",
        "cup": "cup",
        "mug": "cup",
        "bowl": "bowl",
        "bottle": "bottle",
        "water bottle": "bottle",
        "coffee cup": "cup",
        "banana": "banana",
        "apple": "apple",
        "orange": "orange",
        "sandwich": "sandwich",
        "pizza": "pizza",
        "donut": "donut",
        "cake": "cake",
        "fork": "fork",
        "knife": "knife",
        "spoon": "spoon",
        "oven": "oven",
        "microwave": "microwave",
        "toaster": "toaster",
        "fridge": "refrigerator",
        "refrigerator": "refrigerator",
        "sink": "sink",
        "desk": "dining table",
        "lamp": "lamp",
        "light": "lamp",
        "candle": "candle",
        "vase": "vase",
        "picture": "picture",
        "photo": "picture",
        "frame": "picture",
        "mirror": "mirror",
        "window": "window",
        "door": "door",
    }
    return alias_map.get(cleaned, cleaned)


def _label_matches_request(det_label: str, requested_label: Optional[str]) -> bool:
    """Whether a detection matches what the user asked for.

    YOLO26n and the user may use different words for the same thing
    ("cell phone" vs "phone"), so both sides are normalised before
    comparison.  An uninformative "object" label is never treated as a
    match.
    """
    det = _normalise_label(str(det_label or ""))
    if det in ("", "object"):
        return False
    if not requested_label:
        return True
    return det == _normalise_label(str(requested_label))
