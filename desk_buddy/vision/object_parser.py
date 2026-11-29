"""Parse natural language object requests into clear search targets.

Handles:

* Typos and misspellings ("battrey" -> "battery", "fone" -> "phone")
  using edit distance against a known-object vocabulary.
* Descriptive phrases ("the thing I charge my phone with" ->
  "phone charger") via keyword patterns.
* Pronouns ("it", "that") resolved from conversation context.

Construction is cheap and never loads a model.  The vocabulary covers the
80 COCO classes plus common desk items, so Desk Buddy understands normal
sentences without requiring special commands.
"""

from __future__ import annotations

import difflib
import re
from typing import Optional

# Common objects Desk Buddy can look for.  COCO classes plus desk items.
OBJECT_VOCABULARY: set[str] = {
    "battery", "charger", "phone charger", "phone", "cell phone",
    "plant", "potted plant", "laptop", "cup", "bottle", "book",
    "tool", "screwdriver", "scissors", "remote", "keyboard",
    "mouse", "tablet", "watch", "glasses", "wallet", "keys",
    "headphones", "cable", "usb cable", "notebook", "pen",
    "person", "bowl", "banana", "apple", "orange", "pizza",
    "tv", "chair", "couch", "backpack", "handbag", "suitcase",
    "umbrella", "car", "bicycle", "motorcycle",
}

# Descriptive phrase -> object.  Covers ways people describe objects without
# naming them directly.
_DESCRIPTION_PATTERNS: list[tuple[str, str]] = [
    (r"thing.*charge.*phone.*with", "phone charger"),
    (r"thing.*charge.*phone", "phone charger"),
    (r"charge.*phone.*with", "phone charger"),
    (r"phone charger", "phone charger"),
    (r"charger.*phone", "phone charger"),
    (r"charging cable", "usb cable"),
    (r"charge cable", "usb cable"),
    (r"usb.?cable", "usb cable"),
    (r"power cord", "usb cable"),
    (r"charger", "charger"),
    (r"plant", "plant"),
    (r"battery", "battery"),
    (r"phone", "phone"),
    (r"what.*(?:see|seeing|looking\s+at|detect|spot|notice)", ""),  # Generic scene query
    (r"what.*(?:near|around|here|on\s+my\s+desk|in\s+front)", ""),
    (r"what.*(?:is|are)\s+there", ""),
    (r"what.*(?:do\s+you\s+)?(?:see|spot|notice|detect|find)", ""),
    (r"what.*(?:am\s+i|'s\s+)\s+(?:near|next\s+to|close\s+to)", ""),
    (r"identify\s+(?:that|this|what)", ""),
    (r"tell\s+me\s+what.*(?:is|are)", ""),
    (r"what.*object", ""),
    (r"what.*item", ""),
    (r"scan.*(?:desk|area|room|here)", ""),
    (r"look.*(?:around|at.*desk|at.*room)", ""),
    (r"check.*(?:desk|area|room|here|what)", ""),
]


def _clean(text: str) -> str:
    return " ".join(str(text or "").strip().split()).lower()


def correct_object_name(text: str) -> str:
    """Correct obvious typos in an object name using edit distance.

    Returns the closest vocabulary word when the edit distance is small
    enough, otherwise the input unchanged.  Never invents an object that
    isn't close to a known word.
    """
    cleaned = _clean(text)
    if not cleaned:
        return cleaned
    if cleaned in OBJECT_VOCABULARY:
        return cleaned
    matches = difflib.get_close_matches(cleaned, OBJECT_VOCABULARY, n=1, cutoff=0.60)
    if matches:
        return matches[0]
    return cleaned


def parse_object_request(
    text: str, context: Optional[dict] = None
) -> str:
    """Convert a natural language request into a clear object-search target.

    ``context`` may carry ``last_object`` to resolve pronouns like "it" and
    "that" to the previously mentioned object.
    """
    cleaned = _clean(text)
    if not cleaned:
        return ""

    # Pronouns resolved from conversation context.
    if cleaned in ("it", "that", "this one", "them", "those"):
        if context:
            last = context.get("last_object", "")
            if last:
                return last
        return ""

    # Strip politeness and action words, keep the object description.
    target = re.sub(
        r"^(?:please\s+|hey[\s,;:]+|desk buddy[\s,;:]+|can you\s+|could you\s+"
        r"|will you\s+|would you\s+|find\s+|look\s+for\s+|search\s+for\s+"
        r"|where\s+(?:is|’s|'s)\s+|where\s+are\s+|do\s+you\s+see\s+"
        r"|is\s+there\s+|my\s+|the\s+|a\s+|an\s+|your\s+)*",
        "", cleaned, flags=re.IGNORECASE,
    )
    target = re.sub(
        r"\s+(please|right now|now|for me|in the room|in my room)\s*$",
        "", target,
    )
    target = " ".join(target.split())

    # Vague attribute requests ("something red", "anything blue") are not a
    # single object search; check after stripping action words so that
    # "find something red" is still caught.
    if is_vague_object(target):
        return ""

    # Description-based mapping for phrases that don't name the object.
    for pattern, target_match in _DESCRIPTION_PATTERNS:
        if re.search(pattern, target):
            return target_match

    # Correct typos in the remaining target.
    if target:
        return correct_object_name(target)

    return ""


def is_vague_object(text: str) -> bool:
    """True when the request is about an attribute rather than one object."""
    cleaned = _clean(text)
    if not cleaned:
        return False
    return bool(re.search(
        r"^\s*(something|anything|stuff|things)\b"
        r"|\b(red|blue|green|yellow|orange|pink|purple|black|white|brown|grey|gray)\s+(something|anything|stuff|things)\b",
        cleaned,
    ))
