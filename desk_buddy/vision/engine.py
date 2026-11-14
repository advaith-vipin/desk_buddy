"""Image recognition helpers for Desk Buddy.

The slow vision-LLM path (llava/minicpm-v via Ollama) was removed: it took
30-155s per frame on a Pi and blocked the chat LLM. Fast local DEIMv2 DINOv3-S
object detection (COCO, CPU) is used instead, which never touches Ollama.
"""

from __future__ import annotations

import base64
import cv2

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger

# JPEG quality for any frame encoding (kept small = faster).
_IDENTIFY_JPEG_QUALITY = 70


def encode_frame_to_jpeg_b64(frame, max_width: int = 224):
    """Encode a camera frame (true RGB) to a base64 JPEG string.

    Kept as a lightweight helper in case any code path still needs it.
    Converts to BGR because that is what OpenCV's JPEG encoder expects,
    then resizes so the payload stays small.
    """
    try:
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / w
            frame = cv2.resize(frame, (max_width, int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode('.jpg', frame,
                                  [int(cv2.IMWRITE_JPEG_QUALITY), _IDENTIFY_JPEG_QUALITY])
        if not ok:
            return None
        return base64.b64encode(buffer).decode('utf-8')
    except Exception as e:
        logger.error(f"Failed to encode frame: {e}")
        return None


class VisionEngine:
    """Placeholder: vision LLM identification removed for speed.

    ``is_available()`` always returns False so callers gracefully skip
    the slow vision path.
    """

    def identify(self, frame) -> dict:
        """Always returns a 'not available' result — vision LLM removed."""
        return {
            "ok": False,
            "consensus": None,
            "confidence": "low",
            "answers": {},
            "detail": "Vision LLM removed for speed; local detection only.",
        }

    def is_available(self) -> bool:
        """Vision LLM removed — always False."""
        return False
