"""Combining the primary detector with Grounding DINO for open-vocabulary search.

Desk Buddy's object search works in layers:

1. The primary detector (DEIMv2 DINOv3-X, the 80 COCO categories) runs first
   and is fast and certain about the objects it knows.
2. When the requested object is outside COCO, or the primary detector cannot
   find it, Grounding DINO (open vocabulary) is asked about the same frame.
3. Detections from both models are merged and near-duplicates removed (the
   same object seen by both models is reported once, with the better score).
4. The best-supported match is returned with a plain-language message that
   explains uncertainty instead of guessing.

Construction is cheap: nothing is loaded until :meth:`search` runs, and the
shared model manager keeps each model resident only while it is needed.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.vision.grounding_dino import (
    get_grounding_dino_detector,
    GroundingDinoDetector,
    normalise_query,
    queries_for,
)
from desk_buddy.vision.object_detector import (
    map_label,
    resolve_requested_label,
    supported_labels,
)
from desk_buddy.vision.yolo_detector import get_yolo_detector, YOLO_DISPLAY_NAME

PRIMARY_NAME = YOLO_DISPLAY_NAME
GROUNDING_NAME = "Grounding DINO"

# Boxes from two models are treated as the same object when they overlap this
# strongly (intersection over union).
DEDUP_IOU = 0.45


def _iou(a: List[float], b: List[float]) -> float:
    """Intersection-over-union of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _same_label(a: str, b: str) -> bool:
    """True when two detection labels refer to the same kind of object."""
    return str(a or "").strip().lower() == str(b or "").strip().lower()


def _label_matches_request(det_label: str, requested_label: Optional[str]) -> bool:
    """Whether a detection matches what the user asked for.

    The primary detector and Grounding DINO use different words for the same
    thing ("cell phone" vs "phone"), so both sides are normalised through the
    shared label map before comparison.  An uninformative "object" label is
    never treated as a match, and a request that resolved to nothing matches
    any real detection (open vocabulary: take what the model found).
    """
    det = map_label(str(det_label or ""))
    if det in ("", "object"):
        return False
    if not requested_label:
        return True
    return det == map_label(str(requested_label))


@dataclass
class SearchPlan:
    """What :class:`UnifiedObjectSearch` will do for one request."""

    requested: str
    label: Optional[str]
    supported: bool  # whether the primary detector knows the category
    use_primary: bool
    use_grounding: bool
    grounding_queries: List[str] = field(default_factory=list)


def plan_search(request: str) -> SearchPlan:
    """Decide which models can answer a request and in what order.

    The primary detector is always consulted first for categories it knows.
    Grounding DINO is consulted when the category is unknown to the primary
    detector, or when the primary detector comes up empty — a non-COCO object
    (battery, charger, screwdriver, ...) can only come from Grounding DINO.
    """
    cleaned = " ".join(str(request or "").split()).strip()
    label, supported = resolve_requested_label(cleaned)
    use_primary = bool(supported and label)
    use_grounding = True  # Grounding DINO can always confirm / extend
    queries = []
    if use_grounding:
        queries = queries_for(cleaned or request)
    return SearchPlan(
        requested=cleaned,
        label=label,
        supported=supported,
        use_primary=use_primary,
        use_grounding=use_grounding,
        grounding_queries=queries,
    )


@dataclass
class ObjectSearchResult:
    """Structured result of one open-vocabulary object search."""

    requested: str
    found: bool = False
    supported: bool = False
    label: Optional[str] = None
    score: Optional[float] = None
    box: Optional[List[float]] = None
    position: Optional[Dict[str, Any]] = None
    count: int = 0
    detections: List[dict] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    visible_objects: List[str] = field(default_factory=list)
    scene: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    note: Optional[str] = None


class UnifiedObjectSearch:
    """Primary-first, Grounding-DINO-second object search."""

    def __init__(
        self,
        primary: Any = None,
        grounding: Any = None,
    ):
        self.primary = primary or get_yolo_detector()
        self.grounding = grounding or get_grounding_dino_detector()

    # ---------------------------------------------------------------- search
    def search(
        self,
        frames: List[Any],
        request: str,
        attempts: int = 3,
        min_confidence: Optional[float] = None,
    ) -> ObjectSearchResult:
        """Search one or more camera frames for ``request``.

        ``frames`` may contain one frame per retry attempt.  The primary
        detector runs on frames until it finds the requested COCO object;
        Grounding DINO runs once (on the latest frame) when the object is
        outside COCO or the primary detector found nothing.
        """
        result = ObjectSearchResult(requested=request)
        if not frames:
            result.message = f"I couldn't get a camera frame to look for {request}."
            return result

        plan = plan_search(request)
        result.supported = plan.supported
        threshold = min_confidence

        # ------------------------------------------------- primary detector --
        primary_detections: List[dict] = []
        if plan.use_primary and plan.label:
            for frame in frames:
                try:
                    dets = self.primary.detect(
                        frame,
                        threshold=(
                            float(threshold) if threshold is not None else None
                        ),
                    )
                except Exception as exc:  # never crash a search on a bad frame
                    logger.debug("Primary detector frame failed: %s", exc)
                    dets = []
                matches = [
                    d for d in dets
                    if _label_matches_request(
                        str(d.get("label") or ""), plan.label
                    )
                ]
                if matches:
                    primary_detections.extend(matches)
                    break
                primary_detections.extend(d for d in dets if d)  # track scene

        if primary_detections:
            result.sources.append(PRIMARY_NAME)

        # ----------------------------------- grounding DINO (open vocab) ----
        grounding_detections: List[dict] = []
        need_grounding = (
            plan.use_grounding
            and (
                not plan.supported
                or not any(
                    _label_matches_request(
                        str(d.get("label") or ""), plan.label
                    )
                    for d in primary_detections
                )
            )
        )
        if need_grounding and plan.grounding_queries:
            latest_frame = frames[-1]
            try:
                grounding_detections = self.grounding.detect(
                    latest_frame,
                    plan.requested,
                )
            except Exception as exc:
                logger.debug("Grounding DINO search failed: %s", exc)
                grounding_detections = []
            if grounding_detections:
                result.sources.append(GROUNDING_NAME)

        # ----------------------------------------------- merge & deduplicate -
        merged = self._merge(primary_detections, grounding_detections)
        matching = [
            d for d in merged
            if _label_matches_request(
                str(d.get("label") or ""), plan.label
            )
        ]
        matching.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)

        # Visible scene labels (deduplicated, stable order) for honesty messages.
        seen: List[str] = []
        for det in merged:
            label = str(det.get("label") or "").strip()
            if label and label not in seen:
                seen.append(label)
        result.visible_objects = seen[:12]

        if matching:
            best = matching[0]
            result.found = True
            result.label = map_label(str(best.get("label") or plan.label or "object"))
            result.score = round(float(best.get("score") or 0.0), 4)
            result.box = [round(float(v), 4) for v in best.get("box") or []]
            result.count = len(matching)
            result.detections = [
                {
                    "label": map_label(str(d.get("label") or "object")),
                    "score": round(float(d.get("score") or 0.0), 4),
                    "box": [round(float(v), 4) for v in d.get("box") or []],
                }
                for d in matching
            ]
            source_word = (
                " and ".join(result.sources) if result.sources
                else ("the object detector" if plan.supported else "an open-vocabulary model")
            )
            result.note = None
            if not plan.supported:
                result.note = (
                    "That came from the open-vocabulary model (Grounding DINO), "
                    "not the 80-category detector, so treat it as a best guess."
                )
            elif GROUNDING_NAME in result.sources and PRIMARY_NAME in result.sources:
                result.note = (
                    "Both the 80-category detector and Grounding DINO agreed on "
                    "this object."
                )
        else:
            result.found = False
            result.label = plan.label
            result.count = 0
            result.detections = []

        return result

    # ---------------------------------------------------------------- merge --
    def _merge(
        self,
        primary: List[dict],
        grounding: List[dict],
    ) -> List[dict]:
        """Union of both models' outputs, dropping near-duplicate boxes.

        When the same physical object is boxed by both models (IoU above the
        threshold) keep the detection with the higher score and note that two
        models agreed.
        """
        merged: List[dict] = []
        taken_grounding: set[int] = set()

        for det in primary:
            box = det.get("box") or []
            duplicate = None
            for i, gdet in enumerate(grounding):
                if i in taken_grounding:
                    continue
                if not gdet.get("box"):
                    continue
                if _iou(box, gdet["box"]) >= DEDUP_IOU:
                    duplicate = i
                    break
            if duplicate is not None:
                taken_grounding.add(duplicate)
                gdet = grounding[duplicate]
                winner = det if float(det.get("score") or 0) >= float(
                    gdet.get("score") or 0) else gdet
                kept = dict(winner)
                kept["models_agree"] = True
                kept["source_models"] = [PRIMARY_NAME, GROUNDING_NAME]
                merged.append(kept)
            else:
                kept = dict(det)
                kept.setdefault("source_models", [PRIMARY_NAME])
                merged.append(kept)

        for i, gdet in enumerate(grounding):
            if i in taken_grounding:
                continue
            kept = dict(gdet)
            kept.setdefault("source_models", [GROUNDING_NAME])
            merged.append(kept)

        merged.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)
        return merged


# ---------------------------------------------------------------------------
# Shared instance
# ---------------------------------------------------------------------------

_SHARED_SEARCH: Optional[UnifiedObjectSearch] = None
_SHARED_LOCK = threading.Lock()


def get_unified_search() -> UnifiedObjectSearch:
    """Process-wide search helper sharing one instance of each detector."""
    global _SHARED_SEARCH
    if _SHARED_SEARCH is None:
        with _SHARED_LOCK:
            if _SHARED_SEARCH is None:
                _SHARED_SEARCH = UnifiedObjectSearch()
    return _SHARED_SEARCH


def supported_categories() -> List[str]:
    """Categories the primary detector knows (COCO); everything else goes to
    Grounding DINO."""
    return supported_labels()
