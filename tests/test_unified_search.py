"""Tests for the primary + Grounding DINO unified object search."""

from __future__ import annotations

import numpy as np
import pytest

from desk_buddy.vision.unified_search import (
    DEDUP_IOU,
    ObjectSearchResult,
    UnifiedObjectSearch,
    _iou,
    _label_matches_request,
    plan_search,
)


class FakePrimary:
    """Detector stand-in returning canned detections for one frame."""

    def __init__(self, detections):
        self.detections = list(detections)
        self.calls = 0

    def detect(self, _frame, threshold=None):
        self.calls += 1
        return list(self.detections)


class FakeGrounding:
    def __init__(self, detections):
        self.detections = list(detections)
        self.calls = 0
        self.queries = []

    def detect(self, _frame, text_query, **_kwargs):
        self.calls += 1
        self.queries.append(text_query)
        return list(self.detections)


def _det(label, score, box):
    return {"label": label, "score": score, "box": box}


def test_plan_known_goes_to_primary_first():
    plan = plan_search("my phone")
    assert plan.supported is True
    assert plan.use_primary is True
    assert plan.label == "cell phone"


def test_plan_unknown_goes_to_grounding():
    plan = plan_search("wallet")
    assert plan.supported is False
    assert plan.use_primary is False
    assert plan.grounding_queries == ["a wallet"]


def test_plan_vague_still_asks_grounding():
    plan = plan_search("something red")
    assert plan.supported is False
    assert plan.label is None


def test_iou_identical_boxes_is_one():
    assert _iou([0.2, 0.3, 0.7, 0.8], [0.2, 0.3, 0.7, 0.8]) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    assert _iou([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9]) == 0.0


def test_label_matching_absorbs_vocabulary_differences():
    assert _label_matches_request("phone", "cell phone") is True
    assert _label_matches_request("cell phone", "phone") is True
    assert _label_matches_request("plant", "potted plant") is True
    assert _label_matches_request("screwdriver", "screwdriver") is True
    assert _label_matches_request("cup", "bowl") is False
    assert _label_matches_request("object", "cup") is False
    assert _label_matches_request("dog", None) is True   # open vocabulary


def test_merge_deduplicates_boxes_both_models_agree_on():
    primary = [_det("cell phone", 0.8, [0.1, 0.1, 0.5, 0.5])]
    grounding = [_det("cell phone", 0.9, [0.12, 0.12, 0.48, 0.48])]
    merged = UnifiedObjectSearch()._merge(primary, grounding)
    assert len(merged) == 1
    assert merged[0]["score"] == 0.9
    assert merged[0]["models_agree"] is True
    assert merged[0]["source_models"] == ["DEIMv2 DINOv3-X", "Grounding DINO"]


def test_merge_keeps_boxes_that_only_one_model_sees():
    primary = [_det("cup", 0.8, [0.1, 0.1, 0.3, 0.3])]
    grounding = [_det("wallet", 0.9, [0.6, 0.6, 0.9, 0.9])]
    merged = UnifiedObjectSearch()._merge(primary, grounding)
    assert len(merged) == 2
    assert merged[0]["source_models"] == ["Grounding DINO"]   # higher score first


def test_merge_near_duplicate_threshold():
    # Just below the IoU threshold -> both kept.
    primary = [_det("cup", 0.8, [0.1, 0.1, 0.4, 0.4])]
    grounding = [_det("cup", 0.9, [0.2, 0.2, 0.55, 0.55])]
    merged = UnifiedObjectSearch()._merge(primary, grounding)
    iou = _iou([0.1, 0.1, 0.4, 0.4], [0.2, 0.2, 0.55, 0.55])
    assert iou < DEDUP_IOU
    assert len(merged) == 2


def test_merge_overlapping_boxes_become_one():
    primary = [_det("cup", 0.8, [0.1, 0.1, 0.4, 0.4])]
    grounding = [_det("cup", 0.9, [0.12, 0.12, 0.48, 0.48])]
    merged = UnifiedObjectSearch()._merge(primary, grounding)
    iou = _iou([0.1, 0.1, 0.4, 0.4], [0.12, 0.12, 0.48, 0.48])
    assert iou > DEDUP_IOU
    assert len(merged) == 1
    assert merged[0]["models_agree"] is True


def test_search_uses_primary_for_known_category():
    primary = FakePrimary([_det("cell phone", 0.72, [0.6, 0.3, 0.8, 0.55])])
    grounding = FakeGrounding([])
    search = UnifiedObjectSearch(primary=primary, grounding=grounding)
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

    result = search.search(frames, "my phone")

    assert result.found is True
    assert result.supported is True
    assert result.label == "cell phone"
    assert result.score == 0.72
    assert result.count == 1
    assert result.sources == ["DEIMv2 DINOv3-X"]
    assert grounding.calls == 0   # primary found it, no fallback needed


def test_search_falls_back_to_grounding_for_unknown_object():
    primary = FakePrimary([])
    grounding = FakeGrounding([_det("wallet", 0.6, [0.2, 0.3, 0.5, 0.6])])
    search = UnifiedObjectSearch(primary=primary, grounding=grounding)
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

    result = search.search(frames, "wallet")

    assert result.found is True
    assert result.supported is False
    assert result.label == "wallet"
    assert result.score == 0.6
    assert result.sources == ["Grounding DINO"]
    assert grounding.calls == 1
    assert primary.calls == 0   # the primary detector cannot see wallets


def test_search_not_found_reports_honestly():
    primary = FakePrimary([])
    grounding = FakeGrounding([])
    search = UnifiedObjectSearch(primary=primary, grounding=grounding)
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

    result = search.search(frames, "screwdriver")

    assert result.found is False
    assert result.supported is False
    assert result.count == 0
    assert result.label is None
    assert result.sources == []
