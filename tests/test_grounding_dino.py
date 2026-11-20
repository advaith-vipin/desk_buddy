"""Tests for Grounding DINO decoding (no real model weights needed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from desk_buddy.vision import grounding_dino as gd


class _FakeProcessor:
    """Processor stand-in whose post_process returns absolute-pixel boxes.

    Mirrors the real processor by dropping predictions below box_threshold.
    """

    def __init__(self, boxes, scores, labels):
        self.boxes = boxes
        self.scores = scores
        self.labels = labels

    def post_process_grounded_object_detection(
        self, outputs, input_ids, box_threshold, text_threshold, target_sizes
    ):
        kept = [
            (box, score, label)
            for box, score, label in zip(self.boxes, self.scores, self.labels)
            if float(score) >= box_threshold
        ]
        if not kept:
            return [{"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)),
                     "labels": []}]
        boxes, scores, labels = zip(*kept)
        return [
            {
                "boxes": torch.tensor(list(boxes), dtype=torch.float32),
                "scores": torch.tensor(list(scores), dtype=torch.float32),
                "labels": list(labels),
            }
        ]


def _outputs():
    return SimpleNamespace(logits=None, pred_boxes=None)


def test_boxes_are_normalised_to_zero_one():
    processor = _FakeProcessor(
        boxes=[[100, 120, 300, 360]],   # absolute pixels on a 640x480 frame
        scores=[0.8],
        labels=["a cell phone"],
    )
    detections = gd._decode_grounding_detections(
        _outputs(), processor, None,
        box_threshold=0.3, text_threshold=0.25, frame_h=480, frame_w=640,
    )
    assert len(detections) == 1
    assert detections[0]["label"] == "cell phone"   # article stripped
    assert detections[0]["raw_label"] == "a cell phone"
    assert detections[0]["score"] == pytest.approx(0.8)
    assert detections[0]["box"] == pytest.approx([0.15625, 0.25, 0.46875, 0.75])


def test_below_threshold_detections_are_dropped():
    processor = _FakeProcessor(
        boxes=[[100, 100, 200, 200], [10, 10, 50, 50]],
        scores=[0.9, 0.1],
        labels=["a cup", "a bottle"],
    )
    detections = gd._decode_grounding_detections(
        _outputs(), processor, None,
        box_threshold=0.5, text_threshold=0.25, frame_h=480, frame_w=640,
    )
    assert len(detections) == 1
    assert detections[0]["label"] == "cup"


def test_queries_add_an_article():
    assert gd.queries_for("wallet") == ["a wallet"]
    assert gd.queries_for("my USB-C charger") == [
        "a USB-C charger", "USB-C charger"
    ]
    assert gd.queries_for("umbrella") == ["a umbrella"]


def test_empty_frame_returns_none():
    assert gd.normalise_query("") == "object"
    assert gd.normalise_query("   ") == "object"


def test_max_results_cap():
    processor = _FakeProcessor(
        boxes=[[100, 100, 200, 200]] * 5,
        scores=[0.9, 0.8, 0.7, 0.6, 0.5],
        labels=["a cup"] * 5,
    )
    detector = gd.GroundingDinoDetector(max_results=2)
    detections = gd._decode_grounding_detections(
        _outputs(), processor, None,
        box_threshold=0.3, text_threshold=0.25, frame_h=480, frame_w=640,
    )
    # Decoding itself returns all; the detector caps at max_results.
    assert len(detections) == 5
    kept = detector._keep_reasonable(detections)
    assert len(kept) == 2
