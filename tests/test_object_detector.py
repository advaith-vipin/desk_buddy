"""Tests for the DEIMv2 DINOv3-S detector (post-processing + safety)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from desk_buddy.vision import object_detector as od
from desk_buddy.vision.object_detector import (
    COCO_LABELS,
    DEFAULT_MODEL_REPO,
    MODEL_DISPLAY_NAME,
    ObjectDetector,
    _sigmoid_focal_detections,
    deimv2_model_dir,
    map_label,
    model_files_present,
    model_required_files,
    resolve_requested_label,
    supported_labels,
)


def _outputs(logits, boxes):
    logits_array = np.array(logits, dtype=np.float32)[None, ...]
    boxes_array = np.array(boxes, dtype=np.float32)[None, ...]
    return SimpleNamespace(
        logits=torch.from_numpy(logits_array),
        pred_boxes=torch.from_numpy(boxes_array),
    )


def _decode(outputs, threshold=0.3, limit=8):
    return _sigmoid_focal_detections(
        outputs,
        id2label={index: label for index, label in enumerate(COCO_LABELS)},
        threshold=threshold,
        frame_w=640,
        frame_h=480,
        use_focal_loss=True,
        limit=limit,
    )


class TestPostprocess:
    def test_sigmoid_threshold_and_normalized_boxes(self):
        logits = np.full((2, len(COCO_LABELS)), -12.0, dtype=np.float32)
        logits[0, 0] = 4.0    # person
        logits[1, 2] = 1.0    # car
        boxes = [[0.5, 0.5, 0.4, 0.4], [0.25, 0.25, 0.1, 0.1]]

        detections = _decode(_outputs(logits, boxes), threshold=0.8)

        assert len(detections) == 1
        found = detections[0]
        assert found["label"] == "person"
        assert found["score"] > 0.9
        assert found["box"] == pytest.approx([0.3, 0.3, 0.7, 0.7])

    def test_low_scores_produce_no_detections(self):
        logits = np.full((2, len(COCO_LABELS)), -20.0, dtype=np.float32)
        boxes = [[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]

        assert _decode(_outputs(logits, boxes), threshold=0.4) == []

    def test_degenerate_boxes_are_dropped(self):
        logits = np.full((2, len(COCO_LABELS)), -12.0, dtype=np.float32)
        logits[0, 0] = 5.0
        boxes = [[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.2, 0.2]]

        assert _decode(_outputs(logits, boxes)) == []

    def test_results_are_sorted_and_limited(self):
        logits = np.full((3, len(COCO_LABELS)), -20.0, dtype=np.float32)
        logits[0, 0] = 4.0
        logits[1, 2] = 6.0
        logits[2, 16] = 5.0
        boxes = [[0.2, 0.2, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2],
                 [0.8, 0.8, 0.2, 0.2]]

        detections = _decode(_outputs(logits, boxes), limit=2)

        assert [item["label"] for item in detections] == ["car", "dog"]
        assert detections[0]["score"] >= detections[1]["score"]

    def test_model_vocabulary_is_normalised(self):
        logits = np.full((1, len(COCO_LABELS)), -20.0, dtype=np.float32)
        logits[0, 58] = 6.0  # sofa in the exported COCO vocabulary
        boxes = [[0.5, 0.5, 0.4, 0.4]]

        found = _sigmoid_focal_detections(
            _outputs(logits, boxes),
            id2label={58: "sofa"},
            threshold=0.3,
            frame_w=640,
            frame_h=480,
            use_focal_loss=True,
            limit=8,
        )

        assert found[0]["label"] == "couch"


class TestLabels:
    def test_display_name_is_the_exact_model(self):
        assert MODEL_DISPLAY_NAME == "DEIMv2 DINOv3-X"

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("motorbike", "motorcycle"),
            ("aeroplane", "airplane"),
            ("pottedplant", "potted plant"),
            ("diningtable", "dining table"),
            ("tvmonitor", "tv"),
            ("sofa", "couch"),
            ("PERSON", "person"),
            ("", "object"),
        ],
    )
    def test_label_mapping(self, raw, expected):
        assert map_label(raw) == expected

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("my phone", "cell phone"),
            ("the telly", "tv"),
            ("sofa", "couch"),
            ("black laptop", "laptop"),
            ("mug", "cup"),
        ],
    )
    def test_requested_objects_resolve_to_coco(self, text, expected):
        label, supported = resolve_requested_label(text)
        assert supported is True
        assert label == expected

    @pytest.mark.parametrize("text", ["keys", "wallet", "glasses", ""])
    def test_non_coco_objects_are_not_invented(self, text):
        label, supported = resolve_requested_label(text)
        assert supported is False
        assert label is None

    def test_supported_labels_are_coco(self):
        labels = supported_labels()
        assert "cell phone" in labels
        assert "person" in labels
        assert "couch" in labels
        assert "motorbike" not in labels


class TestModelFiles:
    def test_missing_files_detected(self, tmp_path):
        assert model_files_present(tmp_path) is False

    def test_all_required_files(self, tmp_path):
        for name in ("config.json", "preprocessor_config.json",
                     "model.safetensors"):
            (tmp_path / name).write_text("{}")
        assert model_files_present(tmp_path) is True


class TestDetectorSafety:
    def test_invalid_frames_return_empty(self):
        detector = ObjectDetector(score_threshold=0.3)
        assert detector.detect(None) == []
        assert detector.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []
        assert detector.detect(np.zeros((10, 10), dtype=np.uint8)) == []

    def test_keep_nearby_filters_small_and_low_confidence(self):
        detector = ObjectDetector(score_threshold=0.25, max_results=8)
        detector.min_box_area = 0.01
        detector.min_box_side = 0.08
        detector._label_thresholds = {}

        kept = detector._keep_nearby([
            {"label": "person", "score": 0.9, "box": [0.1, 0.1, 0.5, 0.9]},
            {"label": "cup", "score": 0.9, "box": [0.1, 0.1, 0.11, 0.11]},
            {"label": "car", "score": 0.1, "box": [0.1, 0.1, 0.5, 0.5]},
            {"label": "dog", "score": 0.6, "box": [0.4, 0.4, 0.8, 0.8]},
        ])

        assert [item["label"] for item in kept] == ["person", "dog"]

    def test_failed_model_load_is_reported_not_raised(self, monkeypatch):
        class BrokenManager:
            def acquire(self, *_args, **_kwargs):
                raise RuntimeError("model missing")

            def is_loaded(self, _name):
                return False

        monkeypatch.setattr(od, "get_model_manager", lambda: BrokenManager())
        detector = ObjectDetector(score_threshold=0.3)

        assert detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []
        assert "model missing" in detector.last_error
        assert detector.status()["loaded"] is False


class TestXCheckpoint:
    def test_default_model_is_x_checkpoint(self):
        assert DEFAULT_MODEL_REPO == "alessioarcara/deimv2-deimv2_dinov3_x_coco"
        assert MODEL_DISPLAY_NAME == "DEIMv2 DINOv3-X"

    def test_required_files_include_model_weights(self):
        assert "model.safetensors" in model_required_files()
        assert "config.json" in model_required_files()
        assert "preprocessor_config.json" in model_required_files()

    def test_model_dir_name_is_deimv2_x(self):
        assert str(deimv2_model_dir()).endswith("models/deimv2_x")

    def test_status_reports_files_present(self):
        detector = ObjectDetector()
        status = detector.status()
        assert "files_present" in status
        assert "model_id" in status
        assert status["model_id"] == DEFAULT_MODEL_REPO
