"""Tests for the YOLO26n label-matching helper."""

from __future__ import annotations

import pytest

from desk_buddy.vision.unified_search import (
    _label_matches_request,
    _normalise_label,
)


def test_normalise_label_known_coco():
    assert _normalise_label("cell phone") == "cell phone"
    assert _normalise_label("person") == "person"
    assert _normalise_label("potted plant") == "potted plant"
    assert _normalise_label("laptop") == "laptop"
    assert _normalise_label("bottle") == "bottle"


def test_normalise_label_aliases():
    assert _normalise_label("phone") == "cell phone"
    assert _normalise_label("mobile") == "cell phone"
    assert _normalise_label("tv") == "tv"
    assert _normalise_label("television") == "tv"
    assert _normalise_label("plant") == "potted plant"
    assert _normalise_label("couch") == "couch"
    assert _normalise_label("sofa") == "couch"


def test_normalise_label_empty():
    assert _normalise_label("") == "object"
    assert _normalise_label(None) == "object"


def test_label_matching_absorbs_vocabulary_differences():
    assert _label_matches_request("phone", "cell phone") is True
    assert _label_matches_request("cell phone", "phone") is True
    assert _label_matches_request("plant", "potted plant") is True
    assert _label_matches_request("screwdriver", "screwdriver") is True
    assert _label_matches_request("cup", "bowl") is False
    assert _label_matches_request("object", "cup") is False
    assert _label_matches_request("dog", None) is True


def test_label_matching_case_insensitive():
    assert _label_matches_request("CELL PHONE", "cell phone") is True
    assert _label_matches_request("Cell Phone", "CELL PHONE") is True
