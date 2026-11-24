"""Tests for the object request parser (no model required)."""

from __future__ import annotations

import pytest

from desk_buddy.vision.object_parser import (
    correct_object_name,
    is_vague_object,
    parse_object_request,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("battrey", "battery"),
        ("fone", "phone"),
        ("battery", "battery"),
        ("charger", "charger"),
        ("plant", "plant"),
        ("phon", "phone"),
        ("cell phone", "cell phone"),
    ],
)
def test_correct_object_name_typos(text, expected):
    assert correct_object_name(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("find my battrey", "battery"),
        ("where is my fone", "phone"),
        ("find the thing I charge my phone with", "phone charger"),
        ("can u see a plant", "plant"),
        ("look for my phone charger", "phone charger"),
        ("do you see a laptop", "laptop"),
        ("is there a battery", "battery"),
        ("my usb cable", "usb cable"),
        ("the power cord", "usb cable"),
    ],
)
def test_parse_object_request(text, expected):
    assert parse_object_request(text) == expected


def test_parse_object_request_pronoun_context():
    ctx = {"last_object": "phone charger"}
    assert parse_object_request("it", ctx) == "phone charger"
    assert parse_object_request("that", ctx) == "phone charger"


def test_parse_object_request_pronoun_no_context():
    assert parse_object_request("it") == ""
    assert parse_object_request("that") == ""


def test_parse_object_request_vague():
    assert parse_object_request("find something red") == ""
    assert parse_object_request("anything blue") == ""
    assert parse_object_request("") == ""


def test_parse_object_request_unknown():
    # A completely unknown word with no close match is returned as-is.
    assert parse_object_request("find my xyzzything") == "xyzzything"


def test_is_vague_object():
    assert is_vague_object("something red") is True
    assert is_vague_object("anything blue") is True
    assert is_vague_object("find my phone") is False
    assert is_vague_object("") is False
