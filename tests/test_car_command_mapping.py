"""Regression tests for deterministic voice-to-car movement mapping."""

from unittest.mock import Mock

import pytest

from desk_buddy.main import DeskBuddy
from desk_buddy.car.controller import ArduinoCarController


@pytest.mark.parametrize(
    ("phrase", "expected_direction"),
    [
        ("move forward", "forward"),
        ("go forward", "forward"),
        ("drive forward", "forward"),
        ("move straight", "forward"),
        ("go straight", "forward"),
        ("drive straight", "forward"),
        ("move backward", "backward"),
        ("move backwards", "backward"),
        ("go in reverse", "backward"),
        ("drive in reverse", "backward"),
        ("turn to the left", "left"),
        ("steer left", "left"),
        ("turn left", "left"),
        ("turn to the right", "right"),
        ("steer right", "right"),
        ("turn right", "right"),
    ],
)
def test_voice_phrase_maps_to_expected_car_command(phrase, expected_direction):
    buddy = DeskBuddy.__new__(DeskBuddy)
    car_tools = Mock()
    car_tools.execute.return_value = {"ok": True}

    result = buddy._handle_car_fast(phrase, car_tools)

    assert result == f"Moving {expected_direction}."
    car_tools.execute.assert_called_once_with(
        "car_move", {"direction": expected_direction}, user_message=phrase
    )


def test_stop_phrase_sends_stop_command():
    buddy = DeskBuddy.__new__(DeskBuddy)
    car_tools = Mock()
    car_tools.execute.return_value = {"ok": True}
    buddy.car_tools = car_tools
    buddy.car_controller = object()
    buddy._emit = Mock()

    result = buddy._handle_car_command("stop")

    assert result == "Car stopped."
    car_tools.execute.assert_called_once_with(
        "car_stop", {}, user_message="stop"
    )


@pytest.mark.parametrize(
    ("phrase", "expected_direction"),
    [
        ("Move Forward", "forward"),
        ("mOvE bAcKwArD", "backward"),
        ("TURN LEFT", "left"),
        ("turn right", "right"),
        (" Move Forward! ", "forward"),
    ],
)
def test_reserved_commands_route_without_llm(phrase, expected_direction):
    buddy = DeskBuddy.__new__(DeskBuddy)
    buddy.car_tools = Mock()
    buddy.car_tools.execute.return_value = {"ok": True}
    buddy.car_controller = object()
    buddy._emit = Mock()

    result = buddy._handle_car_command(phrase)

    assert result == f"Moving {expected_direction}."
    buddy.car_tools.execute.assert_called_once_with(
        "car_move", {"direction": expected_direction}, user_message=phrase
    )


def test_forward_controller_sends_forward_identifier():
    controller = ArduinoCarController.__new__(ArduinoCarController)
    controller._send_raw = Mock(return_value="OK")
    controller._set_moving = Mock()

    result = controller._cmd_forward({})

    assert result["ok"] is True
    controller._send_raw.assert_called_once_with("F")
    controller._set_moving.assert_called_once_with(True, "forward")

