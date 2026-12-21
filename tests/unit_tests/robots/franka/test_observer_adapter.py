# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Franka motion intent and observer monitoring tests."""

from types import SimpleNamespace

import pytest

from robots.franka.stateless import StatelessFrankaToolkit
from rpent.stateless.observer_prompts import (
    _compact_act_payload,
    _is_open_retreat,
    build_mid_act_user_message,
)


def describe(tool, args, **changes):
    status = {
        "gACT": 1,
        "gSTA": 3,
        "gGTO": 1,
        "fault": 0,
        "position_echo": 0,
        "gOBJ": 3,
        "position": 3,
    }
    status.update(changes)
    raw = {"gripper": status, "gripper_open": status["position"] <= 3}
    record = SimpleNamespace(state={"raw_base_state": raw})
    robot = SimpleNamespace(
        _native=True, _gripper_failed=False, state=SimpleNamespace(get=lambda: record)
    )
    return StatelessFrankaToolkit.observer_arguments(robot, tool, args)


@pytest.mark.parametrize(
    "delta,retreat",
    [
        ([0, 0, 0.12], True),
        ([0, 0, -0.085], False),
        ([0, 0, 0.02], False),
        ([0, -0.1, 0.14], False),
    ],
)
def test_monitored_retreat(delta, retreat):
    args = {"delta_xyz": delta}
    view = describe("move_delta", args)
    assert args == {"delta_xyz": delta}
    assert not _is_open_retreat("move_delta", view)
    e = SimpleNamespace(
        receipt={},
        arguments=view,
        reference_images=[],
        images=[],
        task_description="",
        tool_name="move_delta",
        cell_index=4,
        act_index=1,
        target_query=None,
        cell_code="",
        mode="post_act",
    )
    msg = build_mid_act_user_message(
        e, max_side=336, image_format="jpeg", jpeg_quality=85
    )
    assert ("INTENTIONAL OPEN RETREAT" in msg[0]["text"]) == retreat
    assert ("retreat_note" in _compact_act_payload(e)) == retreat
    if retreat:
        assert "external interference" in msg[0]["text"]


def test_confirmed_hold_and_unknown():
    args = {"delta_xyz": [0, 0, 0.13]}
    held = {"position": 107, "gOBJ": 2, "position_echo": 255}
    assert describe("move_delta", args, **held)["gripper"] == "hold"
    for status in [
        {"fault": 9},
        {"gOBJ": 0},
        {"gACT": 0},
        {"gOBJ": 1},
        {"position_echo": 255, "position": 255},
        {"position": 12},
    ]:
        assert describe("move_delta", args, **status) == args
    assert describe("set_gripper", {"open": True})["gripper"] == "open"
    assert describe("set_gripper", {"mode": "close"})["gripper"] == "close"
