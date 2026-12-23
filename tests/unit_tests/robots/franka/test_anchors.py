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

import time
from types import SimpleNamespace

import numpy as np
import pytest

from robots.franka.native.anchors import Anchors, Frame, Track


def frame(ns, shift=0):
    rgb = np.zeros((110, 140, 3), np.uint8)
    rgb[35:66, 35 + shift : 66 + shift] = np.random.default_rng(123).integers(
        0, 255, (31, 31, 3)
    )
    return Frame(ns, rgb, None, {})


def test_local_reacquire(monkeypatch):
    monkeypatch.setattr(Frame, "project", lambda f, xy: np.array([xy[0] * 0.001, 0, 0]))
    seed = frame(1)
    track = Track("a", seed, [50, 50], [0.05, 0, 0])
    assert track.match(seed, [[50, 50, 961, 35, 35, 65, 65, False]]) is None
    track.match(seed, [[50, 50, 961, 35, 35, 65, 65, True]])
    assert list(track.local(frame(2, 7))) == [57, 50]
    track.accept(frame(10), None, False)
    track.accept(frame(9, 25), np.array([75, 50]), True)
    assert track.estimate(11) is None
    for t in (12, 13):
        f = frame(t, 25)
        track.accept(f, track.local(f), False)
    assert track.estimate(14)[1] == pytest.approx([0.025, 0, 0])
    assert track.estimate(700_000_014) is None
    track.accept(frame(15), None, True)
    assert track.estimate(16) is None


def test_frame_identity_and_expiry(monkeypatch):
    monkeypatch.setattr(Frame, "project", lambda f, xy: np.zeros(3))
    a = Anchors(None, None, True)
    req = {"frame": 9, "xy": [50, 50], "xyz": [0, 0, 0], "query": "cube"}
    a.seed(9, frame(time.monotonic_ns() - 3_000_000_000))
    assert a.bind(req) is None
    a.seed(9, frame(time.monotonic_ns()))
    first = a.bind(req)
    assert first is not None
    a.release(first)
    assert a.bind(req) is None
    a.seed(10, frame(time.monotonic_ns()))
    second = a.bind(dict(req, frame=10, query="plate"))
    a.release(first)
    assert a.active is second and first.key != second.key


@pytest.mark.parametrize("local", [True, False])
def test_shared_pipeline(monkeypatch, local):
    monkeypatch.setattr(Frame, "project", lambda f, xy: np.zeros(3))
    seed = frame(time.monotonic_ns())

    def segment(f, xy=None):
        return [[50, 50, 961, 35, 35, 65, 65, xy is not None]]

    def capture():
        a.publish(time.monotonic_ns(), seed.rgb, None, {}, False)

    a = Anchors(segment, SimpleNamespace(anchor_frame=capture), local)
    a.seed(1, seed)
    a.start()
    try:
        tr = a.bind({"frame": 1, "xy": [50, 50], "xyz": [0, 0, 0], "query": "cube"})
        for _ in range(150):
            if tr.estimate(time.monotonic_ns()) is not None:
                break
            time.sleep(0.01)
        assert tr.estimate(time.monotonic_ns()) is not None, a.error
    finally:
        a.close()
    assert not any(t.is_alive() for t in a.threads)
