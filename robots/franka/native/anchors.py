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

"""Frame-bound visual tracking. Only the native motion owner may retarget."""

import json
import os
import select
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rpent import experiment_metrics as metrics


def server_command():
    return [
        "env",
        "LD_LIBRARY_PATH=" + os.environ["RPENT_SAM_LIB"],
        os.environ["RPENT_SAM_PY"],
        "robots/franka/native/raw_sam.py",
        os.environ["RPENT_SAM_WEIGHTS"],
        os.getenv("RPENT_SAM_DEVICE", "0"),
    ]


class Segmenter:
    def __init__(self, process):
        self.process = process
        if self.read(90) != b"READY":
            raise RuntimeError("Raw FastSAM startup failed")

    def read(self, timeout):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            raise TimeoutError("Raw FastSAM timeout")
        return self.process.stdout.readline(65536).strip()

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.terminate()

    def __call__(self, f, seed_xy=None):
        jpeg = cv2.imencode(
            ".jpg",
            cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 87],
        )[1].tobytes()
        start = time.monotonic()
        x, y = map(round, seed_xy) if seed_xy is not None else (-1, -1)
        self.process.stdin.write(f"{f.ns} {len(jpeg)} {x} {y}\n".encode() + jpeg)
        self.process.stdin.flush()
        seq, regions, inference = json.loads(self.read(3))
        if seq != f.ns:
            raise ValueError("Wrong FastSAM frame")
        metrics.log(
            "anchor_sam",
            frame_ns=seq,
            regions=len(regions),
            bytes=len(jpeg),
            rpc_s=time.monotonic() - start,
            inference_s=inference,
        )
        return regions


@dataclass(frozen=True)
class Frame:
    ns: int
    rgb: np.ndarray
    depth: np.ndarray
    meta: dict
    shared: bool = False

    def project(self, xy):
        from robots.franka import perception as p

        x, y = map(round, xy)
        if not (0 <= x < self.rgb.shape[1] and 0 <= y < self.rgb.shape[0]):
            return None
        result = p._project_view_to_base(
            meta=self.meta,
            state=None,
            step_idx=self.ns,
            camera_alias="third_person",
            row=y,
            col=x,
            t_camera_target=p.load_calibration_bundle(require_wrist=False)["external"][
                "matrix"
            ],
            target_frame="base",
            t_base_tcp=np.eye(4),
            depth_cache={"extra_0": (self.depth, Path("anchor"))},
        )
        if result.get("depth_window_valid_pixels", 0) < 4 or "point_base" not in result:
            return None
        return np.array(result["point_base"], dtype=float)


def histogram(rgb, xy):
    x, y = map(round, xy)
    patch = rgb[max(0, y - 9) : y + 10, max(0, x - 9) : x + 10]
    if not patch.size:
        raise ValueError("Empty anchor patch")
    h = cv2.calcHist(
        [cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)],
        [0, 1],
        None,
        [18, 8],
        [0, 180, 0, 256],
    )
    return h / h.sum()


class Track:
    """All coordinates are relative to a single grounding, never accumulated deltas."""

    def __init__(self, key, seed, xy, xyz):
        self.key = key
        self.seed = seed
        self.xy = np.array(xy, dtype=float)
        self.seed_xy = self.xy.copy()
        self.origin = np.array(xyz, dtype=float)
        self.hist = histogram(seed.rgb, xy)
        self.area = None
        self.offset = np.zeros(2)
        x, y = map(round, xy)
        self.patch = seed.rgb[y - 14 : y + 15, x - 14 : x + 15].copy()
        self.latest = None
        self.previous = None
        self.last_ns = 0
        self.sam_ns = 0
        self.bad = False
        self.lock = threading.Lock()

    def match(self, f, regions):
        with self.lock:
            xy = self.seed_xy.copy() if self.area is None else self.xy.copy()
        candidates = []
        for x, y, n, l, t, r, b, contains in regions:
            center = np.array([x, y])
            if self.area is None:
                if not contains or not (l <= xy[0] <= r and t <= xy[1] <= b):
                    continue
                candidates.append((n, center, n))
            else:
                if not 0.50 * self.area < n < 1.75 * self.area:
                    continue
                point = center + self.offset
                d = np.linalg.norm(point - xy)
                if d > 145 or np.any(point < 0) or np.any(point >= f.rgb.shape[1::-1]):
                    continue
                diff = cv2.compareHist(
                    self.hist, histogram(f.rgb, point), cv2.HISTCMP_BHATTACHARYYA
                )
                if diff < 0.52:
                    candidates.append((diff + 0.002 * d, point, n))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            return None
        cost, point, n = candidates[0]
        if self.area is None:
            self.offset = xy - point
            self.area = n
            return xy
        if len(candidates) > 1 and candidates[1][0] - cost < 0.06:
            return None
        return point

    def local(self, f):
        with self.lock:
            x, y = map(round, self.xy)
        if self.patch.shape != (29, 29, 3) or self.patch.std(axis=(0, 1)).max() < 6:
            return None
        left, top = max(0, x - 55), max(0, y - 55)
        roi = f.rgb[top : y + 56, left : x + 56]
        if min(roi.shape[:2]) < 29:
            return None
        _, score, _, pos = cv2.minMaxLoc(
            cv2.matchTemplate(roi, self.patch, cv2.TM_CCOEFF_NORMED)
        )
        point = np.array(pos) + [left + 14, top + 14]
        if (
            score < 0.76
            or cv2.compareHist(
                self.hist, histogram(f.rgb, point), cv2.HISTCMP_BHATTACHARYYA
            )
            > 0.40
        ):
            return None
        return point

    def accept(self, f, xy, sam):
        xyz = f.project(xy) if xy is not None else None
        valid = (
            xyz is not None
            and np.isfinite(xyz).all()
            and abs(xyz[2] - self.origin[2]) <= 0.015
        )
        metrics.log(
            "anchor_sample",
            key=self.key,
            frame_ns=f.ns,
            source="sam" if sam else "roi",
            status="no_match"
            if xy is None
            else "depth_missing"
            if xyz is None
            else "geometry_rejected"
            if not valid
            else "valid",
            xyz=xyz.tolist() if xyz is not None else None,
        )
        with self.lock:
            if sam:
                if f.ns <= self.sam_ns:
                    return
                self.sam_ns = f.ns
                self.bad = not valid
                if (
                    valid
                    and f.ns <= self.last_ns
                    and (self.latest is None or np.linalg.norm(xy - self.xy) > 15)
                ):
                    # A delayed detection may seed a new search, never replace a newer 3D measurement.
                    self.xy = xy
                    self.latest = self.previous = None
                    return
            if f.ns <= self.last_ns:
                return
            self.last_ns = f.ns
            if not valid:
                self.latest = self.previous = None
                return
            self.xy = xy
            self.previous, self.latest = self.latest, (f.ns, xyz)

    def estimate(self, now):
        with self.lock:
            if self.bad or not self.latest or not self.previous:
                return None
            ts, p = self.latest
            t0, q = self.previous
            if not (
                0 <= now - ts <= 350_000_000
                and 0 <= now - self.sam_ns <= 600_000_000
                and 0 < ts - t0 <= 400_000_000
            ):
                return None
            if np.linalg.norm(q - p) > 0.008:
                return None
            return ts, (p + q) * 0.5 - self.origin


class Anchors:
    """Keep paired frames local. The detector and ROI reader never own robot control."""

    def __init__(self, segment, cameras, local):
        self.segment = segment
        self.local = local
        self.active = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.seeds = {}
        self.frame = None
        self.error = None
        self.cameras = cameras
        self.threads = []

    def start(self):
        self.cameras.anchor_sink = self.publish
        for fn in (self.capture, self.detect):
            th = threading.Thread(
                target=self.run, args=(fn,), daemon=True, name="anchor-" + fn.__name__
            )
            self.threads.append(th)
            th.start()

    def close(self):
        self.stop.set()
        self.cameras.anchor_sink = None
        for th in self.threads:
            th.join(4)

    def run(self, fn):
        try:
            fn()
        except Exception as e:
            self.error = str(e)
            self.stop.set()
            metrics.log("anchor_fault", error=str(e))

    def publish(self, ns, rgb, depth, meta, shared):
        self.frame = Frame(ns, rgb, depth, meta, shared)

    def seed(self, idx, frame):
        with self.lock:
            self.seeds[idx] = frame
            while len(self.seeds) > 4:
                self.seeds.pop(next(iter(self.seeds)))

    def bind(self, request):
        with self.lock:
            f = self.seeds.pop(request["frame"], None)
            if (
                self.error
                or f is None
                or self.active is not None
                or not f.ns
                or not 0 <= time.monotonic_ns() - f.ns <= 2_000_000_000
            ):
                return None
            xy = request["xy"]
            xyz = f.project(xy)
            if (
                xyz is None
                or not np.isfinite(xyz).all()
                or not np.linalg.norm(xyz - request["xyz"]) <= 0.003
            ):
                return None
            self.active = Track((request["query"], f.ns), f, xy, xyz)
            metrics.log("anchor_bind", key=self.active.key, xyz=xyz.tolist())
            return self.active

    def release(self, track):
        with self.lock:
            if self.active is track:
                self.active = None

    def capture(self):
        seen = 0
        while not self.stop.wait(0.005):
            track = self.active
            if track is None:
                continue
            f = self.frame
            if f is None or time.monotonic_ns() - f.ns >= 33_000_000:
                self.cameras.anchor_frame()
                f = self.frame
            if self.active is not track or not f or f.ns <= max(seen, track.seed.ns):
                continue
            seen = f.ns
            if self.local:
                xy = track.local(f)
                track.accept(f, xy, False)
                metrics.log(
                    "anchor_local", frame_ns=f.ns, matched=xy is not None, key=track.key
                )

    def detect(self):
        current = None
        last = 0
        while not self.stop.wait(0.005):
            track = self.active
            if track is None:
                continue
            if track is not current:
                current = track
                seed = track.seed
                start = time.monotonic()
                track.match(seed, self.segment(seed, track.seed_xy))
                self.stop.wait(max(0, 0.2 - (time.monotonic() - start)))
                if self.active is not track:
                    continue
                metrics.log(
                    "anchor_seed", key=track.key, matched=track.area is not None
                )
                if track.area is None:
                    track.bad = True
                    continue
            f = self.frame
            if (
                track.area is None
                or not f
                or f.shared
                or f.ns <= max(last, track.seed.ns)
            ):
                continue
            last = f.ns
            start = time.monotonic()
            regions = self.segment(f)
            if self.active is track:
                xy = track.match(f, regions)
                track.accept(f, xy, True)
                metrics.log(
                    "anchor_match", frame_ns=f.ns, key=track.key, matched=xy is not None
                )
            self.stop.wait(max(0, 0.2 - (time.monotonic() - start)))


class Follow:
    """Bind one hover trajectory to one observed object until its receipt."""

    def __init__(self, backend, track, goal, ee_tcp, enabled):
        self.backend = backend
        self.track = track
        self.goal = goal
        self.ee_tcp = ee_tcp
        self.original = goal[:3, 3].copy()
        self.enabled = enabled
        self.started = time.monotonic_ns()
        self.last = 0
        self.n = 0
        self.reason = None

    def stop(self, reason):
        from .cartesian import ObserverStop

        self.reason = reason
        raise ObserverStop(reason)

    def __call__(self, raw, redirect):
        if not self.enabled:
            return
        now = time.monotonic_ns()
        estimate = self.track.estimate(now)
        if estimate is None:
            if (
                self.backend.anchors.error
                or now - (self.last or self.started) > 650_000_000
            ):
                self.stop("Anchor lost or stale")
            return
        stamp, delta = estimate
        if stamp <= self.last:
            return
        self.last = stamp
        candidate = self.original.copy()
        candidate[:2] += delta[:2]
        remaining = np.linalg.norm(self.goal[:3, 3] - candidate)
        if remaining < 0.004:
            return
        measured = (np.asarray(raw.O_T_EE.matrix) @ self.ee_tcp)[:3, 3]
        if (
            np.linalg.norm(delta[:2]) > 0.06
            or remaining > 0.04
            or np.linalg.norm(measured - self.goal[:3, 3]) < 0.025
            or self.n >= 6
        ):
            self.stop("Anchor changed outside the mid-flight correction window")
        cmd = self.goal.copy()
        cmd[:3, 3] = candidate
        try:
            self.backend.check_workspace(cmd, check_rotation=False)
        except ValueError:
            self.stop("Anchor outside workspace")
        with self.backend._motion_guard:
            if (
                self.backend.arm.observer_stop_requested()
                or self.backend.anchors.active is not self.track
            ):
                self.stop("Anchor motion cancelled")
            if not redirect(cmd @ np.linalg.inv(self.ee_tcp)):
                self.stop("Anchor update arrived after motion")
            self.goal[:] = cmd
            self.backend._active_translation = (
                self.backend._active_translation[0],
                candidate.tolist(),
            )
            self.n += 1
        metrics.log(
            "anchor_redirect",
            key=self.track.key,
            frame_ns=stamp,
            target=candidate.tolist(),
            age_s=(now - stamp) * 1e-9,
        )

    def receipt(self):
        estimate = self.track.estimate(time.monotonic_ns())
        valid = estimate is not None and not self.backend.anchors.error
        if valid:
            _, delta = estimate
            valid = bool(
                np.linalg.norm(self.original[:2] + delta[:2] - self.goal[:2, 3])
                <= 0.006
            )
        metrics.log(
            "anchor_receipt",
            key=self.track.key,
            verified=valid,
            following=self.enabled,
            updates=self.n,
            reason=self.reason,
        )
        return {
            "anchor_id": self.track.key,
            "updates": self.n,
            "following": self.enabled,
            "verified": valid,
            "reason": self.reason,
        }
