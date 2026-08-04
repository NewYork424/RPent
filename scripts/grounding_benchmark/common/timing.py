"""Small wall-clock timing helpers."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


def now_s() -> float:
    return time.perf_counter()


@contextmanager
def timed(bucket: dict[str, float], key: str) -> Iterator[None]:
    start = now_s()
    try:
        yield
    finally:
        bucket[key] = bucket.get(key, 0.0) + (now_s() - start)

