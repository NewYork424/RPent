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

"""Read recorded queue boundaries without executing model code or connecting to a robot."""

import argparse
import ast
import json
import math
from collections import Counter
from pathlib import Path

from rpent.stateless.continuous import (
    _boundary_action,
    _repeated_descent,
    compare_update,
)


def pair(row):
    """Only compare literal translations on the two sides of the edit boundary."""
    b = row["boundary"]
    score = compare_update(
        b.get("running"),
        b.get("current_action"),
        b.get("completed_actions"),
        b["pending"],
        row["update"],
        row["code"],
    )
    if not score:
        return None
    v, w = score["before"], score["after"]
    inferred = score["origin"] == "running" and not b.get("current_action")
    # Isolate the two translations. A later statement may have its own conflict.
    code = ast.unparse(_boundary_action(row["code"]))
    return {
        "exact": tuple(v) == tuple(w),
        **score,
        "inferred": inferred,
        "descent": bool(
            _repeated_descent(
                None, {"tool": "move_delta", "arguments": {"delta_xyz": v}}, [(1, code)]
            )
        ),
        "aligned": sum(x * y for x, y in zip(v, w))
        >= 0.99 * math.hypot(*v) * math.hypot(*w),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    counts = Counter()
    runs = set()
    with args.input.open() as stream:
        for line in stream:
            row = json.loads(line)
            counts["turns"] += 1
            runs.add(row["run"])
            if row["update"] not in {"append", "replace"}:
                continue
            counts["accepted"] += 1
            match = pair(row)
            if match:
                counts["comparable"] += 1
                counts["inferred"] += int(match["inferred"])
                counts["inferred_matches"] += int(
                    match["inferred"] and match["similar"]
                )
                for key in ("exact", "descent", "aligned", "similar"):
                    counts[key] += int(match[key])
                print(json.dumps(dict(run=row["run"], turn=row["turn"], **match)))
    print(json.dumps(dict(runs=len(runs), **counts)))


if __name__ == "__main__":
    main()
