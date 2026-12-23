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

"""Session-owned H100 FastSAM worker. One JPEG in flight, no class whitelist."""

import contextlib
import json
import os
import sys
import tempfile
import time


def main():
    output = sys.stdout
    with (
        tempfile.TemporaryDirectory(prefix="rpent-sam-") as directory,
        contextlib.redirect_stdout(sys.stderr),
    ):
        os.environ.update(YOLO_CONFIG_DIR=directory, YOLO_OFFLINE="true")
        import cv2
        import numpy as np
        from ultralytics import FastSAM

        model = FastSAM(sys.argv[1])

        def predict(image, u=-1, v=-1):
            s = model(
                image,
                device=int(sys.argv[2]),
                imgsz=640,
                conf=0.4,
                retina_masks=True,
                verbose=False,
                save=False,
            )[0]
            masks = s.masks.data.cpu().numpy() if s.masks is not None else []
            regions = []
            for mask in masks:
                y, x = np.nonzero(mask)
                if 48 <= len(x) <= 0.35 * mask.size:
                    regions.append(
                        [
                            float(x.mean()),
                            float(y.mean()),
                            len(x),
                            int(x.min()),
                            int(y.min()),
                            int(x.max()),
                            int(y.max()),
                            bool(
                                0 <= u < mask.shape[1]
                                and 0 <= v < mask.shape[0]
                                and mask[v, u]
                            ),
                        ]
                    )
            return regions

        predict(np.zeros((512, 512, 3), np.uint8))
        print("READY", file=output, flush=True)
        for line in sys.stdin.buffer:
            seq, size, u, v = map(int, line.split())
            if not 0 < size < 2**21:
                raise ValueError("Invalid JPEG length")
            data = sys.stdin.buffer.read(size)
            start = time.monotonic()
            regions = predict(cv2.imdecode(np.frombuffer(data, np.uint8), 1), u, v)
            print(
                json.dumps([seq, regions, time.monotonic() - start]),
                file=output,
                flush=True,
            )


if __name__ == "__main__":
    main()
