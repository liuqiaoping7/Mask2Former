"""Convert the C++ --dump output (raw .bin) to the npz files of run_pipeline.py --dump, in place, so
that eval_alpha.py can read the run.

  python to_npz.py RUN_DIR [RUN_DIR ...]
"""
import os
import sys
from glob import glob

import numpy as np

from compare import load

for run in sys.argv[1:]:
    d = os.path.join(run, "dump")
    for first in sorted(glob(os.path.join(d, "aL_*.bin"))):
        t = first[-8:-4]
        eyes = "LR" if os.path.exists(os.path.join(d, f"aR_{t}.bin")) else "L"  # mono runs have one view
        r = {k + e: load(os.path.join(d, f"{k}{e}_{t}.bin")) for k in "aph" for e in eyes}
        out = {}
        for e in eyes:
            out["a" + e] = r["a" + e].astype(np.float16)
            out["p" + e] = (r["p" + e] * 255 + 0.5).astype(np.uint8)
            out["h" + e] = r["h" + e].astype(bool)
        np.savez_compressed(os.path.join(d, f"{t}.npz"), **out)
        for k in r:
            os.remove(os.path.join(d, f"{k}_{t}.bin"))
