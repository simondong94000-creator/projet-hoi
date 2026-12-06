"""Check our settings on the course's example result (examples/results/example_01, README §5.3).

    python tools/exempleMANO.py
"""
import os

import numpy as np
import trimesh

from check_utils import common  # makes main/ importable
from mano_utils import load_mano, mano_forward  # noqa: E402

EXAMPLE = os.path.join(common.ROOT, "examples", "results", "example_01")
ex = common.load_json(EXAMPLE + ".json")

# 1) MANO settings: your forward pass must reproduce the example vertices
V, _ = mano_forward(load_mano(), ex["mano"]["pose"], ex["mano"]["betas"], ex["mano"]["transl"])
print(np.abs(V - np.array(ex["mano"]["vertices"])).max())                 # < 1e-4

# 2) mesh centered at its centroid
print(trimesh.load(EXAMPLE + ".glb", force="mesh").centroid)              # ~ (0, 0, 0)
