"""Local ShapeNet objects for centered and collision-guarded box search."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .config import SHAPENET_LONG_SIDE_M
from .search import SharedWorkspaceEnv
from .ur5 import template_text


PALETTE = {"bottle": ".25 .55 .66 1", "bowl": ".28 .62 .52 1",
           "camera": ".82 .59 .24 1"}


class ShapeNetEnv(SharedWorkspaceEnv):
    def __init__(self, manifest, split="train"):
        super().__init__()
        self.manifest = Path(manifest).resolve(strict=True)
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assets = [row for row in data if row["split"] == split]
        if not self.assets:
            raise ValueError(f"No ShapeNet objects for split {split}")
        self.models = {}

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._asset_rng = np.random.default_rng(seed + 81_000)
        elif not hasattr(self, "_asset_rng"):
            self._asset_rng = np.random.default_rng()
        opts = options or {}
        chosen = opts.get("model_index")
        if chosen is None:
            chosen = self._asset_rng.integers(len(self.assets))
        self.asset_index = int(chosen)
        self.spec = self.assets[self.asset_index]
        return super().reset(seed=seed, options=opts)

    def _make_model(self):
        if self.asset_index in self.models:
            return self.models[self.asset_index]
        root = ET.fromstring(template_text())
        assets, world = root.find("asset"), root.find("worldbody")
        half = SHAPENET_LONG_SIDE_M * np.asarray(self.spec["unit_extent"]) / 2.
        body = ET.SubElement(world, "body", name="target", pos=f"0 0 {half[2]+.001:.10g}")
        scale = " ".join([str(SHAPENET_LONG_SIDE_M)] * 3)
        files = (self.spec["visual"], *self.spec["collision"])
        for i, filename in enumerate(files):
            name = f"shapenet_mesh_{i}"
            ET.SubElement(assets, "mesh", name=name, file=(self.manifest.parent / filename).as_posix(),
                          scale=scale, inertia="convex")
            if not i:
                ET.SubElement(body, "geom", name="object", type="mesh", mesh=name,
                              contype="0", conaffinity="0",
                              rgba=PALETTE.get(self.spec["category"], ".3 .6 .8 1"))
            else:
                ET.SubElement(body, "geom", name=f"object_part_{i}", type="mesh", mesh=name,
                              group="3", contype="1", conaffinity="1", friction=".5 .008 .002")
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.models[self.asset_index] = model
        return model
