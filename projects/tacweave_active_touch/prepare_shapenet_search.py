"""Prepare local ShapeNet visuals and multi-convex collision assets."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import coacd
import numpy as np
import trimesh

from .config import SURFACE_SAMPLES


CASES = (
    ("bottle", "02876657", "3a9516eb02206108e0c8359faeb78bbe", "train"),
    ("bottle", "02876657", "f6fa8cc6b08aaabb2aafb83519a0c8dc", "test"),
    ("bowl", "02880940", "1b4d7803a3298f8477bdcb8816a3fac9", "test"),
    ("camera", "02942699", "1298634053ad50d36d07c55cf995503e", "train"),
    ("camera", "02942699", "147183af1ba4e97b8a94168388287ad5", "train"),
    ("camera", "02942699", "15e72ce7a8a328d1fd9cfa6c7f5305bc", "test"),
)


def sample_visual_surface(mesh, seed=73):
    rng = np.random.default_rng(seed)
    triangles = mesh.vertices[mesh.faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1)
    selected = triangles[rng.choice(len(triangles), SURFACE_SAMPLES, p=area / area.sum())]
    x = np.sqrt(rng.random(len(selected)))[:, None]
    y = rng.random(len(selected))[:, None]
    return (1-x)*selected[:, 0] + x*(1-y)*selected[:, 1] + x*y*selected[:, 2]


def prepare(case):
    category, synset, model_id, split, source_root, out = case
    src_dir = source_root / synset / model_id
    src = next((p for p in (src_dir / "model.obj", src_dir / "models/model.obj",
                            src_dir / "models/model_normalized.obj") if p.is_file()), None)
    if src is None:
        raise FileNotFoundError(src_dir)
    mesh = trimesh.load_mesh(src, process=True)
    vertices = np.asarray(mesh.vertices)[:, [0, 2, 1]].copy()
    vertices[:, 1] *= -1
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extent = high - low
    vertices = (vertices - (low + high) / 2) / extent.max()
    visual = f"{model_id}-visual.obj"
    normalized = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)
    normalized.export(out / visual, include_color=False)
    surface = f"{model_id}-surface.npy"
    np.save(out / surface, sample_visual_surface(normalized))
    coacd.set_log_level("warn")
    hulls = coacd.run_coacd(coacd.Mesh(vertices, mesh.faces), threshold=.035,
                            max_convex_hull=24, preprocess_resolution=40, resolution=1200,
                            mcts_nodes=12, mcts_iterations=35, seed=18)
    files = []
    for i, (points, triangles) in enumerate(hulls):
        filename = f"{model_id}-part-{i:02d}.obj"
        trimesh.Trimesh(vertices=points, faces=triangles, process=False).export(out / filename, include_color=False)
        files.append(filename)
    if not files:
        raise RuntimeError(f"No collision parts for {model_id}")
    return dict(category=category, synset=synset, model_id=model_id, split=split, visual=visual,
                collision=files, surface_samples_file=surface, unit_extent=(extent / extent.max()).tolist(),
                source_path=str(src.relative_to(source_root)), source_triangles=len(mesh.faces))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapenet", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        items = []
        for row in pool.map(prepare, [(*case, a.shapenet, a.out) for case in CASES]):
            items.append(row)
            print(row["category"], row["split"], row["model_id"], len(row["collision"]), flush=True)
    (a.out / "manifest.json").write_text(json.dumps(items, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
