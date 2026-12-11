"""Paired discovery and coverage evaluation on held-out ShapeNet models."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from .config import COVERAGE_RADIUS_M, MIN_SURFACE_Z_M, SHAPENET_LONG_SIDE_M, SURFACE_SAMPLES, WORKSPACE_SIDE_M
from .optical_search import OpticalShapeNetEnv
from .search import N_SEARCH, SPREAD_XY


POLICIES = ("ppo", "spread_search", "random_search", "random_follow")
WORKER = None


def init_worker(checkpoint, manifest):
    global WORKER
    from sb3_contrib import MaskablePPO
    import torch

    torch.set_num_threads(1)
    WORKER = MaskablePPO.load(checkpoint, device="cpu"), manifest


def score_surface(env):
    points = np.load(env.manifest.parent / env.spec["surface_samples_file"], allow_pickle=False)
    # The fixed workspace origin is not the placed CAD body's origin.
    world = points * SHAPENET_LONG_SIDE_M + env.data.xpos[env.body]
    return world[world[:, 2] >= MIN_SURFACE_Z_M]


def covered_fraction(samples, hits):
    if not hits:
        return 0.
    distances = np.sum((samples[:, None, :] - np.asarray(hits)[None, :, :])**2, axis=-1)
    return float(np.mean(np.any(distances <= COVERAGE_RADIUS_M**2, axis=1)))


def choose_policy(policy, obs, mask, env, rng, mode):
    searching = env.anchor is None
    candidates = np.flatnonzero(mask)
    if (searching and mode == "random_search") or (not searching and mode == "random_follow"):
        return int(rng.choice(candidates))
    if searching and mode == "spread_search":
        tried = np.flatnonzero(obs["attempted"][:N_SEARCH])
        if not len(tried):
            return int(rng.choice(candidates))
        dist = np.linalg.norm(SPREAD_XY[candidates, None] - SPREAD_XY[tried][None, :], axis=-1).min(axis=1)
        return int(rng.choice(candidates[np.isclose(dist, dist.max())]))
    action, _ = policy.predict(obs, deterministic=True, action_masks=mask)
    return int(action)


def episode(env, policy, seed, mode, asset_index):
    obs, _ = env.reset(seed=seed, options={"model_index": asset_index})
    center = env.data.xpos[env.body]
    surface = score_surface(env)
    rng = np.random.default_rng(seed + 200_000)
    events, hits = [], []
    counts = dict(steps=0, tactile=0, spatial=0, both=0)
    for _ in range(env.budget):
        mask = env.action_masks()
        action = choose_policy(policy, obs, mask, env, rng, mode)
        if mode == "ppo" and env.anchor is not None:
            counts["steps"] += 1
            for label, fields in (("tactile", ("tactile",)), ("spatial", ("map",)),
                                  ("both", ("tactile", "map"))):
                counterfactual = {**obs, **{k: np.zeros_like(obs[k]) for k in fields}}
                adjusted, _ = policy.predict(counterfactual, deterministic=True, action_masks=mask)
                counts[label] += int(adjusted) != action
        obs, _, terminated, truncated, info = env.step(action)
        events.append(info)
        if info["valid_contact"]:
            hits.append(info["hit_xyz_m"])
        if terminated or truncated:
            break
    search = [e for e in events if e["phase"] == "search"]
    follow = [e for e in events if e["phase"] == "follow"]
    first_cover, final_cover = covered_fraction(surface, hits[:1]), covered_fraction(surface, hits)
    return dict(
        policy=mode, shape=env.spec["category"], model_id=env.spec["model_id"],
        seed=seed, target_x_m=float(center[0]), target_y_m=float(center[1]),
        found=bool(hits), first_touch_attempt=env.first_contact_step,
        attempts_before_touch=None if not hits else env.first_contact_step-1,
        search_attempts=len(search), search_blocked=sum(e["blocked"] for e in search),
        follow_attempts=len(follow), follow_contacts=sum(e["valid_contact"] for e in follow),
        follow_blocked=sum(e["blocked"] for e in follow),
        first_coverage=first_cover, final_coverage=final_cover, coverage_gain=final_cover-first_cover,
        sim_s=sum(e["sim_elapsed_s"] for e in events), retreat_failed=any(e["retreat_failed"] for e in events),
        arm_object_contacts=env.arm_object_contacts, guarded_physics_steps=env.guard_committed,
        approach_vetoes=env.planner_vetoes, runtime_guard_vetoes=env.guard_vetoes,
        counterfactual=counts, probes=[e["probe"] for e in events], contacts=hits
    )


def scene(asset_index):
    policy, manifest = WORKER
    env = OpticalShapeNetEnv(manifest, split="test")
    return [episode(env, policy, 88000 + asset_index, mode, asset_index) for mode in POLICIES]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ppo", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    manifest = a.manifest.resolve(strict=True)
    checkpoint = a.ppo.resolve(strict=True)
    cases = range(len(OpticalShapeNetEnv(manifest, split="test").assets))
    a.out.mkdir(parents=True, exist_ok=False)
    results = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                             initargs=(checkpoint, manifest)) as pool:
        for i, rows in enumerate(pool.map(scene, cases), 1):
            results.extend(rows)
            print(f"Held-out placements: {i}/{len(cases)}", flush=True)
    (a.out / "metrics.json").write_text(json.dumps(
        dict(checkpoint=checkpoint.name, workspace_side_m=WORKSPACE_SIDE_M,
             coverage_radius_m=COVERAGE_RADIUS_M, min_scored_height_m=MIN_SURFACE_Z_M,
             surface_samples=SURFACE_SAMPLES, episodes=results), indent=2), encoding="utf-8")
    fields = [key for key in results[0] if key not in ("counterfactual", "probes", "contacts")]
    with (a.out / "trials.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
