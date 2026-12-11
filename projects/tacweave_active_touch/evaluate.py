"""Paired, headless UR5 probe evaluation; simulator truth is used only for scoring."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .env import SHAPES
from .policy import PPOProbePolicy
from .run import select
from .ur5 import UR5ActiveTouchEnv


POLICIES = ("random", "coverage", "ppo128", "ppo2048", "ppo128_no_feedback")
POLICY_MODELS = {}


def load_worker(budget, checkpoints):
    import torch

    torch.set_num_threads(1)
    env = UR5ActiveTouchEnv(budget=budget)
    for label, path in checkpoints.items():
        POLICY_MODELS[label] = PPOProbePolicy.load(path, env.observation_space, env.action_space)


def ablate(obs, *keys):
    return {**obs, **{key: np.zeros_like(obs[key]) for key in keys}}


def evaluate_episode(env, seed, shape, mobile, label):
    obs, _ = env.reset(seed=seed, options={"shape": shape, "mobile": mobile})
    rng = np.random.default_rng(seed + 500_000)
    events, counter = [], dict(eligible=0, tactile=0, map=0, both=0)
    for i in range(env.budget):
        if label == "random":
            action = int(rng.choice(np.flatnonzero(obs["attempted"] == 0)))
        elif label == "coverage":
            action = select(env, obs, rng, "coverage")
        elif label == "ppo128_no_feedback":
            action = POLICY_MODELS["ppo128"].choose(ablate(obs, "map", "tactile"))
        else:
            model = POLICY_MODELS[label]
            action = model.choose(obs)
            if i:
                counter["eligible"] += 1
                for group, keys in (("tactile", ("tactile",)), ("map", ("map",)),
                                    ("both", ("tactile", "map"))):
                    counter[group] += model.choose(ablate(obs, *keys)) != action
        if obs["attempted"][action]:
            raise AssertionError(f"Repeated probe {action} in {label}")
        obs, reward, terminated, truncated, info = env.step(action)
        events.append(dict(info, reward=reward, terminated=terminated, truncated=truncated))
        if terminated or truncated:
            break

    return dict(
        seed=seed, shape=shape, mobile=mobile, policy=label, probes=len(events),
        contacts=sum(e["contact"] for e in events),
        valid_contacts=sum(e["contact"] and not e["blocked"] for e in events),
        blocked=sum(e["blocked"] for e in events),
        misses=sum(not e["contact"] and not e["blocked"] for e in events),
        surface_bins=events[-1]["surface_bins"],
        top_probes=sum(e["probe"] >= 24 for e in events),
        force_stops=sum(e["force_stop"] for e in events),
        max_force_n=max(e["peak_contact_force"] for e in events),
        max_shift_mm=1000 * max(e["sim_displacement_m"] for e in events),
        retreat_failures=sum(e["retreat_failed"] for e in events),
        terminal=events[-1]["terminated"],
        left_workspace=events[-1]["terminated"] and not events[-1]["retreat_failed"],
        sim_s=sum(e["sim_elapsed_s"] for e in events),
        counter=counter, events=events,
    )


def evaluate_scene(case):
    seed, shape, mobile, budget = case
    env = UR5ActiveTouchEnv(budget=budget)
    return [evaluate_episode(env, seed, shape, mobile, label) for label in POLICIES]


def read_live(path):
    episodes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # An open viewer can be appending the last line.
        if "episode" in event:
            episodes.setdefault(event["episode"], []).append(event)
    results = []
    for number, records in sorted(episodes.items()):
        if not any(e["event"] == "episode_complete" for e in records):
            continue
        events = [e for e in records if e["event"] == "probe_complete"]
        if not events:
            continue
        results.append(dict(episode=number, probes=len(events),
                            contacts=sum(e["contact"] for e in events),
                            valid_contacts=sum(e["contact"] and not e["blocked"] for e in events),
                            surface_bins=events[-1]["surface_bins"],
                            blocked=sum(e["blocked"] for e in events),
                            misses=sum(not e["contact"] and not e["blocked"] for e in events),
                            retreat_failures=sum(e["retreat_failed"] for e in events),
                            force_stops=sum(e["force_stop"] for e in events),
                            max_force_n=max(e["peak_contact_force"] for e in events),
                            repeated=len(events) - len({e["probe"] for e in events}),
                            sim_s=sum(e["sim_elapsed_s"] for e in events)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo128", type=Path, required=True)
    parser.add_argument("--ppo2048", type=Path, required=True)
    parser.add_argument("--live-log", type=Path, help="Optional JSONL log from the live viewer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    budget = 8
    paths = {k: getattr(args, k).resolve(strict=True) for k in ("ppo128", "ppo2048")}
    live = read_live(args.live_log) if args.live_log else []
    cases = [(base + 100 * i + j, shape, mobile, budget)
             for mobile, base, n in ((False, 52000, 10), (True, 62000, 4))
             for i, shape in enumerate(SHAPES) for j in range(n)]
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_worker,
                             initargs=(budget, paths)) as pool:
        for i, rows in enumerate(pool.map(evaluate_scene, cases), 1):
            results.extend(rows)
            if i % 6 == 0 or i == len(cases):
                print(f"Paired scenes complete: {i}/{len(cases)}", flush=True)
    report = dict(budget=budget, live_log=str(args.live_log) if args.live_log else None,
                  live=live, episodes=results,
                  checkpoints={k: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                               for k, path in paths.items()})
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    keys = [k for k in results[0] if k not in ("counter", "events")]
    with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
