"""Reproducible rollout and short PPO training for ActiveTouchEnv."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import gymnasium as gym
import numpy as np

from .env import ActiveTouchEnv, PROBES, SHAPES


def select(env, obs, rng, policy, model=None):
    if model is not None:
        return int(model.predict(obs, deterministic=True)[0].item())
    if policy == "random":
        return int(rng.integers(env.action_space.n))
    unused = np.flatnonzero(obs["attempted"] == 0)
    if not len(unused):
        return int(rng.integers(env.action_space.n))
    # A simple coverage and travel baseline, independent of the simulator pose.
    known = np.argwhere(obs["map"][1] > .2)
    if not len(known) and 24 in unused:
        return 24
    scores = []
    for i in unused:
        probe = PROBES[i]
        mid = probe.start*.3 + probe.limit*.7
        cell = np.asarray(env.cell(mid))
        distance = np.min(np.linalg.norm(known - cell, axis=1)) if len(known) else 0.
        scores.append(distance - .5*np.linalg.norm(probe.start[:2]) + rng.uniform(0, .05))
    return int(unused[np.argmax(scores)])


def rollout(env, seed, shape, mobile, policy, model=None):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed, options={"shape": shape, "mobile": mobile})
    events = []
    done = False
    while not done:
        action = select(env, obs, rng, policy, model)
        obs, reward, terminated, truncated, info = env.step(action)
        events.append(dict(info, reward=reward, terminated=terminated, truncated=truncated,
                           tactile=obs["tactile"].tolist()))
        done = terminated or truncated
    return {
        "seed": seed, "shape": shape, "mobile": mobile, "policy": policy,
        "contacts": sum(e["contact"] for e in events), "attempts": len(events),
        "unique_surface_bins": events[-1]["surface_bins"],
        "contact_loss": sum(e["lost_before_retract"] for e in events),
        "max_displacement_m": max(e["sim_displacement_m"] for e in events),
        "max_rotation_rad": max(e["sim_rotation_rad"] for e in events),
        "total_reward": sum(e["reward"] for e in events),
        "sim_elapsed_s": sum(e["sim_elapsed_s"] for e in events),
        "events": events,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=0, help="PPO steps; zero runs only scripted policies")
    p.add_argument("--backend", choices=("probe","ur5"), default="ur5")
    p.add_argument("--ur5-template", type=Path)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--budget", type=int, default=16)
    args = p.parse_args()
    if args.steps < 0:
        p.error("--steps must be nonnegative")
    if args.backend == "probe" and args.ur5_template is not None:
        p.error("--ur5-template is only for the UR5 backend")

    def build_env():
        if args.backend == "ur5":
            from .ur5 import DEFAULT_TEMPLATE, UR5ActiveTouchEnv
            return UR5ActiveTouchEnv(budget=args.budget, template=args.ur5_template or DEFAULT_TEMPLATE)
        return ActiveTouchEnv(budget=args.budget)

    args.out.mkdir(exist_ok=False, parents=True)
    env = build_env()
    policies = ["random", "coverage"]
    model = None
    if args.steps:
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(2)
        learner = gym.wrappers.FlattenObservation(env)
        model = PPO("MlpPolicy", learner, n_steps=64, batch_size=32, n_epochs=3,
                    policy_kwargs={"net_arch": [64, 64]}, seed=args.seed, device="cpu", verbose=1)
        model.learn(total_timesteps=args.steps)
        model.save(args.out / "ppo_smoke")
        policies.append("ppo")

    episodes = []
    for p_name in policies:
        # Reuse the same seed for each policy on a given shape and regime.
        for i, shape in enumerate(SHAPES):
            for mobile in (False, True):
                evaluator = build_env()
                actor = None
                if p_name == "ppo":
                    from gymnasium.spaces.utils import flatten

                    class FlatActor:
                        def predict(self, obs, deterministic=True):
                            return model.predict(flatten(evaluator.observation_space, obs),
                                                 deterministic=deterministic)

                    actor = FlatActor()
                episode = rollout(evaluator,args.seed+400+i,shape,mobile,p_name,actor)
                episodes.append(episode)
    report = {
        "scope": "MuJoCo active touch without reconstruction; not a performance benchmark",
        "backend": args.backend,
        "trained_steps": 0 if model is None else model.num_timesteps,
        "episodes": episodes,
    }
    (args.out / "rollouts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in policies:
        group = [e for e in episodes if e["policy"] == name]
        print(name, "episodes", len(group),
              "contacts", sum(e["contacts"] for e in group),
              "attempts", sum(e["attempts"] for e in group),
              "max mobile displacement mm", round(1000*max(e["max_displacement_m"] for e in group),2))


if __name__ == "__main__":
    main()
