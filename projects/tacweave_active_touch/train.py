"""Train masked PPO in the fixed workspace with tactile images."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

from .optical_search import OpticalShapeNetEnv

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch


def build_env(manifest):
    return Monitor(OpticalShapeNetEnv(manifest, split="train"))


class Milestones(BaseCallback):
    def __init__(self, out):
        super().__init__()
        self.out = out
        self.completed = self.found = 0
        self.planner_vetoes = self.runtime_vetoes = 0
        self.last = -1

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if info["committed_arm_object_contacts"]:
                raise RuntimeError("Body/target collision invariant violated")
            self.planner_vetoes += info["planner_vetoes"]
            self.runtime_vetoes += info["guard_vetoes"]
            if done:
                self.completed += 1
                self.found += info["first_contact_step"] is not None
        return True

    def record(self):
        step = self.num_timesteps
        if not step or step == self.last:
            return
        self.last = step
        filename = f"optical_ppo_{step:06d}.zip"
        tmp = self.out / "checkpoint.tmp.zip"
        self.model.save(tmp)
        tmp.replace(self.out / filename)
        row = dict(step=step, episodes=self.completed, found=self.found, checkpoint=filename,
                   preflight_vetoes=self.planner_vetoes, runtime_vetoes=self.runtime_vetoes)
        with (self.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def _on_rollout_start(self):
        self.record()

    def _on_training_end(self):
        self.record()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=127)
    args = parser.parse_args()
    if args.workers < 1 or args.steps < 1:
        parser.error("--steps and --workers must be positive")
    manifest = args.manifest.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    factories = [partial(build_env, manifest) for _ in range(args.workers)]
    env = (SubprocVecEnv(factories, start_method="spawn") if args.workers > 1
           else DummyVecEnv(factories))
    try:
        env.seed(args.seed)
        model = MaskablePPO("MultiInputPolicy", env, n_steps=64, batch_size=128 if args.workers > 1 else 32,
                            n_epochs=5, learning_rate=4e-4, gamma=.985, ent_coef=.025,
                            policy_kwargs={"net_arch": [96, 64]}, seed=args.seed, device="cpu", verbose=1)
        model.learn(total_timesteps=args.steps, callback=Milestones(args.out))
    finally:
        env.close()


if __name__ == "__main__":
    main()
