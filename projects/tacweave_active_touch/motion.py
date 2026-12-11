"""Execute one guarded approach, image-guided probe, and retreat."""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np

from .config import (CONTACT_COST, GRID, IMAGE, PARK_Z_M, POST_CONTACT_STROKE_M,
                     PROBE_SPEED_M_S, SETTLE_SPEED_M_S, TRANSIT_SPEED_M_S)


PARK = np.array([0., 0., PARK_Z_M])


@dataclass(frozen=True)
class Probe:
    start: np.ndarray
    limit: np.ndarray

    @property
    def axis(self):
        d = self.limit - self.start
        return d / np.linalg.norm(d)


class ActiveTouchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, budget, action_count):
        super().__init__()
        self.budget = budget
        self.action_space = spaces.Discrete(action_count)
        self.observation_space = spaces.Dict({
            "anchor": spaces.Box(-1., 1., (4,), np.float32),
            "attempted": spaces.MultiBinary(action_count),
            "map": spaces.Box(0., 1., (2, GRID, GRID, GRID), np.float32),
            "state": spaces.Box(-1., 1., (4,), np.float32),
            "tactile": spaces.Box(0., 1., (2, IMAGE, IMAGE), np.float32),
        })
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.model = self._make_model()
        self.data = mj.MjData(self.model)
        self.body = self.model.body("target").id
        self.target = self.model.geom("object").id
        self.target_geoms = {i for i in range(self.model.ngeom)
                             if self.model.geom_bodyid[i] == self.body
                             and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])}
        self.tip = self.model.geom("probe").id
        self.table = self.model.geom("table").id
        self._setup_robot()
        for _ in range(90):
            if not self._advance_physics():
                raise RuntimeError("Initial scene did not satisfy the motion guard")
        self.map = np.zeros(self.observation_space["map"].shape, np.float32)
        self.attempted = set()
        self.surface_ids = set()
        self.steps = 0
        self.done = False
        return self._obs(), {}

    def _mark(self, coords, channel):
        idx = self.cell(coords)
        if all(0 <= v < GRID for v in idx):
            key = (channel, *idx)
            prev = self.map[key]
            self.map[key] = 1.
            return prev < .5
        return False

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Call reset before stepping a finished episode")
        if not self.action_space.contains(action) or not self.action_masks()[action]:
            raise ValueError("Probe is not available in the current search phase")
        idx = int(action)
        a = self._probe(idx)
        axis = a.axis
        self._begin_probe(axis)
        start = self.data.time
        hit, free_count, foreign = None, 0, False
        transit_blocked = False
        start_above = np.array([*a.start[:2], PARK[2]])
        for waypoint in (start_above, a.start):
            if self._move(waypoint, TRANSIT_SPEED_M_S, self._transit_blocked):
                transit_blocked = True
                break

        def record(free=False):
            nonlocal hit, free_count, foreign
            point, other = self._contact()
            foreign |= other
            if point is not None:
                if hit is None:
                    hit = point
            elif free and not foreign:
                free_count += self._mark(self._tcp(), 0)
            return point is not None or foreign

        if not transit_blocked:
            self._move(a.limit, PROBE_SPEED_M_S, lambda: record(free=True))
            if hit is not None and not foreign and not self._motion_fault():
                p = self._command_xyz().copy()
                remaining = max(0., float(np.sum((a.limit - p) * axis)))

                def settling_stop():
                    record()
                    return foreign

                self._move(p + min(remaining, POST_CONTACT_STROKE_M) * axis, SETTLE_SPEED_M_S, settling_stop)
            for _ in range(7):
                if foreign or self._motion_fault() or not self._advance_physics():
                    break
                record()
        acquired = hit is not None
        new_surface = False
        if acquired:
            # Object coordinates are used only for the novelty reward, not for observation.
            rot = self.data.xmat[self.body].reshape(3, 3)
            local = np.sum(rot * (hit - self.data.xpos[self.body])[:, None], axis=0)
            hit_key = tuple(np.floor(local / .012).astype(int))
            new_surface = hit_key not in self.surface_ids
            self.surface_ids.add(hit_key)
            self._mark(hit, 1)

        motion_fault = self._motion_fault()
        retreat_failed = self._retreat(a.start, start_above, transit_blocked)
        self.map *= .91
        self.attempted.add(idx)
        self.steps += 1
        blocked = transit_blocked or foreign or motion_fault or retreat_failed
        elapsed = float(self.data.time - start)
        terminated = bool(retreat_failed)
        truncated = self.steps >= self.budget and not terminated
        self.done = terminated or truncated
        # Keep the contact cost of the released optical training run.
        reward = (float(new_surface) + .012 * min(3, free_count) - .20 * (not acquired)
                  - .30 * blocked - CONTACT_COST * acquired - .012 * elapsed - .8 * terminated)
        info = {"contact": acquired, "blocked": blocked, "fresh_surface": new_surface,
                "surface_bins": len(self.surface_ids), "probe": idx,
                "hit_xyz_m": None if hit is None else hit.tolist(),
                "sim_elapsed_s": elapsed, "retreat_failed": retreat_failed, **self._diagnostics()}
        return self._obs(), float(reward), terminated, truncated, info
