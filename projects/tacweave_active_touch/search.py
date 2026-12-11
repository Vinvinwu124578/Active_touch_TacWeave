"""Action bank and image-derived map in a common normalized workspace."""
from __future__ import annotations

import numpy as np

from .approach import GuardedUR5Env
from .config import (FIRST_CONTACT_REWARD, FOLLOW_LIMIT, GRID, MIN_SIDE_PROBE_Z_M,
                     MIN_TOP_PROBE_Z_M, SEARCH_LIMIT, SIDE_STANDOFF_M, TOP_STANDOFF_M,
                     WORKSPACE_SIDE_M)
from .motion import Probe


# Preserve the original grid ordering and spacing reward of the trained policy.
_AXIS = np.linspace(-.20, .20, 11)
SPREAD_XY = np.array([(x, y) for x in _AXIS for y in _AXIS])
BOX_XY = SPREAD_XY / .20 * .98
N_SEARCH = len(BOX_XY)
N_LOCAL = 32
DIRECTIONS = np.column_stack((np.cos(np.arange(8) * np.pi / 4),
                              np.sin(np.arange(8) * np.pi / 4)))


class SharedWorkspaceEnv(GuardedUR5Env):
    def __init__(self):
        self.search_limit, self.follow_limit = SEARCH_LIMIT, FOLLOW_LIMIT
        super().__init__(budget=SEARCH_LIMIT + FOLLOW_LIMIT, action_count=N_SEARCH + N_LOCAL)
        half = WORKSPACE_SIDE_M / 2.
        self.box_center = np.array([0., 0., half])
        self.box_half = np.full(3, half)
        self.box_low = self.box_center - self.box_half
        self.box_high = self.box_center + self.box_half

    def reset(self, *, seed=None, options=None):
        self.anchor = None
        self.first_contact_step = None
        self.local_probes = ()
        self.miss_columns = []
        return super().reset(seed=seed, options=options)

    def _obs(self):
        attempted = np.zeros(self.action_space.n, np.int8)
        attempted[list(self.attempted)] = 1
        anchor = np.zeros(4, dtype=np.float32)
        if self.anchor is None:
            left = 1. - self.steps / self.search_limit
        else:
            left = 1. - (self.steps - self.first_contact_step) / self.follow_limit
            anchor[:3] = np.clip((self.anchor - self.box_center) / self.box_half, -1., 1.)
            anchor[3] = 1.
        state = np.empty(4, dtype=np.float32)
        state[:3] = np.clip((self._tcp() - self.box_center) / self.box_half, -1., 1.)
        state[3] = np.clip(left, 0., 1.)
        return dict(anchor=anchor, attempted=attempted, map=self.map.copy(),
                    state=state, tactile=self.frames.astype(np.float32) / 255.)

    def cell(self, p):
        normalized = (np.asarray(p) - self.box_center) / self.box_half
        if np.any(np.abs(normalized) > 1.0001):
            return (-1,) * 3
        return tuple(np.clip(np.floor((normalized + 1.) * GRID / 2).astype(int), 0, GRID - 1))

    def _vertical(self, uv):
        xy = self.box_center[:2] + self.box_half[:2] * uv
        return Probe(np.r_[xy, self.box_high[2] + TOP_STANDOFF_M],
                     np.r_[xy, max(self.box_low[2] + .012, MIN_TOP_PROBE_Z_M)])

    def _probe(self, action):
        return self._vertical(BOX_XY[action]) if action < N_SEARCH else self.local_probes[action - N_SEARCH]

    def _local_bank(self, anchor):
        uv = np.clip((anchor[:2] - self.box_center[:2]) / self.box_half[:2], -.98, .98)
        bank = [self._vertical(np.clip(uv + radius*d, -.98, .98))
                for radius in (.43, .88) for d in DIRECTIONS]
        for h in (.34, .66):
            z = max(MIN_SIDE_PROBE_Z_M, self.box_low[2] + h * (self.box_high[2] - self.box_low[2]))
            for d in DIRECTIONS:
                offset = min(self.box_half[i] / abs(d[i]) for i in range(2) if abs(d[i]) > 1e-7)
                start = self.box_center[:2] + (offset + SIDE_STANDOFF_M) * d
                goal = self.box_center[:2] + .25 * self.box_half[:2] * uv
                bank.append(Probe(np.r_[start, z], np.r_[goal, z]))
        return tuple(bank)

    def action_masks(self):
        mask = np.zeros(self.action_space.n, dtype=bool)
        if self.anchor is None:
            mask[:N_SEARCH] = True
        else:
            for i, p in enumerate(self.local_probes):
                mask[N_SEARCH + i] = np.all(np.abs(p.start[:2]) <= (.215 if i < 16 else .29))
        mask[list(self.attempted)] = False
        if self.anchor is None and self.miss_columns:
            remaining = np.flatnonzero(mask[:N_SEARCH])
            if len(remaining) > 24:
                d = np.linalg.norm(BOX_XY[remaining, None] - BOX_XY[self.miss_columns][None, :], axis=-1).min(axis=1)
                mask[remaining[d < np.partition(d, -24)[-24] - 1e-8]] = False
        return mask

    def step(self, action):
        searching = self.anchor is None
        previous_search = [a for a in self.attempted if a < N_SEARCH]
        _, reward, terminated, truncated, info = super().step(action)
        valid = bool(info["contact"] and not info["blocked"])
        if valid:
            self.anchor = np.asarray(info["hit_xyz_m"])
            self.local_probes = self._local_bank(self.anchor)
            if searching:
                self.first_contact_step = self.steps
                reward += FIRST_CONTACT_REWARD
        elif searching:
            if not info["blocked"]:
                self.miss_columns.append(int(action))
                if previous_search:
                    spacing = np.min(np.linalg.norm(SPREAD_XY[previous_search] - SPREAD_XY[action], axis=1))
                    reward += .12 * min(float(spacing / .09), 1.)
        exhausted = (self.steps >= self.search_limit if self.anchor is None else
                     self.steps - self.first_contact_step >= self.follow_limit)
        truncated = bool((truncated or exhausted or not self.action_masks().any()) and not terminated)
        self.done = terminated or truncated
        info.update(valid_contact=valid, phase="search" if searching else "follow",
                    first_contact_step=self.first_contact_step)
        return self._obs(), float(reward), terminated, truncated, info
