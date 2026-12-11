"""Independent full-arm clearance checks before any motion is committed."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from .config import BODY_CLEARANCE_M, MAX_CLEARANCE_SUBDIVISIONS, RETRACT_CLEARANCE_M
from .ur5 import UR5ActiveTouchEnv


class GuardedUR5Env(UR5ActiveTouchEnv):
    def _setup_robot(self):
        super()._setup_robot()
        if self.model.body_jntadr[self.body] >= 0:
            raise ValueError("This environment requires a fixed target")
        self.trial = mj.MjData(self.model)
        self.planner_data = mj.MjData(self.model)
        self.in_retreat = False
        self.guard_vetoes = self.guard_committed = self.arm_object_contacts = self.planner_vetoes = 0
        self.body_collision_geoms = np.array(
            [g for g in sorted(self.arm_geoms) if g != self.tip
             and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])], dtype=int)
        self.target_guard_geoms = np.asarray(sorted(self.target_geoms | {self.target}), dtype=int)
        offsets = [np.linalg.norm(self.model.body_pos[i]) for i in range(self.model.nbody)
                   if self.model.body(i).name.startswith("ur5_")]
        radii = self.model.geom_rbound[self.body_collision_geoms]
        local_offsets = np.linalg.norm(self.model.geom_pos[self.body_collision_geoms], axis=1)
        self.arm_sweep_radius = float(sum(offsets) + max(radii + local_offsets))
        self.relative_step = np.zeros(self.model.nv)
        mj.mj_fwdPosition(self.model, self.data)

    def _number_of_body_contacts(self, data):
        body, targets = self.body_collision_geoms, self.target_geoms
        return int(sum((c.geom2 in body if c.geom1 in targets else
                        c.geom1 in body if c.geom2 in targets else False)
                       for c in data.contact[:data.ncon]))

    def _body_separated(self, current, distance):
        arms, targets = self.body_collision_geoms, self.target_guard_geoms
        delta = current.geom_xpos[arms, None, :] - current.geom_xpos[targets][None, :, :]
        possible = np.linalg.norm(delta, axis=-1) <= (
            self.model.geom_rbound[arms, None] + self.model.geom_rbound[targets][None, :] + distance)
        return all(mj.mj_geomDistance(self.model, current, int(arms[i]), int(targets[j]), distance, None) >= distance
                   for i, j in zip(*np.nonzero(possible)))

    def _planned_body_clear(self, q0, q1):
        scratch = self.planner_data
        scratch.qpos[:] = self.data.qpos

        def checked(a, b, depth):
            mid = (a + b) * .5
            scratch.qpos[self.q_indices] = mid
            mj.mj_kinematics(self.model, scratch)
            # Bound the displacement from the midpoint along the entire interpolated segment.
            sweep = .5 * self.arm_sweep_radius * np.sum(np.abs(b - a))
            if self._body_separated(scratch, float(BODY_CLEARANCE_M + sweep)):
                return True
            if not self._body_separated(scratch, BODY_CLEARANCE_M) or depth == MAX_CLEARANCE_SUBDIVISIONS:
                return False
            return checked(a, mid, depth + 1) and checked(mid, b, depth + 1)

        return checked(q0, q1, 0)

    def _known_clear(self, q0, q1, samples):
        if not super()._known_clear(q0, q1, samples):
            return False
        if self._planned_body_clear(q0, q1):
            return True
        self.planner_vetoes += 1
        return False

    def _segment(self, q, seconds, listener, goal=None):
        if not self._planned_body_clear(self.data.qpos[self.q_indices], q):
            self.planner_vetoes += 1
            self.failure = "preflight_arm_clearance"
            return True
        return super()._segment(q, seconds, listener, goal)

    def _advance_physics(self):
        # Simulate privately so a rejected motion never reaches the displayed state.
        mj.mj_copyData(self.trial, self.model, self.data)
        mj.mj_step(self.model, self.trial)
        mj.mj_kinematics(self.model, self.data)
        mj.mj_differentiatePos(self.model, self.relative_step, 1., self.data.qpos, self.trial.qpos)
        body_motion = self.arm_sweep_radius * np.sum(np.abs(self.relative_step[self.d_indices]))
        margin = RETRACT_CLEARANCE_M if self.in_retreat else BODY_CLEARANCE_M
        clearance = float(margin + body_motion)
        if self._number_of_body_contacts(self.trial) or not self._body_separated(self.data, clearance):
            self.guard_vetoes += 1
            self.failure = "body_collision_guard"
            return False
        mj.mj_copyData(self.data, self.model, self.trial)
        self.guard_committed += 1
        self.arm_object_contacts += self._number_of_body_contacts(self.data)
        return True

    def _retreat(self, start, above, transit_blocked):
        self.in_retreat = True
        try:
            return super()._retreat(start, above, transit_blocked)
        finally:
            self.in_retreat = False

    def step(self, action):
        runtime_before, planner_before = self.guard_vetoes, self.planner_vetoes
        obs, reward, terminated, truncated, info = super().step(action)
        info.update(guard_vetoes=self.guard_vetoes - runtime_before,
                    planner_vetoes=self.planner_vetoes - planner_before,
                    committed_arm_object_contacts=self.arm_object_contacts,
                    guard_committed_steps=self.guard_committed)
        return obs, reward, terminated, truncated, info
