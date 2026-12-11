"""Gymnasium v0: spatial active touch with actual MuJoCo contact dynamics."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque

import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np


ORIGIN = np.array([0., 0., .09])
SCALE = .20
PARK = np.array([0., 0., .22])
RADIUS = .012
GRID = 12
HISTORY = 12
DT = .004
MAX_CONTACT_STROKE = .003
PROBE_FORCE_STOP = 5.
SHAPES = ("box", "cylinder", "sphere")


@dataclass(frozen=True)
class Probe:
    start: np.ndarray
    limit: np.ndarray

    @property
    def axis(self):
        d = self.limit - self.start
        return d / np.linalg.norm(d)


def probes():
    result = []
    for height in (.026, .055, .084):
        for a in np.arange(8) * (np.pi / 4):
            radial = np.array([np.cos(a), np.sin(a), 0.])
            result.append(Probe(.13 * radial + [0, 0, height], .018 * radial + [0, 0, height]))
    for x, y in ((0, 0), (.032, 0), (-.032, 0), (0, .032), (0, -.032)):
        result.append(Probe(np.array([x, y, .17]), np.array([x, y, .024])))
    return tuple(result)


PROBES = probes()


def mjcf(kind, size, center, yaw, mobile, mass, friction):
    if kind == "box":
        geom_size = (size, size * .83, size * 1.2)
    elif kind == "cylinder":
        geom_size = (size, size * 1.35)
    else:
        geom_size = (size,)
    xyz = (*center, geom_size[-1] + .001)
    return f"""
    <mujoco model="tacweave_active_touch_v0">
      <compiler angle="radian"/>
      <option timestep="{DT}" integrator="implicitfast"/>
      <worldbody>
        <geom name="table" type="plane" size=".4 .4 .05" friction="{friction} .008 .002"/>
        <body name="target" pos="{' '.join(map(str, xyz))}" euler="0 0 {yaw}">
          {'<freejoint/>' if mobile else ''}
          <geom name="object" type="{kind}" size="{' '.join(map(str, geom_size))}"
                mass="{mass}" friction="{friction} .008 .002" rgba=".3 .6 .8 1"/>
        </body>
        <body name="command_tcp" mocap="true" pos="0 0 .22"/>
        <body name="tip_body" pos="0 0 .22">
          <freejoint/>
          <geom name="probe" type="sphere" size="{RADIUS}" friction=".55 .004 .001"
                mass=".045" rgba=".05 .65 .55 1" solref=".016 1"/>
        </body>
      </worldbody>
      <equality>
        <weld body1="command_tcp" body2="tip_body" solref=".012 1"/>
      </equality>
    </mujoco>
    """


class ActiveTouchEnv(gym.Env):
    """One action = an approach, bounded probe, hold, and retract."""
    metadata = {"render_modes": []}

    def __init__(self, budget=16, mobile_probability=.5):
        super().__init__()
        if budget < 1 or not 0 <= mobile_probability <= 1:
            raise ValueError("Invalid budget or mobile probability")
        self.budget, self.mobile_probability = budget, mobile_probability
        self.action_space = spaces.Discrete(len(PROBES))
        self.observation_space = spaces.Dict({
            "map": spaces.Box(0., 1., (2, GRID, GRID, GRID), np.float32),
            "tactile": spaces.Box(-1., 1., (HISTORY, 7), np.float32),
            "state": spaces.Box(-1., 1., (4,), np.float32),
            "attempted": spaces.MultiBinary(len(PROBES)),
        })
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        r = self.np_random
        kind = opts.get("shape", r.choice(SHAPES))
        if kind not in SHAPES:
            raise ValueError("Expected box, cylinder or sphere")
        mobile = bool(opts.get("mobile", r.random() < self.mobile_probability))
        size, yaw = float(r.uniform(.035, .051)), float(r.uniform(-np.pi, np.pi))
        friction, mass = float(r.uniform(.30, .72)), float(r.uniform(.07, .28))
        center = r.uniform(-.012, .012, 2)
        self.model = self._make_model(kind, size, center, yaw, mobile, mass, friction)
        self.data = mj.MjData(self.model)
        self.body = self.model.body("target").id
        self.target = self.model.geom("object").id
        self.tip = self.model.geom("probe").id
        self.table = self.model.geom("table").id
        self._setup_robot()
        for _ in range(90):
            mj.mj_step(self.model, self.data)
        self.origin_pose = self.data.xpos[self.body].copy()
        self.origin_rot = self.data.xmat[self.body].reshape(3, 3).copy()
        self.map = np.zeros(self.observation_space["map"].shape, np.float32)
        self.history = np.zeros((HISTORY, 7), np.float32)
        self.attempted = set()
        self.surface_ids = set()
        self.steps = 0
        self.done = False
        self.mobile = mobile
        return self._obs(), {}

    def _make_model(self, *params):
        return mj.MjModel.from_xml_string(mjcf(*params))

    def _setup_robot(self):
        pass

    def _begin_probe(self, axis):
        pass

    def _tcp(self):
        return self.data.geom_xpos[self.tip]

    def _command_xyz(self):
        return self.data.mocap_pos[0]

    def _free_sample(self, axis):
        return self._tcp() + RADIUS * axis

    def _transit_blocked(self):
        return any(self.tip in (c.geom1, c.geom2) for c in self.data.contact[:self.data.ncon])

    def _forbidden_contact(self):
        return any({c.geom1, c.geom2} == {self.tip, self.table}
                   for c in self.data.contact[:self.data.ncon])

    def _motion_fault(self):
        return False

    def _diagnostics(self):
        return {}

    def _probe_speed(self):
        return .052

    def _obs(self):
        attempted = np.zeros(len(PROBES), np.int8)
        attempted[list(self.attempted)] = 1
        return {
            "map": self.map.copy(),
            "tactile": self.history.copy(),
            "state": np.asarray([*np.clip((self._tcp() - ORIGIN) / SCALE, -1., 1.),
                                 1 - self.steps / self.budget], dtype=np.float32),
            "attempted": attempted,
        }

    @staticmethod
    def cell(p):
        return tuple(np.floor(((np.asarray(p) - ORIGIN) / SCALE + 1) * GRID / 2).astype(int))

    def _mark(self, coords, channel, confidence=1.):
        idx = self.cell(coords)
        if all(0 <= v < GRID for v in idx):
            key = (channel, *idx)
            prev = self.map[key]
            self.map[key] = max(prev, confidence)
            return prev < .5
        return False

    def _contact(self, axis, u, v):
        """Seven simulated tactile features; no true object pose in the observation."""
        signals = np.zeros(7, np.float32)
        strongest = 0.
        point = None
        foreign = self._forbidden_contact()
        for j in range(self.data.ncon):
            c = self.data.contact[j]
            if self.tip not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.tip else c.geom1
            if other != self.target:
                foreign |= other == self.table
                continue
            wrench = np.zeros(6)
            mj.mj_contactForce(self.model, self.data, j, wrench)
            force = float(wrench[0])
            if force <= strongest:
                continue
            p = c.pos.copy()
            rel = p - self.data.geom_xpos[self.tip]
            rel /= max(1e-6, np.linalg.norm(rel))
            cosine = float(np.clip(np.sum(rel * axis), 0, 1))
            strength = float(np.tanh(force / 2))
            signals[:] = (strength*cosine, strength*np.sqrt(1-cosine**2),
                          np.sum(rel*u), np.sum(rel*v), np.tanh(np.linalg.norm(wrench[1:3]) / 2),
                          np.clip(max(0., -c.dist) / .004, 0., 1.), float(force > .025))
            strongest, point = force, p
        return point if strongest > .025 else None, signals, strongest, foreign

    def _move(self, goal, speed, listener=None):
        p0 = self.data.mocap_pos[0].copy()
        delta = goal - p0
        count = max(1, int(np.ceil(np.linalg.norm(delta) / (speed * DT))))
        for i in range(1, count+1):
            p = p0 + delta * (i / count)
            self.data.mocap_pos[0] = p
            mj.mj_step(self.model, self.data)
            if listener is not None and listener():
                return True
        return False

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Call reset before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError("Probe index out of bounds")
        idx = int(action)
        a = PROBES[idx]
        axis = a.axis
        self._begin_probe(axis)
        reference = np.array([0., 0., 1.]) if abs(axis[2]) < .8 else np.array([1., 0., 0.])
        u = np.cross(axis, reference)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        before, start = self.data.xpos[self.body].copy(), self.data.time
        frames = deque(maxlen=HISTORY)
        hit, hit_key, peak, free_count, foreign = None, None, 0., 0, False
        transit_blocked = False
        start_above = np.array([*a.start[:2], PARK[2]])
        for waypoint in (start_above, a.start):
            if self._move(waypoint, .24, self._transit_blocked):
                transit_blocked = True
                break

        def record(free=False):
            nonlocal hit, hit_key, peak, free_count, foreign
            point, s, force, other = self._contact(axis, u, v)
            foreign |= other
            frames.append(s)
            peak = max(peak, force)
            if point is not None:
                if hit is None:
                    hit = point
                    # Object-frame rebinning is for reward only, never for the map.
                    rot = self.data.xmat[self.body].reshape(3, 3)
                    local = np.sum(rot * (hit - self.data.xpos[self.body])[:, None], axis=0)
                    hit_key = tuple(np.floor(local / .012).astype(int))
            elif free and not foreign:
                # Free evidence applies only to the swept sensor-face sample.
                free_count += self._mark(self._free_sample(axis), 0)
            return point is not None or foreign

        if not transit_blocked:
            self._move(a.limit, self._probe_speed(), lambda: record(free=True))
            if hit is not None and not foreign and peak < PROBE_FORCE_STOP and not self._motion_fault():
                p = self._command_xyz().copy()
                remaining = max(0., float(np.sum((a.limit - p) * axis)))

                def indentation_stop():
                    record()
                    return foreign or peak >= PROBE_FORCE_STOP

                self._move(p + min(remaining, MAX_CONTACT_STROKE) * axis, .025, indentation_stop)
            for _ in range(7):
                if foreign or peak >= PROBE_FORCE_STOP or self._motion_fault():
                    break
                mj.mj_step(self.model, self.data)
                record()
        acquired = hit is not None
        lost = bool(acquired and frames and frames[-1][-1] == 0)
        new_surface = False
        if hit is not None:
            new_surface = hit_key not in self.surface_ids
            self.surface_ids.add(hit_key)
            self._mark(hit, 1)

        # After a transit collision, reverse the partial transit without
        # driving through the standoff. Probe attempts use the planned retreat.
        motion_fault = self._motion_fault()
        retreat_failed = self._retreat(a.start, start_above, transit_blocked)
        after = self.data.xpos[self.body].copy()
        shift = float(np.linalg.norm(after - before))
        displacement = float(np.linalg.norm(after - self.origin_pose))
        rot = self.data.xmat[self.body].reshape(3, 3)
        angle = float(np.arccos(np.clip((np.sum(self.origin_rot * rot) - 1) / 2, -1, 1)))
        # Recency weighting is not pose tracking. Decay in both modes so the
        # actor can't use the update rule to discover the hidden mobile flag.
        self.map *= .91
        self.history.fill(0)
        if frames:
            self.history[-len(frames):] = np.asarray(frames)
        repeat = idx in self.attempted
        self.attempted.add(idx)
        self.steps += 1
        blocked = transit_blocked or foreign or motion_fault or retreat_failed
        elapsed = float(self.data.time - start)
        terminated = bool(np.linalg.norm(after[:2]) > .145 or after[2] < 0. or retreat_failed)
        truncated = self.steps >= self.budget and not terminated
        self.done = terminated or truncated
        reward = (float(new_surface) + .012 * min(3, free_count) - .20 * (not acquired)
                  - .12 * repeat - .30 * blocked - .12 * lost - .012 * elapsed
                  - .18 * (peak >= PROBE_FORCE_STOP)
                  - .6 * min(shift / .035, 1.) - .8 * terminated)
        info = {"contact": acquired, "lost_before_retract": lost, "blocked": blocked,
                "fresh_surface": new_surface, "surface_bins": len(self.surface_ids),
                "probe": idx, "hit_xyz_m": None if hit is None else hit.tolist(),
                "peak_contact_force": peak, "force_stop": peak >= PROBE_FORCE_STOP,
                "sim_elapsed_s": elapsed, "sim_mobile": self.mobile,
                "sim_displacement_m": displacement, "sim_rotation_rad": angle,
                "retreat_failed": retreat_failed, **self._diagnostics()}
        return self._obs(), float(reward), terminated, truncated, info

    def _retreat(self, start, above, transit_blocked):
        if not transit_blocked:
            self._move(start, .13)
        self._move(above, .24)
        self._move(PARK, .24)
        return False
