"""Native MuJoCo viewer for the fixed-workspace optical policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw
from sb3_contrib import MaskablePPO
import torch

from .config import WORKSPACE_SIDE_M
from .optical_search import OpticalShapeNetEnv
from .search import BOX_XY, N_SEARCH


PANEL_W, PANEL_H = 362, 302
PATH_COLOR = np.array([.10, .75, .85, .85], dtype=np.float32)
BOX_COLOR = np.array([.09, .50, .50, .68], dtype=np.float32)
HIT_COLOR = np.array([1., .55, .12, 1.], dtype=np.float32)
SEARCH_COLOR = np.array([.26, .29, .33, .85], dtype=np.float32)


class NextTarget(Exception):
    pass


class ClosedViewer(Exception):
    pass


class OpticalViewer(OpticalShapeNetEnv):
    def __init__(self, manifest, speed, log):
        super().__init__(manifest, split="test")
        self.speed, self.log_path = speed, log
        self.viewer = None
        self.closed = self.paused = self.follow = self.restart = False
        self.episode = 0
        self.hit_points = []
        self.search_path = []
        self.planned_probe = None

    def log(self, event, **fields):
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(event=event, episode=self.episode, **fields)) + "\n")

    def reset(self, *, seed=None, options=None):
        self.episode += 1
        self.hit_points.clear()
        self.search_path.clear()
        self.planned_probe = None
        self.phase = "Ready"
        self.attempt = 0
        self.last_result = "-"
        self.restart = False
        return super().reset(seed=seed, options=options)

    def key(self, code):
        if code == 32:
            self.paused = not self.paused
        elif code == ord("F"):
            self.follow = not self.follow
            self.camera_dirty = True
        elif code == ord("R"):
            self.restart = True
        elif code == 256:
            self.closed = True

    def activate(self, viewer, renderer):
        self.viewer, self.renderer = viewer, renderer
        self.closeup = mj.MjvCamera()
        self.closeup.azimuth, self.closeup.elevation, self.closeup.distance = -36, -24, .27
        self.inset_opts = mj.MjvOption()
        self.inset_opts.geomgroup[[3, 4, 5]] = 0
        with viewer.lock():
            viewer.opt.geomgroup[[3, 4]] = 0
            viewer.opt.geomgroup[5] = 1
            for geom in self.model.geom_group.nonzero()[0]:
                g = self.model.geom(int(geom))
                if g.group == 2 and "tactip" not in g.name and "tcp_link" not in g.name:
                    self.model.geom_group[geom] = 5
        self.camera_dirty = True
        self.sim_anchor = float(self.data.time)
        self.clock_anchor = time.perf_counter() + .8
        self.last_frame = -1.
        self.log("viewer_ready", model_id=self.spec["model_id"], shape=self.spec["category"],
                 workspace_side_m=WORKSPACE_SIDE_M)
        self.present(force=True)

    def _begin_probe(self, axis):
        super()._begin_probe(axis)
        self.phase = "Guarded approach"
        self.first_hit_logged = False
        self.present(force=True)

    def _contact(self):
        point, foreign = super()._contact()
        if point is not None and not self.first_hit_logged:
            self.first_hit_logged = True
            self.phase = "Contact from image"
            self.log("optical_contact", attempt=self.attempt, xyz_m=point.tolist(),
                     active_pixels=int(np.count_nonzero(self.frames[-1])))
            self.present(force=True)
        return point, foreign

    def _actuate(self, q, listener):
        stop = super()._actuate(q, listener)
        self.present()
        return stop

    def _retreat(self, start, above, transit_blocked):
        self.phase = "Checked retreat"
        return super()._retreat(start, above, transit_blocked)

    @staticmethod
    def _add_geom(scene, position, size, color, endpoint=None):
        if scene is None or scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        kind = mj.mjtGeom.mjGEOM_SPHERE if endpoint is None else mj.mjtGeom.mjGEOM_CAPSULE
        mj.mjv_initGeom(geom, kind, np.full(3, size), position, np.eye(3).ravel(), color)
        if endpoint is not None:
            mj.mjv_connector(geom, kind, size, position, endpoint)
        scene.ngeom += 1

    def _paint_paths(self, scene):
        if scene is None:
            return
        scene.ngeom = 0
        if self.planned_probe is not None:
            probe = self.planned_probe
            self._add_geom(scene, probe.start, .0015, PATH_COLOR, probe.limit)
        for action in self.search_path:
            xy = self.box_center[:2] + self.box_half[:2] * BOX_XY[action]
            self._add_geom(scene, np.r_[xy, .003], .0028, SEARCH_COLOR)
        for p in self.hit_points:
            self._add_geom(scene, p, .003, HIT_COLOR)
        corners = np.array([[self.box_high[j] if i & (1 << j) else self.box_low[j]
                             for j in range(3)] for i in range(8)])
        for i in range(8):
            for axis in (1, 2, 4):
                if not i & axis:
                    self._add_geom(scene, corners[i], .0008, BOX_COLOR, corners[i | axis])

    def _panel(self):
        z = self.data.site_xmat[self.site].reshape(3, 3)[:, 2]
        self.closeup.lookat[:] = self._tcp() - .025 * z
        self.renderer.update_scene(self.data, camera=self.closeup, scene_option=self.inset_opts)
        outer = Image.fromarray(self.renderer.render()).convert("RGB")
        panel = Image.new("RGB", (PANEL_W, PANEL_H), "#f6fafb")
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0, 0, PANEL_W - 1, 26), fill="#113542")
        draw.text((10, 8), "LIVE TAC TIP  |  IMAGE FEEDBACK ONLY", fill="white")
        panel.paste(outer.resize((PANEL_W, 131), Image.Resampling.LANCZOS), (0, 27))
        tactile = Image.fromarray(self.frames[-1]).convert("RGB").resize((120, 120), Image.Resampling.NEAREST)
        panel.paste(tactile, (10, 169))
        draw.text((143, 183), "Tactile camera", fill="#113542")
        draw.text((143, 203), "Simulated depth-change image", fill="#123646")
        draw.text((143, 231), f"Active pixels: {np.count_nonzero(self.frames[-1])}", fill="#007e72")
        draw.text((143, 256), "No force input", fill="#123646")
        return panel

    def _paint(self):
        viewer = self.viewer
        with viewer.lock():
            self._paint_paths(viewer.user_scn)
            if self.follow:
                viewer.cam.lookat[:] = self._tcp()
                viewer.cam.distance = .30
            elif self.camera_dirty:
                viewer.cam.lookat[:] = [.07, -.09, .10]
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = -38, -43, 1.03
            self.camera_dirty = False
        v = viewer.viewport
        if v is not None and v.width > 310 and v.height > 210:
            panel = self._panel()
            w = min(PANEL_W, int(v.width * .41))
            size = (w, round(w * PANEL_H / PANEL_W))
            if size != panel.size:
                panel = panel.resize(size, Image.Resampling.LANCZOS)
            viewer.set_images((mj.MjrRect(v.left + v.width - size[0] - 10, v.bottom + 10, *size),
                               np.asarray(panel)))
        first = "-" if self.first_contact_step is None else str(self.first_contact_step)
        phase = "NORMALIZED SEARCH" if self.anchor is None else "TACTILE FOLLOW-UP"
        detail = (f"ShapeNet {self.spec['category']}  |  160 mm workspace\n"
                  f"Episode {self.episode}, probe {self.attempt}\n"
                  f"{'Paused' if self.paused else self.phase}  |  Last: {self.last_result}\n"
                  f"First contact: {first}\n"
                  f"Arm/object contacts: {self.arm_object_contacts}\n"
                  f"Preflight rejects: {self.planner_vetoes}  |  Runtime vetoes: {self.guard_vetoes}")
        viewer.set_texts([
            (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT, phase, detail),
            (mj.mjtFontScale.mjFONTSCALE_100, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
             "Space: pause    F: follow tip    R: new target    Esc: quit\n"
             "Cyan: planned probe    Orange: measured contacts", ""),
        ])
        viewer.sync()

    def present(self, force=False):
        if self.closed or not self.viewer.is_running():
            raise ClosedViewer
        if self.restart:
            raise NextTarget
        if self.paused:
            start = time.perf_counter()
            while self.paused:
                if self.closed or not self.viewer.is_running():
                    raise ClosedViewer
                if self.restart:
                    raise NextTarget
                self._paint()
                time.sleep(.07)
            self.clock_anchor += time.perf_counter() - start
        sim = float(self.data.time)
        if force or sim - self.last_frame >= 1. / 28.:
            delay = self.clock_anchor + (sim - self.sim_anchor) / self.speed - time.perf_counter()
            if delay > 0.:
                time.sleep(delay)
            self._paint()
            self.last_frame = sim

    def idle(self, seconds):
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            self.present(force=True)
            time.sleep(.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ppo", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--speed", type=float, default=1.5)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.speed <= 0.:
        parser.error("--speed must be positive")
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = OpticalViewer(args.manifest, args.speed, args.log)
    policy = MaskablePPO.load(args.ppo, device="cpu")
    if policy.observation_space != env.observation_space or policy.action_space != env.action_space:
        raise ValueError("Use a checkpoint trained for this image and action space")
    env.log("policy_loaded", trained_steps=int(policy.num_timesteps))
    while not env.closed:
        obs, _ = env.reset(seed=args.seed if not env.episode else None)
        try:
            with mj.Renderer(env.model, width=PANEL_W, height=196) as renderer:
                with mj.viewer.launch_passive(env.model, env.data, key_callback=env.key,
                                             show_left_ui=False, show_right_ui=False) as viewer:
                    env.activate(viewer, renderer)
                    for i in range(1, env.budget + 1):
                        action, _ = policy.predict(obs, deterministic=True, action_masks=env.action_masks())
                        a = int(action)
                        env.attempt, env.planned_probe = i, env._probe(a)
                        if a < N_SEARCH:
                            env.search_path.append(a)
                        obs, _, done, truncated, info = env.step(a)
                        env.last_result = ("Blocked" if info["blocked"] else
                                           "Contact" if info["valid_contact"] else "Miss")
                        if info["valid_contact"]:
                            env.hit_points.append(np.asarray(info["hit_xyz_m"]))
                        env.log("probe_complete", attempt=i, **info)
                        if done or truncated:
                            break
                    env.phase = "Episode complete"
                    env.log("episode_complete", first_contact_step=env.first_contact_step,
                            contacts=len(env.hit_points), arm_object_contacts=env.arm_object_contacts,
                            guarded_physics_steps=env.guard_committed)
                    env.idle(1.5)
        except NextTarget:
            continue
        except ClosedViewer:
            break


if __name__ == "__main__":
    main()
