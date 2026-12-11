"""Constant metric workspace and simulated TacTip camera feedback without force readout."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from .config import (IMAGE, MIN_ACTIVE_PIXELS, MIN_CONTACT_FRAMES, MIN_VISIBLE_M,
                     OPTICAL_DEPTH_M, OPTICAL_STRIDE)
from .shapenet_search import ShapeNetEnv


class DepthTactileCamera:
    """Ray-depth difference relative to the unloaded TacTip collision skin."""
    def __init__(self, env):
        self.env = env
        model, data = env.model, env.data
        self.camera = model.camera("tactip_internal_camera").id
        f = np.tan(np.deg2rad(model.cam_fovy[self.camera]) / 2.)
        u = (np.arange(IMAGE) + .5) * (2 * f / IMAGE) - f
        x, y = np.meshgrid(u, -u)
        self.rays = np.column_stack([x.ravel(), y.ravel(), -np.ones(IMAGE * IMAGE)])
        self.rays /= np.linalg.norm(self.rays, axis=1)[:, None]
        self.select = np.zeros(6, dtype=np.uint8)
        self.select[4] = 1
        for geom in env.target_geoms:
            model.geom_group[geom] = 4
        select_reference = np.zeros(6, dtype=np.uint8)
        select_reference[5] = 1
        group = int(model.geom_group[env.tip])
        model.geom_group[env.tip] = 5
        self.depth = np.full(IMAGE * IMAGE, -1.)
        ids = np.empty(1, dtype=np.int32)
        origin, rays = self._camera_rays()
        try:
            for i, ray in enumerate(rays):
                dist = mj.mj_ray(model, data, origin + .12 * ray, -ray,
                                 select_reference, 1, -1, ids)
                if ids[0] == env.tip and 0 < dist < .12:
                    self.depth[i] = .12 - dist
        finally:
            model.geom_group[env.tip] = group
        if np.count_nonzero(self.depth > 0) < 30:
            raise RuntimeError("Could not calibrate the unloaded TacTip image")
        self.ids = np.empty(IMAGE * IMAGE, dtype=np.int32)
        self.ranges = np.empty(IMAGE * IMAGE)

    def _camera_rays(self):
        data = self.env.data
        mj.mj_kinematics(self.env.model, data)
        mj.mj_camlight(self.env.model, data)
        matrix = data.cam_xmat[self.camera].reshape(3, 3)
        return data.cam_xpos[self.camera].copy(), np.einsum("ij,kj->ik", self.rays, matrix)

    def capture(self):
        origin, rays = self._camera_rays()
        mj.mj_multiRay(self.env.model, self.env.data, origin, rays.ravel(), self.select,
                       1, -1, self.ids, self.ranges, None, len(rays), .12)
        delta = np.where((self.ranges > 0.) & (self.depth > 0.), self.depth - self.ranges, 0.)
        image = np.clip(np.rint(delta * (255. / OPTICAL_DEPTH_M)), 0., 255.).astype(np.uint8)
        active = image >= round(255. * MIN_VISIBLE_M / OPTICAL_DEPTH_M)
        estimate = None
        if np.count_nonzero(active) >= MIN_ACTIVE_PIXELS:
            weights = image[active].astype(float)
            depth = self.depth[active] - (weights / 255.) * OPTICAL_DEPTH_M
            estimate = origin + np.average(rays[active] * depth[:, None], axis=0, weights=weights)
        return image.reshape(IMAGE, IMAGE), estimate


class OpticalShapeNetEnv(ShapeNetEnv):
    def reset(self, *, seed=None, options=None):
        self.frames = np.zeros((2, IMAGE, IMAGE), dtype=np.uint8)
        self.camera_tick = -1
        self.image_estimate = None
        self.contact_streak = 0
        return super().reset(seed=seed, options=options)

    def _setup_robot(self):
        super()._setup_robot()
        self.tactile_camera = DepthTactileCamera(self)

    def _contact(self):
        tick = int(round(self.data.time / self.model.opt.timestep))
        if self.camera_tick < 0 or tick - self.camera_tick >= OPTICAL_STRIDE:
            image, estimate = self.tactile_camera.capture()
            self.frames[0] = self.frames[1]
            self.frames[1] = image
            self.camera_tick = tick
            self.contact_streak = self.contact_streak + 1 if estimate is not None else 0
            self.image_estimate = estimate if self.contact_streak >= MIN_CONTACT_FRAMES else None
        return self.image_estimate, self._forbidden_contact()

    def step(self, action):
        self.frames.fill(0)
        self.camera_tick = -1
        self.contact_streak = 0
        self.image_estimate = None
        obs, reward, done, truncated, info = super().step(action)
        info.update(optical_contact_pixels=int(np.count_nonzero(self.frames[-1])),
                    contact_source="simulated_tactile_depth_frames")
        return obs, reward, done, truncated, info
