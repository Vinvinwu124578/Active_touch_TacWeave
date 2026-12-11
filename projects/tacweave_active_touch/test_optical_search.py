import os
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from .config import IMAGE, MIN_SURFACE_Z_M, SHAPENET_LONG_SIDE_M, WORKSPACE_SIDE_M
from .evaluate import score_surface
from .optical_search import OpticalShapeNetEnv
from .search import N_SEARCH
from .ur5 import orientation


MANIFEST = os.environ.get("TACWEAVE_OPTICAL_MANIFEST")


@unittest.skipUnless(MANIFEST, "set TACWEAVE_OPTICAL_MANIFEST to a prepared local ShapeNet manifest")
class OpticalSearchTests(unittest.TestCase):
    def test_every_object_uses_same_metric_workspace(self):
        env = OpticalShapeNetEnv(MANIFEST, split="test")
        ref = None
        for i in range(len(env.assets)):
            obs, _ = env.reset(seed=9, options={"model_index": i})
            np.testing.assert_allclose(env.box_high - env.box_low, WORKSPACE_SIDE_M)
            np.testing.assert_allclose(env.box_low, [-.08, -.08, .0])
            self.assertEqual(obs["tactile"].shape, (2, IMAGE, IMAGE))
            self.assertFalse(obs["tactile"].any())
            if ref is None:
                ref = obs
            else:
                for key in obs:
                    np.testing.assert_allclose(obs[key], ref[key], atol=1e-8)

    def test_optical_contact_does_not_read_force(self):
        env = OpticalShapeNetEnv(MANIFEST, split="test")
        indices = [i for i, row in enumerate(env.assets) if row["category"] in ("camera", "bottle")]
        self.assertGreater(len(indices), 0)
        with patch("mujoco.mj_contactForce", side_effect=AssertionError("force feedback read")):
            for i in indices:
                env.reset(seed=9, options={"model_index": i})
                obs, _, _, _, info = env.step(N_SEARCH // 2)
                self.assertTrue(info["valid_contact"], info)
                self.assertGreater(obs["tactile"].max(), 0.)
                self.assertEqual(info["committed_arm_object_contacts"], 0)
                self.assertNotIn("peak_contact_force", info)

    def test_surface_scoring_uses_placed_object_not_workspace_center(self):
        env = OpticalShapeNetEnv(MANIFEST, split="test")
        for i in range(len(env.assets)):
            env.reset(seed=9, options={"model_index": i})
            points = score_surface(env)
            top = .001 + SHAPENET_LONG_SIDE_M * env.spec["unit_extent"][2]
            self.assertGreater(len(points), 0)
            self.assertGreaterEqual(float(points[:, 2].min()), MIN_SURFACE_Z_M)
            self.assertLessEqual(float(points[:, 2].max()), top + 1e-8)

    def test_colliding_pose_is_rejected_before_commit(self):
        env = OpticalShapeNetEnv(MANIFEST, split="test")
        q_bad = None
        for i, spec in enumerate(env.assets):
            if spec["category"] != "camera":
                continue
            env.reset(seed=9, options={"model_index": i})
            for axis in (np.array([1, 0, 0]), np.array([-1, 0, 0]),
                         np.array([0, 1, 0]), np.array([0, -1, 0])):
                for roll in (0., np.pi/2, -np.pi/2, np.pi):
                    q = env._ik(env.data.xpos[env.body] + .055*axis,
                                orientation(axis, roll), env.q_cmd, 160)
                    if q is None:
                        continue
                    scratch = env.planner_data
                    scratch.qpos[:] = env.data.qpos
                    scratch.qpos[env.q_indices] = q
                    mj.mj_fwdPosition(env.model, scratch)
                    if env._number_of_body_contacts(scratch):
                        q_bad = q
                        break
                if q_bad is not None:
                    break
            if q_bad is not None:
                break
        self.assertIsNotNone(q_bad, "Expected a colliding fixture in the held-out camera scene")
        env._begin_probe([0, 0, -1])
        stamp, qpos = float(env.data.time), env.data.qpos.copy()
        self.assertTrue(env._segment(q_bad, 1., None))
        self.assertEqual(env.failure, "preflight_arm_clearance")
        self.assertEqual(env.data.time, stamp)
        np.testing.assert_equal(env.data.qpos, qpos)
        self.assertEqual(env.arm_object_contacts, 0)


if __name__ == "__main__":
    unittest.main()
