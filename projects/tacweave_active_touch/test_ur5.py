import unittest

from gymnasium.utils.env_checker import check_env
import numpy as np

from .ur5 import UR5ActiveTouchEnv


class UR5Tests(unittest.TestCase):
    def env(self, mobile=False):
        env = UR5ActiveTouchEnv(budget=4)
        env.reset(seed=9, options={"shape": "box", "mobile": mobile})
        return env

    def test_observation_interface(self):
        check_env(UR5ActiveTouchEnv(budget=4), skip_render_check=True)

    def test_ppo_selects_using_scores_without_repeating_probes(self):
        from .policy import choose_untried

        attempted = np.array([0, 1, 0, 0])
        self.assertEqual(choose_untried([.1, .9, .6, .2], attempted), 2)
        self.assertEqual(choose_untried([.7, .9, .6, .2], attempted), 0)
        with self.assertRaises(ValueError):
            choose_untried([.1, .9, .6, .2], np.ones(4))

    def test_live_targets_vary_but_initial_observation_does_not(self):
        from .live import LiveEnv

        env = LiveEnv(speed=1., log=None)
        expected_obs, _ = env.new_episode(seed=9)
        types, sizes, poses, rotations = set(), set(), set(), set()
        for i in range(8):
            if i:
                obs, info = env.new_episode()
                self.assertEqual(info, {})
                self.assertEqual(obs.keys(), {"map", "tactile", "state", "attempted"})
                for key in obs:
                    np.testing.assert_allclose(obs[key], expected_obs[key], atol=1e-7)
            types.add(int(env.model.geom_type[env.target]))
            sizes.add(tuple(env.model.geom_size[env.target]))
            poses.add(tuple(env.data.xpos[env.body]))
            rotations.add(tuple(env.data.xquat[env.body]))
        for samples in (types, sizes, poses, rotations):
            self.assertGreater(len(samples), 1)

    def test_joint_loop_and_top_contact(self):
        env = self.env()
        self.assertEqual((env.model.nu,env.model.nmocap),(6,0))
        self.assertFalse(env._pairs())
        obs, _, done, timeout, info = env.step(24)
        self.assertTrue(info["contact"])
        self.assertGreater(info["ur5_joint_motion_rad"],.05)
        self.assertLess(info["ur5_park_error_m"],.012)
        self.assertFalse(done or timeout)
        self.assertTrue(obs["map"][1].any())
        self.assertEqual(info["sim_displacement_m"],0)

    def test_side_contact(self):
        env = self.env()
        d=env.step(12)[-1]
        self.assertTrue(d["contact"],d)
        self.assertFalse(d["retreat_failed"])
        self.assertLess(abs(d["hit_xyz_m"][2]-.055),.02)

    def test_low_blocked_attempt_is_not_a_contact(self):
        env = self.env()
        obs, _, _, _, d = env.step(2)
        self.assertTrue(d["blocked"],d)
        self.assertFalse(d["contact"])
        self.assertFalse(obs["map"][1].any())
        self.assertFalse(d["retreat_failed"])

    def test_free_body_shifts_on_side_contact(self):
        env = self.env(mobile=True)
        d=env.step(12)[-1]
        self.assertTrue(d["contact"],d)
        self.assertTrue(np.isfinite(d["peak_contact_force"]))
        self.assertGreater(d["sim_displacement_m"],.0001)


if __name__=="__main__":
    unittest.main()
