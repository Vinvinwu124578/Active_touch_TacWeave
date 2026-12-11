import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from .env import ActiveTouchEnv, PROBES


class ActiveTouchTests(unittest.TestCase):
    def test_gym_interface(self):
        check_env(ActiveTouchEnv(budget=4), skip_render_check=True)

    def test_fixed_body_and_episode_budget(self):
        env = ActiveTouchEnv(budget=2)
        obs, info = env.reset(seed=9, options={"shape": "box", "mobile": False})
        self.assertFalse(info)
        self.assertFalse(obs["map"].any())
        obs, _, terminated, truncated, d = env.step(24)
        self.assertTrue(d["contact"])
        self.assertEqual(d["sim_displacement_m"], 0)
        self.assertFalse(terminated or truncated)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(obs["map"][1].any())
        self.assertEqual(int(obs["attempted"].sum()), 1)
        self.assertTrue(env.step(26)[3])

    def test_misses_are_not_surfaces(self):
        env = ActiveTouchEnv(budget=4)
        env.reset(seed=82, options={"shape": "sphere", "mobile": False})
        for i in range(16, 24):
            env.reset(seed=82, options={"shape": "sphere", "mobile": False})
            obs, _, _, _, d = env.step(i)
            if not d["contact"]:
                self.assertTrue(obs["map"][0].any())
                self.assertFalse(obs["map"][1].any())
                return
        self.fail("Expected at least one bounded probe to miss")

    def test_mobile_contact_causes_motion(self):
        env = ActiveTouchEnv(budget=8)
        env.reset(seed=9, options={"shape": "sphere", "mobile": True})
        result = []
        for i in (0,4,2,6,1,3):
            _, _, done, timed_out, info = env.step(i)
            result.append(info)
            if done or timed_out:
                break
        self.assertTrue(any(d["contact"] for d in result))
        self.assertGreater(max(d["sim_displacement_m"] for d in result), .001)

    def test_seed_reproduces_the_same_observation(self):
        env = ActiveTouchEnv(budget=4)
        data = []
        for _ in range(2):
            env.reset(seed=16, options={"mobile": True})
            data.append(env.step(len(PROBES)-1))
        for k in env.observation_space:
            np.testing.assert_allclose(data[0][0][k],data[1][0][k])
        self.assertEqual(data[0][1:],data[1][1:])


if __name__ == "__main__":
    unittest.main()
