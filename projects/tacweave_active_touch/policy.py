"""Select an untried probe using the PPO policy's observation-only scores."""
from __future__ import annotations

from gymnasium.spaces.utils import flatten, flatten_space
import numpy as np


def choose_untried(scores, attempted):
    scores = np.asarray(scores)
    available = np.flatnonzero(np.asarray(attempted) == 0)
    if not len(available):
        raise ValueError("No untried probes remaining")
    return int(available[np.argmax(scores[available])])


class PPOProbePolicy:
    def __init__(self, model, observation_space, action_space):
        if (model.observation_space != flatten_space(observation_space)
                or model.action_space != action_space):
            raise ValueError("PPO checkpoint does not match the active-touch observation/action spaces")
        self.model = model
        self.observation_space = observation_space

    @classmethod
    def load(cls, path, observation_space, action_space):
        from stable_baselines3 import PPO

        return cls(PPO.load(path, device="cpu"), observation_space, action_space)

    def scores(self, observation):
        import torch

        features = flatten(self.observation_space, observation)
        policy = self.model.policy
        policy.set_training_mode(False)
        with torch.inference_mode():
            tensor, _ = policy.obs_to_tensor(features)
            return policy.get_distribution(tensor).distribution.logits[0].cpu().numpy()

    def choose(self, observation):
        return choose_untried(self.scores(observation), observation["attempted"])
