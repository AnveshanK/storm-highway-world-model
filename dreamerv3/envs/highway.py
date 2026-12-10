import pathlib
import sys

import gymnasium as gym
import numpy as np

# reuse the exact environment STORM is trained on (same frames, actions, reward and traffic shift)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from highway_wrapper import HighwayPixelEnv  # noqa: E402


class Highway(gym.Env):
    '''
    DreamerV3 interface (dict observation with is_first / is_terminal, 4-tuple step) around HighwayPixelEnv
    '''
    metadata = {}

    def __init__(self, task, size=(64, 64), seed=0, traffic="light", shift_step=-1, shift_traffic="dense", episode_log=None):
        assert size[0] == size[1]
        env_id = {"fast": "highway-fast-v0", "normal": "highway-v0"}[task]
        self._env = HighwayPixelEnv(image_size=size[0], traffic=traffic, seed=seed, env_id=env_id,
                                    shift_step=shift_step, shift_traffic=shift_traffic, episode_log=episode_log)
        self._size = size
        self.reward_range = [-np.inf, np.inf]

    @property
    def observation_space(self):
        return gym.spaces.Dict({"image": gym.spaces.Box(0, 255, self._size + (3,), np.uint8)})

    @property
    def action_space(self):
        space = gym.spaces.Discrete(self._env.action_space.n)
        space.discrete = True
        return space

    def reset(self):
        image, _ = self._env.reset()
        return {"image": image, "is_first": True, "is_terminal": False}

    def step(self, action):
        if np.ndim(action) >= 1:
            action = int(np.argmax(action))
        image, reward, terminated, truncated, info = self._env.step(action)
        obs = {"image": image, "is_first": False, "is_terminal": bool(terminated)}
        return obs, reward, bool(terminated or truncated), info

    def close(self):
        return self._env.close()
