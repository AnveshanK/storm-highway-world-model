import os
# on a headless server SDL's "dummy" driver renders black frames; "offscreen" renders correctly
if not os.environ.get("DISPLAY") and os.environ.get("SDL_VIDEODRIVER", "dummy") == "dummy":
    os.environ["SDL_VIDEODRIVER"] = "offscreen"

import gymnasium
import highway_env  # noqa: F401  (registers highway-* envs)
import numpy as np
import cv2


# traffic presets used for the light -> dense shift experiment
TRAFFIC = {
    "light": dict(vehicles_count=10, vehicles_density=0.6),
    "medium": dict(vehicles_count=30, vehicles_density=1.3),
    "dense": dict(vehicles_count=50, vehicles_density=2.2),
}


class HighwayPixelEnv(gymnasium.Wrapper):
    '''
    highway-env with an ego-centred RGB view, resized to image_size x image_size,
    and the info keys STORM's train loop expects (life_loss, episode_frame_number).

    The traffic shift lives here so every method (STORM, its variants, DreamerV3) gets the same rule:
    once shift_step environment steps have been taken, the next episode starts in shift_traffic.
    If episode_log is a path, one CSV row is appended per finished episode.
    '''
    def __init__(self, image_size=64, traffic="light", seed=0, env_id="highway-fast-v0",
                 shift_step=-1, shift_traffic="dense", episode_log=None):
        config = {
            "lanes_count": 4,
            "screen_width": 128,
            "screen_height": 128,
            "scaling": 3.0,
            "centering_position": [0.35, 0.5],
            **TRAFFIC[traffic],
        }
        env = gymnasium.make(env_id, render_mode="rgb_array", config=config)
        super().__init__(env)
        self.image_size = image_size
        self.traffic = traffic
        self.seed = seed
        self.shift_step = shift_step
        self.shift_traffic = shift_traffic
        self.episode_log = episode_log
        self.episode_count = 0
        self.total_steps = 0
        self.steps = 0
        self.episode_return = 0.0
        self.observation_space = gymnasium.spaces.Box(0, 255, (image_size, image_size, 3), np.uint8)
        self.env.action_space.seed(seed)
        if episode_log is not None and not os.path.exists(episode_log):
            with open(episode_log, "w") as f:
                f.write("env_step,episode_return,episode_length,crashed,traffic\n")

    def _frame(self):
        frame = self.env.render()
        return cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

    def set_traffic(self, traffic):
        # takes effect at the next reset
        self.traffic = traffic
        self.env.unwrapped.configure(TRAFFIC[traffic])
        return traffic

    def reset(self, **kwargs):
        if self.shift_step > 0 and self.total_steps >= self.shift_step and self.traffic != self.shift_traffic:
            self.set_traffic(self.shift_traffic)
        kwargs["seed"] = self.seed + self.episode_count
        self.episode_count += 1
        self.steps = 0
        self.episode_return = 0.0
        _, info = self.env.reset(**kwargs)
        info["life_loss"] = False
        info["episode_frame_number"] = 0
        info["dense"] = self.traffic == "dense"
        frame = self._frame()
        if self.episode_count == 1 and frame.max() == 0:
            raise RuntimeError("highway-env rendered a blank frame; check SDL_VIDEODRIVER (use 'offscreen' on headless machines)")
        return frame, info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(int(action))
        self.steps += 1
        self.total_steps += 1
        self.episode_return += float(reward)
        info["life_loss"] = False
        info["episode_frame_number"] = self.steps * 4  # train.py divides by the Atari frameskip
        info["crashed"] = bool(info.get("crashed", False))
        info["dense"] = self.traffic == "dense"
        if (terminated or truncated) and self.episode_log is not None:
            with open(self.episode_log, "a") as f:
                f.write(f"{self.total_steps},{self.episode_return:.4f},{self.steps},{int(info['crashed'])},{self.traffic}\n")
        return self._frame(), float(reward), terminated, truncated, info
