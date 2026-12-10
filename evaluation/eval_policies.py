'''
Evaluate trained checkpoints of all four runs on the SAME fixed, unseen highway-env seeds and save
per-episode stats (+ rendered frames for the demo video).

Each method uses its own native evaluation protocol:
  STORM variants: action sampled from the policy, context carried across episodes (as in train.py/eval.py)
  DreamerV3:      actor mode (its eval mode), recurrent state reset at the start of each episode

usage (from the repository root, after training or after extracting the results archives here):
  python evaluation/eval_policies.py --greedy --act_on posterior --step 50000 --traffic light --episodes 300
Checkpoints are read from ckpt/<run>/ (STORM variants) and runs/run4-dreamer/ (DreamerV3).
'''
import argparse
import json
import os
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from collections import deque
from einops import rearrange

from highway_wrapper import HighwayPixelEnv

EVAL_SEED = 100000  # training used seeds 1 .. ~10k (seed + episode index), so these layouts are unseen

RUNS = {
    "storm":  ("run1-base", "highway_base.yaml"),
    "ens":    ("run2-ens", "highway_ens.yaml"),
    "gru":    ("run3-gru", "highway_gru.yaml"),
    "dreamer": ("run4-dreamer", None),
}


class RecordingEnv(HighwayPixelEnv):
    '''keeps the full 128x128 render of every step (the agent still sees the 64x64 resize)'''
    def _frame(self):
        import cv2
        full = self.env.render()
        self.last_full = full
        return cv2.resize(full, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)


def run_episodes(env, act_fn, reset_fn, n, keep_frames):
    stats, frames = [], []
    for ep in range(n):
        obs, info = env.reset()
        reset_fn()
        ep_frames = [env.last_full.copy()] if ep < keep_frames else None
        ep_info = [(0.0, 0.0, float(env.env.unwrapped.vehicle.speed))]
        ret, length, done, crashed, speeds = 0.0, 0, False, False, []
        while not done:
            action = act_fn(obs)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            length += 1
            done = term or trunc
            crashed = bool(info["crashed"])
            speeds.append(float(info["speed"]))
            ep_info.append((r, ret, float(info["speed"])))
            if ep_frames is not None:
                ep_frames.append(env.last_full.copy())
        stats.append({"seed": EVAL_SEED + ep, "return": ret, "length": length, "crashed": crashed,
                      "mean_speed": float(np.mean(speeds))})
        if ep_frames is not None:
            frames.append((np.stack(ep_frames), np.array(ep_info, dtype=np.float32)))
    return stats, frames


def storm_policy(results, run_name, cfg_name, step, greedy=False, act_on="prior"):
    import train  # STORM builders
    from utils import load_config
    conf = load_config(str(ROOT / "config_files" / cfg_name))
    wm = train.build_world_model(conf, 5)
    agent = train.build_agent(conf, 5)
    ck = pathlib.Path(results) / "ckpt" / run_name
    wm.load_state_dict(torch.load(ck / f"world_model_{step}.pth", map_location="cuda"))
    agent.load_state_dict(torch.load(ck / f"agent_{step}.pth", map_location="cuda"))
    wm.eval(); agent.eval()
    ctx_obs, ctx_act = deque(maxlen=16), deque(maxlen=16)
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def act(obs):
        cur = rearrange(torch.Tensor(obs[None]).cuda(), "B H W C -> B 1 C H W") / 255
        if len(ctx_act) == 0:
            a = np.array([rng.integers(5)])
        else:
            latent = wm.encode_obs(torch.cat(list(ctx_obs), dim=1))
            acts = torch.Tensor(np.stack(list(ctx_act), axis=1)).cuda()
            prior, feat = wm.calc_last_dist_feat(latent, acts)
            if act_on == "posterior":
                # our modification: use the encoding of the frame actually observed now,
                # instead of the world model's prediction of it (original STORM)
                prior = wm.encode_obs(cur)
            a = agent.sample_as_env_action(torch.cat([prior, feat], dim=-1), greedy=greedy)
        ctx_obs.append(cur)
        ctx_act.append(a)
        return int(a[0])

    return act, (lambda: None)  # context is carried across episodes exactly like train.py


def dreamer_policy(results, step):
    sys.path.insert(0, str(ROOT / "dreamerv3"))
    os.chdir(ROOT / "dreamerv3")
    import ruamel.yaml as yaml
    import dreamer as D
    import tools
    from envs.highway import Highway
    configs = yaml.YAML(typ="safe", pure=True).load((ROOT / "dreamerv3" / "configs.yaml").read_text())
    conf = {}
    for name in ["defaults", "highway"]:
        for k, v in configs[name].items():
            if isinstance(v, dict) and k in conf:
                conf[k].update(v)
            else:
                conf[k] = v
    conf = types.SimpleNamespace(**conf)
    conf.compile = False
    conf.num_actions = 5
    conf.device = "cuda:0"
    env = Highway("fast")
    logger = tools.Logger(pathlib.Path("/tmp") / "dreamer_eval_logs", 0)
    agent = D.Dreamer(env.observation_space, env.action_space, conf, logger, None).to(conf.device)
    sd = torch.load(pathlib.Path(results) / "runs" / "run4-dreamer" / f"ckpt_{step}.pt",
                    map_location="cuda", weights_only=False)["agent_state_dict"]
    agent.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
    agent.eval()
    state = {"s": None, "first": True}

    @torch.no_grad()
    def act(obs):
        o = {"image": obs[None], "is_first": np.array([state["first"]]), "is_terminal": np.array([False])}
        out, state["s"] = agent._policy(o, state["s"], training=False)
        state["first"] = False
        return int(out["action"][0].argmax().item())

    def reset():
        state["s"], state["first"] = None, True

    return act, reset


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT), help="folder containing ckpt/ and runs/")
    p.add_argument("--step", type=int, default=50000)
    p.add_argument("--traffic", default="light")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--keep_frames", type=int, default=0, help="also save rendered frames of the first N episodes")
    p.add_argument("--methods", nargs="+", default=list(RUNS))
    p.add_argument("--out", default=str(ROOT / "evaluation" / "results"))
    p.add_argument("--act_on", default="prior", choices=["prior", "posterior"],
                   help="STORM: act on the predicted latent of the current frame (original) or on its real encoding")
    p.add_argument("--greedy", action="store_true", help="STORM variants take the most likely action (DreamerV3 always does in eval)")
    args = p.parse_args()
    args.results = os.path.abspath(args.results)
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)

    for m in args.methods:
        run_name, cfg = RUNS[m]
        act, reset = (dreamer_policy(args.results, args.step) if m == "dreamer"
                      else storm_policy(args.results, run_name, cfg, args.step, args.greedy, args.act_on))
        env = RecordingEnv(traffic=args.traffic, seed=EVAL_SEED)
        stats, frames = run_episodes(env, act, reset, args.episodes, args.keep_frames)
        env.close()
        tag = f"{m}_{args.traffic}_{args.step}"
        json.dump(stats, open(f"{args.out}/{tag}.json", "w"))
        if frames:
            np.savez_compressed(f"{args.out}/{tag}_frames.npz",
                                **{f"f{i}": f for i, (f, _) in enumerate(frames)},
                                **{f"i{i}": inf for i, (_, inf) in enumerate(frames)})
        print(f"{tag}: crash {100*np.mean([s['crashed'] for s in stats]):.0f}%  "
              f"speed {np.mean([s['mean_speed'] for s in stats]):.1f} m/s  "
              f"return {np.mean([s['return'] for s in stats]):.2f}  length {np.mean([s['length'] for s in stats]):.1f}",
              flush=True)
