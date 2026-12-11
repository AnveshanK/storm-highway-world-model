# STORM on Highway Driving: Transformer World Models under a Traffic Shift

Course project (Reinforcement Learning) built on **STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning** (Zhang et al., NeurIPS 2023, [arXiv:2310.09615](https://arxiv.org/abs/2310.09615)).

We apply STORM to **autonomous highway driving from pixels** ([highway-env](https://github.com/Farama-Foundation/HighwayEnv)), where traffic switches from **light (10 cars)** to **dense (50 cars)** halfway through training, and compare it with **DreamerV3** and with a **GRU version of STORM**. As an ablation we add a **dynamics-head ensemble** that measures the uncertainty of the world model's imagination.

**Team:** Anveshan Khanna · Krishna Shukla · Ramneek Uttam · Sahil Nain

---

## Credits and licences

- **STORM**: this repository was created from a clone of the authors' official repository, [github.com/weipu-zhang/STORM](https://github.com/weipu-zhang/STORM) (commit `e8be598`), with its full commit history preserved. Everything after `e8be598` is our work (see `git diff e8be598`). All credit for the original method and code goes to Weipu Zhang, Gang Wang, Jian Sun, Yetian Yuan and Gao Huang. The upstream repository does not specify a licence; their code is included here for academic, non-commercial use with attribution.
- **DreamerV3 baseline**: `dreamerv3/` is [dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) by NM512, a PyTorch reimplementation of DreamerV3 (Hafner et al., 2023), under the MIT licence (see `dreamerv3/LICENSE`). We only added a highway-env adapter and config.
- **highway-env** by the Farama Foundation (MIT), used as an installed package.

## What we added

| Change | Files |
|---|---|
| Highway-env pixel environment (64×64 RGB, 5 meta-actions) with a light → dense traffic shift and per-episode logging, shared by every method | `highway_wrapper.py`, `dreamerv3/envs/highway.py` |
| **Ablation: ensemble of K = 5 dynamics heads.** Disagreement u = mean KL(p_k ‖ p̄) measures uncertainty; imagined reward is lowered by α·max(0, u/ū − 1) | `sub_models/world_models.py`, `config_files/highway_ens.yaml` |
| **STORM with GRU**: identical STORM with only the Transformer replaced by a GRU (isolates the sequence model) | `sub_models/gru_model.py`, `config_files/highway_gru.yaml` |
| Training on highway-env, traffic-shift schedule, logging of real prediction error and uncertainty | `train.py`, `utils.py` |
| One-command launcher for the 4 runs (creates a venv, picks the right CUDA build) | `run.sh` |
| Environment setup, and a launcher that trains all experiments in parallel on the available GPUs | `scripts/setup_env.sh`, `scripts/run_all.sh` |
| Inference / evaluation of all 4 agents on unseen traffic, and the report figures | `evaluation/` |
| Side-by-side demo video of trained agents (recorded episodes + video scripts) | `evaluation/make_demo_v2.py`, `evaluation/video_clips/`, `evaluation/demo/` |

### Where the ablation is implemented (changes to the STORM code)

The ensemble is switched on by `NumDynHeads: 5` and `UncPenalty: 0.1` in `config_files/highway_ens.yaml`; with `NumDynHeads: 1` the code is the original STORM. Run `git diff e8be598 -- sub_models/world_models.py train.py` to see every changed line.

| What | Where |
|---|---|
| K dynamics (prior) heads instead of one, each a separate linear layer on the Transformer output | `sub_models/world_models.py`: `DistHead.__init__` (`self.prior_heads`) and `DistHead.forward_prior_all` |
| Ensemble prediction = mean of the heads' probabilities | `DistHead.forward_prior`, and in `WorldModel.calc_last_dist_feat` / `predict_next` / `update` |
| Uncertainty u = mean over heads of KL(p_k ‖ p̄) | `DistHead.disagreement` |
| Each head trained with its own dynamics loss (averaged) | `WorldModel.update` (`dyn_losses`) |
| Uncertainty recorded at every imagined step | `WorldModel.imagine_data` (`self.unc_buffer`) |
| Pessimism: imagined reward r̂ − α·max(0, u/ū − 1), with ū a running mean | end of `WorldModel.imagine_data` (`unc_running_mean`, `unc_penalty`) |
| Config options passed to the world model | `train.py` (`num_dyn_heads`, `unc_penalty`, `unc_truncate`) |
| Uncertainty and real prediction error logged at every real step (for the 3.5× plot) | `train.py` (`real_log`) → `results/run2-ens/real_step_log.npz` |

## The 4 runs

Same budget for every run: **102,000 real environment steps**, one world-model update and one actor-critic update per real step, no demonstrations, light traffic until step 50,000 and dense traffic afterwards.

| Command | Run | Method | GPU used · time |
|---|---|---|---|
| `./run.sh run1` | run1-base | STORM (Transformer) | RTX 5060 Ti · 7.2 h |
| `./run.sh run2` | run2-ens | STORM + 5-head ensemble (our ablation) | RTX 5090 · 4.5 h |
| `./run.sh run3` | run3-gru | STORM with GRU | RTX 5090 · 4.1 h |
| `./run.sh run4` | run4-dreamer | DreamerV3 (dreamerv3-torch) | RTX 5090 · 5.3 h |

`./run.sh runN test` does a 5–10 minute check first. The first call creates `.venv` and installs everything (needs an NVIDIA GPU, Python ≥ 3.10 and internet). Outputs go to `runs/<run>/` (episode log, TensorBoard, DreamerV3 checkpoints), `ckpt/<run>/` (STORM checkpoints every 10k steps) and `logs/`. A `results_<run>.tar.gz` is packed at the end, so runs can be done on different machines and extracted into this folder afterwards.

## Trained checkpoints

`checkpoints/` holds the trained models of all 4 runs that the evaluation uses: the end of the light-traffic phase (50k steps) and the final model (100k steps). Total size about 600 MB.

```
checkpoints/ckpt/run1-base/   world_model_{50000,100000}.pth, agent_{50000,100000}.pth   STORM
checkpoints/ckpt/run2-ens/    same files                                                 STORM + ensemble
checkpoints/ckpt/run3-gru/    same files                                                 STORM with GRU
checkpoints/runs/run4-dreamer/ ckpt_{50000,100000}.pt                                    DreamerV3
checkpoints/SHA256SUMS        file hashes (check with: cd checkpoints && sha256sum -c SHA256SUMS)
```

The other checkpoints saved during training (every 10k steps) are not included, to keep the repository small.

## Inference (evaluation of trained agents)

Frozen checkpoints drive unseen traffic layouts (seeds never used in training), identical for every method. Each agent takes its most likely action and acts on the encoding of the frame it currently observes. Without training anything, the commands below use `checkpoints/`; after your own training they use your `ckpt/` and `runs/` (or pass `--results <folder>`).

```bash
source .venv/bin/activate        # created by ./run.sh or scripts/setup_env.sh (conda activate storm if setup_env.sh used conda)
# end of the light-traffic phase
python evaluation/eval_policies.py --greedy --act_on posterior --step 50000  --traffic light --episodes 300
# final checkpoints in dense traffic
python evaluation/eval_policies.py --greedy --act_on posterior --step 100000 --traffic dense --episodes 300
```

**Decision rule.** The original STORM code chooses each action from the world model's prediction of the current frame (`--act_on prior`, the default). DreamerV3 encodes the frame it actually observes. For a like-for-like comparison we evaluate every agent on the observed frame (`--act_on posterior`). Training is unchanged.

Results are written to `evaluation/results/` (one JSON per method with return, length, crash and mean speed per episode). Our results are in `evaluation/results_300/`. GPU computation is not bit-exact between runs, so a re-run can differ in individual episodes; the averages over 300 episodes agree within normal variation.

## Results

**300 unseen episodes per method** (light: 50k checkpoint, dense: final checkpoint):

| Method | Light: return ↑ | Light: crash % ↓ | Dense: return ↑ | Dense: crash % ↓ |
|---|---|---|---|---|
| **STORM** | **29.0** | **4.0%** | 10.6 | 81.0% |
| STORM + ensemble (ours) | 28.6 | 5.0% | **10.9** | **77.0%** |
| STORM with GRU | 28.1 | 7.3% | 9.4 | 83.7% |
| DreamerV3 | 26.0 | 5.7% | 10.5 | 79.7% |

**World-model quality** (one-step prediction error KL(real latent ‖ predicted) during training, lower is better): Transformer vs GRU is 13.6 vs 18.2 in light traffic and 33 vs 43 in dense traffic. The ensemble's disagreement rises **3.5×** when traffic switches from light to dense.

![training return](evaluation/figures/learning_return.png)
![prediction error](evaluation/figures/prediction_error.png)
![ensemble uncertainty](evaluation/figures/uncertainty.png)

Regenerate the figures from the training logs in `results/`:

```bash
python evaluation/make_plots.py
```

## Demo video

`evaluation/demo/storm_highway_demo.mp4` (66 s) shows trained agents side by side on the same unseen traffic: STORM vs STORM with GRU (light), STORM vs DreamerV3 (light), and STORM vs STORM + ensemble (dense). The frames are in `evaluation/video_clips/` and were recorded with:

```bash
python evaluation/eval_policies.py --greedy --act_on posterior --methods storm gru dreamer --episodes 60 --keep_frames 60 --step 50000 --traffic light --out evaluation/video_clips/out_video
python evaluation/eval_policies.py --greedy --act_on posterior --methods storm ens --episodes 60 --keep_frames 60 --step 100000 --traffic dense --out evaluation/video_clips/out_video
python evaluation/eval_policies.py --greedy --act_on posterior --methods storm gru --episodes 200 --keep_frames 200 --step 50000 --traffic light --out evaluation/video_clips/out_video_gru
```
 Each segment card shows that pair's 300-episode result; the episodes shown were chosen to illustrate it. The committed clips are the recordings used in the video. To rebuild the video:

```bash
python evaluation/make_demo_v2.py
```

## Repository layout

```
train.py, agents.py, utils.py, replay_buffer.py, env_wrapper.py   STORM training (upstream + our changes)
sub_models/        world model, Transformer, GRU variant, ensemble heads, losses
highway_wrapper.py highway-env pixel environment + traffic shift
config_files/      highway_base / highway_ens / highway_gru
dreamerv3/         dreamerv3-torch baseline (MIT) + highway adapter
run.sh             launcher for run1..run4
scripts/           environment setup and parallel launcher for all experiments
evaluation/        inference (eval_policies.py), plots (make_plots.py), figures, 300-episode results,
                   demo video (make_demo_v2.py, video_clips/, demo/)
results/           per-run training logs (episodes.csv, real_step_log.npz, DreamerV3 metrics.jsonl)
checkpoints/       trained 50k and 100k models of the 4 runs (used by the evaluation)
```

## Citation

```bibtex
@inproceedings{zhang2023storm,
  title     = {{STORM}: Efficient Stochastic Transformer based World Models for Reinforcement Learning},
  author    = {Zhang, Weipu and Wang, Gang and Sun, Jian and Yuan, Yetian and Huang, Gao},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  year      = {2023}
}
```
