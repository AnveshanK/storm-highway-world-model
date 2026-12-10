import gymnasium
import argparse
from tensorboardX import SummaryWriter
import cv2
import numpy as np
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from tqdm import tqdm
import copy
import colorama
import random
import json
import shutil
import pickle
import os

from utils import seed_np_torch, Logger, load_config
from replay_buffer import ReplayBuffer
import env_wrapper
import agents
from sub_models.functions_losses import symexp
from sub_models.world_models import WorldModel, MSELoss


def build_single_env(env_name, image_size, seed, traffic="light", shift_step=-1, shift_traffic="dense", episode_log=None):
    if env_name.startswith("highway"):
        from highway_wrapper import HighwayPixelEnv
        return HighwayPixelEnv(image_size=image_size, traffic=traffic, seed=seed, env_id=env_name,
                               shift_step=shift_step, shift_traffic=shift_traffic, episode_log=episode_log)
    env = gymnasium.make(env_name, full_action_space=False, render_mode="rgb_array", frameskip=1)
    env = env_wrapper.SeedEnvWrapper(env, seed=seed)
    env = env_wrapper.MaxLast2FrameSkipWrapper(env, skip=4)
    env = gymnasium.wrappers.ResizeObservation(env, shape=image_size)
    env = env_wrapper.LifeLossInfo(env)
    return env


def build_vec_env(env_name, image_size, num_envs, seed, traffic="light", shift_step=-1, shift_traffic="dense", episode_log=None):
    # lambda pitfall refs to: https://python.plainenglish.io/python-pitfalls-with-variable-capture-dcfc113f39b7
    assert num_envs == 1 or shift_step < 0, "the per-env traffic shift assumes a single env"
    def lambda_generator(env_name, image_size):
        return lambda: build_single_env(env_name, image_size, seed, traffic, shift_step, shift_traffic, episode_log)
    env_fns = []
    env_fns = [lambda_generator(env_name, image_size) for i in range(num_envs)]
    # gymnasium>=1.0 defaults to NEXT_STEP autoreset, which ignores the action after a done and
    # would put a fake transition in the replay buffer; SAME_STEP matches the gym 0.26 behaviour STORM was written for
    vec_env = gymnasium.vector.AsyncVectorEnv(env_fns=env_fns, autoreset_mode=gymnasium.vector.AutoresetMode.SAME_STEP)
    return vec_env


def train_world_model_step(replay_buffer: ReplayBuffer, world_model: WorldModel, batch_size, demonstration_batch_size, batch_length, logger):
    obs, action, reward, termination = replay_buffer.sample(batch_size, demonstration_batch_size, batch_length)
    world_model.update(obs, action, reward, termination, logger=logger)


@torch.no_grad()
def world_model_imagine_data(replay_buffer: ReplayBuffer,
                             world_model: WorldModel, agent: agents.ActorCriticAgent,
                             imagine_batch_size, imagine_demonstration_batch_size,
                             imagine_context_length, imagine_batch_length,
                             log_video, logger):
    '''
    Sample context from replay buffer, then imagine data with world model and agent
    '''
    world_model.eval()
    agent.eval()

    sample_obs, sample_action, sample_reward, sample_termination = replay_buffer.sample(
        imagine_batch_size, imagine_demonstration_batch_size, imagine_context_length)
    latent, action, reward_hat, termination_hat = world_model.imagine_data(
        agent, sample_obs, sample_action,
        imagine_batch_size=imagine_batch_size+imagine_demonstration_batch_size,
        imagine_batch_length=imagine_batch_length,
        log_video=log_video,
        logger=logger
    )
    return latent, action, None, None, reward_hat, termination_hat


def joint_train_world_model_agent(env_name, max_steps, num_envs, image_size,
                                  replay_buffer: ReplayBuffer,
                                  world_model: WorldModel, agent: agents.ActorCriticAgent,
                                  train_dynamics_every_steps, train_agent_every_steps,
                                  batch_size, demonstration_batch_size, batch_length,
                                  imagine_batch_size, imagine_demonstration_batch_size,
                                  imagine_context_length, imagine_batch_length,
                                  save_every_steps, seed, logger):
    # create ckpt dir
    os.makedirs(f"ckpt/{args.n}", exist_ok=True)

    # build vec env, not useful in the Atari100k setting
    # but when the max_steps is large, you can use parallel envs to speed up
    vec_env = build_vec_env(env_name, image_size, num_envs=num_envs, seed=seed, traffic=args.traffic,
                            shift_step=args.shift_step, shift_traffic=args.shift_traffic,
                            episode_log=f"runs/{args.n}/episodes.csv")
    print("Current env: " + colorama.Fore.YELLOW + f"{env_name}" + colorama.Style.RESET_ALL)

    # reset envs and variables
    sum_reward = np.zeros(num_envs)
    episode_steps = np.zeros(num_envs, dtype=np.int64)
    current_obs, current_info = vec_env.reset()
    context_obs = deque(maxlen=16)
    context_action = deque(maxlen=16)
    # per real env step: ensemble disagreement u_t and the actual one-step prediction error
    # KL(posterior(o_t) || prior(z_t | history)), for the calibration / traffic-shift analysis
    real_log = {"step": [], "uncertainty": [], "pred_error": [], "dense": [], "crashed": [], "reward": []}
    step_unc, step_err = np.full(num_envs, np.nan), np.full(num_envs, np.nan)

    # sample and train
    for total_steps in tqdm(range(max_steps//num_envs)):
        if args.shift_step > 0 and total_steps*num_envs == args.shift_step:
            print(colorama.Fore.MAGENTA + f"Traffic shift -> {args.shift_traffic} at step {total_steps*num_envs} (from next episode)" + colorama.Style.RESET_ALL)
        # sample part >>>
        if replay_buffer.ready():
            world_model.eval()
            agent.eval()
            with torch.no_grad():
                if len(context_action) == 0:
                    action = vec_env.action_space.sample()
                else:
                    context_latent = world_model.encode_obs(torch.cat(list(context_obs), dim=1))
                    model_context_action = np.stack(list(context_action), axis=1)
                    model_context_action = torch.Tensor(model_context_action).cuda()
                    prior_flattened_sample, last_dist_feat, step_unc_t, prior_logits = world_model.calc_last_dist_feat(
                        context_latent, model_context_action, return_extra=True)
                    # prior_logits predict z_t of the frame current_obs, compare with its posterior
                    post_logits = world_model.encode_obs_logits(rearrange(torch.Tensor(current_obs).cuda(), "B H W C -> B 1 C H W")/255)
                    log_q = F.log_softmax(post_logits.float(), dim=-1)
                    log_p = F.log_softmax(prior_logits.float(), dim=-1)
                    step_err = (log_q.exp()*(log_q-log_p)).sum(dim=(-1, -2))[:, 0].cpu().numpy()
                    step_unc = step_unc_t[:, 0].float().cpu().numpy()
                    action = agent.sample_as_env_action(
                        torch.cat([prior_flattened_sample, last_dist_feat], dim=-1),
                        greedy=False
                    )

            context_obs.append(rearrange(torch.Tensor(current_obs).cuda(), "B H W C -> B 1 C H W")/255)
            context_action.append(action)
        else:
            action = vec_env.action_space.sample()

        obs, reward, done, truncated, info = vec_env.step(action)
        replay_buffer.append(current_obs, action, reward, np.logical_or(done, info["life_loss"]))

        done_flag = np.logical_or(done, truncated)
        for i in range(num_envs):
            real_log["step"].append(total_steps*num_envs+i)
            real_log["uncertainty"].append(step_unc[i])
            real_log["pred_error"].append(step_err[i])
            real_log["dense"].append(bool(info["dense"][i]))
            real_log["crashed"].append(bool(done[i]))
            real_log["reward"].append(float(reward[i]))
        step_unc, step_err = np.full(num_envs, np.nan), np.full(num_envs, np.nan)
        sum_reward += reward * done_flag  # include the last step's reward in the logged return
        if done_flag.any():
            for i in range(num_envs):
                if done_flag[i]:
                    logger.log(f"sample/{env_name}_reward", sum_reward[i])
                    logger.log(f"sample/{env_name}_episode_steps", episode_steps[i]+1)
                    if env_name.startswith("highway"):
                        logger.log(f"sample/{env_name}_crashed", float(done[i]))
                    logger.log("replay_buffer/length", len(replay_buffer))
                    sum_reward[i] = 0
                    episode_steps[i] = -1

        # update current_obs, current_info and sum_reward
        sum_reward += reward * (~done_flag)
        episode_steps += 1
        current_obs = obs
        current_info = info
        # <<< sample part

        # train world model part >>>
        if replay_buffer.ready() and total_steps % (train_dynamics_every_steps//num_envs) == 0:
            train_world_model_step(
                replay_buffer=replay_buffer,
                world_model=world_model,
                batch_size=batch_size,
                demonstration_batch_size=demonstration_batch_size,
                batch_length=batch_length,
                logger=logger
            )
        # <<< train world model part

        # train agent part >>>
        if replay_buffer.ready() and total_steps % (train_agent_every_steps//num_envs) == 0 and total_steps*num_envs >= 0:
            if total_steps % (save_every_steps//num_envs) == 0:
                log_video = True
            else:
                log_video = False

            imagine_latent, agent_action, agent_logprob, agent_value, imagine_reward, imagine_termination = world_model_imagine_data(
                replay_buffer=replay_buffer,
                world_model=world_model,
                agent=agent,
                imagine_batch_size=imagine_batch_size,
                imagine_demonstration_batch_size=imagine_demonstration_batch_size,
                imagine_context_length=imagine_context_length,
                imagine_batch_length=imagine_batch_length,
                log_video=log_video,
                logger=logger
            )

            agent.update(
                latent=imagine_latent,
                action=agent_action,
                old_logprob=agent_logprob,
                old_value=agent_value,
                reward=imagine_reward,
                termination=imagine_termination,
                logger=logger
            )
        # <<< train agent part

        # save model per episode
        if total_steps % (save_every_steps//num_envs) == 0:
            print(colorama.Fore.GREEN + f"Saving model at total steps {total_steps}" + colorama.Style.RESET_ALL)
            torch.save(world_model.state_dict(), f"ckpt/{args.n}/world_model_{total_steps}.pth")
            torch.save(agent.state_dict(), f"ckpt/{args.n}/agent_{total_steps}.pth")
            np.savez_compressed(f"runs/{args.n}/real_step_log.npz", **{k: np.array(v) for k, v in real_log.items()})

    np.savez_compressed(f"runs/{args.n}/real_step_log.npz", **{k: np.array(v) for k, v in real_log.items()})
    vec_env.close()


def build_world_model(conf, action_dim):
    return WorldModel(
        in_channels=conf.Models.WorldModel.InChannels,
        action_dim=action_dim,
        transformer_max_length=conf.Models.WorldModel.TransformerMaxLength,
        transformer_hidden_dim=conf.Models.WorldModel.TransformerHiddenDim,
        transformer_num_layers=conf.Models.WorldModel.TransformerNumLayers,
        transformer_num_heads=conf.Models.WorldModel.TransformerNumHeads,
        sequence_model=conf.Models.WorldModel.SequenceModel,
        num_dyn_heads=conf.Models.WorldModel.NumDynHeads,
        unc_penalty=conf.Models.WorldModel.UncPenalty,
        unc_truncate=conf.Models.WorldModel.UncTruncate
    ).cuda()


def build_agent(conf, action_dim):
    return agents.ActorCriticAgent(
        feat_dim=32*32+conf.Models.WorldModel.TransformerHiddenDim,
        num_layers=conf.Models.Agent.NumLayers,
        hidden_dim=conf.Models.Agent.HiddenDim,
        action_dim=action_dim,
        gamma=conf.Models.Agent.Gamma,
        lambd=conf.Models.Agent.Lambda,
        entropy_coef=conf.Models.Agent.EntropyCoef,
    ).cuda()


if __name__ == "__main__":
    # ignore warnings
    import warnings
    warnings.filterwarnings('ignore')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=str, required=True)
    parser.add_argument("-seed", type=int, required=True)
    parser.add_argument("-config_path", type=str, required=True)
    parser.add_argument("-env_name", type=str, required=True)
    parser.add_argument("-trajectory_path", type=str, default="")
    parser.add_argument("-traffic", type=str, default="light")
    parser.add_argument("-shift_traffic", type=str, default="dense")
    parser.add_argument("-shift_step", type=int, default=-1, help="env step at which traffic switches; -1 = never")
    parser.add_argument("-max_steps", type=int, default=-1, help="override SampleMaxSteps (for benchmarking)")
    parser.add_argument("-buffer_on_cpu", action="store_true", help="keep the replay buffer in RAM (small GPUs); same algorithm")
    args = parser.parse_args()
    conf = load_config(args.config_path)
    print(colorama.Fore.RED + str(args) + colorama.Style.RESET_ALL)

    # set seed
    seed_np_torch(seed=args.seed)
    # tensorboard writer
    logger = Logger(path=f"runs/{args.n}")
    # copy config file
    shutil.copy(args.config_path, f"runs/{args.n}/config.yaml")

    # distinguish between tasks, other debugging options are removed for simplicity
    if conf.Task == "JointTrainAgent":
        # getting action_dim with dummy env
        dummy_env = build_single_env(args.env_name, conf.BasicSettings.ImageSize, seed=0)
        action_dim = dummy_env.action_space.n
        dummy_env.close()

        # build world model and agent
        world_model = build_world_model(conf, action_dim)
        agent = build_agent(conf, action_dim)

        # build replay buffer
        replay_buffer = ReplayBuffer(
            obs_shape=(conf.BasicSettings.ImageSize, conf.BasicSettings.ImageSize, 3),
            num_envs=conf.JointTrainAgent.NumEnvs,
            max_length=conf.JointTrainAgent.BufferMaxLength,
            warmup_length=conf.JointTrainAgent.BufferWarmUp,
            store_on_gpu=conf.BasicSettings.ReplayBufferOnGPU and not args.buffer_on_cpu
        )

        # judge whether to load demonstration trajectory
        if conf.JointTrainAgent.UseDemonstration:
            print(colorama.Fore.MAGENTA + f"loading demonstration trajectory from {args.trajectory_path}" + colorama.Style.RESET_ALL)
            replay_buffer.load_trajectory(path=args.trajectory_path)

        # train
        joint_train_world_model_agent(
            env_name=args.env_name,
            num_envs=conf.JointTrainAgent.NumEnvs,
            max_steps=args.max_steps if args.max_steps > 0 else conf.JointTrainAgent.SampleMaxSteps,
            image_size=conf.BasicSettings.ImageSize,
            replay_buffer=replay_buffer,
            world_model=world_model,
            agent=agent,
            train_dynamics_every_steps=conf.JointTrainAgent.TrainDynamicsEverySteps,
            train_agent_every_steps=conf.JointTrainAgent.TrainAgentEverySteps,
            batch_size=conf.JointTrainAgent.BatchSize,
            demonstration_batch_size=conf.JointTrainAgent.DemonstrationBatchSize if conf.JointTrainAgent.UseDemonstration else 0,
            batch_length=conf.JointTrainAgent.BatchLength,
            imagine_batch_size=conf.JointTrainAgent.ImagineBatchSize,
            imagine_demonstration_batch_size=conf.JointTrainAgent.ImagineDemonstrationBatchSize if conf.JointTrainAgent.UseDemonstration else 0,
            imagine_context_length=conf.JointTrainAgent.ImagineContextLength,
            imagine_batch_length=conf.JointTrainAgent.ImagineBatchLength,
            save_every_steps=conf.JointTrainAgent.SaveEverySteps,
            seed=args.seed,
            logger=logger
        )
    else:
        raise NotImplementedError(f"Task {conf.Task} not implemented")
