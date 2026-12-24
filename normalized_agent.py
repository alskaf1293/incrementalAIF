"""SAC+AE with a deterministic transition model and AVG normalization."""
import json
from pathlib import Path

import dmc2gym
import numpy as np
import torch
from gym.wrappers.normalize import RunningMeanStd
from torch import nn
from torch.nn import functional as F

import train
import utils
from transition_agent import TransitionAgent


class UnitNorm(nn.Module):
    def forward(self, features):
        return F.normalize(features, dim=-1)


class NormalizedAgent(TransitionAgent):
    def __init__(self, *, obs_shape, **kwargs):
        super().__init__(obs_shape=obs_shape, **kwargs)
        self.obs_stats = RunningMeanStd(shape=obs_shape)
        # Keep the output layer indices and existing optimizer parameters.
        for net in (self.actor, self.critic.Q1, self.critic.Q2,
                    self.critic_target.Q1, self.critic_target.Q2):
            net.trunk[-2] = nn.Sequential(net.trunk[-2], UnitNorm())

    def observe(self, obs):
        self.obs_stats.update(np.asarray(obs, dtype=np.float64)[None])

    def normalize(self, obs):
        mean = obs.new_tensor(self.obs_stats.mean)
        std = obs.new_tensor(np.sqrt(self.obs_stats.var + 1e-8))
        return (obs - mean) / std

    @torch.no_grad()
    def _action(self, obs, sample):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
        mu, pi, _, _ = self.actor(self.normalize(x), compute_pi=sample, compute_log_pi=False)
        return (pi if sample else mu).cpu().numpy().flatten()

    def sample_action(self, obs):
        return self._action(obs, True)

    def select_action(self, obs):
        return self._action(obs, False)

    def save(self, model_dir, step):
        super().save(model_dir, step)
        np.savez(Path(model_dir) / f"obs_stats_{step}.npz", **vars(self.obs_stats))

    def load(self, model_dir, step):
        super().load(model_dir, step)
        with np.load(Path(model_dir) / f"obs_stats_{step}.npz") as stats:
            self.obs_stats.mean = stats["mean"]
            self.obs_stats.var = stats["var"]
            self.obs_stats.count = float(stats["count"])


def train_normalized(args):
    """Update statistics once per new training observation, never on replay or evaluation."""
    utils.set_seed_everywhere(args.seed)
    env = dmc2gym.make(domain_name=args.domain_name, task_name=args.task_name,
                       seed=args.seed, visualize_reward=False, from_pixels=False,
                       height=args.image_size, width=args.image_size, frame_skip=args.action_repeat)
    env.seed(args.seed)
    out = Path(args.work_dir)
    model = out / "model"
    model.mkdir()
    args.obs_norm, args.pnorm, args.transition_weight = True, "both", 0.1
    (out / "args.json").write_text(json.dumps(vars(args), indent=4, sort_keys=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shapes = env.observation_space.shape, env.action_space.shape
    replay = utils.ReplayBuffer(*shapes, capacity=args.replay_buffer_capacity,
                                batch_size=args.batch_size, device=device)
    agent = train.make_agent(*shapes, args, device)
    logger = train.Logger(args.work_dir, use_tb=args.save_tb)
    video = train.VideoRecorder(None)
    done = True
    episode = 0
    try:
        for step in range(args.num_train_steps):
            if done:
                if step:
                    logger.log("train/episode_reward", total, step)
                    logger.dump(step)
                if step % args.eval_freq == 0:
                    logger.log("eval/episode", episode, step)
                    train.evaluate(env, agent, video, args.num_eval_episodes, logger, step)
                    agent.save(model, step)
                if step == args.num_train_steps - 1:
                    break
                obs = env.reset()
                agent.observe(obs)
                episode += 1
                total = length = 0
                logger.log("train/episode", episode, step)
            if step < args.init_steps:
                action = env.action_space.sample()
            else:
                with utils.eval_mode(agent):
                    action = agent.sample_action(obs)
                for _ in range(args.init_steps if step == args.init_steps else 1):
                    agent.update(replay, logger, step)
            next_obs, reward, done, _ = env.step(action)
            agent.observe(next_obs)
            length += 1
            total += reward
            terminal = done and length < env._max_episode_steps
            replay.add(obs, action, reward, next_obs, float(terminal))
            obs = next_obs
    finally:
        env.close()
