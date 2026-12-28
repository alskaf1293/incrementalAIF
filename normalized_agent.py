"""SAC+AE with a deterministic transition model and AVG normalization."""
import json
from collections import deque
from pathlib import Path

import dmc2gym
import numpy as np
import torch
from gym.wrappers.normalize import RunningMeanStd
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

import train
import utils
from transition_agent import TransitionAgent
from training_state import save_training, restore_training

class RunningStats:
    """Welford statistics with the original checkpoint fields and precision."""

    def __init__(self):
        self.n, self.m, self.s = 0.0, None, 0.0

    def update(self, value):
        x = np.array(value, dtype=np.float32)
        self.n += 1
        if self.n == 1:
            self.m = x
            return
        delta = x - self.m
        self.m += delta / self.n
        self.s += delta * (x - self.m)

    @property
    def variance(self):
        return self.s / self.n if self.n else 0.0


class TDErrorScaler:
    """Return-based scaling adapted from gauthamvasan/avg (MIT notice below)."""

    def __init__(self):
        self.gamma_rms = RunningStats()
        self.return_sq_rms = RunningStats()
        self.reward_rms = RunningStats()
        self.return_rms = RunningStats()

    def update(self, reward, gamma, G):
        if G is not None:
            self.return_sq_rms.update(G ** 2)
            self.return_rms.update(G)
        self.reward_rms.update(reward)
        self.gamma_rms.update(gamma)

    @property
    def sigma(self):
        returns = self.return_sq_rms
        mean_square = returns.m if returns.n else 0.0
        variance = self.reward_rms.variance + self.gamma_rms.variance * mean_square
        if not returns.n and variance <= 0.01:
            return 1.0
        return np.sqrt(max(variance, 1e-4))


class EpisodeLogger(train.Logger):
    """Keep detailed JSON logs but publish only episode and evaluation summaries."""
    tags = {
        "eval/episode_reward": "return/evaluation",
        "train/mean_last_20": "return/training_mean_20",
        "train_actor/loss": "loss/actor",
        "train/ae_loss": "loss/reconstruction_mse",
        "train_model/transition_mse": "loss/transition_mse",
    }

    def __init__(self, log_dir, use_tb):
        super().__init__(log_dir, use_tb=False)
        self.writer = SummaryWriter(str(Path(log_dir) / "tb"), flush_secs=5) if use_tb else None

    def dump(self, step):
        if self.writer:
            for group in (self._train_mg, self._eval_mg):
                for key, meter in group._meters.items():
                    if key in self.tags:
                        self.writer.add_scalar(self.tags[key], meter.value(), step)
        super().dump(step)

    def close(self):
        if self.writer:
            self.writer.close()


class UnitNorm(nn.Module):
    def forward(self, features):
        return F.normalize(features, dim=-1)


class SingleCritic(nn.Module):
    """Keep the original encoder and Q1 initialization, including PNorm."""
    def __init__(self, critic):
        super().__init__()
        self.encoder = critic.encoder
        self.Q1 = critic.Q1

    def forward(self, obs, action, detach_encoder=False):
        return (self.Q1(self.encoder(obs, detach=detach_encoder), action),)


def policy_value(values):
    return values[0] if len(values) == 1 else torch.minimum(*values)


class NormalizedAgent(TransitionAgent):
    def __init__(self, *, obs_shape, **kwargs):
        super().__init__(obs_shape=obs_shape, **kwargs)
        self.obs_stats = RunningMeanStd(shape=obs_shape)
        self.td_scaler = TDErrorScaler()
        self.episode_return = 0.0
        self.entropy_reward = 0.0
        # Keep the output layer indices and existing optimizer parameters.
        for net in (self.actor, self.critic.Q1, self.critic.Q2,
                    self.critic_target.Q1, self.critic_target.Q2):
            net.trunk[-2] = nn.Sequential(net.trunk[-2], UnitNorm())

    def stabilize_world(self):
        # The transition parameters are the encoder optimizer's second group.
        for optimizer in (self.encoder_optimizer, self.decoder_optimizer):
            for group in optimizer.param_groups:
                group["betas"] = (0.0, group["betas"][1])
        for net in (self.decoder, self.transition):
            net[-2] = nn.Sequential(net[-2], UnitNorm())
        self.world_mse = {}

    def update_actor_and_alpha(self, obs, L, step):
        if self.log_alpha_optimizer is not None:
            return super().update_actor_and_alpha(obs, L, step)
        # Same SAC actor objective, without a temperature update.
        _, action, log_pi, log_std = self.actor(obs, detach_encoder=True)
        q = policy_value(self.critic(obs, action, detach_encoder=True))
        loss = (self.alpha * log_pi - q).mean()
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        L.log("train_actor/loss", loss.detach(), step)
        entropy = (log_std + 0.5 * np.log(2 * np.pi * np.e)).sum(-1).mean()
        L.log("train_actor/entropy", entropy.detach(), step)
        L.log("train_alpha/value", self.alpha, step)

    def observe(self, obs):
        self.obs_stats.update(np.asarray(obs, dtype=np.float64)[None])

    def normalize(self, obs):
        mean = obs.new_tensor(self.obs_stats.mean)
        std = obs.new_tensor(np.sqrt(self.obs_stats.var + 1e-8))
        return (obs - mean) / std

    def update_td_scale(self, reward, done):
        r_ent = reward + self.entropy_reward
        self.episode_return += r_ent

        if done:
            self.td_scaler.update(
                reward=r_ent,
                gamma=0.0,
                G=self.episode_return,
            )
            self.episode_return = 0.0
        else:
            self.td_scaler.update(
                reward=r_ent,
                gamma=self.discount,
                G=None,
            )


    def update_critic(
        self, obs, action, reward, next_obs, not_done, L, step
    ):
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)

            bootstrap = self.critic if self.critic_target is None else self.critic_target
            target_V = policy_value(bootstrap(next_obs, policy_action)) - self.alpha.detach() * log_pi

            target_Q = reward + not_done * self.discount * target_V

        values = self.critic(obs, action)

        # AVG TD-error scaling
        sigma = float(self.td_scaler.sigma)

        critic_loss = sum(((target_Q - q) / sigma).square().mean() for q in values)

        L.log("train_critic/loss", critic_loss, step)
        L.log("train_critic/td_scale", sigma, step)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if len(values) == 2:
            self.critic.log(L, step)

    @torch.no_grad()
    def _action(self, obs, sample):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
        mu, pi, _, _ = self.actor(self.normalize(x), compute_pi=sample, compute_log_pi=False)
        return (pi if sample else mu).cpu().numpy().flatten()

    @torch.no_grad()
    def sample_action(self, obs):
        x = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        )[None]

        _, pi, log_pi, _ = self.actor(self.normalize(x))

        self.entropy_reward = -(self.alpha * log_pi).item()

        return pi.cpu().numpy().flatten()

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
    if args.save_model:
        model.mkdir()
    args.obs_norm, args.pnorm, args.transition_weight = True, "both", 0.1
    (out / "args.json").write_text(json.dumps(vars(args), indent=4, sort_keys=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shapes = env.observation_space.shape, env.action_space.shape
    replay = None
    if args.replay_buffer_capacity:
        replay = utils.ReplayBuffer(*shapes, capacity=args.replay_buffer_capacity,
                                    batch_size=args.batch_size, device=device)
    agent = train.make_agent(*shapes, args, device)
    if args.single_critic:
        agent.critic = SingleCritic(agent.critic)
        agent.critic_target = SingleCritic(agent.critic_target)
        agent.critic_optimizer = torch.optim.Adam(
            agent.critic.parameters(), lr=args.critic_lr, betas=(args.critic_beta, 0.999))
    if args.fixed_alpha is not None:
        agent.log_alpha.requires_grad_(False)
        agent.log_alpha_optimizer = None
    if args.world_stabilizers:
        agent.stabilize_world()
    if args.no_target:
        # Drop the target after initialization to preserve the seed-42 RNG stream.
        agent.critic_target = None
    elif args.no_target_encoder:
        agent.critic_target.encoder = agent.critic.encoder
    logger = EpisodeLogger(args.work_dir, use_tb=args.save_tb)
    video = train.VideoRecorder(None)
    done = True
    start = episode = 0
    recent = deque(maxlen=20)
    if args.resume:
        start, episode = restore_training(args.resume, agent, replay, env, args, recent)
    try:
        for step in range(start, args.num_train_steps):
            if done:
                if step > start:
                    logger.log("train/episode_reward", total, step)
                    recent.append(total)
                    if len(recent) == 20:
                        logger.log("train/mean_last_20", float(np.mean(recent)), step)
                    logger.dump(step)
                if step % args.eval_freq == 0 and (step > start or not args.resume):
                    logger.log("eval/episode", episode, step)
                    train.evaluate(env, agent, video, args.num_eval_episodes, logger, step)
                    if args.save_model:
                        agent.save(model, step)
                        if step:
                            save_training(model / "latest.pt", agent, replay, env,
                                          args, step, episode, recent)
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
                if replay is not None:
                    for _ in range(args.init_steps if step == args.init_steps else 1):
                        agent.update(replay, logger, step)
            next_obs, reward, done, _ = env.step(action)
            agent.observe(next_obs)

            if step >= args.init_steps:
                agent.update_td_scale(reward, done)
            length += 1
            total += reward
            terminal = done and length < env._max_episode_steps
            if replay is None:
                batch = tuple(torch.as_tensor(value, dtype=torch.float32, device=device)[None]
                              for value in (obs, action, [reward], next_obs, [1.0 - terminal]))
                agent.update_batch(batch, logger, step)
            else:
                replay.add(obs, action, reward, next_obs, float(terminal))
            obs = next_obs
    finally:
        logger.close()
        env.close()


# TD scaling code adapted from https://github.com/gauthamvasan/avg
# MIT License
#
# Copyright (c) 2024 Gautham Vasan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
