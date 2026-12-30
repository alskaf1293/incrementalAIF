"""One online update per transition, with a shared encoder and a single Q head."""
import numpy as np
import torch
from gym.wrappers.normalize import RunningMeanStd
from torch.nn import functional as F

from networks import build_networks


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


class Agent:
    def __init__(self, obs_shape, action_shape, device, config):
        self.device = device
        self.discount = config.discount
        self.decoder_latent_lambda = config.decoder_latent_lambda
        self.transition_weight = config.transition_weight
        self.log_alpha = torch.tensor(np.log(config.fixed_alpha), device=device)
        self.alpha = self.log_alpha.exp()
        self.actor, self.critic, self.encoder, self.decoder, self.transition = build_networks(
            obs_shape, action_shape, device, config
        )
        # The critic and world model maintain separate Adam state for the encoder.
        betas = (0.0, 0.999)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr, betas=betas)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr, betas=betas)
        self.encoder_optimizer = torch.optim.Adam(
            [dict(params=self.encoder.parameters()), dict(params=self.transition.parameters())],
            lr=config.encoder_lr, betas=betas)
        self.decoder_optimizer = torch.optim.Adam(
            self.decoder.parameters(), lr=config.decoder_lr, betas=betas,
            weight_decay=config.decoder_weight_lambda)
        self.world_mse = {}
        self.obs_stats = RunningMeanStd(shape=obs_shape)
        self.td_scaler = TDErrorScaler()
        self.episode_return = 0.0
        self.entropy_reward = 0.0

    @torch.no_grad()
    def act(self, obs, *, evaluate=False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]

        # passes observation through the actor. 
        # The encoder is called internally within the actor's forward pass.
        # The observation is normalized first as in AVG
        mu, pi, log_pi, _ = self.actor(
            self.normalize(x), compute_pi=not evaluate, compute_log_pi=not evaluate
        )
        if evaluate:
            return mu.cpu().numpy().flatten()
        self.entropy_reward = -(self.alpha * log_pi).item()
        return pi.cpu().numpy().flatten()

    def update(self, obs, action, reward, next_obs, done, terminal, logger, step):
        self.observe(next_obs)
        # Time limits end the return statistic but still allow bootstrapping.
        self.update_td_scale(reward, done)

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.device)[None]

        obs = self.normalize(tensor(obs))
        next_obs = self.normalize(tensor(next_obs))
        action = tensor(action)
        reward = tensor([reward])
        not_done = tensor([1.0 - terminal])
        logger.log("train/batch_reward", reward.mean(), step)

        self.update_critic(obs, action, reward, next_obs, not_done, logger, step)
        self.update_actor(obs, logger, step)
        self.update_dynamics(obs, action, next_obs, logger, step)

    def update_critic(self, obs, action, reward, next_obs, not_done, logger, step):
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            next_value = self.critic(next_obs, policy_action) - self.alpha * log_pi
            target = reward + not_done * self.discount * next_value

        sigma = float(self.td_scaler.sigma)
        loss = ((target - self.critic(obs, action)) / sigma).square().mean()
        logger.log("train_critic/loss", loss, step)
        logger.log("train_critic/td_scale", sigma, step)
        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()

    def update_actor(self, obs, logger, step):
        # The actor uses the shared encoder without updating it.
        _, action, log_pi, log_std = self.actor(obs, detach_encoder=True)
        q = self.critic(obs, action, detach_encoder=True)
        loss = (self.alpha * log_pi - q).mean()
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        logger.log("train_actor/loss", loss.detach(), step)
        entropy = (log_std + 0.5 * np.log(2 * np.pi * np.e)).sum(-1).mean()
        logger.log("train_actor/entropy", entropy.detach(), step)
        logger.log("train_alpha/value", self.alpha, step)

    def update_dynamics(self, obs, action, next_obs, logger, step):
        z = self.encoder(obs)
        reconstruction = F.mse_loss(obs, self.decoder(z))
        latent = (0.5 * z.square().sum(dim=1)).mean()
        prediction = self.transition(torch.cat((z, action), dim=-1))
        with torch.no_grad():
            target = self.encoder(next_obs)
        # Average over samples and features, matching the tested reduction order.
        dynamics = (target - prediction).square().sum(dim=-1).mean() / z.size(-1)
        rec_loss = self.scale_world_loss("reconstruction", reconstruction, logger, step)
        dyn_loss = self.scale_world_loss("transition", dynamics, logger, step)
        loss = rec_loss + self.decoder_latent_lambda * latent + self.transition_weight * dyn_loss
        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()
        loss.backward()
        self.encoder_optimizer.step()
        self.decoder_optimizer.step()
        logger.log("train_model/transition_mse", dynamics, step)
        logger.log("train/ae_loss", reconstruction, step)
        logger.log("train_ae/total_loss", loss, step)

    def scale_world_loss(self, name, mse, logger, step):
        # Squaring an RMS-normalized residual divides MSE by its running mean.
        # Keep the scale out of autograd and bound amplification near zero.
        value = mse.detach().item()
        previous = self.world_mse.get(name, value)
        running = previous + 0.001 * (value - previous)
        self.world_mse[name] = running
        scale_sq = max(running, 1e-4)
        scaled = mse / scale_sq
        logger.log(f"train_model/{name}_rms_scale", scale_sq ** 0.5, step)
        logger.log(f"train_model/{name}_scaled_mse", scaled.detach(), step)
        return scaled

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
