"""Deterministic latent dynamics for the state-based SAC+AE runner."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import utils
from sac_ae import SacAeAgent


class TransitionAgent(SacAeAgent):
    world_mse = None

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

    def __init__(self, *, action_shape, hidden_dim, encoder_feature_dim, **kwargs):
        super().__init__(action_shape=action_shape, hidden_dim=hidden_dim,
                         encoder_feature_dim=encoder_feature_dim, **kwargs)
        # Keep the baseline policy's random stream unchanged.
        with torch.random.fork_rng(devices=[]):
            self.transition = nn.Sequential(
                nn.Linear(encoder_feature_dim + action_shape[0], hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, encoder_feature_dim),
            ).to(self.device)
        self.encoder_optimizer.add_param_group({"params": self.transition.parameters()})

    def normalize(self, obs):
        return obs

    def update(self, replay_buffer, L, step):
        # Share the same sampled transition across the critic and dynamics losses.
        self.update_batch(replay_buffer.sample(), L, step)

    def update_batch(self, batch, L, step):
        obs, action, reward, next_obs, not_done = batch
        obs, next_obs = self.normalize(obs), self.normalize(next_obs)
        L.log("train/batch_reward", reward.mean(), step)
        self.update_critic(obs, action, reward, next_obs, not_done, L, step)
        if step % self.actor_update_freq == 0:
            self.update_actor_and_alpha(obs, L, step)
        if self.critic_target is not None and step % self.critic_target_update_freq == 0:
            for name in ("Q1", "Q2") if hasattr(self.critic, "Q2") else ("Q1",):
                utils.soft_update_params(getattr(self.critic, name),
                                         getattr(self.critic_target, name), self.critic_tau)
            if self.critic_target.encoder is not self.critic.encoder:
                utils.soft_update_params(self.critic.encoder, self.critic_target.encoder,
                                         self.encoder_tau)
        if step % self.decoder_update_freq == 0:
            self.update_dynamics(obs, action, next_obs, L, step)

    def update_dynamics(self, obs, action, next_obs, L, step):
        z = self.critic.encoder(obs)
        reconstruction = F.mse_loss(obs, self.decoder(z))
        latent = (0.5 * z.square().sum(dim=1)).mean()
        prediction = self.transition(torch.cat((z, action), dim=-1))
        with torch.no_grad():
            target = self.critic.encoder(next_obs)
        # Average over samples and features, matching the tested reduction order.
        dynamics = (target - prediction).square().sum(dim=-1).mean() / z.size(-1)
        rec_loss, dyn_loss = reconstruction, dynamics
        if self.world_mse is not None:
            rec_loss = self.scale_world_loss("reconstruction", reconstruction, L, step)
            dyn_loss = self.scale_world_loss("transition", dynamics, L, step)
        loss = rec_loss + self.decoder_latent_lambda * latent + 0.1 * dyn_loss
        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()
        loss.backward()
        self.encoder_optimizer.step()
        self.decoder_optimizer.step()
        L.log("train_model/transition_mse", dynamics, step)
        L.log("train/ae_loss", reconstruction, step)
        L.log("train_ae/total_loss", loss, step)
        self.decoder.log(L, step, log_freq=10000)

    def save(self, model_dir, step):
        super().save(model_dir, step)
        torch.save(self.transition.state_dict(), Path(model_dir) / f"transition_{step}.pt")

    def load(self, model_dir, step):
        for name in ("actor", "critic", "decoder", "transition"):
            path = Path(model_dir) / f"{name}_{step}.pt"
            state = torch.load(path, map_location=self.device, weights_only=True)
            getattr(self, name).load_state_dict(state)
