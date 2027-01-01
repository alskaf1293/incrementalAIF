"""The five networks and the original seed-compatible SAC+AE initialization."""
# Actor, critic and initialization adapted from Denis Yarats' SAC+AE (LICENSE-SAC-AE).
import math

import torch
from torch import nn
from torch.nn import functional as F


def weight_init(module):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


class MLPEncoder(nn.Module):
    def __init__(self, obs_shape, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Linear(obs_shape[0], 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        )

    def forward(self, obs, detach=False):
        z = self.net(obs)
        return z.detach() if detach else z


class MLPDecoder(nn.Sequential):
    def __init__(self, obs_shape, feature_dim):
        super().__init__(
            nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, obs_shape[0])
        )


class UnitNorm(nn.Module):
    def forward(self, features):
        return F.normalize(features, dim=-1)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, outputs),
    )


class Actor(nn.Module):
    def __init__(self, obs_shape, actions, config):
        super().__init__()
        self.encoder = MLPEncoder(obs_shape, config.encoder_feature_dim)
        self.trunk = mlp(self.encoder.feature_dim, config.hidden_dim, 2 * actions)
        self.log_std_min = config.actor_log_std_min
        self.log_std_max = config.actor_log_std_max
        self.apply(weight_init)

    def forward(self, obs, compute_pi=True, compute_log_pi=True, detach_encoder=False):
        z = self.encoder(obs, detach=detach_encoder)
        mu, raw = self.trunk(z).chunk(2, dim=-1)
        span = self.log_std_max - self.log_std_min
        log_std = self.log_std_min + 0.5 * span * (raw.tanh() + 1)
        action = log_pi = None
        if compute_pi:
            noise = torch.randn_like(mu)
            action = torch.tanh(mu + noise * log_std.exp())
            if compute_log_pi:
                # Gaussian log density with the tanh change of variables.
                residual = (-0.5 * noise.pow(2) - log_std).sum(-1, keepdim=True)
                log_pi = residual - 0.5 * math.log(2 * math.pi) * noise.size(-1)
                log_pi -= torch.log(F.relu(1 - action.pow(2)) + 1e-6).sum(-1, keepdim=True)
        return mu.tanh(), action, log_pi, log_std


class QFunction(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.trunk = mlp(inputs, hidden, 1)

    def forward(self, z, action):
        return self.trunk(torch.cat((z, action), dim=1))


class SingleCritic(nn.Module):
    def __init__(self, obs_shape, actions, config):
        super().__init__()
        latent = config.encoder_feature_dim
        self.encoder = MLPEncoder(obs_shape, latent)
        self.Q1 = QFunction(latent + actions, config.hidden_dim)
        # Preserve the original twin critic's RNG draws without keeping a second head.
        unused_head = QFunction(latent + actions, config.hidden_dim)
        self.apply(weight_init)
        unused_head.apply(weight_init)

    def forward(self, obs, action, detach_encoder=False):
        return self.Q1(self.encoder(obs, detach=detach_encoder), action)


def build_networks(obs_shape, action_shape, device, config):
    hidden = config.hidden_dim
    latent = config.encoder_feature_dim
    actions = action_shape[0]
    actor = Actor(obs_shape, actions, config)
    critic = SingleCritic(obs_shape, actions, config)
    # The old target critic consumed random draws before decoder initialization.
    SingleCritic(obs_shape, actions, config)
    actor.encoder = critic.encoder
    decoder = MLPDecoder(obs_shape, latent)
    decoder.apply(weight_init)
    with torch.random.fork_rng(devices=[]):
        transition = nn.Sequential(
            nn.Linear(latent + action_shape[0], hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    for trunk in (actor.trunk, critic.Q1.trunk, decoder, transition):
        trunk[-2] = nn.Sequential(trunk[-2], UnitNorm())
    return (
        actor.to(device), critic.to(device), critic.encoder,
        decoder.to(device), transition.to(device),
    )
