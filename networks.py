"""The five networks and the original seed-compatible SAC+AE initialization."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# SAC+AE uses absolute imports for its sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent / "pytorch_sac_ae"))
try:
    import encoder
    from sac_ae import Actor, Critic, weight_init
finally:
    sys.path.pop(0)


class MLPEncoder(nn.Module):
    def __init__(self, obs_shape, feature_dim, num_layers, num_filters):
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


class SingleCritic(nn.Module):
    """Keep the original encoder and Q1 initialization, including PNorm."""
    def __init__(self, critic):
        super().__init__()
        self.encoder = critic.encoder
        self.Q1 = critic.Q1

    def forward(self, obs, action, detach_encoder=False):
        return self.Q1(self.encoder(obs, detach=detach_encoder), action)


def build_networks(obs_shape, action_shape, device, config):
    hidden = config.hidden_dim
    latent = config.encoder_feature_dim
    encoder._AVAILABLE_ENCODERS["mlp"] = MLPEncoder
    # SAC+AE requires two unused convolution settings for its encoder factory.
    shape = (obs_shape, action_shape, hidden, "mlp", latent)
    actor = Actor(*shape, config.actor_log_std_min, config.actor_log_std_max, 4, 32)
    critic = SingleCritic(Critic(*shape, 4, 32))
    # Consume the old target initialization's random draws for exact seed parity.
    Critic(*shape, 4, 32)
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
