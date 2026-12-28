"""Train SAC+AE on Cartpole Swingup state observations.

From the incrementalAIF root, with SAC+AE dependencies installed, run

    python train_mlp.py --seed 42
    python train_mlp.py --transition --seed 42
    python train_mlp.py --avg-normalization --seed 42
    python train_mlp.py --avg-normalization --no-replay --seed 42
    python train_mlp.py --avg-normalization --no-replay --no-target --steps 2000000 --seed 42
    python train_mlp.py --avg-normalization --no-replay --world-stabilizers --steps 2000000 --seed 42
    python train_mlp.py --avg-normalization --no-replay --world-stabilizers --actor-every-step --fixed-alpha 0.05
    python train_mlp.py --avg-normalization --no-replay --world-stabilizers --actor-every-step --fixed-alpha 0.05 --single-critic --steps 5000000 --seed 42

For a fresh checkout with an empty pytorch_sac_ae directory, first run

    git clone https://github.com/denisyarats/pytorch_sac_ae.git pytorch_sac_ae
    git -C pytorch_sac_ae checkout 7fa560e21c026c04bb8dcd72959ecf4e3424476c

The default run evaluates ten episodes every 10,000 agent steps, including
step 60,000. Each step repeats one action for eight environment steps.
With --transition the runner evaluates every 5,000 steps and adds a
deterministic next-latent prediction loss with weight 0.1. Checkpoints
contain actor, critic, decoder and (when enabled) transition weights.
--avg-normalization includes the transition model, running observation
statistics and actor/critic PNorm. It evaluates through step 200,000.
"""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from torch import nn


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

    def copy_conv_weights_from(self, source):
        # SAC+AE calls this hook to share the actor and critic encoders.
        self.net = source.net

    def log(self, L, step, log_freq):
        pass


class MLPDecoder(nn.Sequential):
    def __init__(self, obs_shape, feature_dim, num_layers, num_filters):
        super().__init__(
            nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, obs_shape[0])
        )

    def log(self, L, step, log_freq):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--avg-normalization", action="store_true",
                        help="Enable observation normalization and PNorm with transition learning")
    parser.add_argument("--transition", action="store_true",
                        help="Train the deterministic latent transition model")
    parser.add_argument("--no-replay", action="store_true",
                        help="With --avg-normalization, learn from each single transition from step zero")
    parser.add_argument("--no-target-encoder", action="store_true",
                        help="Use the online encoder with the slow target Q head")
    parser.add_argument("--no-target", action="store_true",
                        help="Bootstrap from the online critic without target networks")
    parser.add_argument("--single-critic", action="store_true",
                        help="Use Q1 with fixed alpha and no target critic by default")
    parser.add_argument("--world-stabilizers", action="store_true",
                        help="Use beta1=0, decoder/transition PNorm and separate RMS loss scales")
    parser.add_argument("--actor-every-step", action="store_true",
                        help="Update the actor on every critic update")
    parser.add_argument("--fixed-alpha", type=float, help="Constant entropy coefficient")
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--steps", type=int, help="Total normalized training steps (multiple of 5000)")
    parser.add_argument("--resume", help="Normalized training checkpoint to resume in a new work_dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.no_target_encoder and (args.no_target or not args.single_critic):
        parser.error("--no-target-encoder requires --single-critic with a target critic")
    # Keep --no-target-encoder as the explicit slow-Q baseline.
    if args.single_critic and not args.no_target_encoder:
        args.no_target = True
    if args.single_critic and args.fixed_alpha is None:
        parser.error("--single-critic requires --fixed-alpha")
    if (args.actor_every_step or args.fixed_alpha is not None) and not args.avg_normalization:
        parser.error("--actor-every-step and --fixed-alpha require --avg-normalization")
    if args.fixed_alpha is not None and not 0 < args.fixed_alpha < float("inf"):
        parser.error("--fixed-alpha must be positive and finite")
    if args.world_stabilizers and not args.avg_normalization:
        parser.error("--world-stabilizers requires --avg-normalization")
    if (args.resume or args.steps is not None) and not args.avg_normalization:
        parser.error("--steps and --resume require --avg-normalization")
    if args.steps is not None and (args.steps <= 0 or args.steps % 5000):
        parser.error("--steps must be a positive multiple of 5000")
    if (args.no_replay or args.no_target) and not args.avg_normalization:
        parser.error("--no-replay and --no-target require --avg-normalization")
    upstream = Path(__file__).resolve().parent / "pytorch_sac_ae"
    if not (upstream / "train.py").is_file():
        parser.error("Missing pytorch_sac_ae checkout. See --help for setup.")
    sys.path.insert(0, str(upstream))
    import decoder
    import encoder
    import train

    encoder._AVAILABLE_ENCODERS["mlp"] = MLPEncoder
    decoder._AVAILABLE_DECODERS["mlp"] = MLPDecoder
    if args.avg_normalization:
        args.transition = True
        from normalized_agent import NormalizedAgent, train_normalized
        train.SacAeAgent = NormalizedAgent
    elif args.transition:
        from transition_agent import TransitionAgent
        train.SacAeAgent = TransitionAgent
    prefix = "transition" if args.transition else "mlp"
    if args.avg_normalization:
        prefix = "pnorm_online" if args.no_replay else "pnorm"
    if args.no_target:
        prefix += "_no_target"
    if args.single_critic:
        prefix += "_single"
    if args.no_target_encoder:
        prefix += "_no_target_encoder"
    if args.world_stabilizers:
        prefix += "_world_stabilizers"
    if args.actor_every_step:
        prefix += "_every_step"
    if args.fixed_alpha is not None:
        prefix += f"_alpha_{args.fixed_alpha}"
    out = args.work_dir or Path("runs") / f"{prefix}_seed_{args.seed}"
    if out.exists():
        parser.error(f"{out} already exists. Choose a fresh --work_dir.")
    out.mkdir(parents=True)

    # The upstream entry point reads its configuration from sys.argv.
    sys.argv = [
        str(upstream / "train.py"),
        "--domain_name", "cartpole", "--task_name", "swingup",
        "--encoder_type", "mlp", "--decoder_type", "mlp",
        "--encoder_feature_dim", "16", "--hidden_dim", "128",
        "--action_repeat", "8", "--batch_size", "1" if args.no_replay else "128",
        "--num_train_steps", "200001" if args.avg_normalization else "60001",
        "--eval_freq", "5000" if args.transition else "10000",
        "--num_eval_episodes", "10", "--seed", str(args.seed),
        "--work_dir", str(out),
    ]
    if not args.no_checkpoints:
        sys.argv.append("--save_model")
    if args.no_replay:
        sys.argv += ["--init_steps", "0", "--replay_buffer_capacity", "0"]
    if args.avg_normalization:
        sys.argv += [
            "--actor_beta", "0.0",
            "--critic_beta", "0.0",
            "--save_tb",
        ]
        if args.actor_every_step:
            sys.argv += ["--actor_update_freq", "1"]
        if args.fixed_alpha is not None:
            sys.argv += ["--init_temperature", str(args.fixed_alpha)]
        config = train.parse_args()
        config.fixed_alpha = args.fixed_alpha
        config.single_critic = args.single_critic
        config.resume = args.resume
        config.no_target = args.no_target
        config.no_target_encoder = args.no_target_encoder
        config.world_stabilizers = args.world_stabilizers
        if args.steps:
            config.num_train_steps = args.steps + 1
        train_normalized(config)
    else:
        train.main()


if __name__ == "__main__":
    main()
