"""Train SAC+AE on Cartpole Swingup state observations.

From the incrementalAIF root, with SAC+AE dependencies installed, run

    python train_mlp.py --seed 42
    python train_mlp.py --transition --seed 42
    python train_mlp.py --avg-normalization --seed 42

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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", type=Path, help="New output directory")
    args = parser.parse_args()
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
        prefix = "pnorm"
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
        "--action_repeat", "8", "--batch_size", "128",
        "--num_train_steps", "200001" if args.avg_normalization else "60001",
        "--eval_freq", "5000" if args.transition else "10000",
        "--num_eval_episodes", "10", "--seed", str(args.seed),
        "--save_model", "--work_dir", str(out),
    ]
    if args.avg_normalization:
        sys.argv += [
            "--actor_beta", "0.0",
            "--critic_beta", "0.0",
            "--save_tb",
        ]
        train_normalized(train.parse_args())
    else:
        train.main()


if __name__ == "__main__":
    main()
