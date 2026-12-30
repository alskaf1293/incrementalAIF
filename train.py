"""Train the fully incremental Cartpole Swingup agent."""
import argparse
import json
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import dmc2gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from agent import Agent
from checkpoint import restore_training, save_training, save_weights
from pytorch_sac_ae.logger import Logger
from pytorch_sac_ae.utils import set_seed_everywhere


def configuration():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200000, help="Total steps including resumed steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", help="New directory for logs and checkpoints")
    parser.add_argument("--resume", help="Full training checkpoint, e.g. model/latest.pt")
    parser.add_argument("--no-checkpoints", dest="save_model", action="store_false")
    parser.set_defaults(
        domain_name="cartpole", task_name="swingup", action_repeat=8,
        hidden_dim=128, encoder_feature_dim=16, actor_log_std_min=-10, actor_log_std_max=2,
        actor_lr=1e-3, critic_lr=1e-3, encoder_lr=1e-3, decoder_lr=1e-3,
        discount=0.99, fixed_alpha=0.05, decoder_latent_lambda=1e-6,
        decoder_weight_lambda=1e-7, transition_weight=0.1,
        eval_freq=5000, num_eval_episodes=10,
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % args.eval_freq:
        parser.error(f"--steps must be a positive multiple of {args.eval_freq}")
    args.work_dir = args.work_dir or f"runs/incremental_seed_{args.seed}"
    if Path(args.work_dir).exists():
        parser.error("Choose a fresh --work_dir to preserve existing runs")
    return args


class EpisodeLogger(Logger):
    """Keep detailed JSON logs but publish only episode and evaluation summaries."""
    tags = {
        "eval/episode_reward": "return/evaluation",
        "train/mean_last_20": "return/training_mean_20",
        "train_actor/loss": "loss/actor",
        "train/ae_loss": "loss/reconstruction_mse",
        "train_model/transition_mse": "loss/transition_mse",
    }

    def __init__(self, log_dir):
        super().__init__(log_dir, use_tb=False)
        self.writer = SummaryWriter(str(Path(log_dir) / "tb"), flush_secs=5)

    def dump(self, step):
        if self.writer:
            for group in (self._train_mg, self._eval_mg):
                for key, meter in group._meters.items():
                    if key in self.tags:
                        self.writer.add_scalar(self.tags[key], meter.value(), step)
        super().dump(step)

    def close(self):
        self.writer.close()


def evaluate(agent, env, logger, config, step, episode, recent):
    logger.log("eval/episode", episode, step)
    for _ in range(config.num_eval_episodes):
        obs = env.reset()
        total = 0
        done = False
        while not done:
            obs, reward, done, _ = env.step(agent.act(obs, evaluate=True))
            total += reward
        logger.log("eval/episode_reward", total, step)
    logger.dump(step)

    if config.save_model:
        model = Path(config.work_dir) / "model"
        save_weights(model, agent, step)
        if step:
            save_training(model / "latest.pt", agent, env, config, step, episode, recent)


def train(agent, env, logger, config):
    recent = deque(maxlen=20)
    if config.resume:
        step, episode = restore_training(config.resume, agent, env, config, recent)
    else:
        step = episode = 0
        evaluate(agent, env, logger, config, step, episode, recent)

    while step < config.steps:
        obs = env.reset()
        agent.observe(obs)
        episode += 1
        logger.log("train/episode", episode, step)
        total = length = 0
        done = False
        while not done:
            action = agent.act(obs)
            next_obs, reward, done, _ = env.step(action)
            length += 1
            terminal = done and length < env._max_episode_steps
            agent.update(obs, action, reward, next_obs, done, terminal, logger, step)
            obs = next_obs
            total += reward
            step += 1

        recent.append(total)
        logger.log("train/episode_reward", total, step)
        if len(recent) == recent.maxlen:
            logger.log("train/mean_last_20", float(np.mean(recent)), step)
        logger.dump(step)
        if step % config.eval_freq == 0:
            evaluate(agent, env, logger, config, step, episode, recent)


def main():
    config = configuration()
    set_seed_everywhere(config.seed)
    env = dmc2gym.make(domain_name=config.domain_name, task_name=config.task_name,
                       seed=config.seed, visualize_reward=False, from_pixels=False,
                       height=84, width=84, frame_skip=config.action_repeat)
    env.seed(config.seed)
    out = Path(config.work_dir)
    out.mkdir(parents=True)
    if config.save_model:
        (out / "model").mkdir()
    (out / "args.json").write_text(json.dumps(vars(config), indent=4, sort_keys=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = Agent(env.observation_space.shape, env.action_space.shape, device, config)
    logger = EpisodeLogger(config.work_dir)
    try:
        train(agent, env, logger, config)
    finally:
        logger.close()
        env.close()


if __name__ == "__main__":
    main()
