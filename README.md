# Incremental Active Inference

Active Inference (AIF) has been proposed as a theory based on the Free Energy principle that unifies perception, action, inference, and learning under the objective of minimizing Variational Free Energy and for future reward, Expected Free Energy. Millidge has shown that with the assumptions of active inference can derive a five network agent, two of which are the Actor and Critic (from conventional reward maximizing actor-critic methods), and three others which consistute the world model: the encoder, decoder, and transition model, which are not as commonly cited in the conventional RL literature. Using stabilization techniques from AVG, I have introduced these networks on top of SAC such that this fully incremental active inference algorithm converges on a wide variety of tasks.  

## Algorithm Features

Many of the features of SAC are stabilization techniques that prevents the algorithm from learning online, which this algorithm does not have. The algorithm has the following features:

- No replay buffer
- Batch size 1
- No warmup
- No target encoder
- No target critic
- No twin critic
- No delayed actor updates
- Fixed entropy
- AVG stabilizers applied to all five networks

By bringing active inference and reinforcement learning to a fully incremental setting, it is possible to instantiate RL as a physical settling process (via predictive coding networks) instead of an algorithm executed on silicon von Neumann architectures. The hope is that this work will progress neuromorphic hardware for world model formation and embodied AI.  

## Running Cartpole Swingup

The runner is self-contained apart from its Python dependencies. The actor, critic and initialization are adapted from [SAC+AE](https://github.com/denisyarats/pytorch_sac_ae/tree/7fa560e21c026c04bb8dcd72959ecf4e3424476c) under the [MIT license](LICENSE-SAC-AE). You can train and resume checkpoints without cloning the upstream repository.

The CPU parity tests used PyTorch 2.4.1, NumPy 1.26.4, Gym 0.23.1, dm_control 1.0.54, dmc2gym 1.0.0 and TensorBoard 2.22.0.

Run the five-network agent with one update per transition and no target networks.

```bash
python train.py --seed 42 --steps 200000 --work_dir runs/cartpole
```

Each agent step repeats the action for eight simulator steps. Every 5,000 agent steps the runner evaluates ten episodes and saves a full checkpoint. To continue, use a fresh output directory and specify the total number of steps, including those already completed.

```bash
python train.py --seed 42 --steps 5000000 --resume runs/cartpole/model/latest.pt --work_dir runs/continued
```

## Code

- `train.py` runs the environment loop, evaluation and TensorBoard logging.
- `networks.py` builds the shared encoder, decoder, transition model, actor and critic.
- `agent.py` updates the critic, actor and world model in that order.
- `checkpoint.py` saves and restores training state.
