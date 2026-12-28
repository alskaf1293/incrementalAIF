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

This repository is branched off of the SAC + AE reposistory.