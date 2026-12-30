"""Episode-boundary checkpoints for normalized Cartpole runs, after evaluation."""
import random

import numpy as np
import torch


PARTS = ('actor', 'critic', 'decoder', 'transition',
         'actor_optimizer', 'critic_optimizer', 'encoder_optimizer',
         'decoder_optimizer')


def save_weights(path, agent, step):
    for name in ("actor", "critic", "decoder", "transition"):
        torch.save(getattr(agent, name).state_dict(), path / f"{name}_{step}.pt")
    np.savez(path / f"obs_stats_{step}.npz", **vars(agent.obs_stats))


def pack_rng(state):
    name, keys, index, cached, value = state
    return name, torch.tensor(keys.astype(np.int64)), index, cached, value


def unpack_rng(state):
    name, keys, index, cached, value = state
    return name, keys.numpy().astype(np.uint32), index, cached, value


def save_training(path, agent, env, args, step, episode, recent):
    state = {name: getattr(agent, name).state_dict() for name in PARTS}
    state['world_mse'] = agent.world_mse.copy()
    stats = agent.obs_stats
    state.update(
        config=vars(args), step=step, episode=episode, recent=list(map(float, recent)),
        log_alpha=agent.log_alpha.detach(),
        obs=(torch.as_tensor(stats.mean), torch.as_tensor(stats.var), float(stats.count)),
        td={k: (v.n, torch.as_tensor(v.m), float(v.s))
            for k, v in vars(agent.td_scaler).items() if v.n},
        python=random.getstate(), numpy=pack_rng(np.random.get_state()),
        task=pack_rng(env.unwrapped._env.task.random.get_state()),
        rng=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)
    if step % 100000 == 0 or step == args.steps:
        (path.parent / f'training_{step}.pt').hardlink_to(path)


def restore_training(path, agent, env, args, recent):
    state = torch.load(path, map_location='cpu', weights_only=True)
    saved = state["config"]
    if ("world_mse" not in state or saved.get("actor_update_freq", 1) != 1
            or any(key in state for key in ("buffer", "critic_target", "log_alpha_optimizer"))):
        raise ValueError("Expected a fully incremental checkpoint with fixed entropy")
    for key, value in vars(args).items():
        if key not in ("work_dir", "steps", "save_model", "resume"):
            if saved.get(key) != value:
                raise ValueError(f"Checkpoint mismatch for {key}")
    agent.world_mse.update(state["world_mse"])
    if state['step'] >= args.steps:
        raise ValueError('Set --steps above the checkpoint step')
    for name in PARTS:
        getattr(agent, name).load_state_dict(state[name])
    agent.log_alpha.copy_(state["log_alpha"])
    agent.alpha = agent.log_alpha.exp()
    mean, var, count = state['obs']
    agent.obs_stats.mean, agent.obs_stats.var, agent.obs_stats.count = mean.numpy(), var.numpy(), count
    for k, (n, m, s) in state['td'].items():
        stats = getattr(agent.td_scaler, k)
        stats.n, stats.m, stats.s = n, m.numpy(), s
    recent.extend(state['recent'])
    random.setstate(state['python'])
    np.random.set_state(unpack_rng(state['numpy']))
    env.unwrapped._env.task.random.set_state(unpack_rng(state['task']))
    torch.set_rng_state(state['rng'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    return state['step'], state['episode']
