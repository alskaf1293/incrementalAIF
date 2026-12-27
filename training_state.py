"""Episode-boundary checkpoints for normalized Cartpole runs, after evaluation."""
import random

import numpy as np
import torch


PARTS = ('actor', 'critic', 'critic_target', 'decoder', 'transition',
         'actor_optimizer', 'critic_optimizer', 'encoder_optimizer',
         'decoder_optimizer', 'log_alpha_optimizer')
BUFFER = ('obses', 'next_obses', 'actions', 'rewards', 'not_dones')


def pack_rng(state):
    name, keys, index, cached, value = state
    return name, torch.tensor(keys.astype(np.int64)), index, cached, value


def unpack_rng(state):
    name, keys, index, cached, value = state
    return name, keys.numpy().astype(np.uint32), index, cached, value


def save_training(path, agent, replay, env, args, step, episode, recent):
    state = {name: getattr(agent, name).state_dict() for name in PARTS
             if getattr(agent, name) is not None}
    if agent.world_mse is not None:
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
    if replay is not None:
        end = replay.capacity if replay.full else replay.idx
        state['buffer'] = {key: torch.from_numpy(getattr(replay, key)[:end])
                           for key in BUFFER}
        state['idx'], state['full'] = replay.idx, replay.full
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)
    if step % 100000 == 0 or step == args.num_train_steps - 1:
        (path.parent / f'training_{step}.pt').hardlink_to(path)


def restore_training(path, agent, replay, env, args, recent):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state["config"].get("no_target_encoder", False) != args.no_target_encoder:
        raise ValueError("Checkpoint differs from --no-target-encoder setting")
    if state['config'].get('single_critic', False) != args.single_critic:
        raise ValueError('Checkpoint differs from --single-critic setting')
    if ('log_alpha_optimizer' in state) != (agent.log_alpha_optimizer is not None):
        raise ValueError('Checkpoint entropy tuning differs from --fixed-alpha setting')
    if ('world_mse' in state) != (agent.world_mse is not None):
        raise ValueError('Checkpoint differs from --world-stabilizers setting')
    if agent.world_mse is not None:
        agent.world_mse.update(state['world_mse'])
    if ('critic_target' in state) != (agent.critic_target is not None):
        raise ValueError('Checkpoint target network setting differs from --no-target')
    for k, value in state['config'].items():
        if k not in ('work_dir', 'num_train_steps', 'save_model', 'save_tb', 'resume'):
            if getattr(args, k) != value:
                raise ValueError(f'Checkpoint mismatch for {k}')
    if state['step'] >= args.num_train_steps - 1:
        raise ValueError('Set --steps above the checkpoint step')
    for name in PARTS:
        if getattr(agent, name) is not None:
            getattr(agent, name).load_state_dict(state[name])
    with torch.no_grad():
        agent.log_alpha.copy_(state['log_alpha'])
    mean, var, count = state['obs']
    agent.obs_stats.mean, agent.obs_stats.var, agent.obs_stats.count = mean.numpy(), var.numpy(), count
    for k, (n, m, s) in state['td'].items():
        stats = getattr(agent.td_scaler, k)
        stats.n, stats.m, stats.s = n, m.numpy(), s
    if replay is not None:
        replay.idx, replay.full = state['idx'], state['full']
        for key, data in state['buffer'].items():
            getattr(replay, key)[:len(data)] = data.numpy()
    recent.extend(state['recent'])
    random.setstate(state['python'])
    np.random.set_state(unpack_rng(state['numpy']))
    env.unwrapped._env.task.random.set_state(unpack_rng(state['task']))
    torch.set_rng_state(state['rng'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    return state['step'], state['episode']
