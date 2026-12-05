"""Memory-bounded mathematically identical pooled REINFORCE update.

Returns/normalization are global over the entire on-policy batch. Microbatches
only accumulate one gradient; Adam steps exactly once after all transitions.
"""
import numpy as np
import torch
from minimal_study.update import norm


def global_weights(rewards, gamma=.97, correction=1, epsilon=np.finfo(np.float32).eps):
    assert rewards.ndim==2 and rewards.shape[1]==200
    running=np.zeros(rewards.shape[0],np.float64)
    returns=np.empty(rewards.shape,np.float32)
    for t in range(199,-1,-1):
        running=rewards[:,t].astype(np.float64)+float(gamma)*running
        returns[:,t]=running
    flat=torch.from_numpy(returns.reshape(-1))
    weights=(flat-flat.mean())/(flat.std(correction=correction)+float(epsilon))
    assert torch.isfinite(weights).all()
    return weights


def update_arrays(actor,optimizer,observations,actions,rewards,config,microbatch=8192):
    assert observations.shape==(*rewards.shape,3)
    assert actions.shape==(*rewards.shape,1)
    assert rewards.shape==(config.episodes_per_actor_update,200)
    assert not any([config.C,config.S,config.T,config.G])
    assert config.centering==config.scaling=='update' and config.actor_loss_reduction=='sum'
    weights=global_weights(rewards,config.gamma,config.weight_sd_correction,config.weight_sd_epsilon)
    obs=torch.from_numpy(observations.reshape(-1,3))
    act=torch.from_numpy(actions.reshape(-1,1))
    before=[p.detach().clone() for p in actor.parameters()]
    optimizer.zero_grad(set_to_none=True)
    loss_total=0.
    for start in range(0,len(weights),microbatch):
        end=min(len(weights),start+microbatch)
        loss=-(actor.log_prob(obs[start:end],act[start:end])*weights[start:end]).sum()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite microbatch loss')
        loss.backward()
        loss_total+=float(loss.detach())
    gradient_norm=norm(actor.parameters(),grad=True)
    if not np.isfinite(gradient_norm):raise FloatingPointError('Nonfinite gradient')
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in actor.parameters()):raise FloatingPointError('Nonfinite parameter')
    return dict(policy_loss_pre=loss_total,actor_gradient_norm=gradient_norm,
                actor_update_norm=norm([p-b for p,b in zip(actor.parameters(),before)]),
                policy_log_std=actor.log_std.detach().tolist(),actor_steps=1,
                gradient_microbatches=(len(weights)+microbatch-1)//microbatch,
                raw_action_clip_fraction=float(np.mean(np.abs(actions)>2)),
                training_return=float(np.mean(rewards.sum(axis=1))))
