"""Exactly one actor update, then independent full-batch critic fitting."""
import numpy as np
import torch
from torch.distributions import Normal, kl_divergence
from .estimators import build_weights


def norm(parameters, grad=False):
    tensors = [p.grad if grad else p for p in parameters]
    return float(torch.sqrt(sum(t.detach().square().sum() for t in tensors if t is not None)))


def actor_loss(actor, observations, actions, weights, config):
    if weights.requires_grad:
        raise ValueError("Actor weights must be detached old predictions")
    if config.implementation == "source_hf":
        # Same per-step operation shapes and loss reduction as retained HF graphs.
        terms = [-actor.log_prob(o.unsqueeze(0), a.unsqueeze(0)).reshape(1) * w
                 for o, a, w in zip(observations, actions, weights)]
        losses = torch.cat(terms)
    else:
        losses = -actor.log_prob(observations, actions) * weights
    return losses.sum() if config.actor_loss_reduction == "sum" else losses.mean()


def update_batch(actor, critic, actor_optimizer, critic_optimizer, episodes, config):
    if len(episodes) != config.episodes_per_actor_update:
        raise ValueError("Only complete declared collection batches may update")
    if any(len(e["rewards"]) != config.episode_horizon for e in episodes):
        raise ValueError("Every rollout episode must contain exactly 200 transitions")
    versions = {e.get("actor_version", 0) for e in episodes}
    if len(versions) != 1:
        raise ValueError("Rollouts were not collected under one frozen policy")
    weights, targets = build_weights(episodes, config)
    observations = torch.as_tensor(np.concatenate([e["observations"] for e in episodes]), dtype=torch.float32)
    actions = torch.as_tensor(np.concatenate([e["actions"] for e in episodes]), dtype=torch.float32)
    if observations.shape != (len(weights), 3) or actions.shape != (len(weights), 1):
        raise ValueError("Observation/action shapes must be (N,3)/(N,1); broadcasting is forbidden")
    if not torch.isfinite(observations).all() or not torch.isfinite(actions).all():
        raise FloatingPointError("Nonfinite observation/raw action")
    if weights.requires_grad or targets.requires_grad:
        raise ValueError("Detached targets required")
    with torch.no_grad():
        old = actor.distribution(observations)
        old = Normal(old.loc.clone(), old.scale.clone())
        actor_before = [p.detach().clone() for p in actor.parameters()]
        critic_before = [p.detach().clone() for p in critic.parameters()] if critic else []
        value_pre = float(((critic(observations) - targets)**2).mean()) if critic else None
    # No critic optimization can occur above this actor update.
    actor_optimizer.zero_grad(set_to_none=True)
    loss = actor_loss(actor, observations, actions, weights, config)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite policy loss")
    loss.backward()
    actor_gradient_norm = norm(actor.parameters(), grad=True)
    if not np.isfinite(actor_gradient_norm):
        raise FloatingPointError("Nonfinite policy gradient")
    actor_optimizer.step()
    critic_gradient_norm = None
    for _ in range(config.critic_fit_iterations):
        critic_optimizer.zero_grad(set_to_none=True)
        value_loss = ((critic(observations) - targets) ** 2).mean()
        if not torch.isfinite(value_loss):
            raise FloatingPointError("Nonfinite critic loss")
        value_loss.backward()
        critic_gradient_norm = norm(critic.parameters(), grad=True)
        if not np.isfinite(critic_gradient_norm):
            raise FloatingPointError("Nonfinite critic gradient")
        critic_optimizer.step()
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise FloatingPointError("Nonfinite actor parameter")
    if critic and not all(torch.isfinite(p).all() for p in critic.parameters()):
        raise FloatingPointError("Nonfinite critic parameter")
    with torch.no_grad():
        policy_loss_post = float(actor_loss(actor, observations, actions, weights, config))
        new = actor.distribution(observations)
        exact_kl = float(kl_divergence(old, new).sum(-1).mean())
        actor_update_norm = norm([p - b for p, b in zip(actor.parameters(), actor_before)])
        value_post = float(((critic(observations) - targets) ** 2).mean()) if critic else None
        target_var = float(targets.var(correction=0))
        ev = 1 - float((targets - critic(observations)).var(correction=0)) / target_var if critic and target_var > 0 else None
        critic_update_norm = norm([p - b for p, b in zip(critic.parameters(), critic_before)]) if critic else None
    return dict(policy_loss_pre=float(loss.detach()), policy_loss_post=policy_loss_post,
                actor_gradient_norm=actor_gradient_norm, actor_update_norm=actor_update_norm,
                exact_gaussian_kl=exact_kl, weight_mean=float(weights.mean()),
                weight_population_sd=float(weights.std(correction=0)), value_loss_pre=value_pre,
                value_loss_post=value_post, explained_variance_post=ev,
                critic_gradient_norm_last=critic_gradient_norm, critic_update_norm=critic_update_norm,
                actor_steps=1, critic_steps=config.critic_fit_iterations,
                actor_loss_reduction=config.actor_loss_reduction, adam_epsilon=config.adam_epsilon,
                policy_log_std=actor.log_std.detach().tolist(),
                raw_action_clip_fraction=float(np.mean(np.any(np.abs(actions.numpy()) > 2, axis=-1))),
                raw_action_rms=float(torch.sqrt(actions.square().mean())),
                executed_action_rms=float(torch.sqrt(actions.clamp(-2, 2).square().mean())))
