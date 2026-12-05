"""Old-value estimators with orthogonal baseline/tail/GAE and normalization switches."""
import numpy as np
import torch


def discounted_sum(values, discount, tail=0.):
    """Common arithmetic: Python float backward recurrence; cast only at output."""
    result = [0.] * len(values)
    running = float(tail)
    for i in reversed(range(len(values))):
        running = float(values[i]) + float(discount) * running
        result[i] = running
    return np.asarray(result, dtype=np.float32)


def should_bootstrap(terminated, truncated, manual_timeout=False, enabled=True):
    if not (terminated or truncated or manual_timeout):
        raise ValueError("Bootstrap decision is only defined at an episode boundary")
    return bool(enabled and not terminated)


def episode_weights(episode, config):
    rewards = episode["rewards"]
    if not len(rewards):
        raise ValueError("Empty episode")
    values = np.asarray(episode.get("values", np.zeros(len(rewards))), dtype=np.float32)
    if values.shape != (len(rewards),):
        raise ValueError("One old value required per reward")
    tail_enabled = should_bootstrap(episode.get("terminated", False), episode.get("truncated", True),
                                   episode.get("manual_timeout", False), config.T)
    tail = episode.get("final_value", 0.) if tail_enabled else 0
    if config.implementation == "source_vpg":
        from scipy.signal import lfilter
        # Preserve np.append promotion in the archived buffer (float32 bootstrap, int zero).
        tail = np.asarray(tail, dtype=np.float32) if tail_enabled else 0
        rews = np.append(np.asarray(rewards, dtype=np.float32), tail)
        vals = np.append(values, tail)
        deltas = rews[:-1] + config.gamma * vals[1:] - vals[:-1]
        weights = lfilter([1], [1, -float(config.gamma * config.gae_lambda)], deltas[::-1])[::-1].astype(np.float32)
        targets = lfilter([1], [1, -float(config.gamma)], rews[::-1])[::-1][:-1].astype(np.float32)
    else:
        targets = discounted_sum(rewards, config.gamma, tail)
        if config.G:
            next_values = [float(v) for v in values[1:]] + [float(tail)]
            deltas = [float(r) + config.gamma * nv - float(v) for r, nv, v in zip(rewards, next_values, values)]
            weights = discounted_sum(deltas, config.gamma * config.gae_lambda)
        elif config.S:
            weights = targets - values
        else:
            weights = targets.copy()
    return torch.tensor(weights, dtype=torch.float32).detach(), torch.tensor(targets, dtype=torch.float32).detach()


def normalize_weights(episode_weights_list, config):
    """Scopes are independent; SD always computed from original, uncentered weights."""
    original = [w.detach().to(dtype=torch.float32) for w in episode_weights_list]
    if not original or any(w.ndim != 1 or not len(w) for w in original):
        raise ValueError("Expected nonempty one-dimensional episode weights")
    pooled = torch.cat(original)
    if not torch.isfinite(pooled).all():
        raise FloatingPointError("Nonfinite actor weights")
    if config.implementation == "source_vpg":
        a = pooled.numpy().copy()
        mean = np.sum(a) / len(a)
        sd = np.sqrt(np.sum((a - mean) ** 2) / len(a))
        if not np.isfinite(sd) or sd <= 0:
            raise FloatingPointError("Zero/nonfinite source VPG standard deviation")
        return torch.as_tensor((a - mean) / sd, dtype=torch.float32).detach()
    result = []
    for w in original:
        center_ref = pooled if config.centering == "update" else w
        scale_ref = pooled if config.scaling == "update" else w
        out = w - center_ref.mean() if config.centering != "none" else w.clone()
        if config.scaling != "none":
            if len(scale_ref) <= config.weight_sd_correction:
                raise ValueError("SD degrees of freedom exhausted")
            sd = scale_ref.std(correction=config.weight_sd_correction)
            denom = sd + config.weight_sd_epsilon
            if not torch.isfinite(denom) or denom <= 0:
                raise FloatingPointError("Zero/nonfinite standard deviation denominator")
            out = out / denom
        result.append(out)
    out = torch.cat(result).detach()
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite normalized actor weights")
    return out


def build_weights(episodes, config):
    pieces = [episode_weights(ep, config) for ep in episodes]
    weights = normalize_weights([x[0] for x in pieces], config)
    targets = torch.cat([x[1] for x in pieces]).detach()
    return weights, targets
