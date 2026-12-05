"""Explicit mechanism and numerical settings, independent of run/seed permissions."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Config:
    implementation: str = "canonical"
    node_id: str = "hf64"
    config_id: str = "diagnostic"
    gamma: float = .97
    actor_lr: float = .0003
    initial_log_std: float = -.5
    episodes_per_actor_update: int = 1
    C: bool = False
    S: bool = False
    T: bool = False
    G: bool = False
    gae_lambda: float = 1.0
    critic_lr: float | None = None
    critic_fit_iterations: int = 0
    centering: str = "episode"
    scaling: str = "episode"
    weight_sd_correction: int = 1
    weight_sd_epsilon: float = 1.1920928955078125e-7
    actor_loss_reduction: str = "sum"
    adam_epsilon: float = 1e-8
    env_id: str = "Pendulum-v1"
    episode_horizon: int = 200

    def validate(self):
        if self.implementation not in {"canonical", "source_hf", "source_vpg"}:
            raise ValueError("Unknown implementation path")
        if self.env_id != "Pendulum-v1" or self.episode_horizon != 200:
            raise ValueError("This study fixes Pendulum-v1 to complete 200-step episodes")
        if any(type(getattr(self, k)) is not bool for k in ("C", "S", "T", "G")):
            raise ValueError("Mechanism switches must be Boolean")
        if (self.S or self.T or self.G) and not self.C:
            raise ValueError("Baseline, tail and GAE require a critic")
        if self.G and not self.S:
            raise ValueError("Conventional GAE requires baseline subtraction")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("Invalid discount/lambda")
        if not self.G and self.gae_lambda != 1:
            raise ValueError("Lambda below one must be an explicit G mechanism")
        if self.G and self.gae_lambda == 1:
            raise ValueError("Lambda=1 is MC-baseline, not a distinct G mechanism")
        if type(self.episodes_per_actor_update) is not int or self.episodes_per_actor_update < 1:
            raise ValueError("Batch must contain a positive integral number of episodes")
        if type(self.critic_fit_iterations) is not int or self.critic_fit_iterations < 0:
            raise ValueError("Invalid critic step count")
        if self.C and (self.critic_lr is None or self.critic_lr <= 0):
            raise ValueError("Enabled critic needs positive learning rate")
        if not self.C and (self.critic_fit_iterations or self.critic_lr is not None):
            raise ValueError("Absent critic cannot carry fitting settings")
        if self.centering not in {"none", "episode", "update"} or self.scaling not in {"none", "episode", "update"}:
            raise ValueError("Unknown normalization scope")
        if self.weight_sd_correction not in (0, 1) or self.weight_sd_epsilon < 0:
            raise ValueError("Invalid standard-deviation convention")
        if self.actor_loss_reduction not in {"sum", "mean"}:
            raise ValueError("Unknown actor loss reduction")
        numeric = [self.gamma, self.actor_lr, self.initial_log_std, self.gae_lambda,
                   self.weight_sd_epsilon, self.adam_epsilon]
        if self.critic_lr is not None:
            numeric.append(self.critic_lr)
        if not all(math.isfinite(v) for v in numeric) or self.actor_lr <= 0 or self.adam_epsilon < 0:
            raise ValueError("Nonfinite or invalid numerical setting")
        if self.implementation == "source_hf" and (self.C or self.episodes_per_actor_update != 1 or
                self.centering != "episode" or self.scaling != "episode" or
                self.weight_sd_correction != 1 or self.weight_sd_epsilon != 1.1920928955078125e-7 or
                self.actor_loss_reduction != "sum"):
            raise ValueError("source_hf requires literal archived HF mechanism/convention")
        if self.implementation == "source_vpg" and (not (self.C and self.S and self.T and self.G) or
                self.centering != "update" or self.scaling != "update" or
                self.weight_sd_correction != 0 or self.weight_sd_epsilon != 0 or
                self.actor_loss_reduction != "mean"):
            raise ValueError("source_vpg requires literal corrected VPG mechanism/convention")
        return self

    @property
    def steps_per_update(self):
        return self.episode_horizon * self.episodes_per_actor_update

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_manifest(cls, row, **overrides):
        allowed = set(cls.__dataclass_fields__)
        data = {k: v for k, v in row.items() if k in allowed}
        if data.get("weight_sd_epsilon") == "float32_machine_epsilon":
            data["weight_sd_epsilon"] = 1.1920928955078125e-7
        data.update(overrides)
        obj = cls(**data).validate()
        if row.get("training_steps_per_actor_update", obj.steps_per_update) != obj.steps_per_update:
            raise ValueError("Manifest transition-count mismatch")
        return obj
