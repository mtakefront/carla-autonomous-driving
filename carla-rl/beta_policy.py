"""Beta-distribution policy for Stable-Baselines3 PPO (continuous actions).

SB3 only ships Gaussian policies for Box actions. A Gaussian is unbounded and
its samples get clipped to [-1, 1]; Roach (arXiv 2108.08265) found Gaussian PPO
in CARLA stuck in a "standing still" local minimum and used a Beta distribution
instead, as does CaRL (arXiv 2504.17838). Here, per action dimension:

    alpha, beta = softplus(net) + 1      (>= 1: unimodal, no U shape)
    x ~ Beta(alpha, beta) in [0, 1],  action = 2x - 1 in [-1, 1]

Deterministic actions use the mean, which CaRL reports works better than the
mode. Use with: PPO(BetaPolicy, env, policy_kwargs=dict(net_arch=[...])),
with CarlaEnv(creep_throttle=0.0) (plain pedal: > 0 throttle, < 0 brake).
Loading a saved model needs this module importable (PPO.load unpickles it).
"""
import math

import torch as th
from torch import nn
from torch.distributions import Beta
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.preprocessing import get_action_dim

EPS = 1e-6  # keeps x off 0/1, where the Beta log-density is infinite


class BetaDistribution(Distribution):
    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.distribution = None

    def proba_distribution_net(self, latent_dim: int) -> nn.Module:
        # One output per (alpha, beta) per action dimension
        return nn.Linear(latent_dim, 2 * self.action_dim)

    def proba_distribution(self, params: th.Tensor) -> "BetaDistribution":
        alpha, beta = th.chunk(nn.functional.softplus(params) + 1.0, 2, dim=-1)
        self.distribution = Beta(alpha, beta)
        return self

    @staticmethod
    def _to_unit(actions: th.Tensor) -> th.Tensor:
        return ((actions + 1.0) / 2.0).clamp(EPS, 1.0 - EPS)

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        # log|dx/da| = log(1/2) per dimension (constant; kept for correctness)
        lp = self.distribution.log_prob(self._to_unit(actions)).sum(dim=-1)
        return lp - self.action_dim * math.log(2.0)

    def entropy(self) -> th.Tensor:
        return self.distribution.entropy().sum(dim=-1) + self.action_dim * math.log(2.0)

    def sample(self) -> th.Tensor:
        return 2.0 * self.distribution.rsample() - 1.0

    def mode(self) -> th.Tensor:
        return 2.0 * self.distribution.mean - 1.0  # mean, as CaRL recommends

    def actions_from_params(self, params: th.Tensor, deterministic: bool = False) -> th.Tensor:
        self.proba_distribution(params)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, params: th.Tensor):
        actions = self.actions_from_params(params)
        return actions, self.log_prob(actions)


class BetaPolicy(ActorCriticPolicy):
    """ActorCriticPolicy with a Beta action head instead of a Gaussian one."""

    def _build(self, lr_schedule) -> None:
        self.action_dist = BetaDistribution(get_action_dim(self.action_space))
        self._build_mlp_extractor()
        self.action_net = self.action_dist.proba_distribution_net(self.mlp_extractor.latent_dim_pi)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            # Same gains as SB3: the small action gain starts alpha ~ beta,
            # i.e. a wide, centred distribution (std ~0.48 in action units)
            for module, gain in ((self.features_extractor, math.sqrt(2)),
                                 (self.mlp_extractor, math.sqrt(2)),
                                 (self.action_net, 0.01), (self.value_net, 1.0)):
                module.apply(lambda m, g=gain: self.init_weights(m, gain=g))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> BetaDistribution:
        return self.action_dist.proba_distribution(self.action_net(latent_pi))
