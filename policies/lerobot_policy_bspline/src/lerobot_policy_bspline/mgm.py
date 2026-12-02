"""Midpoint Generative Models (arXiv 2605.29920) as a one-step generative spline head (`bspline_mode="mgm"`).

The generator is `onestep`'s UNet fed noise instead of zeros: ``ctrl = G(z, obs)`` with ``z ~ N(0, I)`` of
shape ``(n_fine, action_dim)``, decoded on the same fixed knot grid. It is trained against the
demonstrations' least-squares control points ``x1`` with the MGM objective:

- ``x0 = G(z, obs)``, ``t ~ U[0, 1/2]`` and a hidden flip ``b ~ Bernoulli(1/2)`` give the observation
  ``x~ = x_t`` or ``x_{1-t}`` of the linear interpolant ``x_t = (1 - t) x0 + t x1``, plus
  ``sqrt(mgm_noise * t (1 - t)) * eps``.
- A vector-valued critic ``f(x~, t, obs)`` (a second UNet, initialised as a copy of G's, with ``t`` in the
  timestep embedding) regresses ``x1 - x0``: Flow Matching on the flipped observation.
- G minimises ``2 <f, x1 - x0> - |f|^2`` through the frozen critic.

Both losses come from one forward and one backward: the critic loss sees ``x0`` detached and the generator
loss sees the critic's parameters and the observation features detached, so each loss trains only its own
network. The observation encoder is trained by the critic loss only. The critic is not used at inference.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from torch.func import functional_call

from lerobot.utils.constants import ACTION

from .configuration_bspline import BsplineConfig
from .planbind import PlanBindModel


class MgmModel(PlanBindModel):
    """`PlanBindModel` whose UNet is a noise-to-control-points generator, plus the MGM critic."""

    def __init__(self, config: BsplineConfig):
        """Build the generator modules and a critic UNet that starts as a copy of the generator's."""
        super().__init__(config)
        self.critic = copy.deepcopy(self.unet)

    def sample(self, global_cond: Tensor, z: Tensor | None = None) -> Tensor:
        """Fine control points ``(B, n_fine, D)`` from noise `z` (drawn when None) in one UNet call."""
        if z is None:
            z = torch.randn(
                global_cond.shape[0],
                self.n_fine,
                self.config.action_feature.shape[0],
                device=global_cond.device,
                dtype=global_cond.dtype,
            )
        role = torch.zeros(global_cond.shape[0], dtype=torch.long, device=global_cond.device)
        return self._run_unet(z, role, global_cond)

    def _critic(self, x: Tensor, t: Tensor, global_cond: Tensor, frozen: bool = False) -> Tensor:
        """Critic output at time ``t`` (B,); `frozen` lets gradients reach the inputs but not the weights."""
        net = self.critic
        if frozen:
            params = {name: p.detach() for name, p in self.critic.named_parameters()}

            def net(*args, **kwargs):
                return functional_call(self.critic, params, args, kwargs)

        return self._run_unet(x, t * self.config.num_train_timesteps, global_cond, net=net)

    def _flipped(self, x1: Tensor, x0: Tensor, noisy: bool) -> tuple[Tensor, Tensor]:
        """Times ``t`` (B,) and the flipped stochastic interpolant between generated `x0` and data `x1`."""
        t = 0.5 * torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        tt = t[:, None, None]
        x_t = (1 - tt) * x0 + tt * x1
        x_1mt = tt * x0 + (1 - tt) * x1
        if noisy and self.config.mgm_noise > 0:
            # sigma_t = sigma_{1-t} and only one branch is kept per sample, so one draw serves both.
            noise = torch.randn_like(x_t) * (self.config.mgm_noise * tt * (1 - tt)).sqrt()
            x_t, x_1mt = x_t + noise, x_1mt + noise
        flip = torch.rand(x1.shape[0], device=x1.device) < 0.5
        return t, torch.where(flip[:, None, None], x_1mt, x_t)

    def losses(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Critic and generator losses of one batch (mean over control points and action dims)."""
        actions = batch[ACTION][:, : self.config.bspline_window]
        x1 = torch.einsum("nw,bwd->bnd", self.fine_fit, actions)
        global_cond = self._prepare_global_conditioning(batch)
        cond = global_cond.detach()
        x0 = self.sample(cond)

        t, x = self._flipped(x1, x0.detach(), noisy=True)
        critic_loss = F.mse_loss(self._critic(x, t, global_cond), x1 - x0.detach())

        t, x = self._flipped(x1, x0, noisy=self.config.mgm_noise_on_generator)
        f = self._critic(x, t, cond, frozen=True)
        gen_loss = (2 * f * (x1 - x0) - f.square()).mean()
        return critic_loss, gen_loss
