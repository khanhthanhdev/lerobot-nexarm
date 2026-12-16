"""MeanFlow objective that runs the head once per training step.

`dem`'s objective runs the head twice: inside the Jacobian-vector product for the velocity and its time
derivative, then again with autograd for the hidden state of the dispersive regularizer. Both passes see
the same `(z, r, t)` and context, so the second repeats the first's primal. Here the hidden state leaves the
Jacobian-vector product as its auxiliary output. The loss, its random draws and its gradients are those of
`dem`'s objective.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from dem.head import MeanFlowObjective
from torch import Tensor, nn


class SinglePassMeanFlowObjective(MeanFlowObjective):
    """`MeanFlowObjective` whose dispersive term reuses the Jacobian-vector product's forward pass."""

    def loss(self, model: nn.Module, x: Tensor, cond: dict) -> tuple[Tensor, dict]:
        """MeanFlow loss on normalized chunks `x` `[B, H, A]`; `aux` holds `raw_mse` and, if enabled, `disp`."""
        if "_ctx" not in cond and hasattr(model, "build_ctx"):
            # The context does not depend on (z, r, t): build it once, outside the Jacobian-vector product.
            # The MoT context expert's fused attention also cannot be backpropagated from inside it on CUDA.
            cond = {**cond, "_ctx": model.build_ctx(cond)}
        r, t = self.sample_rt(x.shape[0], x.device)
        eps = torch.randn_like(x)
        t_ = t[:, None, None]
        z = (1 - t_) * x + t_ * eps
        v = eps - x

        def u_fn(z_in: Tensor, r_in: Tensor, t_in: Tensor) -> tuple[Tensor, Tensor]:
            return model(z_in, r_in, t_in, cond, return_hidden=True)

        # du/dt along the trajectory: tangent (v, 0, 1) for (z, r, t).
        u, dudt, mid = torch.func.jvp(
            u_fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)), has_aux=True
        )
        u_tgt = (v - (t - r)[:, None, None] * dudt).detach()
        sq = (u - u_tgt).pow(2).mean(dim=(1, 2))
        w = (sq.detach() + self.c).pow(-self.p)
        loss = (w * sq).mean() / w.detach().mean().clamp_min(1e-8)
        aux = {"raw_mse": sq.mean().item()}
        if self.disp_w > 0:
            f = F.normalize(mid.mean(dim=1), dim=-1)
            disp = torch.log(torch.exp(-torch.cdist(f, f).pow(2) / self.disp_tau).mean())
            loss = loss + self.disp_w * disp
            aux["disp"] = disp.item()
        return loss, aux
