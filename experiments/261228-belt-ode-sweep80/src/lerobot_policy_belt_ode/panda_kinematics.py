"""Analytical Franka Emika Panda forward kinematics and geometric Jacobian in pure PyTorch.

Matches ManiSkill's `panda_v2.urdf` / `panda_v3.urdf` chain (`panda_link0` -> `panda_hand_tcp`) used in
SWEEP-Bench (`ConveyorWorkspaceEnv`, where the robot base is aligned with the world frame and the conveyor
moves along world Y).

All operations are batched over arbitrary leading dimensions `[..., 7]` and differentiable in `q`.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

_HALF_PI = 0.5 * math.pi
_NEG_QUARTER_PI = -0.25 * math.pi

# (tx, ty, tz, rx, ry, rz) for the 7 revolute joints followed by 3 fixed TCP transforms from panda_v2.urdf.
_JOINT_ORIGINS: tuple[tuple[float, float, float, float, float, float], ...] = (
    (0.0, 0.0, 0.333, 0.0, 0.0, 0.0),  # panda_joint1
    (0.0, 0.0, 0.0, -_HALF_PI, 0.0, 0.0),  # panda_joint2
    (0.0, -0.316, 0.0, _HALF_PI, 0.0, 0.0),  # panda_joint3
    (0.0825, 0.0, 0.0, _HALF_PI, 0.0, 0.0),  # panda_joint4
    (-0.0825, 0.384, 0.0, -_HALF_PI, 0.0, 0.0),  # panda_joint5
    (0.0, 0.0, 0.0, _HALF_PI, 0.0, 0.0),  # panda_joint6
    (0.088, 0.0, 0.0, _HALF_PI, 0.0, 0.0),  # panda_joint7
)

# Fixed chain panda_link7 -> panda_link8 -> panda_hand -> panda_hand_tcp:
#   T_7_8      = Trans(0, 0, 0.107)
#   T_8_hand   = RotZ(-pi/4)
#   T_hand_tcp = Trans(0, 0, 0.1034)
# Combined: Trans(0, 0, 0.2104) @ RotZ(-pi/4)
_TCP_Z_OFFSET = 0.107 + 0.1034
_COS_M45 = math.cos(_NEG_QUARTER_PI)
_SIN_M45 = math.sin(_NEG_QUARTER_PI)


def _fixed_rot_x(angle: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    c = math.cos(angle)
    s = math.sin(angle)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], device=device, dtype=dtype)


def _rot_z(theta: Tensor) -> Tensor:
    """Batched 3x3 rotation matrix around local Z for angles `theta` `[...]`."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    row0 = torch.stack([c, -s, z], dim=-1)
    row1 = torch.stack([s, c, z], dim=-1)
    row2 = torch.stack([z, z, o], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def panda_fk_and_jacobian(q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Compute TCP position `[..., 3]`, TCP rotation `[..., 3, 3]`, and geometric Jacobian `[..., 6, 7]`.

    Args:
        q: Joint angles in radians of shape `[..., 7]`.

    Returns:
        tcp_pos: `[..., 3]` TCP position in robot base frame (`panda_link0`).
        tcp_rot: `[..., 3, 3]` TCP rotation matrix in robot base frame.
        jac: `[..., 6, 7]` geometric Jacobian `[J_v; J_w]` mapping `dq -> [v_tcp; w_tcp]` in base frame.
    """
    if q.shape[-1] != 7:
        raise ValueError(f"Expected 7 Panda arm joints in last dim, got shape {tuple(q.shape)}.")
    lead_shape = q.shape[:-1]
    q_flat = q.reshape(-1, 7)
    n = q_flat.shape[0]
    device, dtype = q_flat.device, q_flat.dtype

    rot = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(n, 3, 3).clone()
    pos = torch.zeros(n, 3, device=device, dtype=dtype)

    joint_positions: list[Tensor] = []
    joint_axes: list[Tensor] = []

    rx_pos = _fixed_rot_x(_HALF_PI, device, dtype)
    rx_neg = _fixed_rot_x(-_HALF_PI, device, dtype)

    for i, (tx, ty, tz, rx, _ry, _rz) in enumerate(_JOINT_ORIGINS):
        if tx != 0.0 or ty != 0.0 or tz != 0.0:
            t_local = torch.tensor([tx, ty, tz], device=device, dtype=dtype)
            pos = pos + torch.matmul(rot, t_local)
        if rx > 0.0:
            rot = torch.matmul(rot, rx_pos)
        elif rx < 0.0:
            rot = torch.matmul(rot, rx_neg)

        # Revolute joint rotates around its local Z axis (after fixed origin transform).
        joint_positions.append(pos)
        joint_axes.append(rot[:, :, 2])
        rot = torch.matmul(rot, _rot_z(q_flat[:, i]))

    # Fixed transform from panda_link7 to panda_hand_tcp: offset along link7 Z by 0.2104, then RotZ(-pi/4).
    tcp_pos = pos + _TCP_Z_OFFSET * rot[:, :, 2]
    rz_hand = torch.tensor(
        [[_COS_M45, -_SIN_M45, 0.0], [_SIN_M45, _COS_M45, 0.0], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )
    tcp_rot = torch.matmul(rot, rz_hand)

    j_lin_cols = [
        torch.linalg.cross(z_i, tcp_pos - p_i, dim=-1)
        for z_i, p_i in zip(joint_axes, joint_positions, strict=True)
    ]
    j_lin = torch.stack(j_lin_cols, dim=-1)  # [N, 3, 7]
    j_ang = torch.stack(joint_axes, dim=-1)  # [N, 3, 7]
    jac = torch.cat([j_lin, j_ang], dim=-2)  # [N, 6, 7]

    return (
        tcp_pos.reshape(*lead_shape, 3),
        tcp_rot.reshape(*lead_shape, 3, 3),
        jac.reshape(*lead_shape, 6, 7),
    )


def panda_belt_pinv_column(
    q: Tensor,
    *,
    axis: int = 1,
    damping: float = 0.05,
    max_norm: float = 15.0,
) -> Tensor:
    """Damped least-squares joint-space vector `dq / ds` `[..., 7]` for unit TCP translation along `axis`.

    Solves `min ||J_6 dq - e_axis||^2 + damping^2 ||dq||^2` so the end-effector translates along the belt
    axis (`axis=1` = world Y in SWEEP-Bench) while holding X, Z, and orientation fixed.

    Args:
        q: Joint angles in radians of shape `[..., 7]`.
        axis: Cartesian translation axis (`0=X, 1=Y, 2=Z`). Default `1` (SWEEP-Bench belt axis).
        damping: Levenberg-Marquardt damping `lambda` in meters/rad (prevents singular blowup).
        max_norm: Optional safety clamp on the L2 norm of the returned joint vector (rad per meter).

    Returns:
        dq_ds: `[..., 7]` joint velocity per unit belt velocity (`rad / m`).
    """
    if axis not in (0, 1, 2):
        raise ValueError(f"`axis` must be 0, 1, or 2. Got {axis}.")
    _, _, jac = panda_fk_and_jacobian(q.float())
    lead_shape = q.shape[:-1]
    j_flat = jac.reshape(-1, 6, 7)
    n = j_flat.shape[0]
    eye6 = torch.eye(6, device=q.device, dtype=torch.float32).unsqueeze(0).expand(n, 6, 6)
    gram = torch.bmm(j_flat, j_flat.transpose(1, 2)) + (damping * damping) * eye6  # [N, 6, 6]
    rhs = torch.zeros(n, 6, 1, device=q.device, dtype=torch.float32)
    rhs[:, axis, 0] = 1.0
    sol = torch.linalg.solve(gram, rhs)  # [N, 6, 1]
    dq_ds = torch.bmm(j_flat.transpose(1, 2), sol).squeeze(-1)  # [N, 7]
    if max_norm > 0.0:
        norms = dq_ds.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = torch.clamp(max_norm / norms, max=1.0)
        dq_ds = dq_ds * scale
    return dq_ds.reshape(*lead_shape, 7).to(dtype=q.dtype)
