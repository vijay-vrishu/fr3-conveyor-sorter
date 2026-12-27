"""Damped least-squares IK and moving-belt intercept controller for Franka FR3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


HOME_ARM_QPOS = np.array([0.0, -0.35, 0.0, -1.95, 0.0, 1.60, 0.7854], dtype=np.float64)
ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
ARM_ACTUATOR_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR_NAME = "hand_actuator8"
TCP_SITE_NAME = "hand_tcp_site"

GRIPPER_OPEN_CTRL = 255.0
GRIPPER_CLOSE_CTRL = 0.0


def _rotation_error_so3(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
  """Computes world-frame rotation vector error driving r_cur -> r_des."""
  r_err = r_des @ r_cur.T
  trace = float(np.clip(np.trace(r_err), -1.0, 3.0))
  cos_theta = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
  theta = float(np.arccos(cos_theta))
  skew = np.array([
      r_err[2, 1] - r_err[1, 2],
      r_err[0, 2] - r_err[2, 0],
      r_err[1, 0] - r_err[0, 1],
  ])
  if theta < 1e-6:
    return 0.5 * skew
  sin_theta = float(np.sin(theta))
  if abs(sin_theta) < 1e-5:
    return 0.5 * skew
  return (theta / (2.0 * sin_theta)) * skew


def top_down_grasp_rotation(part_yaw_rad: float) -> np.ndarray:
  """Tool frame with +Z pointing straight down (-Z world) and +Y (jaw axis) across part width."""
  # Part local +X is its length (80 mm), local +Y is its grasp width (56 mm).
  # Franka Hand fingers translate along tool +Y, so align tool +Y with part +Y.
  y_axis = np.array([-np.sin(part_yaw_rad), np.cos(part_yaw_rad), 0.0], dtype=np.float64)
  z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  x_axis = np.cross(y_axis, z_axis)
  x_axis /= np.linalg.norm(x_axis)
  return np.column_stack((x_axis, y_axis, z_axis))


@dataclass
class IKResult:
  q_arm: np.ndarray
  pos_err_m: float
  rot_err_rad: float
  converged: bool


class FR3Kinematics:
  """Dedicated scratch MjData solver for exact DLS Jacobian IK without disturbing sim state."""

  def __init__(self, model: mujoco.MjModel) -> None:
    self.model = model
    self.ik_data = mujoco.MjData(model)
    self.arm_qpos_adrs = np.array([model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES])
    self.arm_dof_adrs = np.array([model.joint(n).dofadr[0] for n in ARM_JOINT_NAMES])
    self.q_min = np.array([model.joint(n).range[0] for n in ARM_JOINT_NAMES])
    self.q_max = np.array([model.joint(n).range[1] for n in ARM_JOINT_NAMES])
    self.tcp_site_id = model.site(TCP_SITE_NAME).id
    self.jacp = np.zeros((3, model.nv), dtype=np.float64)
    self.jacr = np.zeros((3, model.nv), dtype=np.float64)

  def solve_ik(
      self,
      target_pos: np.ndarray,
      target_rot: np.ndarray,
      q_init: np.ndarray,
      max_iters: int = 140,
      pos_tol: float = 0.001,
      rot_tol: float = 0.01,
      damping: float = 0.025,
  ) -> IKResult:
    q = np.clip(q_init.copy(), self.q_min + 0.02, self.q_max - 0.02)
    q_null = HOME_ARM_QPOS
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(max_iters):
      self.ik_data.qpos[self.arm_qpos_adrs] = q
      mujoco.mj_kinematics(self.model, self.ik_data)
      mujoco.mj_comPos(self.model, self.ik_data)

      cur_pos = self.ik_data.site(TCP_SITE_NAME).xpos
      cur_rot = self.ik_data.site(TCP_SITE_NAME).xmat.reshape(3, 3)

      e_pos = target_pos - cur_pos
      e_rot = _rotation_error_so3(cur_rot, target_rot)
      pos_err = float(np.linalg.norm(e_pos))
      rot_err = float(np.linalg.norm(e_rot))
      if pos_err < pos_tol and rot_err < rot_tol:
        return IKResult(q_arm=q, pos_err_m=pos_err, rot_err_rad=rot_err, converged=True)

      mujoco.mj_jacSite(self.model, self.ik_data, self.jacp, self.jacr, self.tcp_site_id)
      j = np.vstack((self.jacp[:, self.arm_dof_adrs], self.jacr[:, self.arm_dof_adrs]))

      err = np.concatenate((e_pos, 1.0 * e_rot))
      jjt = j @ j.T + (damping ** 2) * eye6
      j_pinv = j.T @ np.linalg.solve(jjt, np.eye(6, dtype=np.float64))

      dq_task = j_pinv @ err
      null_proj = np.eye(7) - j_pinv @ j
      dq_null = 0.05 * (null_proj @ (q_null - q))
      dq = dq_task + dq_null

      step_norm = float(np.max(np.abs(dq)))
      if step_norm > 0.25:
        dq *= 0.25 / step_norm

      q = np.clip(q + dq, self.q_min + 0.01, self.q_max - 0.01)

    self.ik_data.qpos[self.arm_qpos_adrs] = q
    mujoco.mj_kinematics(self.model, self.ik_data)
    cur_pos = self.ik_data.site(TCP_SITE_NAME).xpos
    cur_rot = self.ik_data.site(TCP_SITE_NAME).xmat.reshape(3, 3)
    pos_err = float(np.linalg.norm(target_pos - cur_pos))
    rot_err = float(np.linalg.norm(_rotation_error_so3(cur_rot, target_rot)))
    return IKResult(
        q_arm=q,
        pos_err_m=pos_err,
        rot_err_rad=rot_err,
        converged=(pos_err < 0.008 and rot_err < 0.08),
    )


def get_arm_qpos(data: mujoco.MjData) -> np.ndarray:
  return np.array([data.joint(n).qpos[0] for n in ARM_JOINT_NAMES], dtype=np.float64)


def set_arm_ctrl(data: mujoco.MjData, q_arm: np.ndarray) -> None:
  for name, val in zip(ARM_ACTUATOR_NAMES, q_arm):
    data.actuator(name).ctrl[0] = float(val)


def set_gripper_ctrl(data: mujoco.MjData, ctrl: float) -> None:
  data.actuator(GRIPPER_ACTUATOR_NAME).ctrl[0] = float(ctrl)


def set_conveyor_speed(data: mujoco.MjData, speed_mps: float) -> None:
  data.actuator("conveyor_drive").ctrl[0] = float(speed_mps)


def interpolate_joint_step(
    q_current: np.ndarray,
    q_target: np.ndarray,
    max_speed_rad_s: float,
    dt: float,
) -> np.ndarray:
  """Rate-limits joint commands smoothly toward target."""
  delta = q_target - q_current
  max_step = max_speed_rad_s * dt
  max_delta = float(np.max(np.abs(delta)))
  if max_delta <= max_step or max_delta < 1e-9:
    return q_target.copy()
  return q_current + delta * (max_step / max_delta)


def check_part_in_bin(
    data: mujoco.MjData,
    body_name: str,
    bin_cfg: dict[str, Any],
) -> bool:
  """Returns True if part center rests inside the target sorting bin footprint and height."""
  px, py, pz = data.body(body_name).xpos
  cx, cy, cz = bin_cfg["center_m"]
  ix, iy, ih = bin_cfg["inner_size_m"]
  return bool(
      abs(px - cx) <= ix * 0.52
      and abs(py - cy) <= iy * 0.52
      and (cz - ih * 0.6) <= pz <= (cz + ih * 0.9)
  )
