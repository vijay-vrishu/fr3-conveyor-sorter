# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco>=3.2.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Interactive live 3D viewer for the Franka FR3 AUTO-ECU-H1 conveyor sorter."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from motion_controller import (
    FR3Kinematics,
    GRIPPER_CLOSE_CTRL,
    GRIPPER_OPEN_CTRL,
    HOME_ARM_QPOS,
    check_part_in_bin,
    get_arm_qpos,
    interpolate_joint_step,
    set_arm_ctrl,
    set_conveyor_speed,
    set_gripper_ctrl,
    top_down_grasp_rotation,
)
from scene_builder import BELT_THICKNESS_M, SpawnedPart, build_conveyor_cell
from spec_loader import InspectionResult, classify_part, get_bin_pose, load_spec


def _quat_to_yaw(quat: np.ndarray) -> float:
  w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
  return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _part_pose_and_vel(data: mujoco.MjData, part: SpawnedPart) -> tuple[np.ndarray, float, float]:
  jnt = data.joint(part.joint_name)
  return jnt.qpos[:3].copy(), _quat_to_yaw(jnt.qpos[3:7]), float(jnt.qvel[1])


def _make_batch(rng: np.random.Generator, batch_idx: int) -> list[tuple[str, float, float]]:
  if batch_idx == 0:
    return [
        ("ECU-STD", -0.015, math.radians(10.0)),
        ("ECU-HV", 0.012, math.radians(-12.0)),
        ("ECU-DEF-OVERSIZE", -0.010, math.radians(6.0)),
        ("ECU-DEF-MISSING-TAB", 0.015, math.radians(-8.0)),
    ]
  variants = ["ECU-STD", "ECU-HV", "ECU-DEF-OVERSIZE", "ECU-DEF-MISSING-TAB"]
  rng.shuffle(variants)
  return [
      (v, float(rng.uniform(-0.025, 0.025)), float(rng.uniform(-0.26, 0.26)))
      for v in variants
  ]


def _setup_batch(spec_cfg: dict, schedule: list[tuple[str, float, float]]):
  scene_spec, spawned = build_conveyor_cell(spec_cfg, schedule)
  model = scene_spec.compile()
  data = mujoco.MjData(model)

  for i, q_val in enumerate(HOME_ARM_QPOS, start=1):
    data.joint(f"fr3_joint{i}").qpos[0] = float(q_val)
  set_arm_ctrl(data, HOME_ARM_QPOS)
  set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)

  belt_speed = float(spec_cfg["conveyor"]["belt_speed_mps"])
  set_conveyor_speed(data, belt_speed)
  data.joint("conveyor_belt_joint").qvel[0] = belt_speed
  for part in spawned:
    data.joint(part.joint_name).qvel[1] = belt_speed

  mujoco.mj_forward(model, data)
  return model, data, spawned, FR3Kinematics(model)


def run_interactive(
    speed_factor: float = 1.0,
    loop: bool = True,
    smoke_steps: int = 0,
) -> None:
  spec_cfg = load_spec()
  conv_cfg = spec_cfg["conveyor"]
  belt_speed = float(conv_cfg["belt_speed_mps"])
  belt_top_z = float(conv_cfg["belt_center_m"][2]) + BELT_THICKNESS_M * 0.5
  insp_y = float(conv_cfg["inspection_y_m"])
  pick_y_min, pick_y_max = float(conv_cfg["pick_window_y_m"][0]), float(conv_cfg["pick_window_y_m"][1])
  hover_clear_z = belt_top_z + 0.145
  carry_z = belt_top_z + 0.175

  rng = np.random.default_rng(42)
  batch_idx = 0
  model, data, spawned, ik = _setup_batch(spec_cfg, _make_batch(rng, batch_idx))

  def step_controller(
      state_dict: dict,
      model_: mujoco.MjModel,
      data_: mujoco.MjData,
      spawned_: list[SpawnedPart],
      ik_: FR3Kinematics,
  ) -> None:
    dt = float(model_.opt.timestep)
    t = float(data_.time)
    set_conveyor_speed(data_, belt_speed)

    for part in spawned_:
      if part.part_id in state_dict["inspected"]:
        continue
      pos, yaw, _ = _part_pose_and_vel(data_, part)
      if pos[1] >= insp_y:
        res = classify_part(
            part_id=part.part_id,
            measured_size_m=part.size_m,
            measured_mass_kg=part.mass_kg,
            corner_tabs=part.corner_tabs,
            yaw_rad=yaw,
            spec=spec_cfg,
        )
        state_dict["inspected"][part.part_id] = res
        state_dict["queue"].append(part)
        state_dict["classified_bin"][part.part_id] = res.target_bin
        print(
            f"[batch {batch_idx + 1} | t={t:5.2f}s] INSPECT {part.part_id} "
            f"({part.variant}) -> {res.target_bin}"
        )

    st = state_dict["state"]
    active_part: SpawnedPart | None = state_dict["active_part"]
    active_result: InspectionResult | None = state_dict["active_result"]
    q_cmd: np.ndarray = state_dict["q_cmd"]

    if st == "IDLE":
      while state_dict["queue"]:
        cand = state_dict["queue"][0]
        cpos, _, _ = _part_pose_and_vel(data_, cand)
        if cpos[1] > pick_y_max:
          state_dict["missed"].add(cand.part_id)
          state_dict["queue"].pop(0)
        elif cpos[1] >= pick_y_min:
          state_dict["active_part"] = state_dict["queue"].pop(0)
          state_dict["active_result"] = state_dict["inspected"][state_dict["active_part"].part_id]
          state_dict["state"] = "APPROACH_TRACK"
          state_dict["state_t0"] = t
          set_gripper_ctrl(data_, GRIPPER_OPEN_CTRL)
          break
        else:
          break
      q_cmd = interpolate_joint_step(q_cmd, HOME_ARM_QPOS, 1.4, dt)

    elif st == "APPROACH_TRACK" and active_part is not None:
      ppos, pyaw, pvy = _part_pose_and_vel(data_, active_part)
      target_pos = np.array([ppos[0], ppos[1] + max(0.0, pvy) * 0.14, hover_clear_z])
      res_ik = ik_.solve_ik(target_pos, top_down_grasp_rotation(pyaw), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.2, dt)
      set_gripper_ctrl(data_, GRIPPER_OPEN_CTRL)
      tcp = data_.site("hand_tcp_site").xpos
      if (np.linalg.norm(tcp[:2] - ppos[:2]) < 0.025 and abs(tcp[2] - hover_clear_z) < 0.03) or (
          t - state_dict["state_t0"] > 1.4
      ):
        state_dict["state"] = "DESCEND_TRACK"
        state_dict["state_t0"] = t

    elif st == "DESCEND_TRACK" and active_part is not None:
      ppos, pyaw, pvy = _part_pose_and_vel(data_, active_part)
      grasp_z = belt_top_z + float(spec_cfg["variants"][active_part.variant]["grasp_z_offset_m"])
      target_pos = np.array([ppos[0], ppos[1] + max(0.0, pvy) * 0.08, grasp_z])
      res_ik = ik_.solve_ik(target_pos, top_down_grasp_rotation(pyaw), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.4, dt)
      set_gripper_ctrl(data_, GRIPPER_OPEN_CTRL)
      tcp = data_.site("hand_tcp_site").xpos
      if (np.linalg.norm(tcp[:2] - ppos[:2]) < 0.016 and abs(tcp[2] - grasp_z) < 0.014) or (
          t - state_dict["state_t0"] > 1.1
      ):
        state_dict["state"] = "GRASP_HOLD"
        state_dict["state_t0"] = t
        set_gripper_ctrl(data_, GRIPPER_CLOSE_CTRL)

    elif st == "GRASP_HOLD" and active_part is not None:
      ppos, pyaw, pvy = _part_pose_and_vel(data_, active_part)
      grasp_z = belt_top_z + float(spec_cfg["variants"][active_part.variant]["grasp_z_offset_m"])
      target_pos = np.array([ppos[0], ppos[1] + max(0.0, pvy) * 0.04, grasp_z])
      res_ik = ik_.solve_ik(target_pos, top_down_grasp_rotation(pyaw), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.0, dt)
      set_gripper_ctrl(data_, GRIPPER_CLOSE_CTRL)
      if t - state_dict["state_t0"] > 0.55:
        state_dict["state"] = "LIFT"
        state_dict["state_t0"] = t

    elif st == "LIFT" and active_part is not None:
      ppos, pyaw, _ = _part_pose_and_vel(data_, active_part)
      res_ik = ik_.solve_ik(np.array([ppos[0], ppos[1], carry_z]), top_down_grasp_rotation(pyaw), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 1.8, dt)
      set_gripper_ctrl(data_, GRIPPER_CLOSE_CTRL)
      if data_.site("hand_tcp_site").xpos[2] >= carry_z - 0.028 or (t - state_dict["state_t0"] > 0.90):
        state_dict["state"] = "MOVE_TO_BIN"
        state_dict["state_t0"] = t

    elif st == "MOVE_TO_BIN" and active_part is not None and active_result is not None:
      bin_center, drop_z = get_bin_pose(spec_cfg, active_result.target_bin)
      same_bin = sum(
          1 for pid in state_dict["completed"] if state_dict["classified_bin"][pid] == active_result.target_bin
      )
      x_off = -0.045 if same_bin == 1 else (0.045 if same_bin >= 2 else 0.0)
      if active_result.target_bin == "REJECT" and same_bin == 0:
        x_off = 0.042
      target_pos = np.array([bin_center[0] + x_off, bin_center[1], max(drop_z + 0.02, carry_z - 0.02)])
      res_ik = ik_.solve_ik(target_pos, top_down_grasp_rotation(0.0), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.0, dt)
      set_gripper_ctrl(data_, GRIPPER_CLOSE_CTRL)
      if np.linalg.norm(get_arm_qpos(data_) - res_ik.q_arm) < 0.08 or (t - state_dict["state_t0"] > 2.2):
        state_dict["state"] = "RELEASE"
        state_dict["state_t0"] = t
        set_gripper_ctrl(data_, GRIPPER_OPEN_CTRL)

    elif st == "RELEASE" and active_part is not None:
      set_gripper_ctrl(data_, GRIPPER_OPEN_CTRL)
      if t - state_dict["state_t0"] > 0.45:
        state_dict["completed"].add(active_part.part_id)
        print(f"[batch {batch_idx + 1} | t={t:5.2f}s] RELEASED {active_part.part_id} -> {active_result.target_bin}")
        state_dict["active_part"] = None
        state_dict["active_result"] = None
        state_dict["state"] = "RETREAT"
        state_dict["state_t0"] = t

    elif st == "RETREAT":
      set_gripper_ctrl(data_, GRIPPER_OPEN_CTRL)
      q_cmd = interpolate_joint_step(q_cmd, HOME_ARM_QPOS, 2.0, dt)
      if np.linalg.norm(get_arm_qpos(data_) - HOME_ARM_QPOS) < 0.14 or (t - state_dict["state_t0"] > 1.2):
        state_dict["state"] = "IDLE"
        state_dict["state_t0"] = t

    state_dict["q_cmd"] = q_cmd
    set_arm_ctrl(data_, q_cmd)

  def fresh_state() -> dict:
    return {
        "inspected": {},
        "classified_bin": {},
        "queue": [],
        "completed": set(),
        "missed": set(),
        "active_part": None,
        "active_result": None,
        "state": "IDLE",
        "state_t0": 0.0,
        "q_cmd": HOME_ARM_QPOS.copy(),
        "finish_time": None,
    }

  state_dict = fresh_state()

  if smoke_steps > 0:
    for _ in range(smoke_steps):
      step_controller(state_dict, model, data, spawned, ik)
      mujoco.mj_step(model, data)
    print(f"SMOKE OK: stepped {smoke_steps} ticks, sim_time={data.time:.3f}s")
    return

  print("Launching MuJoCo interactive viewer... (Drag to orbit, scroll to zoom, Space to pause, Esc to quit)")
  with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.35, 0.0, 0.50]
    viewer.cam.distance = 2.15
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -26.0

    while viewer.is_running():
      t_wall0 = time.perf_counter()
      step_controller(state_dict, model, data, spawned, ik)
      mujoco.mj_step(model, data)
      viewer.sync()

      if len(state_dict["completed"]) + len(state_dict["missed"]) == len(spawned) and state_dict["state"] == "IDLE":
        if state_dict["finish_time"] is None:
          state_dict["finish_time"] = float(data.time)
          ok = sum(
              1 for p in spawned if check_part_in_bin(data, p.body_name, spec_cfg["bins"][p.expected_bin])
          )
          print(f"=== Batch {batch_idx + 1} complete: {ok}/{len(spawned)} sorted correctly ===")
        elif float(data.time) - state_dict["finish_time"] >= 1.8:
          if not loop:
            break
          # Reset same model in-place cleanly with shuffled arrival order & poses.
          batch_idx += 1
          mujoco.mj_resetData(model, data)
          for i, q_val in enumerate(HOME_ARM_QPOS, start=1):
            data.joint(f"fr3_joint{i}").qpos[0] = float(q_val)
          set_arm_ctrl(data, HOME_ARM_QPOS)
          set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)
          set_conveyor_speed(data, belt_speed)
          data.joint("conveyor_belt_joint").qvel[0] = belt_speed
          cx, _, _ = conv_cfg["belt_center_m"]
          spawn_y0 = float(conv_cfg["spawn_y_m"])
          slot_order = list(range(len(spawned)))
          rng.shuffle(slot_order)
          for slot_idx, part in zip(slot_order, spawned):
            x_off = float(rng.uniform(-0.025, 0.025))
            yaw = float(rng.uniform(-0.26, 0.26))
            jnt = data.joint(part.joint_name)
            jnt.qpos[:3] = [cx + x_off, spawn_y0 - slot_idx * 0.38, belt_top_z + 0.001]
            half = 0.5 * yaw
            jnt.qpos[3:7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
            jnt.qvel[:] = [0.0, belt_speed, 0.0, 0.0, 0.0, 0.0]
          mujoco.mj_forward(model, data)
          state_dict = fresh_state()
          print(f"--- Starting batch {batch_idx + 1} ---")

      dt_target = float(model.opt.timestep) / max(0.1, speed_factor)
      sleep_s = dt_target - (time.perf_counter() - t_wall0)
      if sleep_s > 0.0:
        time.sleep(sleep_s)


def main() -> None:
  parser = argparse.ArgumentParser(description="Interactive MuJoCo viewer for FR3 conveyor sorter.")
  parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 1.5).")
  parser.add_argument("--once", action="store_true", help="Run a single batch instead of looping.")
  parser.add_argument("--smoke-steps", type=int, default=0, help="Headless smoke-test step count.")
  args = parser.parse_args()
  run_interactive(speed_factor=args.speed, loop=not args.once, smoke_steps=args.smoke_steps)


if __name__ == "__main__":
  main()
