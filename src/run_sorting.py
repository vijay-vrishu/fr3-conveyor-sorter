# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco>=3.2.0",
#   "numpy>=1.26.0",
#   "Pillow>=10.0.0",
#   "imageio>=2.34.0",
#   "imageio-ffmpeg>=0.5.0",
# ]
# ///
"""Runs the Franka FR3 AUTO-ECU-H1 conveyor sorting simulation in MuJoCo."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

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
  siny_cosp = 2.0 * (w * z + x * y)
  cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
  return math.atan2(siny_cosp, cosy_cosp)


def _save_png(rgb: np.ndarray, path: Path) -> None:
  Image.fromarray(rgb).save(path)


def _part_pose_and_vel(data: mujoco.MjData, part: SpawnedPart) -> tuple[np.ndarray, float, float]:
  """Returns (pos_xyz, yaw_rad, vy_mps) of the part."""
  jnt = data.joint(part.joint_name)
  pos = jnt.qpos[:3].copy()
  yaw = _quat_to_yaw(jnt.qpos[3:7])
  vy = float(jnt.qvel[1])
  return pos, yaw, vy


def run_simulation(record_video: bool = True, max_sim_time: float = 42.0) -> dict[str, Any]:
  spec_cfg = load_spec()
  out_dir = PROJECT_ROOT / "outputs"
  out_dir.mkdir(parents=True, exist_ok=True)

  # Mixed 4-part batch testing standard pass, HV variant pass, oversize reject, missing-tab reject.
  part_schedule = [
      ("ECU-STD", -0.015, math.radians(10.0)),
      ("ECU-HV", 0.012, math.radians(-12.0)),
      ("ECU-DEF-OVERSIZE", -0.010, math.radians(6.0)),
      ("ECU-DEF-MISSING-TAB", 0.015, math.radians(-8.0)),
  ]

  scene_spec, spawned = build_conveyor_cell(spec_cfg, part_schedule)
  model = scene_spec.compile()
  data = mujoco.MjData(model)

  # Export generated scene XML for reference & MuJoCo Studio inspection.
  (out_dir / "conveyor_cell.xml").write_text(scene_spec.to_xml(), encoding="utf-8")

  # Initialize arm at comfortable ready pose with open gripper.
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

  ik = FR3Kinematics(model)
  conv_cfg = spec_cfg["conveyor"]
  belt_top_z = float(conv_cfg["belt_center_m"][2]) + BELT_THICKNESS_M * 0.5
  insp_y = float(conv_cfg["inspection_y_m"])
  pick_y_min, pick_y_max = float(conv_cfg["pick_window_y_m"][0]), float(conv_cfg["pick_window_y_m"][1])

  # Offscreen renderer.
  renderer = mujoco.Renderer(model, height=540, width=960)
  insp_renderer = mujoco.Renderer(model, height=360, width=480)
  video_writer = None
  if record_video:
    video_path = out_dir / "fr3_conveyor_sort.mp4"
    video_writer = imageio.get_writer(str(video_path), fps=25, macro_block_size=1)

  dt = float(model.opt.timestep)
  steps_per_frame = max(1, int(round((1.0 / 25.0) / dt)))
  max_steps = int(round(max_sim_time / dt))

  inspected: dict[str, InspectionResult] = {}
  queue: list[SpawnedPart] = []
  completed_ids: set[str] = set()
  missed_ids: set[str] = set()
  active_part: SpawnedPart | None = None
  active_result: InspectionResult | None = None
  state = "IDLE"
  state_t0 = 0.0
  q_cmd = HOME_ARM_QPOS.copy()
  ik_stats: list[float] = []
  part_logs: dict[str, dict[str, Any]] = {}

  saved_inspection = False
  saved_grasp = False
  saved_overview = False
  finish_time: float | None = None

  hover_clear_z = belt_top_z + 0.145
  carry_z = belt_top_z + 0.175

  for step in range(max_steps):
    t = float(data.time)
    set_conveyor_speed(data, belt_speed)

    # Check inspection zone for newly arrived parts.
    for part in spawned:
      if part.part_id in inspected:
        continue
      pos, yaw, _ = _part_pose_and_vel(data, part)
      if pos[1] >= insp_y:
        res = classify_part(
            part_id=part.part_id,
            measured_size_m=part.size_m,
            measured_mass_kg=part.mass_kg,
            corner_tabs=part.corner_tabs,
            yaw_rad=yaw,
            spec=spec_cfg,
        )
        inspected[part.part_id] = res
        queue.append(part)
        part_logs[part.part_id] = {
            "variant_true": part.variant,
            "expected_bin": part.expected_bin,
            "classified_bin": res.target_bin,
            "passed_spec": res.passed_spec,
            "reasons": list(res.reasons),
            "inspected_t": round(t, 3),
        }
        print(
            f"[t={t:5.2f}s] INSPECT {part.part_id} ({part.variant}) -> "
            f"{res.target_bin} ({', '.join(res.reasons)})"
        )
        if not saved_inspection:
          insp_renderer.update_scene(data, camera="inspection_cam")
          _save_png(insp_renderer.render(), out_dir / "frame_inspection_cam.png")
          saved_inspection = True

    if not saved_overview and step == int(0.4 / dt):
      renderer.update_scene(data, camera="overview_cam")
      _save_png(renderer.render(), out_dir / "frame_overview.png")
      saved_overview = True

    # Drop any queued part that scrolled past pick window while arm was busy.
    if state == "IDLE":
      while queue:
        cand = queue[0]
        cpos, _, _ = _part_pose_and_vel(data, cand)
        if cpos[1] > pick_y_max:
          print(f"[t={t:5.2f}s] MISSED {cand.part_id} (y={cpos[1]:.3f} > {pick_y_max:.3f})")
          missed_ids.add(cand.part_id)
          queue.pop(0)
        elif cpos[1] >= pick_y_min:
          active_part = queue.pop(0)
          active_result = inspected[active_part.part_id]
          part_logs[active_part.part_id]["pick_start_t"] = round(t, 3)
          state = "APPROACH_TRACK"
          state_t0 = t
          set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)
          break
        else:
          # Wait until part enters pick window.
          break
      q_cmd = interpolate_joint_step(q_cmd, HOME_ARM_QPOS, 1.4, dt)

    elif state == "APPROACH_TRACK" and active_part is not None:
      ppos, pyaw, pvy = _part_pose_and_vel(data, active_part)
      lead_y = ppos[1] + max(0.0, pvy) * 0.14
      target_pos = np.array([ppos[0], lead_y, hover_clear_z], dtype=np.float64)
      target_rot = top_down_grasp_rotation(pyaw)
      res_ik = ik.solve_ik(target_pos, target_rot, q_cmd)
      ik_stats.append(res_ik.pos_err_m)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.2, dt)
      set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)

      tcp_pos = data.site("hand_tcp_site").xpos
      if (np.linalg.norm(tcp_pos[:2] - ppos[:2]) < 0.025 and abs(tcp_pos[2] - hover_clear_z) < 0.03) or (
          t - state_t0 > 1.4
      ):
        state = "DESCEND_TRACK"
        state_t0 = t

    elif state == "DESCEND_TRACK" and active_part is not None:
      ppos, pyaw, pvy = _part_pose_and_vel(data, active_part)
      v_cfg = spec_cfg["variants"][active_part.variant]
      grasp_z = belt_top_z + float(v_cfg["grasp_z_offset_m"])
      lead_y = ppos[1] + max(0.0, pvy) * 0.08
      target_pos = np.array([ppos[0], lead_y, grasp_z], dtype=np.float64)
      target_rot = top_down_grasp_rotation(pyaw)
      res_ik = ik.solve_ik(target_pos, target_rot, q_cmd)
      ik_stats.append(res_ik.pos_err_m)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.4, dt)
      set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)

      tcp_pos = data.site("hand_tcp_site").xpos
      if (np.linalg.norm(tcp_pos[:2] - ppos[:2]) < 0.016 and abs(tcp_pos[2] - grasp_z) < 0.014) or (
          t - state_t0 > 1.1
      ):
        state = "GRASP_HOLD"
        state_t0 = t
        set_gripper_ctrl(data, GRIPPER_CLOSE_CTRL)

    elif state == "GRASP_HOLD" and active_part is not None:
      ppos, pyaw, pvy = _part_pose_and_vel(data, active_part)
      v_cfg = spec_cfg["variants"][active_part.variant]
      grasp_z = belt_top_z + float(v_cfg["grasp_z_offset_m"])
      # Track belt velocity smoothly while fingers close firmly around the housing.
      target_pos = np.array([ppos[0], ppos[1] + max(0.0, pvy) * 0.04, grasp_z], dtype=np.float64)
      res_ik = ik.solve_ik(target_pos, top_down_grasp_rotation(pyaw), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.0, dt)
      set_gripper_ctrl(data, GRIPPER_CLOSE_CTRL)

      if t - state_t0 > 0.55:
        if not saved_grasp:
          renderer.update_scene(data, camera="overview_cam")
          _save_png(renderer.render(), out_dir / "frame_grasp.png")
          saved_grasp = True
        state = "LIFT"
        state_t0 = t

    elif state == "LIFT" and active_part is not None:
      ppos, pyaw, _ = _part_pose_and_vel(data, active_part)
      target_pos = np.array([ppos[0], ppos[1], carry_z], dtype=np.float64)
      res_ik = ik.solve_ik(target_pos, top_down_grasp_rotation(pyaw), q_cmd)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 1.8, dt)
      set_gripper_ctrl(data, GRIPPER_CLOSE_CTRL)
      if data.site("hand_tcp_site").xpos[2] >= carry_z - 0.028 or (t - state_t0 > 0.90):
        print(
            f"[t={t:5.2f}s] LIFTED {active_part.part_id} z_part={ppos[2]:.3f}m "
            f"(belt_top={belt_top_z:.3f}m)"
        )
        state = "MOVE_TO_BIN"
        state_t0 = t

    elif state == "MOVE_TO_BIN" and active_part is not None and active_result is not None:
      bin_center, drop_z = get_bin_pose(spec_cfg, active_result.target_bin)
      # Place slightly offset inside each bin if multiple parts share Reject bin.
      same_bin_count = sum(
          1 for pid in completed_ids if part_logs[pid]["classified_bin"] == active_result.target_bin
      )
      x_off = -0.045 if same_bin_count == 1 else (0.045 if same_bin_count >= 2 else 0.0)
      if active_result.target_bin == "REJECT" and same_bin_count == 0:
        x_off = 0.042
      target_pos = np.array([bin_center[0] + x_off, bin_center[1], max(drop_z + 0.02, carry_z - 0.02)], dtype=np.float64)
      target_rot = top_down_grasp_rotation(0.0)
      res_ik = ik.solve_ik(target_pos, target_rot, q_cmd)
      ik_stats.append(res_ik.pos_err_m)
      q_cmd = interpolate_joint_step(q_cmd, res_ik.q_arm, 2.0, dt)
      set_gripper_ctrl(data, GRIPPER_CLOSE_CTRL)

      if np.linalg.norm(get_arm_qpos(data) - res_ik.q_arm) < 0.08 or (t - state_t0 > 2.2):
        state = "RELEASE"
        state_t0 = t
        set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)

    elif state == "RELEASE" and active_part is not None:
      set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)
      if t - state_t0 > 0.45:
        completed_ids.add(active_part.part_id)
        part_logs[active_part.part_id]["release_t"] = round(t, 3)
        part_logs[active_part.part_id]["cycle_s"] = round(
            t - part_logs[active_part.part_id]["pick_start_t"], 3
        )
        print(
            f"[t={t:5.2f}s] RELEASED {active_part.part_id} -> {active_result.target_bin} "
            f"(cycle={part_logs[active_part.part_id]['cycle_s']:.2f}s)"
        )
        active_part = None
        active_result = None
        state = "RETREAT"
        state_t0 = t

    elif state == "RETREAT":
      set_gripper_ctrl(data, GRIPPER_OPEN_CTRL)
      q_cmd = interpolate_joint_step(q_cmd, HOME_ARM_QPOS, 2.0, dt)
      if np.linalg.norm(get_arm_qpos(data) - HOME_ARM_QPOS) < 0.14 or (t - state_t0 > 1.2):
        state = "IDLE"
        state_t0 = t

    set_arm_ctrl(data, q_cmd)
    mujoco.mj_step(model, data)

    if video_writer is not None and step % steps_per_frame == 0:
      renderer.update_scene(data, camera="overview_cam")
      video_writer.append_data(renderer.render())

    # Allow 1.5s settle after last part is handled.
    if len(completed_ids) + len(missed_ids) == len(spawned) and state == "IDLE":
      if finish_time is None:
        finish_time = t
      elif t - finish_time >= 1.5:
        break

  # Final verification renders.
  renderer.update_scene(data, camera="overview_cam")
  _save_png(renderer.render(), out_dir / "frame_sorted.png")
  renderer.update_scene(data, camera="top_cam")
  _save_png(renderer.render(), out_dir / "frame_top_sorted.png")

  if video_writer is not None:
    video_writer.close()
  renderer.close()
  insp_renderer.close()

  # Evaluate final settled part positions against expected bins.
  sorted_correct = 0
  for part in spawned:
    pos, _, _ = _part_pose_and_vel(data, part)
    in_expected = check_part_in_bin(data, part.body_name, spec_cfg["bins"][part.expected_bin])
    if in_expected:
      sorted_correct += 1
    entry = part_logs.setdefault(part.part_id, {"variant_true": part.variant, "expected_bin": part.expected_bin})
    entry["final_pos_m"] = [round(float(v), 4) for v in pos]
    entry["in_expected_bin"] = in_expected

  summary = {
      "total_parts": len(spawned),
      "sorted_correct": sorted_correct,
      "missed": len(missed_ids),
      "sim_duration_s": round(float(data.time), 2),
      "mean_ik_pos_err_mm": round(float(np.mean(ik_stats) * 1000.0), 3) if ik_stats else None,
      "max_ik_pos_err_mm": round(float(np.max(ik_stats) * 1000.0), 3) if ik_stats else None,
      "parts": part_logs,
  }
  (out_dir / "sort_telemetry.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

  print("\n=== SORTING SUMMARY ===")
  print(f"Sorted correctly : {sorted_correct}/{len(spawned)}")
  print(f"Missed           : {len(missed_ids)}")
  print(f"Sim duration     : {summary['sim_duration_s']:.2f} s")
  print(f"IK error (mean)  : {summary['mean_ik_pos_err_mm']} mm")
  for pid, info in part_logs.items():
    print(
        f"  {pid} ({info['variant_true']:20s}): expected={info['expected_bin']:6s} "
        f"in_bin={str(info['in_expected_bin']):5s} final_pos={info['final_pos_m']}"
    )
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description="Franka FR3 AUTO-ECU-H1 conveyor sorter simulation.")
  parser.add_argument("--no-video", action="store_true", help="Skip MP4 recording for faster checks.")
  parser.add_argument("--max-time", type=float, default=42.0, help="Maximum simulation time (s).")
  args = parser.parse_args()
  run_simulation(record_video=not args.no_video, max_sim_time=args.max_time)


if __name__ == "__main__":
  main()
