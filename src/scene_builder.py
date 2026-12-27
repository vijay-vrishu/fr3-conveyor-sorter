"""Builds the Franka FR3 + Franka Hand conveyor sorting cell using MuJoCo MjSpec."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FR3_XML = PROJECT_ROOT / "assets" / "fr3_arm" / "fr3.xml"
HAND_XML = PROJECT_ROOT / "assets" / "franka_hand" / "hand.xml"

PEDESTAL_HEIGHT_M = 0.36
BELT_THICKNESS_M = 0.04  # Top surface at center_z + 0.02


@dataclass(frozen=True)
class SpawnedPart:
  part_id: str
  variant: str
  body_name: str
  joint_name: str
  spawn_pos: tuple[float, float, float]
  spawn_yaw: float
  size_m: tuple[float, float, float]
  mass_kg: float
  corner_tabs: int
  expected_bin: str


def _yaw_to_quat(yaw_rad: float) -> list[float]:
  half = 0.5 * yaw_rad
  return [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]


def _add_part_body(
    spec: mujoco.MjSpec,
    part: SpawnedPart,
    variant_cfg: dict[str, Any],
) -> None:
  """Adds a multi-part AUTO-ECU-H1 automotive housing with separate visual/collision geoms."""
  lx, wy, hz = part.size_m
  hx, hy, hh = lx * 0.5, wy * 0.5, hz * 0.5

  housing_rgba = variant_cfg["housing_rgba"]
  conn_rgba = variant_cfg["connector_rgba"]
  stripe_rgba = variant_cfg["stripe_rgba"]
  friction = variant_cfg["friction"]

  body = spec.worldbody.add_body(
      name=part.body_name,
      pos=list(part.spawn_pos),
      quat=_yaw_to_quat(part.spawn_yaw),
  )
  body.add_freejoint(name=part.joint_name)

  # Primary collision box (group 3, carries mass, semi-transparent green).
  body.add_geom(
      name=f"{part.body_name}_col",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=3,
      pos=[0.0, 0.0, hh],
      size=[hx, hy, hh],
      mass=part.mass_kg,
      contype=1,
      conaffinity=1,
      condim=4,
      friction=friction,
      solref=[0.004, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )

  # Visual main die-cast housing (group 2, zero mass).
  body.add_geom(
      name=f"{part.body_name}_housing_vis",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=2,
      pos=[0.0, 0.0, hh],
      size=[hx, hy, hh],
      mass=0.0,
      density=0.0,
      contype=0,
      conaffinity=0,
      rgba=housing_rgba,
  )

  # Recessed top cover plate + cooling fins.
  body.add_geom(
      name=f"{part.body_name}_lid_vis",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=2,
      pos=[0.0, 0.0, hz + 0.0015],
      size=[hx * 0.88, hy * 0.82, 0.0018],
      mass=0.0,
      density=0.0,
      contype=0,
      conaffinity=0,
      rgba=[housing_rgba[0] * 0.78, housing_rgba[1] * 0.78, housing_rgba[2] * 0.78, 1.0],
  )
  for idx, x_frac in enumerate((-0.48, -0.16, 0.16, 0.48)):
    body.add_geom(
        name=f"{part.body_name}_fin_{idx}_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=2,
        pos=[hx * x_frac, 0.0, hz + 0.0042],
        size=[0.0025, hy * 0.70, 0.0020],
        mass=0.0,
        density=0.0,
        contype=0,
        conaffinity=0,
        rgba=[0.42, 0.45, 0.49, 1.0],
    )

  # Color-coded variant/spec identification band along top.
  body.add_geom(
      name=f"{part.body_name}_stripe_vis",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=2,
      pos=[0.0, 0.0, hz + 0.0033],
      size=[hx * 0.86, 0.0055, 0.0014],
      mass=0.0,
      density=0.0,
      contype=0,
      conaffinity=0,
      rgba=stripe_rgba,
  )

  # Sealed front automotive connector shroud (+X face).
  body.add_geom(
      name=f"{part.body_name}_connector_vis",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=2,
      pos=[hx + 0.006, 0.0, hh * 0.85],
      size=[0.006, hy * 0.42, hh * 0.50],
      mass=0.0,
      density=0.0,
      contype=0,
      conaffinity=0,
      rgba=conn_rgba,
  )

  # Corner mounting flange tabs (4 nominal, 3 on ECU-DEF-MISSING-TAB).
  corners = [
      (hx + 0.005, hy - 0.006),
      (hx + 0.005, -hy + 0.006),
      (-hx - 0.005, hy - 0.006),
      (-hx - 0.005, -hy + 0.006),
  ]
  for idx, (tx, ty) in enumerate(corners[: part.corner_tabs]):
    body.add_geom(
        name=f"{part.body_name}_tab_{idx}_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=2,
        pos=[tx, ty, 0.0035],
        size=[0.0065, 0.0065, 0.0035],
        mass=0.0,
        density=0.0,
        contype=0,
        conaffinity=0,
        rgba=housing_rgba,
    )
    body.add_geom(
        name=f"{part.body_name}_bolt_{idx}_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        group=2,
        pos=[tx, ty, 0.0072],
        size=[0.0030, 0.0012],
        mass=0.0,
        density=0.0,
        contype=0,
        conaffinity=0,
        rgba=[0.20, 0.22, 0.25, 1.0],
    )

  # Semantic grasp center site (group 4).
  body.add_site(
      name=f"{part.body_name}_grasp_site",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=4,
      pos=[0.0, 0.0, float(variant_cfg["grasp_z_offset_m"])],
      size=[0.010, hy, 0.010],
      rgba=[0.95, 0.25, 0.25, 0.35],
  )


def _add_sorting_bin(
    spec: mujoco.MjSpec,
    bin_key: str,
    bin_cfg: dict[str, Any],
) -> None:
  """Adds a hollow 5-wall industrial sorting tote on a floor stand."""
  cx, cy, cz = bin_cfg["center_m"]
  ix, iy, ih = bin_cfg["inner_size_m"]
  wall_t = 0.008
  floor_t = 0.010
  rgba = bin_cfg["color_rgba"]

  bin_body = spec.worldbody.add_body(
      name=f"bin_{bin_key.lower()}",
      pos=[cx, cy, cz],
  )

  # Support stand down to floor (z=0).
  stand_h = cz - ih * 0.5 - floor_t
  if stand_h > 0.01:
    bin_body.add_geom(
        name=f"bin_{bin_key.lower()}_stand",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=1,
        pos=[0.0, 0.0, -ih * 0.5 - floor_t - stand_h * 0.5],
        size=[ix * 0.42, iy * 0.42, stand_h * 0.5],
        rgba=[0.26, 0.28, 0.31, 1.0],
        contype=1,
        conaffinity=1,
    )

  # Hollow container floor + 4 walls (separate visual/collision).
  walls = [
      ("bottom", [0.0, 0.0, -ih * 0.5 - floor_t * 0.5], [ix * 0.5 + wall_t, iy * 0.5 + wall_t, floor_t * 0.5]),
      ("wall_px", [ix * 0.5 + wall_t * 0.5, 0.0, 0.0], [wall_t * 0.5, iy * 0.5 + wall_t, ih * 0.5]),
      ("wall_nx", [-ix * 0.5 - wall_t * 0.5, 0.0, 0.0], [wall_t * 0.5, iy * 0.5 + wall_t, ih * 0.5]),
      ("wall_py", [0.0, iy * 0.5 + wall_t * 0.5, 0.0], [ix * 0.5, wall_t * 0.5, ih * 0.5]),
      ("wall_ny", [0.0, -iy * 0.5 - wall_t * 0.5, 0.0], [ix * 0.5, wall_t * 0.5, ih * 0.5]),
  ]
  for wname, wpos, wsize in walls:
    bin_body.add_geom(
        name=f"bin_{bin_key.lower()}_{wname}_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=2,
        pos=wpos,
        size=wsize,
        mass=0.0,
        density=0.0,
        contype=0,
        conaffinity=0,
        rgba=rgba,
    )
    bin_body.add_geom(
        name=f"bin_{bin_key.lower()}_{wname}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=3,
        pos=wpos,
        size=wsize,
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.85, 0.02, 0.005],
        rgba=[0.25, 0.55, 0.90, 0.45],
    )

  bin_body.add_site(
      name=f"bin_{bin_key.lower()}_drop_site",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=4,
      pos=[0.0, 0.0, ih * 0.5 + float(bin_cfg["drop_height_m"])],
      size=[ix * 0.35, iy * 0.35, 0.015],
      rgba=[0.15, 0.80, 0.85, 0.30],
  )


def _add_conveyor(spec: mujoco.MjSpec, conv_cfg: dict[str, Any]) -> None:
  """Adds a contact-driven moving conveyor belt with stationary frame, rails, and gantry."""
  cx, cy, cz = conv_cfg["belt_center_m"]
  belt_len = float(conv_cfg["belt_length_m"])
  belt_w = float(conv_cfg["belt_width_m"])
  belt_top_z = cz + BELT_THICKNESS_M * 0.5
  friction = conv_cfg["surface_friction"]

  frame = spec.worldbody.add_body(name="conveyor_frame", pos=[cx, cy, 0.0])

  # Conveyor support legs (4 legs resting at z=0).
  leg_h = cz - BELT_THICKNESS_M * 0.5
  for idx, (lx, ly) in enumerate((
      (-belt_w * 0.48, -belt_len * 0.42),
      (belt_w * 0.48, -belt_len * 0.42),
      (-belt_w * 0.48, belt_len * 0.42),
      (belt_w * 0.48, belt_len * 0.42),
  )):
    frame.add_geom(
        name=f"conveyor_leg_{idx}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=1,
        pos=[lx, ly, leg_h * 0.5],
        size=[0.022, 0.022, leg_h * 0.5],
        rgba=[0.24, 0.27, 0.30, 1.0],
        contype=1,
        conaffinity=1,
    )

  # Side chassis & low guide rails (keeps parts centered, leaves top open for grasping).
  rail_h = 0.018
  for side, sx in (("left", -1.0), ("right", 1.0)):
    frame.add_geom(
        name=f"conveyor_chassis_{side}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=1,
        pos=[sx * (belt_w * 0.5 + 0.012), 0.0, cz],
        size=[0.012, belt_len * 0.52, BELT_THICKNESS_M * 0.52],
        rgba=[0.30, 0.33, 0.37, 1.0],
        contype=1,
        conaffinity=1,
    )
    frame.add_geom(
        name=f"conveyor_rail_{side}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        group=1,
        pos=[sx * (belt_w * 0.5 + 0.008), 0.0, belt_top_z + rail_h * 0.5],
        size=[0.006, belt_len * 0.50, rail_h * 0.5],
        rgba=[0.66, 0.70, 0.75, 1.0],
        contype=1,
        conaffinity=1,
    )

  # End rollers (visual polish).
  for end, ey in (("infeed", -belt_len * 0.5), ("outfeed", belt_len * 0.5)):
    frame.add_geom(
        name=f"conveyor_roller_{end}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        group=2,
        pos=[0.0, ey, cz],
        quat=[0.70710678, 0.0, 0.70710678, 0.0],
        size=[BELT_THICKNESS_M * 0.5, belt_w * 0.5],
        mass=0.0,
        density=0.0,
        contype=0,
        conaffinity=0,
        rgba=[0.52, 0.55, 0.58, 1.0],
    )

  # Inspection overhead arch positioned on the far outer side (+X) so arm swings freely.
  insp_y = float(conv_cfg["inspection_y_m"]) - cy
  arch_h = 0.38
  frame.add_geom(
      name="inspection_post",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=1,
      pos=[belt_w * 0.5 + 0.045, insp_y, belt_top_z + arch_h * 0.5],
      size=[0.015, 0.015, arch_h * 0.5],
      rgba=[0.20, 0.22, 0.26, 1.0],
      contype=1,
      conaffinity=1,
  )
  frame.add_geom(
      name="inspection_arm",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=1,
      pos=[0.08, insp_y, belt_top_z + arch_h],
      size=[belt_w * 0.42, 0.018, 0.012],
      rgba=[0.20, 0.22, 0.26, 1.0],
      contype=1,
      conaffinity=1,
  )
  frame.add_geom(
      name="inspection_scanner_light",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=2,
      pos=[0.0, insp_y, belt_top_z + arch_h - 0.016],
      size=[0.065, 0.024, 0.004],
      mass=0.0,
      density=0.0,
      contype=0,
      conaffinity=0,
      rgba=[0.18, 0.85, 0.96, 1.0],
  )
  frame.add_site(
      name="inspection_zone_site",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=4,
      pos=[0.0, insp_y, belt_top_z + 0.025],
      size=[belt_w * 0.44, 0.045, 0.025],
      rgba=[0.10, 0.85, 0.95, 0.28],
  )

  # Overhead inspection camera looking straight down at the inspection zone.
  frame.add_camera(
      name="inspection_cam",
      pos=[0.0, insp_y, belt_top_z + 0.35],
      xyaxes=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
      fovy=52.0,
  )

  # Long contact-driven moving belt surface (slide along +Y).
  # Extra length upstream ensures the surface stays continuous under the full batch.
  belt_slide_len = belt_len + 2.8
  belt_body = frame.add_body(name="conveyor_belt", pos=[0.0, -1.35, cz])
  belt_body.add_joint(
      name="conveyor_belt_joint",
      type=mujoco.mjtJoint.mjJNT_SLIDE,
      axis=[0.0, 1.0, 0.0],
      range=[-0.5, 4.0],
      damping=12.0,
      armature=0.5,
  )
  belt_body.add_geom(
      name="conveyor_belt_surface_col",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=3,
      pos=[0.0, 0.0, 0.0],
      size=[belt_w * 0.49, belt_slide_len * 0.5, BELT_THICKNESS_M * 0.5],
      mass=8.0,
      contype=1,
      conaffinity=1,
      condim=4,
      friction=friction,
      solref=[0.004, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  belt_body.add_geom(
      name="conveyor_belt_surface_vis",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      group=2,
      pos=[0.0, 0.0, 0.0],
      size=[belt_w * 0.49, belt_slide_len * 0.5, BELT_THICKNESS_M * 0.5],
      mass=0.0,
      density=0.0,
      contype=0,
      conaffinity=0,
      material="belt_mat",
  )

  # Velocity actuator driving belt motion at target speed (m/s).
  spec.add_actuator(
      name="conveyor_drive",
      target="conveyor_belt_joint",
      trntype=mujoco.mjtTrn.mjTRN_JOINT,
      dyntype=mujoco.mjtDyn.mjDYN_NONE,
      gaintype=mujoco.mjtGain.mjGAIN_FIXED,
      biastype=mujoco.mjtBias.mjBIAS_AFFINE,
      gainprm=[800.0] + [0.0] * 9,
      biasprm=[0.0, 0.0, -800.0] + [0.0] * 7,
      forcerange=[-400.0, 400.0],
      ctrlrange=[0.0, 0.5],
  )


def build_conveyor_cell(
    spec_cfg: dict[str, Any],
    part_schedule: list[tuple[str, float, float]],
) -> tuple[mujoco.MjSpec, list[SpawnedPart]]:
  """Assembles the complete Franka FR3 conveyor-sorting cell MjSpec.

  Args:
    spec_cfg: Loaded dict from specs/parts_spec.json.
    part_schedule: List of (variant_name, x_offset_m, yaw_rad) spawned upstream.
  """
  scene = mujoco.MjSpec()
  scene.modelname = "fr3_conveyor_sorter"
  scene.compiler.degree = False
  scene.compiler.autolimits = True

  scene.option.timestep = 0.002
  scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  scene.option.impratio = 5.0

  # Visual settings & headlighting.
  scene.visual.global_.offwidth = 1280
  scene.visual.global_.offheight = 720
  scene.visual.quality.shadowsize = 4096
  scene.visual.headlight.ambient = [0.42, 0.44, 0.48]
  scene.visual.headlight.diffuse = [0.55, 0.55, 0.55]
  scene.visual.headlight.specular = [0.25, 0.25, 0.25]

  # Textures & materials.
  scene.add_texture(
      name="floor_grid_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.20, 0.22, 0.25],
      rgb2=[0.24, 0.26, 0.30],
      width=512,
      height=512,
  )
  floor_mat = scene.add_material(name="floor_mat", texrepeat=[10, 10], texuniform=True, reflectance=0.06)
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid_tex"

  scene.add_texture(
      name="belt_stripe_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.11, 0.12, 0.14],
      rgb2=[0.16, 0.18, 0.21],
      width=256,
      height=256,
  )
  belt_mat = scene.add_material(name="belt_mat", texrepeat=[2, 24], texuniform=False, specular=0.15, shininess=0.2)
  belt_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "belt_stripe_tex"

  # Lighting.
  scene.worldbody.add_light(
      name="key_light",
      pos=[0.8, -0.8, 2.4],
      dir=[-0.25, 0.25, -0.94],
      diffuse=[0.85, 0.86, 0.90],
      specular=[0.35, 0.35, 0.35],
      castshadow=True,
  )
  scene.worldbody.add_light(
      name="fill_light",
      pos=[-1.0, 1.0, 1.8],
      dir=[0.45, -0.45, -0.77],
      diffuse=[0.35, 0.38, 0.44],
      castshadow=False,
  )

  # Overview & side cameras for rendering/verification.
  scene.worldbody.add_camera(
      name="overview_cam",
      pos=[1.82, -1.45, 1.56],
      xyaxes=[0.66, 0.75, 0.0, -0.40, 0.35, 0.85],
      fovy=50.0,
  )
  scene.worldbody.add_camera(
      name="side_cam",
      pos=[0.45, -1.35, 0.86],
      xyaxes=[1.0, 0.0, 0.0, 0.0, 0.32, 0.95],
      fovy=44.0,
  )
  scene.worldbody.add_camera(
      name="top_cam",
      pos=[0.32, 0.0, 1.85],
      xyaxes=[0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
      fovy=48.0,
  )

  # Floor plane.
  scene.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[4.0, 4.0, 0.05],
      material="floor_mat",
      contype=1,
      conaffinity=1,
      condim=3,
      friction=[0.8, 0.02, 0.005],
  )

  # FR3 mounting pedestal.
  pedestal = scene.worldbody.add_body(name="fr3_pedestal", pos=[0.0, 0.0, 0.0])
  pedestal.add_geom(
      name="pedestal_column",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      group=1,
      pos=[0.0, 0.0, PEDESTAL_HEIGHT_M * 0.5],
      size=[0.11, PEDESTAL_HEIGHT_M * 0.5],
      rgba=[0.20, 0.22, 0.25, 1.0],
      contype=1,
      conaffinity=1,
  )
  pedestal.add_geom(
      name="pedestal_flange",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      group=1,
      pos=[0.0, 0.0, PEDESTAL_HEIGHT_M - 0.008],
      size=[0.14, 0.008],
      rgba=[0.36, 0.39, 0.43, 1.0],
      contype=1,
      conaffinity=1,
  )

  # Attach official Franka FR3 arm onto pedestal top.
  fr3_spec = mujoco.MjSpec.from_file(str(FR3_XML))
  # Remove standalone keyframe from sub-spec before composing scene keyframes.
  while fr3_spec.keys:
    fr3_spec.delete(fr3_spec.keys[0])

  # Attach official Franka Hand onto FR3 link7 flange (exact Panda mounting offset).
  hand_spec = mujoco.MjSpec.from_file(str(HAND_XML))
  hand_root = hand_spec.worldbody.first_body()
  hand_root.quat = [1.0, 0.0, 0.0, 0.0]

  # Add TCP pinch site right between fingertip pads.
  hand_root.add_site(
      name="tcp_site",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      group=4,
      pos=[0.0, 0.0, 0.1029],
      size=[0.008],
      rgba=[1.0, 0.2, 0.2, 0.55],
  )

  # Boost finger pad friction for crisp industrial ECU grasping.
  for g in hand_spec.geoms:
    if (g.name and "pad" in g.name) or (g.type == mujoco.mjtGeom.mjGEOM_BOX and g.pos[2] > 0.035):
      g.friction = [1.4, 0.06, 0.01]
      g.condim = 4
      g.solref = [0.004, 1.0]

  # Scale Franka Hand tendon servo stiffness so ctrl=0 delivers ~34 N firm clamping
  # on a 56 mm housing while ctrl=255 still maps exactly to 80 mm full opening.
  for act in hand_spec.actuators:
    if act.name == "actuator8":
      act.gainprm = [1200.0 * 0.04 / 255.0] + [0.0] * 9
      act.biasprm = [0.0, -1200.0, -60.0] + [0.0] * 7
      act.forcerange = [-140.0, 140.0]

  fr3_link7 = fr3_spec.body("fr3_link7")
  flange_frame = fr3_link7.add_frame(
      name="flange_mount",
      pos=[0.0, 0.0, 0.107],
      quat=[0.9238795, 0.0, 0.0, -0.3826834],
  )
  fr3_spec.attach(hand_spec, frame=flange_frame, prefix="hand_")

  # Prevent flange self-collision.
  fr3_spec.add_exclude(bodyname1="fr3_link7", bodyname2="hand_hand")

  # Attach FR3+Hand to scene pedestal.
  mount_frame = scene.worldbody.add_frame(name="fr3_mount", pos=[0.0, 0.0, PEDESTAL_HEIGHT_M])
  scene.attach(fr3_spec, frame=mount_frame, prefix="")

  # Conveyor & sorting bins.
  conv_cfg = spec_cfg["conveyor"]
  _add_conveyor(scene, conv_cfg)
  for bin_key, bin_cfg in spec_cfg["bins"].items():
    _add_sorting_bin(scene, bin_key, bin_cfg)

  # Spawn scheduled AUTO-ECU-H1 parts upstream along the belt.
  cx, _, cz = conv_cfg["belt_center_m"]
  belt_top_z = cz + BELT_THICKNESS_M * 0.5
  spawn_y0 = float(conv_cfg["spawn_y_m"])
  part_spacing_y = 0.38  # Clean spacing between incoming parts.

  spawned: list[SpawnedPart] = []
  for idx, (variant_name, x_offset, yaw_rad) in enumerate(part_schedule):
    v_cfg = spec_cfg["variants"][variant_name]
    size_m = tuple(float(s) for s in v_cfg["nominal_size_m"])
    part_id = f"PART-{idx + 1:03d}"
    body_name = f"ecu_part_{idx + 1:02d}"
    joint_name = f"{body_name}_free"
    spawn_pos = (
        float(cx + x_offset),
        float(spawn_y0 - idx * part_spacing_y),
        float(belt_top_z + 0.001),
    )
    part = SpawnedPart(
        part_id=part_id,
        variant=variant_name,
        body_name=body_name,
        joint_name=joint_name,
        spawn_pos=spawn_pos,
        spawn_yaw=float(yaw_rad),
        size_m=size_m,
        mass_kg=float(v_cfg["nominal_mass_kg"]),
        corner_tabs=int(v_cfg["corner_tabs"]),
        expected_bin=str(v_cfg["target_bin"]),
    )
    _add_part_body(scene, part, v_cfg)
    spawned.append(part)

  return scene, spawned
