"""Spec loader and design-specification classifier for AUTO-ECU-H1 parts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPEC_PATH = PROJECT_ROOT / "specs" / "parts_spec.json"


@dataclass(frozen=True)
class InspectionResult:
  part_id: str
  variant: str
  target_bin: str
  passed_spec: bool
  reasons: tuple[str, ...]
  measured_size_m: tuple[float, float, float]
  measured_mass_kg: float
  corner_tabs: int
  yaw_rad: float


def load_spec(path: Path = DEFAULT_SPEC_PATH) -> dict[str, Any]:
  with open(path, "r", encoding="utf-8") as f:
    return json.load(f)


def classify_part(
    part_id: str,
    measured_size_m: tuple[float, float, float],
    measured_mass_kg: float,
    corner_tabs: int,
    yaw_rad: float,
    spec: dict[str, Any],
) -> InspectionResult:
  """Classifies an inspected part against nominal specs and tolerances."""
  rules = spec["sorting_rules"]
  dim_tol = float(rules["dimension_tolerance_m"])
  mass_tol = float(rules["mass_tolerance_kg"])
  req_tabs = bool(rules["require_all_corner_tabs"])
  max_yaw = float(rules["max_allowed_yaw_error_rad"])

  # Compare against passable (non-REJECT) variants first.
  pass_variants = [
      (name, v)
      for name, v in spec["variants"].items()
      if v["target_bin"] != "REJECT"
  ]

  best_match: str | None = None
  best_score = float("inf")
  closest_name = "UNKNOWN"
  closest_reasons: list[str] = []

  for name, v in pass_variants:
    nom_size = v["nominal_size_m"]
    nom_mass = float(v["nominal_mass_kg"])
    nom_tabs = int(v["corner_tabs"])

    size_errs = [abs(m - n) for m, n in zip(measured_size_m, nom_size)]
    mass_err = abs(measured_mass_kg - nom_mass)
    score = sum(e / dim_tol for e in size_errs) + mass_err / mass_tol

    reasons: list[str] = []
    for axis, err in zip(("L", "W", "H"), size_errs):
      if err > dim_tol:
        reasons.append(f"{axis}_err={err*1000:.2f}mm>{dim_tol*1000:.2f}mm")
    if mass_err > mass_tol:
      reasons.append(f"mass_err={mass_err*1000:.1f}g>{mass_tol*1000:.1f}g")
    if req_tabs and corner_tabs != nom_tabs:
      reasons.append(f"tabs={corner_tabs}!={nom_tabs}")
    if abs(yaw_rad) > max_yaw:
      reasons.append(f"yaw={yaw_rad:.2f}rad")

    if not reasons and score < best_score:
      best_score = score
      best_match = name
    elif score < best_score and best_match is None:
      best_score = score
      closest_name = name
      closest_reasons = reasons

  if best_match is not None:
    return InspectionResult(
        part_id=part_id,
        variant=best_match,
        target_bin=spec["variants"][best_match]["target_bin"],
        passed_spec=True,
        reasons=("within_tolerance",),
        measured_size_m=measured_size_m,
        measured_mass_kg=measured_mass_kg,
        corner_tabs=corner_tabs,
        yaw_rad=yaw_rad,
    )

  return InspectionResult(
      part_id=part_id,
      variant=closest_name,
      target_bin="REJECT",
      passed_spec=False,
      reasons=tuple(closest_reasons or ["no_matching_spec"]),
      measured_size_m=measured_size_m,
      measured_mass_kg=measured_mass_kg,
      corner_tabs=corner_tabs,
      yaw_rad=yaw_rad,
  )


def get_bin_pose(spec: dict[str, Any], bin_key: str) -> tuple[list[float], float]:
  """Returns (center_xyz, drop_z) for the target sorting bin."""
  b = spec["bins"][bin_key]
  cx, cy, cz = b["center_m"]
  inner_h = b["inner_size_m"][2]
  drop_z = cz + inner_h * 0.5 + float(b["drop_height_m"])
  return [cx, cy, cz], drop_z
