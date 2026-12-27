# Franka FR3 Automotive Conveyor Sorter (MuJoCo)

Simulation-only proof of concept for **spec-driven automotive part sorting** using a **Franka FR3** 7-DOF arm with a **Franka Hand** parallel gripper in **MuJoCo**.

Read the full project write-up in **[ARTICLE.md](ARTICLE.md)**.

## Part Family: `AUTO-ECU-H1` (Brand-Neutral)
Defined in [`specs/parts_spec.json`](specs/parts_spec.json):

| Variant | Nominal Size (L × W × H) | Mass | Tabs | Target Bin |
| :--- | :--- | :--- | :--- | :--- |
| `ECU-STD` | 80 × 56 × 32 mm | 220 g | 4 | **Bin A** (`PASS_A`, Green) |
| `ECU-HV` | 80 × 56 × 44 mm | 310 g | 4 | **Bin B** (`PASS_B`, Blue) |
| `ECU-DEF-OVERSIZE` | 86 × 62 × 32 mm | 245 g | 4 | **Bin C** (`REJECT`, Red) |
| `ECU-DEF-MISSING-TAB` | 80 × 56 × 32 mm | 212 g | 3 | **Bin C** (`REJECT`, Red) |

## Structure
- `specs/parts_spec.json` — Part tolerances, conveyor geometry, bin positions, and gripper limits.
- `assets/fr3_arm/` — Official Franka FR3 model from MuJoCo Menagerie.
- `assets/franka_hand/` — Official Franka Hand parallel gripper from MuJoCo Menagerie.
- `src/spec_loader.py` — Loads design specs and classifies inspected parts.
- `src/scene_builder.py` — Builds the conveyor cell, contact-driven moving belt, bins, cameras, and multi-part ECU housings using `mujoco.MjSpec`.
- `src/motion_controller.py` — Damped least-squares Jacobian IK, smooth rate-limited control, and bin verification.
- `src/run_sorting.py` — Runs the full sorting batch, records MP4 video + snapshots, and writes `outputs/sort_telemetry.json`.

## Running
```powershell
uv run src/run_sorting.py
```

Outputs are written to `outputs/`:
- `fr3_conveyor_sort.mp4` — Full rollout video
- `frame_overview.png`, `frame_inspection_cam.png`, `frame_grasp.png`, `frame_sorted.png`, `frame_top_sorted.png`
- `sort_telemetry.json` — Per-part spec classification, cycle times, IK error, and final bin check
- `conveyor_cell.xml` — Compiled MuJoCo cell XML
