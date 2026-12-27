# Building a Spec-Driven Automotive Conveyor Sorter in MuJoCo with a Franka FR3

Most robotics motion-control ideas never need a physical factory cell on day one. Before spending money on robot arms, safety PLCs, or fixtures, you can validate grasping, moving-belt interception, tolerance checks, and sorting logic directly on a laptop inside **MuJoCo**.

In this project, I built a **simulation-only automotive conveyor sorting cell** powered by a **Franka FR3** 7-DOF arm and **Franka Hand** parallel gripper. Incoming automotive ECU housings travel along a contact-driven moving belt, get evaluated against a JSON design specification, and are picked and sorted mid-motion into color-coded bins — all verified at **4/4 sorted correctly, 0 missed, and 0.563 mm mean IK error**.

![Franka FR3 conveyor sorting cell overview](outputs/frame_overview.png)

---

## Why Spec-Driven Sorting?

Instead of hardcoding part positions or sorting rules inside the control loop, every dimension, mass, tolerance, friction value, conveyor speed, and bin coordinate lives in a single editable config: [`specs/parts_spec.json`](specs/parts_spec.json).

The project uses a brand-neutral automotive part family (**`AUTO-ECU-H1`**) with parallel side walls sized for the Franka Hand's 80 mm max opening:

| Variant | Nominal Size (L × W × H) | Mass | Mounting Tabs | Target Bin | Rule |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`ECU-STD`** | 80 × 56 × 32 mm | 220 g | 4 | **Bin A** (`PASS_A`, Green) | Standard pass |
| **`ECU-HV`** | 80 × 56 × 44 mm | 310 g | 4 | **Bin B** (`PASS_B`, Blue) | Extended high-voltage variant |
| **`ECU-DEF-OVERSIZE`** | 86 × 62 × 32 mm | 245 g | 4 | **Bin C** (`REJECT`, Red) | Exceeds ±1.5 mm size & ±20 g mass tol |
| **`ECU-DEF-MISSING-TAB`** | 80 × 56 × 32 mm | 212 g | 3 | **Bin C** (`REJECT`, Red) | Missing corner mounting tab (`3 != 4`) |

Each housing is modeled as a multi-part body (die-cast housing, recessed top lid, cooling fins, sealed front connector shroud, corner flange tabs with bolts, and color-coded ID stripe) with **separate visual (`group="2"`) and collision (`group="3"`) geometry** so mass and contacts stay clean.

![Overhead inspection camera view of ECU-STD](outputs/frame_inspection_cam.png)

---

## System Architecture

The cell runs as a closed physics loop in MuJoCo — the belt drives parts forward purely through friction contact, and the arm intercepts each part live as it enters the pick window:

```mermaid
flowchart LR
    A["parts_spec.json<br/>(Tolerances & Cell Layout)"] --> B["scene_builder.py<br/>(MuJoCo MjSpec Cell)"]
    B --> C["Contact-Driven<br/>Moving Conveyor Belt"]
    C --> D["Inspection Zone<br/>(spec_loader.py)"]
    D -->|"PASS_A / PASS_B / REJECT"| E["DLS Jacobian IK<br/>(motion_controller.py)"]
    E --> F["Pick -> Lift -> Bin Place<br/>(Franka FR3 + Hand)"]
    F --> G["Telemetry, PNGs, MP4<br/>& Live 3D Viewer"]
```

### Key Implementation Details
- **Official robot models:** Uses the **Franka FR3** arm and **Franka Hand** parallel gripper from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), composed programmatically via `mujoco.MjSpec.attach()` with the exact flange mounting transform.
- **Moving-belt physics:** A slide-jointed belt surface driven by a velocity servo (`conveyor_drive`) carries the parts at `0.08 m/s` through real contact friction (`condim=4`).
- **Real-time intercept IK:** A dedicated scratch `MjData` damped least-squares (DLS) Jacobian IK solver (`mujoco.mj_jacSite`) tracks the part's live position, velocity lead, and yaw while keeping the arm biased toward an elbow-up ready posture.
- **Zero-overlap layout:** Conveyor rails, pedestal, overhead scanner arch, and all three hollow 5-wall bins sit well inside the FR3's comfortable reach envelope (`0.45–0.58 m`).

---

## What Broke First — and What Fixed It

The first simulation run looked good until I inspected the rendered frames: **every part stayed on the belt** and got knocked sideways instead of being lifted.

Checking the physics directly turned up two concrete root causes:

1. **Weak default tendon clamping force (~2.8 N):** Menagerie's stock Franka Hand tendon actuator uses `biasprm = [0, -100, -10]`. Across a 56 mm housing (`q = 0.028 m` per finger), closing to `ctrl = 0` only generates **2.8 N** of tendon force (~1.4 N normal force per finger) — far below what is needed to lift a 310 g `ECU-HV` housing under acceleration. Increasing tendon servo stiffness (`gainprm = 1200 * 0.04 / 255`, `biasprm = [0, -1200, -60]`, `forcerange = [-140, 140]`) kept `ctrl = 255` mapped to the exact **80 mm** full opening while giving **~34 N** firm clamping on a 56 mm part.
2. **IK rotation error (`~9.3°`):** With a lighter rotation weight and 80 iterations, position converged to `1.08 mm` while jaw yaw lagged by `0.163 rad`, causing the descending fingers to clip rotated corners. Increasing `max_iters` to `140`, tightening `rot_tol` to `0.01 rad`, and matching the rotation weight to `1.0` drove mean tracking error down to **`0.563 mm`**.

![Franka FR3 grasping a moving ECU-STD housing](outputs/frame_grasp.png)

---

## Verified Results

From [`outputs/sort_telemetry.json`](outputs/sort_telemetry.json) (recorded rollout: [`outputs/fr3_conveyor_sort.mp4`](outputs/fr3_conveyor_sort.mp4)):

- **Sorted correctly:** `4 / 4` (`100%`)
- **Missed parts:** `0`
- **Mean / Max IK position error:** `0.563 mm` / `1.794 mm`
- **Total simulation time:** `27.32 s`

| Part ID | Variant | Decision | Inspection Reason | Cycle Time | In Target Bin |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PART-001` | `ECU-STD` | `PASS_A` | `within_tolerance` | `3.50 s` | Yes |
| `PART-002` | `ECU-HV` | `PASS_B` | `within_tolerance` | `3.70 s` | Yes |
| `PART-003` | `ECU-DEF-OVERSIZE` | `REJECT` | `L_err=6.00mm`, `W_err=6.00mm`, `mass_err=25.0g` | `3.18 s` | Yes |
| `PART-004` | `ECU-DEF-MISSING-TAB` | `REJECT` | `tabs=3!=4` | `3.98 s` | Yes |

Notice in the final top-down frame that `ECU-STD` sits cleanly in the green bin, `ECU-HV` in the blue bin, and both defective housings (oversize and 3-tab) landed inside the red reject bin — with the missing-tab unit stacking cleanly atop the oversize unit.

![Top-down verification showing all 4 sorted parts in their target bins](outputs/frame_top_sorted.png)

---

## Project Structure

```text
fr3-conveyor-sorter/
├── specs/
│   └── parts_spec.json         # Part tolerances, belt speed, and bin layout
├── assets/
│   ├── fr3_arm/                # Franka FR3 model (MuJoCo Menagerie, Apache 2.0)
│   └── franka_hand/            # Franka Hand gripper (MuJoCo Menagerie, Apache 2.0)
├── src/
│   ├── spec_loader.py          # Spec loading and tolerance classification
│   ├── scene_builder.py        # Procedural MuJoCo MjSpec conveyor cell builder
│   ├── motion_controller.py    # DLS Jacobian IK, smoothing, and bin check
│   ├── run_sorting.py          # Headless batch runner, telemetry, PNG & MP4 export
│   └── run_interactive.py      # Live 3D MuJoCo viewer with looping batches
├── outputs/
│   ├── fr3_conveyor_sort.mp4   # Recorded sorting rollout
│   ├── sort_telemetry.json     # Per-part decisions, cycle times, IK error
│   ├── conveyor_cell.xml       # Exported compiled MJCF scene
│   └── frame_*.png             # Inspection and verification snapshots
├── run_live_viewer.bat         # One-click Windows launcher (interactive 3D)
└── run_batch_video.bat         # One-click Windows launcher (video + telemetry)
```

---

## Run It Locally

Install [`uv`](https://docs.astral.sh/uv/) (Python and MuJoCo dependencies auto-provision via PEP 723 script headers — no manual virtual environment setup needed):

```bash
# Live interactive 3D viewer (loops randomized arrival orders)
uv run src/run_interactive.py

# Headless batch run (saves MP4 video, snapshots, and telemetry JSON)
uv run src/run_sorting.py
```

On Windows, you can also double-click `run_live_viewer.bat` or `run_batch_video.bat`.

**Viewer controls:** Left-drag to orbit · Right-drag to pan · Scroll to zoom · `Space` to pause/resume · `Esc` to quit.

---

## Roadmap & Next Steps

1. **Pixel-based inspection:** Replace ground-truth measurements in the inspection zone with OpenCV contour/dimension checks directly on `inspection_cam` RGB frames.
2. **Real CAD geometry:** Swap procedural housing blocks for parametric `STEP`/`STL` meshes (e.g., via Build123d or existing automotive supplier CAD).
3. **Throughput stress testing:** Sweep belt speeds, part spacing, and larger yaw errors across multi-seed batches to map the FR3's exact cycle-time limits.
4. **Hardware bridge:** Keep `parts_spec.json` and classification logic unchanged while swapping the MuJoCo control layer for a real-robot interface (e.g., `libfranka` / ROS 2) and plant safety hardware.

---

## Credits & License

- **Franka FR3 & Franka Hand MJCF assets:** [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache License 2.0 — see included `LICENSE` files under `assets/fr3_arm/` and `assets/franka_hand/`).
- **Simulator:** [MuJoCo](https://mujoco.org/) by Google DeepMind.
- **Safety note:** This project is a **simulation-only proof of concept**. Real automotive plant deployment requires certified industrial hardware, E-stops, guarding, and compliance with applicable standards (e.g., ISO 10218).
