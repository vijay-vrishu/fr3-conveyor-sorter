# How This Can Help Electro-Mechanical Parts Manufacturing and Distributors

Electro-mechanical parts — housings, relays, actuators, ECU enclosures, connectors, and mounting brackets — look simple from a distance, yet they are unforgiving on a production or fulfillment line. One millimeter off spec, a single missing mounting tab, or a mixed-up voltage variant can stall an assembly line or trigger a costly return.

Traditionally, finding out whether a robot cell can reliably inspect and sort those parts meant buying hardware, integrating fixtures, stopping a line, and troubleshooting on the shop floor. This project demonstrates a faster, lower-risk starting point: a **spec-driven Franka FR3 conveyor-sorting simulation running entirely on a laptop in MuJoCo**.

![Franka FR3 conveyor sorting cell overview](outputs/frame_overview.png)

---

## The Core Idea: One Spec Sheet Drives the Line

Rather than hardcoding robot moves for one fixed part, the cell reads every requirement from [`specs/parts_spec.json`](specs/parts_spec.json):

- Nominal dimensions and tolerances (for example, ±1.5 mm)
- Target mass and tolerance (±20 g)
- Required physical features (such as all 4 corner mounting tabs)
- Conveyor speed, gripper opening limits, and bin locations

When an electro-mechanical part travels down the moving belt past the inspection zone, the system checks it against that spec and routes it automatically:
- **Green bin (`PASS_A`):** Standard part within tolerance
- **Blue bin (`PASS_B`):** Extended / high-voltage variant within tolerance
- **Red bin (`REJECT`):** Defective part (oversized, overweight, or missing a mounting tab)

In verified laptop testing, the cell sorted **4 out of 4 mixed parts correctly** with **0 missed**, averaging **~3.6 seconds per part** and **0.563 mm** mean IK tracking error.

![Top-down view of sorted electro-mechanical housings in target bins](outputs/frame_top_sorted.png)

---

## How It Helps Electro-Mechanical Manufacturers

### 1. Catch Mechanical and Assembly Defects Earlier
Defects like warped housings, flash/oversize molding, underweight castings, or broken/missing mounting tabs are easy to miss in high-speed batches. Encoding those checks directly into the sorting spec helps catch bad units before they reach downstream sub-assembly or customer docks.

### 2. Validate Automation *Before* Tooling or Capital Spend
Before buying a 7-DOF arm, custom gripper fingers, or conveyor hardware, manufacturing engineers can test:
- Does the gripper opening clear the widest part variant with safe margin?
- Does the arm reach every bin without colliding with rails or scanners?
- How much clamping force is actually needed to lift heavier housings without slipping?

In this very project, simulation caught a real physical problem early: a stock gripper tendon spring applied only ~2.8 N across a 56 mm housing — enough to nudge the part, not lift it. Tuning grip stiffness virtually fixed it in minutes instead of on a factory floor.

### 3. Plan Line Speed and Throughput Realistically
By adjusting belt speed, part spacing, and yaw variation inside one config file, teams can estimate cycle time per part (here `3.18 s – 3.98 s` at `0.08 m/s` belt speed) and spot bottlenecks long before installation.

### 4. Bridge Design Changes to Automation Faster
When engineering revises a housing thickness, adds a heatsink flange, or introduces a new variant, the spec file updates first — letting teams re-run the cell immediately to check whether the pick-and-place routine still passes.

---

## How It Helps Electro-Mechanical Distributors

### 1. Prevent Costly Wrong-Part Shipments
Distributors routinely stock near-identical SKUs — for example, a standard enclosure versus an extended or high-voltage variant. Spec-driven sorting keeps look-alike variants cleanly separated during receiving, put-away, or kitting.

### 2. Speed Up Receiving Inspection and Kitting
Incoming supplier lots can be checked against dimensional, weight, and feature specs as part of automated sorting — helping flag off-spec shipments early and keep clean stock flowing into customer orders.

### 3. Reduce Risk When Onboarding New SKUs
Every time a distributor adds a new supplier part, teams can validate grasping, orientation tolerance, and bin sizing in simulation before changing warehouse workflows or training operators.

### 4. Communicate Clear Digital Specs Across the Supply Chain
A structured JSON spec gives manufacturers, distributors, and automation integrators a single unambiguous contract — dimensions, mass, friction, grasp span, and pass/fail criteria — instead of relying on informal emails or static PDFs alone.

---

## What It Is — and What Comes Next

This repository is a **simulation-only proof of concept**, not a turnkey factory safety system. Taking the concept onto an active electro-mechanical plant or warehouse floor builds cleanly on top of it:

1. **Swap in real sensing:** Connect overhead RGB/3D cameras, scales, or barcode/RFID scanners so inspection measurements come directly from physical sensors.
2. **Import supplier CAD:** Replace procedural housings with real `STEP`/`STL` meshes for exact fixture and gripper-finger clearance checks.
3. **Stress-test throughput:** Run multi-seed batches at faster belt speeds, tighter part spacing, and heavier payloads.
4. **Integrate plant hardware & safety:** Bridge the validated motion logic to an industrial robot controller (e.g., `libfranka` / ROS 2 / PLC) alongside certified E-stops, guarding, and compliance with applicable standards such as ISO 10218.

---

## Try the Project

- **Full technical write-up:** [ARTICLE.md](ARTICLE.md)
- **Live 3D viewer:** `uv run src/run_interactive.py` (or double-click `run_live_viewer.bat` on Windows)
- **Batch video & telemetry:** `uv run src/run_sorting.py` (outputs MP4, snapshots, and `outputs/sort_telemetry.json`)
- **Repository:** [github.com/vijay-vrishu/fr3-conveyor-sorter](https://github.com/vijay-vrishu/fr3-conveyor-sorter)
