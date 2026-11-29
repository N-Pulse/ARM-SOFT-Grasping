---
created: 2026-11-27
updated: 2026-11-27
tags:
  - N-pulse
  - proposal
  - simulation
  - mujoco
  - robot-vision
status: draft
language:
  - en
---

# N-Pulse Prosthetic Arm Digital Twin in MuJoCo — Project Proposal

## 1. Summary

We will turn the Fusion design of the N-Pulse prosthetic arm into a **validated MuJoCo
digital twin** and use it as a **synthetic data generator** for arm and hand recognition
(detection, 17-keypoint pose, segmentation, 3D joint and link states).

The work has two connected goals:

- **A. Mechanical fidelity.** The simulated arm must move like the real one: the same
  kinematic tree, joint limits, finger linkages and couplings, actuation, mass and contact
  behaviour. We will check it against the physical arm, not only against the CAD.
- **B. Data generation.** The simulator must produce chest-camera RGB-D frames that look
  like real Intel RealSense D405 frames. Each frame comes with exact labels for free:
  2D and 3D keypoints with occlusion flags, part masks, depth, joint angles, link poses and
  hand opening.

Synthetic data supplements real data; it does not replace it. **We will evaluate every model
on real, held-out D405 capture sessions only.** We will use simulation only where it gives a
measured gain on that real test set.

### How this fits existing work

| Existing piece | How the simulator uses or extends it |
|---|---|
| [Pose estimation proposal](pose_estimation_proposal.md) §3.3–3.4 | Supplies the "full mechanical model" that the mechanically constrained network and rendering-based supervision require |
| 17-keypoint schema ([keypoints.py](../armsoft/mechanical_hand/keypoints.py), [mechanical_hand_pose.yaml](../configs/mechanical_hand_pose.yaml)) | Synthetic labels use the same order, names and YOLO visibility convention (0 absent, 1 occluded, 2 visible) |
| [SimulatedSource](../armsoft/sources/simulated.py) and [artifacts.py](../armsoft/sources/artifacts.py) | A new `MujocoSource` implements the same `FrameSource` interface; the existing worm and hole artifacts carry over into the D405 sensor model |
| YOLO pose export and training tools | Synthetic datasets are written in the same YOLO-pose layout, so training needs no new tooling |
| ARM-SOFT-data real captures | Real-only validation and test splits; also used to calibrate the sensor model and domain randomization |

## 2. Scope

**In scope:** Fusion-to-MJCF conversion, mechanical modelling and validation, a wearer and
chest-camera scene, D405 sensor modelling, randomized dataset generation with labels,
dataset versioning, and sim-to-real training experiments.

**Out of scope for this phase:** controller and reinforcement-learning training,
EMG or intent simulation, soft-body simulation of the socket or skin, and real-time
simulation on the UNO Q. The model will not block these later uses.

## 3. Inputs Needed from the Hardware Team

Most of the fidelity work depends on these inputs. The design must be prepared once in Fusion;
after that, the export is a script, not manual work.

| Input | Why it is needed | Form |
|---|---|---|
| Fusion design with **one component per rigid link** and Fusion joints between them | The exporter maps each component to a MuJoCo body and each Fusion joint to a MuJoCo joint | `.f3d`/`.f3z` archive, plus a link list |
| Joint list: type, axis, limits, and which joints are **actuated, coupled or passive** | Defines degrees of freedom and actuators | Table (we provide a template) |
| Finger mechanism: linkage (four-bar), tendon/cable routing, or gears; any springs | Closed loops and couplings must be modelled explicitly (see §4.3) | Sketch plus key dimensions, or the Fusion motion links |
| Actuators: motor or servo model, gear ratio, stall torque, no-load speed, control mode | Actuator model and timing | Datasheets |
| Materials and print settings (infill), plus **measured mass per link** | Fusion assumes solid parts; printed parts weigh less | Table |
| Surface finishes and colours, marker positions | Visual appearance and marker rendering | Photos plus Fusion appearances |
| Socket/mounting geometry and the chest-camera mount (GoPro adapter CAD) | Fixes the camera-to-arm geometry of the chest view | CAD |

**Fusion preparation rules** (for the exporter to work):

1. One component per rigid link. Fasteners and small hardware are grouped into their link
   with rigid groups, or they are excluded.
2. Joints connect components in a **tree** rooted at the socket/base. Closed loops are allowed
   but must be listed, so we can model them as equality constraints.
3. Name components and joints with a stable convention, for example `link_index_proximal` and
   `joint_index_mcp`. The model and labels key on these names.
4. Put the design in a known reference pose (fully open hand, neutral wrist) with zero joint values.
5. Assign physical materials so that Fusion reports usable centre of mass and inertia.

## 4. Workstream A — Fusion to a Validated MuJoCo Model

### 4.1 Pipeline

```text
Fusion design
  └─ Fusion API export script (Python add-in, in this repo)
       ├─ per-link meshes (OBJ, with appearance colours)
       └─ mechanical manifest (JSON): links, joints, axes, limits, mass, CoM, inertia,
          loops, reference pose, design version
            └─ MJCF builder (Python, in this repo)
                 ├─ visual meshes (high resolution)
                 ├─ collision geometry (convex decomposition or primitives)
                 ├─ joints, equality constraints, tendons, actuators, contacts
                 └─ keypoint and marker sites
                      └─ arm.xml  →  validation suite  →  versioned model release
```

We regenerate the model from the Fusion design rather than hand-editing XML.
Hand-tuned parameters (damping, friction, solver settings) live in a small YAML overlay that
the builder applies. A new Fusion revision then becomes a re-export plus a validation run.

### 4.2 Exporter Choice

| Option | Advantages | Drawbacks |
|---|---|---|
| **fusion2urdf**-style add-in → URDF → MuJoCo | Fast first result; widely used | URDF cannot express closed loops or couplings; naming and mesh handling are fixed; still needs MJCF post-editing |
| Fusion add-in that writes MJCF directly (for example ACDC4Robot) | Fewer conversion steps | Less control; depends on how well the add-in is maintained |
| **Own Fusion API script → manifest JSON + meshes → own MJCF builder** | Full control over names, sites, loops, units and versioning; repeatable | About one week of initial work |

**Recommendation:** first use an existing add-in to get a moving model within days and to
uncover design-preparation problems early. Then move to our own exporter and builder as the
maintained path. Known pitfalls to handle in the exporter:

- The Fusion API uses **centimetres** internally (inertia in kg·cm²). MuJoCo uses SI units.
  Convert every value explicitly and check it with a unit test.
- Joint frames must be expressed relative to the parent body. Occurrence transforms in
  nested sub-assemblies are a common source of offset errors.
- Mass and inertia from Fusion are rescaled to the **measured** link masses.

### 4.3 Mechanical Modelling in MJCF

| Aspect | MuJoCo modelling |
|---|---|
| Kinematic tree | `body`/`joint` hierarchy from the manifest; hinge or slide joints with `range`, `damping`, `armature` and `frictionloss` |
| Finger four-bar linkages (closed loops) | Model all links; close each loop with an `equality connect` constraint at the loop joint. This gives the true non-linear coupling, unlike a linear approximation |
| Coupled or under-actuated fingers | Either a full linkage (above) or `equality joint` with a polynomial fitted to the Fusion motion study. Choose per finger, based on accuracy needs |
| Tendon or cable drive | `spatial` tendons routed through `site`s and wrapping geoms, with `stiffness` and `springlength` for elastic return and `limited` for slack behaviour |
| Return springs | Joint `stiffness` plus `springref`, or tendon springs |
| Actuators | `position` actuators (servo-like, with `kp` and `kv`), `gear` ratio, `forcerange` from stall torque and `ctrlrange` from limits. Add a first-order filter (`dyntype="filter"`) to match the real response time |
| Backlash and compliance | Not native; approximate with low-stiffness joints or a small dead band in the controller. Only add this if validation shows it is needed |
| Contact | Collision geoms from convex decomposition (CoACD or V-HACD) or fitted primitives; fingertip pads with `condim="4"` or `"6"` and softer `solref`/`solimp` for silicone; tuned `friction` |
| Visual geometry | Separate high-resolution meshes in a visual-only geom group; collision geoms stay hidden from cameras |
| Keypoints and markers | One `site` per keypoint and per physical marker, placed from CAD (see §4.4) |

### 4.4 Keypoint Definitions — a Key Sim-to-Real Risk

The 17 keypoints in the schema are currently defined by how people annotate images. To get
synthetic labels that agree with real labels, each keypoint needs a **geometric definition on the
CAD**. For example: `wrist` is the point on the wrist rotation axis at the flange face, and
`*_tip` is the centre of the distal pad surface.

We will:

1. Write these definitions into the keypoint documentation, with a CAD image for each point.
2. Place the corresponding sites in the model from the CAD.
3. Check that annotators follow the same definitions, by comparing sim-projected and human labels
   on real frames where the joint state is known (see §4.5).

For each keypoint we will keep both the **surface point**, which is what the camera sees, and
the **internal joint centre**, which is what kinematics needs. The pose proposal keeps these two
separate, and so will we.

### 4.5 Validation Against the Physical Arm

| Test | Method | Pass criterion (to agree with hardware) |
|---|---|---|
| Kinematics | Command or pose the real arm into N reference configurations; measure fingertip and joint positions (calipers, a jig, or multiview triangulation) and compare with forward kinematics in the simulator | Fingertip error ≤ target (proposed starting point: a few mm) |
| Ranges and couplings | Full open-to-close sweep per finger; compare joint-angle curves with the Fusion motion study and with video of the real arm | Curves overlap within tolerance; no impossible poses |
| Dynamics | Step commands on the real arm; compare rise time and overshoot with the simulator | Timing within an agreed percentage |
| Appearance and geometry | Place the real arm in a known configuration in front of the D405; render the same scene in the simulator with calibrated intrinsics; compare silhouette IoU and depth residuals | IoU and depth error within targets; this also checks the camera model |
| Grasp sanity | Simulated grasps of the six target object classes; check for stable contact, no interpenetration and plausible closure | Qualitative review, plus penetration below a threshold |

The model is versioned (`arm-model vX.Y`, linked to the Fusion design version). Every dataset
records which model version generated it.

## 5. Workstream B — Synthetic Data Generation

### 5.1 Scene: Wearer, Arm and Chest Camera

The real data is egocentric: a D405 on the wearer's chest looks at the prosthesis attached to the
same wearer. The scene must reproduce that geometry:

- **Wearer body:** a simple parametric torso, shoulder and residual limb, scaled across a range
  of body sizes. The socket attaches the arm to the residual limb. The body supplies realistic
  occlusion, such as the torso edge or the other arm.
- **Arm placement:** sample shoulder and residual-limb poses from plausible ranges (reaching,
  table-top, holding near the body, door-handle height) rather than uniformly.
- **Camera:** attached to the chest with the GoPro-adapter offset, plus randomized mount tilt and
  offset, and small body sway or motion between frames. Intrinsics come from the real D405
  calibration; MuJoCo 3.x cameras accept pixel focal length, principal point and resolution
  directly.
- **Environment:** tables, walls, clutter and the six object classes (can, bottle, box, ball,
  pen/pencil, door handle). The detector work already uses these classes, so the same scenes can
  produce object labels too.

### 5.2 Pose and Motion Sampling

Uniform sampling of joint space wastes data on poses the arm never takes and leaves out the poses
that matter. We will mix:

| Source | Share (initial) | Purpose |
|---|---|---|
| Physically simulated grasp sequences on the target objects (approach → close → hold → release) | ~50% | Realistic poses, hand-object occlusion and contact |
| Scripted gestures (open, close, point, pinch, rest) with random timing | ~25% | Covers the states the hand-opening measure needs |
| Random joint configurations within limits and couplings | ~25% | Coverage of rare poses; robustness |

Sequences are rendered as short clips, so temporal models and trackers can also use the data.
Motion blur can be added by averaging sub-frame renders.

### 5.3 Rendering

| Stage | Renderer | Use |
|---|---|---|
| 1 (default) | MuJoCo offscreen renderer (`mujoco.Renderer`): RGB, metric depth and per-geom segmentation in one pass | Fast, exact labels; good for depth and geometry; RGB realism comes from randomization |
| 2 (if the measured sim-to-real gap in RGB requires it) | Export simulator states to Blender (MuJoCo's USD export, or BlenderProc) for path-traced RGB | More realistic materials, shadows and reflections, at a higher cost per frame |

MuJoCo remains the **single source of truth** for state and labels. Any external renderer only
replays the recorded states. We will move to stage 2 only if the experiments in §6 show that RGB
realism is the limiting factor.

### 5.4 D405 Sensor Model

The D405 is a short-range stereo depth camera. Its errors are structured, not just Gaussian, and
models trained on clean depth fail on real depth. We will build the sensor model in two levels:

1. **Analytic model (first):** depth noise that grows with distance squared, σ_z ∝ z²/(f·B);
   flying pixels and dropouts at depth edges; a minimum-range cut-off; holes on
   low-texture or specular surfaces; the existing worm and hole artifacts from
   [artifacts.py](../armsoft/sources/artifacts.py); and RGB noise, exposure, white balance and
   blur.
2. **Stereo simulation (if needed):** render a left/right pair with the real baseline and run
   stereo matching (OpenCV SGBM) to get depth. This reproduces texture-dependent holes and edge
   artifacts naturally.

We will fit the parameters to real D405 recordings from ARM-SOFT-data (for example, noise
against distance on flat surfaces, and hole statistics on the arm's own materials) and compare
real and synthetic depth statistics before generating large datasets.

### 5.5 Domain Randomization

| Factor | Randomized over |
|---|---|
| Lighting | Number, position, colour temperature and intensity of lights; ambient level; shadows |
| Arm appearance | Small colour and gloss variation around measured colours; with and without markers; dirt or wear textures |
| Background | Indoor textures and images, random clutter meshes, table materials |
| Camera | Intrinsics within calibration tolerance, mount pose, exposure, blur, noise |
| Wearer | Body size, clothing colour and texture, sleeve occlusion |
| Objects | Class, size, colour, placement, being held or not |
| Physics (small) | Friction, damping, actuator gains around their identified values |

The ranges start wide and are then narrowed or widened based on the ablations in §6.

### 5.6 Labels Produced per Frame

| Label | How it is computed |
|---|---|
| 2D keypoints (17) with visibility 0/1/2 | Project keypoint sites with the camera model. Visibility uses a ray cast from the camera (`mj_ray`) plus the segmentation buffer: 2 = visible, 1 = in frame but occluded (by the arm itself, the body or an object), 0 = outside the image |
| 3D keypoints, surface and joint centres | Site positions in the camera frame, in metres |
| Joint angles and actuator states | `qpos`/`ctrl` |
| Link 6D poses | Body poses in the camera frame |
| Hand opening (per finger and overall) | From joint states, using the same definition as the real pipeline |
| Instance and part masks | Segmentation render, with geom IDs mapped to links |
| Bounding boxes | From masks (arm, hand, objects) |
| Depth: clean and sensor-corrupted | Both stored, to support denoising and ablation studies |
| Metadata | Model version, scene seed, randomization parameters, camera intrinsics and extrinsics |

### 5.7 Dataset Format and Reproducibility

- **YOLO-pose export** in the layout of
  [mechanical_hand_pose.yaml](../configs/mechanical_hand_pose.yaml), so the existing training
  entry point works without changes.
- **Rich format** (per-frame PNG/EXR plus NPZ or JSON) for 3D pose and rendering-supervised work.
- Each frame is reproducible from `(model version, generator version, seed)`. We store the
  generator configuration with the dataset, not the frames, in Git. Following the repository rules,
  frames and meshes stay out of normal Git: datasets go to ARM-SOFT-data storage and large meshes
  use Git LFS or the data repository.
- Generation runs headless (EGL on Linux, or the default context on Windows) and in parallel
  processes. We will measure throughput on the team's machines before planning dataset sizes.

## 6. Workstream C — Training and Sim-to-Real Evaluation

All experiments use the **same real test set**: held-out D405 capture sessions, split by session.
Real validation data is used for model selection; the test set is used only for final reports.

| Experiment | Question it answers |
|---|---|
| Real only (baseline) | Reference performance with current data |
| Simulation only | How large is the raw sim-to-real gap? |
| Pre-train on simulation → fine-tune on real | Does simulation reduce the number of real labels needed? Measured as a learning curve over 10%, 25%, 50% and 100% of the real labels |
| Mixed training at several sim:real ratios | Best mix ratio |
| Ablations: sensor model on/off, randomization groups on/off, MuJoCo vs Blender RGB | Which simulation features actually matter |

**Metrics:** OKS-based keypoint AP and PCK for 2D; MPJPE in the camera frame and per-joint angle
error for 3D; hand-opening error; and the rate of occluded keypoints falsely reported as visible.
Results are reported per keypoint group (wrist and palm, each finger), because fingertips usually
dominate the error.

**Additional uses of the twin**, enabled by this work:

- The mechanical model and meshes for the **rendering-based supervision** in the pose proposal
  (§3.4). A differentiable renderer (for example nvdiffrast or PyTorch3D) can load the same meshes
  and kinematics.
- **Pseudo-label checking:** fit the twin to a real frame and flag annotations that no reachable
  arm pose can explain.
- **Pipeline regression tests:** `MujocoSource` lets the full live pipeline run on known ground
  truth, as `SimulatedSource` already does for objects.

## 7. Proposed Repository Layout

```text
tools/fusion_export/            Fusion API add-in: meshes + mechanical manifest
armsoft/sim/
  model_builder.py              manifest + overlay YAML → MJCF
  scene.py                      wearer, chest camera, environment, objects
  sampling.py                   grasp sequences, gestures, random poses
  sensor_d405.py                depth/RGB corruption (reuses sources/artifacts.py)
  labels.py                     keypoints, visibility, masks, poses
  writers.py                    YOLO-pose and rich-format writers
armsoft/sources/mujoco_source.py  FrameSource for the live pipeline
configs/sim/                    model overlay, randomization and generation configs
tools/generate_sim_dataset.py   CLI entry point
armsoft/tests/test_sim_*.py     units, kinematics against reference poses, label consistency
```

Assets (meshes, generated MJCF) are versioned outside normal Git, consistent with the
repository's data rules.

## 8. Milestones

The durations are estimates for planning. We will revise them after M0, once we have seen the
state of the Fusion design.

| Milestone | Main activities | Exit criteria |
|---|---|---|
| **M0 — Design intake** (≈1 week) | Review the Fusion design with the hardware team; agree the link and joint list, mechanism types and keypoint definitions; first export with an existing add-in | The arm loads and moves in MuJoCo; list of design fixes needed |
| **M1 — Kinematic twin** (≈2–3 weeks) | Own exporter and builder; full kinematic tree; finger loops and couplings; keypoint sites; units tests | Forward kinematics matches the real arm in reference poses within the agreed tolerance; full open/close sweep without errors |
| **M2 — First synthetic dataset** (≈2 weeks, in parallel with M1's end) | Wearer and chest-camera scene; MuJoCo rendering; analytic D405 model; label generation; YOLO export | Dataset passes label checks (projections overlay correctly on renders); first sim-only and sim+real training results on the real test set |
| **M3 — Dynamics and contact** (≈2–3 weeks) | Actuator models, system identification, grasp simulation with target objects | Dynamics and grasp tests in §4.5 pass; grasp-based sequences used in datasets |
| **M4 — Closing the gap** (≈3 weeks) | Sensor-model calibration on real data; randomization ablations; stereo or Blender rendering if indicated; recommendation for the training recipe | Documented real-test gain (or no gain) from simulation, with a recommended data recipe and a released dataset and model version |

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| The Fusion design does not match the built arm (late changes, tolerances, manual fixes) | Validate against the physical arm (§4.5), not only CAD; record design version per model |
| Fusion structure is unsuitable for export (nested assemblies, missing joints) | M0 intake with the hardware team; written preparation rules (§3) |
| Finger linkages modelled wrongly as simple joints | Explicit loop and coupling modelling, checked against the motion study and the real arm |
| Keypoint definitions differ between simulation and human annotation | CAD-based definitions and an annotator consistency check (§4.4) |
| RGB realism gap from rasterized rendering | Domain randomization first; Blender path-traced RGB only if experiments show the need |
| Unrealistic depth noise | D405 model fitted to real recordings; stereo simulation as a fallback |
| Synthetic data hurts real performance (overfitting to simulation look) | Real-only test set; learning curves and ablations; use simulation only where it gives a measured gain |
| Effort grows ("sophisticated" without limit) | Each fidelity feature is added only when a validation test or a training ablation shows it is needed |

## 10. Decisions Needed

1. Who on the hardware team owns the Fusion design preparation and the joint/mechanism table (§3)?
2. Mechanism details: are fingers linkage-driven, tendon-driven or gear-driven, and which joints
   are passive?
3. Accuracy tolerances for kinematic and dynamic validation (§4.5).
4. Storage for meshes and generated datasets (Git LFS or the ARM-SOFT-data repository).
5. Compute for generation and training (local GPU machines or a shared server).
