"""
Check a built hand model (armsoft/sim/model_builder.py output).

1. Placement: in qpos0 every mesh must sit where the Fusion export put it.
2. Linkage: sweep each finger motor over its range and measure how far the
   loop-closure (connect) constraints are violated, plus the coupled joint
   angles. A wrong hinge axis or pivot shows up as a large violation.
3. Pictures: renders open / half / closed side and oblique views into one PNG.

    python tools/sim_check_hand.py --model <hand.xml> --out <sheet.png>
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np


def obj_vertices(path: Path) -> np.ndarray:
    v = [line.split()[1:4] for line in path.read_text().splitlines() if line.startswith("v ")]
    return np.asarray(v, float)


def check_placement(model, data, meshdir: Path, n_check=8):
    mujoco.mj_forward(model, data)
    worst = 0.0
    geoms = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    for g in geoms[:: max(1, len(geoms) // n_check)]:
        mid = model.geom_dataid[g]
        a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        local = model.mesh_vert[a:a + n]
        world = data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
        ref = obj_vertices(meshdir / (name + ".obj"))
        err = np.abs(np.r_[world.min(0) - ref.min(0), world.max(0) - ref.max(0)]).max()
        worst = max(worst, err)
    print("placement: worst bbox error over sampled meshes = %.3f mm" % (worst * 1000))
    return worst


def loop_violation(model, data) -> float:
    worst = 0.0
    for e in range(model.neq):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_CONNECT:
            continue
        b1, b2 = model.eq_obj1id[e], model.eq_obj2id[e]
        p1 = data.xpos[b1] + data.xmat[b1].reshape(3, 3) @ model.eq_data[e][0:3]
        p2 = data.xpos[b2] + data.xmat[b2].reshape(3, 3) @ model.eq_data[e][3:6]
        worst = max(worst, float(np.linalg.norm(p1 - p2)))
    return worst


def settle(model, data, ctrl, seconds=0.6):
    data.ctrl[:] = ctrl
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def sweep(model, data):
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    print("\nsweep (all fingers together): target -> reached motor angle, "
          "worst loop gap, finger_a joint angles")
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    a_joints = [j for j, n in enumerate(names) if n.startswith("finger_a")]
    rows = []
    for f in np.linspace(0, 1, 6):
        target = lo + f * (hi - lo)
        settle(model, data, target)
        reached = [data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]] for a in range(model.nu)]
        gap = loop_violation(model, data)
        angles = {names[j].split("_", 2)[-1]: round(math.degrees(data.qpos[model.jnt_qposadr[j]]), 1)
                  for j in a_joints}
        print("  %4.0f deg -> %s deg, gap %.3f mm, %s" % (
            math.degrees(target[0]), [round(math.degrees(r), 1) for r in reached], gap * 1000, angles))
        rows.append(gap)
    return max(rows)


def render_sheet(model, data, out: Path):
    renderer = mujoco.Renderer(model, 480, 640)
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    centre = np.mean(data.xpos[1:], axis=0)
    span = np.ptp(data.xpos[1:], axis=0).max()
    # View along the finger hinge axis (side view) and an oblique view.
    ax = model.jnt_axis[0]
    side_az = math.degrees(math.atan2(ax[1], ax[0]))
    views = [("side", side_az, 0.0), ("oblique", side_az + 50, -25.0)]
    tiles = []
    for vname, az, el in views:
        row = []
        for f in (0.0, 0.5, 1.0):
            mujoco.mj_resetData(model, data)
            settle(model, data, lo + f * (hi - lo))
            cam = mujoco.MjvCamera()
            cam.lookat[:] = np.mean(data.xpos[1:], axis=0)
            cam.distance = max(span, 0.05) * 2.2
            cam.azimuth, cam.elevation = az, el
            renderer.update_scene(data, camera=cam)
            img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(img, "%s  motor %d%%" % (vname, f * 100), (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            row.append(img)
        tiles.append(np.hstack(row))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(tiles))
    print("\nwrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    model = mujoco.MjModel.from_xml_path(a.model)
    data = mujoco.MjData(model)
    meshdir = Path(model.__class__.__name__ and "")  # placeholder, replaced below
    import xml.etree.ElementTree as ET
    meshdir = Path(ET.parse(a.model).getroot().find("compiler").get("meshdir"))
    check_placement(model, data, meshdir)
    mujoco.mj_resetData(model, data)
    print("loop gap in qpos0: %.3f mm" % (loop_violation(model, data) * 1000))
    worst = sweep(model, data)
    print("\nworst loop gap over sweep: %.3f mm" % (worst * 1000))
    render_sheet(model, data, Path(a.out))


if __name__ == "__main__":
    main()
