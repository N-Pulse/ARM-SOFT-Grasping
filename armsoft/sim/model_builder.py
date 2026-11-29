"""
armsoft/sim/model_builder.py
============================
Fusion export (manifest.json + meshes/*.obj) + topology YAML  ->  MJCF.

The Fusion export is written by tools/fusion_export/ExportArmForMuJoCo. Every
mesh in it is in metres in the Fusion world frame, in the exported pose. The
builder therefore uses world-aligned body frames: each body's origin is placed
on its joint axis, and its meshes are attached with the inverse offset, so the
model in qpos0 reproduces the Fusion pose exactly.

Closed kinematic loops (finger and thumb linkages) are cut into a tree; each
cut hinge becomes an `equality/connect` constraint at the hinge point.

Part references in the topology YAML (inside a mechanism with `context` C):
    "Name"              every occurrence "C+Name:<n>" and everything nested in it
    "Path:3"            exactly that occurrence (prefixed with "C+" if C is set)
                        and everything nested in it
    "Path:3!Body name"  only the body called "Body name" owned by that occurrence
Only parts and bodies that are visible in the Fusion design are used, so the
model looks like what the camera sees.

Usage:
    python -m armsoft.sim.model_builder --export <arm_export_dir> \
        --topology configs/sim/hand_topology.yaml --out <model.xml>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import yaml


# ── manifest access ──────────────────────────────────────────────────────────

@dataclass
class Joint:
    name: str
    context: str | None
    point: tuple[float, float, float]      # a point on the axis, world, m
    axis: tuple[float, float, float]       # unit vector, world (Fusion's sign)
    range: tuple[float, float] | None      # rad, relative to the exported pose
    occurrence_one: str | None = None      # the part Fusion moves
    occurrence_two: str | None = None


class Manifest:
    def __init__(self, export_dir: Path):
        self.dir = Path(export_dir)
        self.data = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.links = self.data["links"]
        self.joints = self.data["joints"]

    def bodies(self, context: str | None, ref: str, visible_only: bool = True):
        """(link, body) pairs for one part reference (see module docstring)."""
        ref, _, body_name = ref.partition("!")
        full = "%s+%s" % (context, ref) if context else ref
        exact = re.search(r":\d+$", ref) is not None
        out = []
        for l in self.links:
            path = l.get("fusion_path") or ""
            if body_name:
                hit = path == full
            elif exact:
                hit = path == full or path.startswith(full + "+")
            else:
                hit = path.startswith(full + ":")
            if not hit or (visible_only and l.get("visible") is False):
                continue
            for b in l["bodies"]:
                if body_name and b["name"] != body_name:
                    continue
                if visible_only and b.get("visible") is False:
                    continue
                if b.get("mesh"):
                    out.append((l, b))
        return out

    def joint(self, context: str | None, name: str) -> Joint:
        found = [j for j in self.joints
                 if j["context"] == context and j["name"] == name and not j.get("suppressed")]
        if len(found) != 1:
            raise KeyError("joint %r in %r: %d matches" % (name, context, len(found)))
        j = found[0]
        motion = j.get("motion") or {}
        point = (j.get("geometry_one") or {}).get("origin_m")
        axis = motion.get("rotationAxisVector")
        if point is None or axis is None:
            raise ValueError("joint %r in %r has no origin/axis" % (name, context))
        n = math.sqrt(sum(a * a for a in axis))
        lim = motion.get("rotationLimits_rad") or {}
        rng = None
        if lim.get("min_enabled") and lim.get("max_enabled"):
            # Fusion limits are absolute joint values; qpos0 is the exported
            # pose, whose value is rotationValue.
            cur = motion.get("rotationValue_rad") or 0.0
            rng = (lim["min"] - cur, lim["max"] - cur)
        return Joint(name, context, tuple(point), tuple(a / n for a in axis), rng,
                     j.get("occurrence_one"), j.get("occurrence_two"))


# ── helpers ──────────────────────────────────────────────────────────────────

def _fmt(v) -> str:
    return " ".join("%.6g" % x for x in v)


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _centre(pairs) -> tuple[float, float, float]:
    boxes = [b["mesh_bbox_m"] for _, b in pairs if b.get("mesh_bbox_m")]
    if not boxes:
        return (0.0, 0.0, 0.0)
    lo = [min(b[0][k] for b in boxes) for k in range(3)]
    hi = [max(b[1][k] for b in boxes) for k in range(3)]
    return tuple((lo[k] + hi[k]) / 2 for k in range(3))


# ── builder ──────────────────────────────────────────────────────────────────

class ModelBuilder:

    def __init__(self, manifest: Manifest, topology: dict, model_name: str = "npulse_hand"):
        self.m = manifest
        self.topo = topology
        self.defaults = topology.get("defaults", {})
        self.root = ET.Element("mujoco", model=model_name)
        ET.SubElement(self.root, "compiler", angle="radian", autolimits="true",
                      meshdir=str((manifest.dir / "meshes").resolve()).replace("\\", "/"))
        ET.SubElement(self.root, "option", timestep="0.001", integrator="implicitfast")
        # Off-screen framebuffer large enough for full-HD synthetic frames.
        visual = ET.SubElement(self.root, "visual")
        ET.SubElement(visual, "global", offwidth="1920", offheight="1080")
        default = ET.SubElement(self.root, "default")
        # Linkage parts overlap at their pins; collisions are off for now and
        # get proper collision geometry in a later step.
        ET.SubElement(default, "geom", contype="0", conaffinity="0", group="1")
        ET.SubElement(default, "joint", damping="0.002", armature="1e-6")
        # Stiff loop closures (time constant = 2 x timestep, the stable minimum):
        # the default soft constraints let the pins drift ~1 mm under gravity.
        ET.SubElement(default, "equality", solref="0.002 1", solimp="0.95 0.99 0.001")
        self.asset = ET.SubElement(self.root, "asset")
        self.world = ET.SubElement(self.root, "worldbody")
        ET.SubElement(self.world, "light", pos="0 0 1", dir="0 0 -1", directional="true")
        self.equality = ET.SubElement(self.root, "equality")
        self.actuator = ET.SubElement(self.root, "actuator")
        self.meshes: set[str] = set()
        self.used: set[str] = set()            # mesh files already given to a body
        self.bodies_el: dict[str, tuple[ET.Element, tuple]] = {}
        self.report: list[str] = []

    # ── geoms ────────────────────────────────────────────────────────────────

    def _density(self, ref: str) -> float:
        per = self.defaults.get("part_density", {})
        for key, dens in per.items():
            if key in ref:
                return float(dens)
        return float(self.defaults.get("density", 1240))

    def _add_geoms(self, body_el, body_world, context, refs, prefix,
                   exclude=()) -> int:
        n = 0
        for ref in refs:
            for link, b in self.m.bodies(context, ref):
                path = link.get("fusion_path") or ""
                if any(path.startswith(x) for x in exclude) or b["mesh"] in self.used:
                    continue
                self.used.add(b["mesh"])
                stem = Path(b["mesh"]).stem
                if stem not in self.meshes:
                    ET.SubElement(self.asset, "mesh", name=stem, file=Path(b["mesh"]).name)
                    self.meshes.add(stem)
                rgba = b.get("color_rgba") or [0.7, 0.7, 0.7, 1.0]
                ET.SubElement(body_el, "geom", type="mesh", mesh=stem,
                              name=("%s_%s" % (prefix, stem))[:120],
                              pos=_fmt(_sub((0, 0, 0), body_world)),
                              density="%g" % self._density(ref),
                              rgba=_fmt(rgba[:3] + [1.0]))
                n += 1
        return n

    # ── mechanisms ───────────────────────────────────────────────────────────

    def _parent(self, name):
        if name is None:
            return self.world, (0.0, 0.0, 0.0)
        return self.bodies_el[name]

    def _hinge_axis(self, j: Joint, context, refs, label):
        # Fusion measures a joint angle as occurrence ONE turning relative to
        # occurrence TWO about rotationAxisVector. When the child body here is
        # occurrence two, the same motion is a rotation about the reversed
        # axis; flipping it keeps Fusion's angle values and limits valid.
        # (Getting this wrong drove the fingers backwards into a locked linkage.)
        # (path, whole_subtree): a "Path!Body" reference owns one body of that
        # occurrence, not the occurrences nested below it.
        paths = {(l.get("fusion_path") or "", "!" not in r) for r in refs
                 for l, _ in self.m.bodies(context, r, visible_only=False)}

        def side(occ):
            return occ is not None and any(
                p == occ or p.startswith(occ + "+") or (tree and occ.startswith(p + "+"))
                for p, tree in paths)

        one, two = side(j.occurrence_one), side(j.occurrence_two)
        if two and not one:
            return tuple(-a for a in j.axis)
        if not one:
            self.report.append("  WARNING: %s: child is neither side of joint %r; "
                               "axis sign unverified" % (label, j.name))
        return j.axis

    def _align_rotation(self, spec, context, ref_context, body):
        """Rotation (about the body's own hinge) that puts this mechanism's
        linkage in the same assembly configuration as the reference copy.

        A four-bar loop closes in two mirror configurations, and Fusion accepts
        either. Some finger copies were assembled in the other one (their tip
        bends the wrong way). For each body listed under `align.bodies`, the
        angle of (pin - pivot) is compared with the reference finger in a
        finger-local frame and the body is rotated by the difference.
        Returns (quat_wxyz, degrees) or None.
        """
        al = spec.get("align")
        if not al or not ref_context or context == ref_context:
            return None
        entry = next((a for a in al["bodies"] if a["body"] == body["name"]), None)
        if entry is None:
            return None
        fr = al["frame"]

        def local(ctx, jname):
            o = self.m.joint(ctx, fr["origin"])
            n = o.axis
            x = _sub(self.m.joint(ctx, fr["x_toward"]).point, o.point)
            dn = sum(a * b for a, b in zip(x, n))
            x = tuple(a - dn * b for a, b in zip(x, n))
            xl = math.sqrt(sum(a * a for a in x))
            x = tuple(a / xl for a in x)
            y = (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0])
            p = _sub(self.m.joint(ctx, jname).point, o.point)
            return (sum(a * b for a, b in zip(p, x)), sum(a * b for a, b in zip(p, y))), n

        (p_this, n), (piv_this, _) = local(context, entry["pin"]), local(context, body["joint"])
        (p_ref, _), (piv_ref, _) = local(ref_context, entry["pin"]), local(ref_context, body["joint"])
        a_this = math.atan2(p_this[1] - piv_this[1], p_this[0] - piv_this[0])
        a_ref = math.atan2(p_ref[1] - piv_ref[1], p_ref[0] - piv_ref[0])
        delta = (a_ref - a_this + math.pi) % (2 * math.pi) - math.pi
        if abs(delta) < math.radians(0.5):
            return None
        s = math.sin(delta / 2)
        return (math.cos(delta / 2), n[0] * s, n[1] * s, n[2] * s), math.degrees(delta)

    def add_mechanism(self, name: str, spec: dict, context: str | None = None,
                      attach_to: str | None = None, exclude=(), align_to: str | None = None):
        """One kinematic group: bodies (tree), loop closures and actuators."""
        joints = {}
        for b in spec["bodies"]:
            full = "%s_%s" % (name, b["name"])
            if b.get("parent"):
                parent_el, parent_world = self.bodies_el["%s_%s" % (name, b["parent"])]
            else:
                parent_el, parent_world = self._parent(attach_to)
            jref = b.get("joint")
            if jref:
                jname, jctx = (jref["name"], jref.get("context")) if isinstance(jref, dict) \
                    else (jref, context)
                j = self.m.joint(jctx, jname)
                joints[b["name"]] = j
                pos = j.point
            else:
                j = None
                pos = _centre([p for r in b["parts"] for p in self.m.bodies(context, r)])
            el = ET.SubElement(parent_el, "body", name=full, pos=_fmt(_sub(pos, parent_world)))
            rot = self._align_rotation(spec, context, align_to, b) if j is not None else None
            if j is not None and b.get("repose_deg"):
                # Manual re-pose about the hinge (Fusion's axis sign), e.g. to put
                # a linkage the CAD assembled mirrored into its other configuration.
                h = math.radians(b["repose_deg"]) / 2
                rot = ((math.cos(h),) + tuple(a * math.sin(h) for a in j.axis), b["repose_deg"])
            if rot:
                # Parent frames are world-aligned in the exported pose, so this
                # world rotation about the hinge is also the parent-relative one.
                el.set("quat", _fmt(rot[0]))
                self.report.append("  %s: re-posed %.1f deg about its hinge to match %s"
                                   % (full, rot[1], align_to))
            if j is not None:
                axis = self._hinge_axis(j, context, b["parts"], full)
                if b.get("reverse"):          # convention: positive = closing
                    axis = tuple(-a for a in axis)
                attrs = dict(name=full, type="hinge", axis=_fmt(axis))
                rng = b.get("range", j.range)
                if rng:
                    attrs["range"] = _fmt(rng)
                ET.SubElement(el, "joint", **attrs)
            self.bodies_el[full] = (el, pos)
            n = self._add_geoms(el, pos, context, b["parts"], full, exclude)
            self.report.append("%s: %d mesh geoms" % (full, n))

        for loop in spec.get("loops", []):
            jref = loop["joint"]
            jname, jctx = (jref["name"], jref.get("context")) if isinstance(jref, dict) \
                else (jref, context)
            j = self.m.joint(jctx, jname)
            b1 = "%s_%s" % (name, loop["body1"])
            ET.SubElement(self.equality, "connect",
                          name="%s_loop_%s_%s" % (name, loop["body1"], loop["body2"]),
                          body1=b1, body2="%s_%s" % (name, loop["body2"]),
                          anchor=_fmt(_sub(j.point, self.bodies_el[b1][1])))

        for act in spec.get("actuators", []):
            body = next(b for b in spec["bodies"] if b["name"] == act["body"])
            rng = act.get("range") or body.get("range") or joints[act["body"]].range
            attrs = dict(name="%s_%s" % (name, act.get("name", act["body"])),
                         joint="%s_%s" % (name, act["body"]),
                         kp="%g" % act["kp"], kv="%g" % act.get("kv", 0))
            if rng:
                attrs["ctrlrange"] = _fmt(rng)
            ET.SubElement(self.actuator, "position", **attrs)

    def add_static(self, name: str, parts: list[str], exclude=(), parent: str | None = None):
        """Body without a joint, made of every visible part under the given
        references; rigidly attached to `parent` (or the world)."""
        parent_el, parent_world = self._parent(parent)
        # Origin at the world origin, so the exported mesh coordinates apply.
        el = ET.SubElement(parent_el, "body", name=name, pos=_fmt(_sub((0, 0, 0), parent_world)))
        self.bodies_el[name] = (el, (0.0, 0.0, 0.0))
        n = self._add_geoms(el, (0.0, 0.0, 0.0), None, parts, name, exclude=exclude)
        self.report.append("%s (fixed%s): %d mesh geoms"
                           % (name, " to " + parent if parent else "", n))

    def _claimed(self) -> list[str]:
        """Exact part paths used by any mechanism; fixed groups skip them."""
        out = []
        for item in self.topo["assembly"]:
            if item["kind"] != "mechanism" or item.get("context"):
                continue
            for b in item["bodies"]:
                out += [r for r in b["parts"] if "!" not in r]
        return out

    def build_hand(self):
        """Process `assembly` in order; a parent must come before its children."""
        claimed = self._claimed()
        for item in self.topo["assembly"]:
            kind = item["kind"]
            if kind == "fixed":
                self.add_static(item["name"], item["parts"],
                                exclude=claimed + item.get("exclude", []),
                                parent=item.get("parent"))
            elif kind == "fingers":
                template = self.topo[item["template"]]
                for f in item["fingers"]:
                    self.add_mechanism(f["name"], template, f["context"], item.get("parent"),
                                       align_to=item.get("align_to"))
            elif kind == "mechanism":
                self.add_mechanism(item["name"], item, item.get("context"), item.get("parent"))
            else:
                raise ValueError("unknown assembly item kind %r" % kind)
        return self

    def xml(self) -> str:
        ET.indent(self.root)
        return ET.tostring(self.root, encoding="unicode")


def build(export_dir, topology_path, out_path) -> Path:
    manifest = Manifest(Path(export_dir))
    topology = yaml.safe_load(Path(topology_path).read_text(encoding="utf-8"))
    builder = ModelBuilder(manifest, topology).build_hand()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(builder.xml(), encoding="utf-8")
    print("\n".join(builder.report))
    print("wrote", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, help="arm_export_<stamp> folder")
    ap.add_argument("--topology", default="configs/sim/hand_topology.yaml")
    ap.add_argument("--out", required=True, help="output MJCF path")
    a = ap.parse_args(argv)
    build(a.export, a.topology, a.out)


if __name__ == "__main__":
    main()
