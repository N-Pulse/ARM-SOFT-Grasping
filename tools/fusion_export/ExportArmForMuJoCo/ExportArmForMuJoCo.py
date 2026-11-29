"""
ExportArmForMuJoCo — Fusion script
==================================
Exports the active Fusion design so the MuJoCo digital twin can be built from it
(see docs/mujoco_simulation_proposal.md).

Run it inside Fusion: Utilities > ADD-INS > Scripts and Add-Ins > Scripts tab,
add this folder with "+", select it, Run. Pick an output folder when asked.

It writes a new timestamped folder containing:

  manifest.json       links (occurrences), bodies, mass properties, joints,
                      rigid groups, user parameters, warnings
  meshes/*.obj        one mesh per body, in METRES, in the Fusion world frame
                      (root component) in the pose the design is currently in
  screenshots/*.png   iso / front / top / right views
  arm.step, arm.f3z   reference copies of the whole design
  summary.txt         counts and warnings

Conventions written to manifest.json:
  * all lengths in metres (the Fusion API works in cm internally; converted here)
  * angles in radians, masses in kg
  * inertia: kg*m^2 about the WORLD ORIGIN, world axes (as Fusion reports it);
    the MJCF builder moves it to the centre of mass
  * every value comes from the design in its CURRENT pose — put the hand in
    the reference pose (open, wrist neutral) before running

The script does not modify the design.
"""

import datetime
import json
import math
import os
import re
import traceback

import adsk.core
import adsk.fusion

SCHEMA_VERSION = 1
CM = 0.01        # Fusion internal length unit (cm) -> m
KGCM2 = 1e-4     # kg*cm^2 -> kg*m^2

# Solids with more faces than this are not meshed. They are almost always
# scans or meshes converted to solids (thousands of tiny faces), and Fusion's
# mesh calculator can run for practically forever on them. They are listed in
# the warnings so they can be exported by hand if one turns out to matter.
HEAVY_FACE_LIMIT = 5000

# STEP + F3Z copies of the whole assembly. Off by default: on a large
# assembly with many linked documents they can take a very long time. Save an
# archive from File > Export instead if needed.
EXPORT_REFERENCE_FILES = False

# Joint-motion attributes read generically, whatever the joint type.
VECTOR_ATTRS = ("rotationAxisVector", "slideDirectionVector",
                "normalDirectionVector", "primarySlideDirectionVector",
                "pitchDirectionVector", "yawDirectionVector")
ANGLE_LIMIT_ATTRS = ("rotationLimits", "pitchLimits", "yawLimits", "rollLimits")
LENGTH_LIMIT_ATTRS = ("slideLimits", "primarySlideLimits", "secondarySlideLimits")
ANGLE_VALUE_ATTRS = ("rotationValue", "pitchValue", "yawValue", "rollValue")
LENGTH_VALUE_ATTRS = ("slideValue", "primarySlideValue", "secondarySlideValue")
JOINT_TYPE_NAMES = ("RigidJointType", "RevoluteJointType", "SliderJointType",
                    "CylindricalJointType", "PinSlotJointType",
                    "PlanarJointType", "BallJointType")


# ── small helpers ────────────────────────────────────────────────────────────

def items(collection):
    """Fusion collection or vector -> Python list.

    Most API collections have .count/.item(i); some (e.g. MeshBodyVector) are
    plain sequences without .count.
    """
    if collection is None:
        return []
    try:
        return [collection.item(i) for i in range(collection.count)]
    except AttributeError:
        return list(collection)


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def pt_m(p):
    return None if p is None else [p.x * CM, p.y * CM, p.z * CM]


def vec(v):
    return None if v is None else [v.x, v.y, v.z]


def occ_path(occ):
    return None if occ is None else occ.fullPathName


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "unnamed"


def matrix_rows(m):
    """Matrix3D -> 4x4 row-major list, translation in metres."""
    a = list(m.asArray())
    for i in (3, 7, 11):
        a[i] *= CM
    return [a[0:4], a[4:8], a[8:12], a[12:16]]


def apply_matrix(a, x, y, z, translate=True):
    """a: 16 floats row-major (Fusion units). Returns transformed point."""
    t = 1.0 if translate else 0.0
    return (a[0] * x + a[1] * y + a[2] * z + a[3] * t,
            a[4] * x + a[5] * y + a[6] * z + a[7] * t,
            a[8] * x + a[9] * y + a[10] * z + a[11] * t)


def bbox_of(coords):
    xs, ys, zs = coords[0::3], coords[1::3], coords[2::3]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def bbox_inside(inner, outer):
    """inner/outer: (min, max) in cm. Fusion b-rep boxes can be loose, so the
    test is containment with a tolerance, not equality."""
    (imin, imax), (omin, omax) = inner, outer
    diag = math.dist(omin, omax)
    tol = 0.05 * diag + 0.05
    return all(imin[k] >= omin[k] - tol and imax[k] <= omax[k] + tol
               for k in range(3))


def limits_dict(lim, scale):
    if lim is None:
        return None
    return {
        "min_enabled": safe(lambda: lim.isMinimumValueEnabled),
        "min": safe(lambda: lim.minimumValue * scale),
        "max_enabled": safe(lambda: lim.isMaximumValueEnabled),
        "max": safe(lambda: lim.maximumValue * scale),
        "rest_enabled": safe(lambda: lim.isRestValueEnabled),
        "rest": safe(lambda: lim.restValue * scale),
    }


def appearance_rgba(appearance):
    """Best-effort base colour of a Fusion appearance, 0..1 RGBA."""
    if appearance is None:
        return None
    props = safe(lambda: appearance.appearanceProperties)
    if props is None:
        return None
    for prop_id in ("opaque_albedo", "generic_diffuse", "metal_f0",
                    "transparent_color", "layered_diffuse"):
        prop = safe(lambda: adsk.core.ColorProperty.cast(props.itemById(prop_id)))
        if prop and prop.value:
            c = prop.value
            return [c.red / 255.0, c.green / 255.0, c.blue / 255.0,
                    c.opacity / 255.0]
    return None


# ── exporter ─────────────────────────────────────────────────────────────────

class Exporter:

    def __init__(self, app, design, folder):
        self.app = app
        self.ui = app.userInterface
        self.design = design
        self.root = design.rootComponent
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out = os.path.join(folder, "arm_export_" + stamp)
        self.mesh_dir = os.path.join(self.out, "meshes")
        self.shot_dir = os.path.join(self.out, "screenshots")
        os.makedirs(self.mesh_dir)
        os.makedirs(self.shot_dir)
        self.warnings = []
        self._names = set()
        self.cancelled = False

    def warn(self, msg):
        self.warnings.append(msg)

    def unique(self, base):
        name, n = base, 2
        while name in self._names:
            name, n = "%s_%d" % (base, n), n + 1
        self._names.add(name)
        return name

    # ── meshes ───────────────────────────────────────────────────────────────

    def write_body_mesh(self, body, path, occ_matrix):
        calc = body.meshManager.createMeshCalculator()
        calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.HighQualityTriangleMesh)
        mesh = calc.calculate()
        coords = list(mesh.nodeCoordinatesAsDouble)          # cm
        normals = list(mesh.normalVectorsAsDouble)
        idx = list(mesh.nodeIndices)
        return self.write_obj(body, coords, normals, idx, path, occ_matrix)

    def write_mesh_body(self, mbody, path, occ_matrix):
        """A Fusion mesh body (imported STL/OBJ, scan): already triangles."""
        mesh = mbody.mesh
        coords = list(mesh.nodeCoordinatesAsDouble)
        normals = list(safe(lambda: mesh.normalVectorsAsDouble) or [])
        idx = list(safe(lambda: mesh.triangleNodeIndices) or [])
        quads = list(safe(lambda: mesh.quadNodeIndices) or [])
        for i in range(0, len(quads), 4):
            a, b, c, d = quads[i:i + 4]
            idx.extend((a, b, c, a, c, d))
        return self.write_obj(mbody, coords, normals, idx, path, occ_matrix)

    def write_obj(self, body, coords, normals, idx, path, occ_matrix):
        if not coords or not idx:
            raise RuntimeError("empty mesh")

        # Body proxies should already be in world coordinates. Verify against
        # the body's world bounding box; if the mesh came back in component
        # coordinates instead, move it with the occurrence transform.
        frame = "world"
        world_box = safe(lambda: (
            [body.boundingBox.minPoint.x, body.boundingBox.minPoint.y,
             body.boundingBox.minPoint.z],
            [body.boundingBox.maxPoint.x, body.boundingBox.maxPoint.y,
             body.boundingBox.maxPoint.z]))
        if world_box and not bbox_inside(bbox_of(coords), world_box):
            if occ_matrix is not None:
                moved = []
                for i in range(0, len(coords), 3):
                    moved.extend(apply_matrix(occ_matrix, *coords[i:i + 3]))
                if bbox_inside(bbox_of(moved), world_box):
                    coords = moved
                    if len(normals) == len(coords):
                        rot = []
                        for i in range(0, len(normals), 3):
                            rot.extend(apply_matrix(occ_matrix, *normals[i:i + 3],
                                                    translate=False))
                        normals = rot
                    frame = "world (moved by occurrence transform)"
                else:
                    frame = "UNVERIFIED"
            else:
                frame = "UNVERIFIED"

        has_n = len(normals) == len(coords)
        with open(path, "w", encoding="utf-8") as f:
            f.write("# ExportArmForMuJoCo: units=m, frame=Fusion world, "
                    "body=%s\n" % body.name)
            for i in range(0, len(coords), 3):
                f.write("v %.7g %.7g %.7g\n" % (coords[i] * CM,
                                                coords[i + 1] * CM,
                                                coords[i + 2] * CM))
            if has_n:
                for i in range(0, len(normals), 3):
                    f.write("vn %.5f %.5f %.5f\n" % tuple(normals[i:i + 3]))
            for i in range(0, len(idx), 3):
                a, b, c = idx[i] + 1, idx[i + 1] + 1, idx[i + 2] + 1
                if has_n:
                    f.write("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c))
                else:
                    f.write("f %d %d %d\n" % (a, b, c))

        box = bbox_of(coords)
        return {
            "triangles": len(idx) // 3,
            "vertices": len(coords) // 3,
            "frame_check": frame,
            "mesh_bbox_m": [[v * CM for v in box[0]], [v * CM for v in box[1]]],
        }

    # ── links (one per occurrence, plus the root component) ──────────────────

    def export_link(self, occ, bodies, name_hint):
        name = self.unique(slug(name_hint))
        occ_matrix = None
        link = {"name": name}
        if occ is None:
            link.update({"fusion_path": None, "component": self.root.name,
                         "parent_path": None, "is_root_component": True})
        else:
            m = safe(lambda: occ.transform2) or safe(lambda: occ.transform)
            occ_matrix = list(m.asArray()) if m else None
            link.update({
                "fusion_path": occ.fullPathName,
                "occurrence_name": occ.name,
                "component": occ.component.name,
                "parent_path": occ_path(safe(lambda: occ.assemblyContext)),
                "is_root_component": False,
                "visible": safe(lambda: occ.isLightBulbOn and occ.isVisible),
                "grounded": safe(lambda: occ.isGrounded),
                "world_transform_m": matrix_rows(m) if m else None,
                "appearance_override": safe(lambda: occ.appearance.name),
            })

        mass = 0.0
        com_acc = [0.0, 0.0, 0.0]
        inertia = {k: 0.0 for k in ("xx", "yy", "zz", "xy", "yz", "xz")}
        body_entries = []
        for body in bodies:
            if self.cancelled:
                break
            log("    body %r: properties" % safe(lambda: body.name))
            entry = {
                "name": body.name,
                "visible": safe(lambda: body.isVisible),
                "is_solid": safe(lambda: body.isSolid),
                "material": safe(lambda: body.material.name),
                "appearance": safe(lambda: body.appearance.name),
                "color_rgba": appearance_rgba(
                    safe(lambda: occ.appearance) if occ is not None else None)
                    or appearance_rgba(safe(lambda: body.appearance)),
            }
            pp = safe(lambda: body.physicalProperties)
            if pp is not None:
                b_mass = pp.mass
                com = pp.centerOfMass
                entry["mass_kg"] = b_mass
                entry["volume_m3"] = safe(lambda: pp.volume * CM ** 3)
                entry["com_m"] = pt_m(com)
                res = safe(lambda: pp.getXYZMomentsOfInertia())
                if res and res[0]:
                    _, xx, yy, zz, xy, yz, xz = res
                    b_in = {"xx": xx, "yy": yy, "zz": zz,
                            "xy": xy, "yz": yz, "xz": xz}
                    entry["inertia_world_origin_kgm2"] = {
                        k: v * KGCM2 for k, v in b_in.items()}
                    for k in inertia:
                        inertia[k] += b_in[k]
                mass += b_mass
                for k, c in enumerate((com.x, com.y, com.z)):
                    com_acc[k] += b_mass * c
            else:
                self.warn("%s / %s: no physical properties" % (name, body.name))

            mesh_file = "%s__%s.obj" % (name, slug(body.name))
            n_faces = safe(lambda: body.faces.count)
            entry["faces"] = n_faces
            if n_faces is not None and n_faces > HEAVY_FACE_LIMIT:
                entry["mesh"] = None
                entry["mesh_skipped"] = "heavy solid: %d faces" % n_faces
                self.warn("%s / %s: NOT meshed, %d faces (scan or converted "
                          "mesh?); export it by hand if it is needed"
                          % (name, body.name, n_faces))
                log("    body %r: SKIPPED mesh, %d faces" % (body.name, n_faces))
                body_entries.append(entry)
                continue
            log("    body %r: mesh (%s faces)" % (body.name, n_faces))
            try:
                info = self.write_body_mesh(
                    body, os.path.join(self.mesh_dir, mesh_file), occ_matrix)
                entry["mesh"] = "meshes/" + mesh_file
                entry.update(info)
                if info["frame_check"] == "UNVERIFIED":
                    self.warn("%s / %s: mesh position could not be verified "
                              "against the body's world box" % (name, body.name))
            except Exception as exc:
                entry["mesh"] = None
                self.warn("%s / %s: mesh export failed: %s" % (name, body.name, exc))
            body_entries.append(entry)
            adsk.doEvents()

        # Mesh bodies (imported STL/OBJ, scans) live outside bRepBodies. They
        # have no mass properties in Fusion; the builder assigns mass later.
        mesh_bodies = safe(lambda: items(occ.meshBodies if occ is not None
                                         else self.root.meshBodies), [])
        for mb in mesh_bodies:
            mb_name = safe(lambda: mb.name) or "mesh"
            entry = {"name": mb_name, "kind": "mesh_body",
                     "visible": safe(lambda: mb.isVisible),
                     "appearance": safe(lambda: mb.appearance.name),
                     "color_rgba": appearance_rgba(safe(lambda: mb.appearance))}
            mesh_file = "%s__%s.obj" % (name, slug(mb_name))
            log("    mesh body %r" % mb_name)
            try:
                entry.update(self.write_mesh_body(
                    mb, os.path.join(self.mesh_dir, mesh_file), occ_matrix))
                entry["mesh"] = "meshes/" + mesh_file
            except Exception as exc:
                entry["mesh"] = None
                self.warn("%s / %s: mesh-body export failed: %s" % (name, mb_name, exc))
            body_entries.append(entry)

        link["bodies"] = body_entries
        link["mass_kg"] = mass
        link["com_m"] = ([c / mass * CM for c in com_acc] if mass > 0 else None)
        link["inertia_world_origin_kgm2"] = (
            {k: v * KGCM2 for k, v in inertia.items()} if mass > 0 else None)
        return link

    # ── joints ───────────────────────────────────────────────────────────────

    def geometry_dict(self, g):
        if g is None:
            return None
        jg = adsk.fusion.JointGeometry.cast(g)
        if not jg:
            jo = adsk.fusion.JointOrigin.cast(g)
            jg = safe(lambda: jo.geometry) if jo else None
        if not jg:
            return None
        return {
            "origin_m": pt_m(safe(lambda: jg.origin)),
            "primary_axis": vec(safe(lambda: jg.primaryAxisVector)),
            "secondary_axis": vec(safe(lambda: jg.secondaryAxisVector)),
            "third_axis": vec(safe(lambda: jg.thirdAxisVector)),
        }

    def joint_dict(self, j, kind, context):
        d = {
            "name": j.name,
            "kind": kind,                      # "joint" or "as_built"
            "context": context,                # occurrence the joint lives in
            "suppressed": safe(lambda: j.isSuppressed),
            "occurrence_one": occ_path(safe(lambda: j.occurrenceOne)),
            "occurrence_two": occ_path(safe(lambda: j.occurrenceTwo)),
        }
        if kind == "joint":
            d["geometry_one"] = self.geometry_dict(safe(lambda: j.geometryOrOriginOne))
            d["geometry_two"] = self.geometry_dict(safe(lambda: j.geometryOrOriginTwo))
            d["flipped"] = safe(lambda: j.isFlipped)
            d["angle_offset_rad"] = safe(lambda: j.angle.value)
            d["offset_m"] = safe(lambda: j.offset.value * CM)
        else:
            d["geometry_one"] = self.geometry_dict(safe(lambda: j.geometry))

        motion = safe(lambda: j.jointMotion)
        if motion is not None:
            jt = safe(lambda: motion.jointType)
            d["type"] = next((n for n in JOINT_TYPE_NAMES
                              if safe(lambda: getattr(adsk.fusion.JointTypes, n)) == jt),
                             str(jt))
            m = {}
            for a in VECTOR_ATTRS:
                v = safe(lambda: getattr(motion, a))
                if v is not None:
                    m[a] = vec(v)
            for a in ANGLE_LIMIT_ATTRS:
                v = safe(lambda: getattr(motion, a))
                if v is not None:
                    m[a + "_rad"] = limits_dict(v, 1.0)
            for a in LENGTH_LIMIT_ATTRS:
                v = safe(lambda: getattr(motion, a))
                if v is not None:
                    m[a + "_m"] = limits_dict(v, CM)
            for a in ANGLE_VALUE_ATTRS:
                v = safe(lambda: getattr(motion, a))
                if v is not None:
                    m[a + "_rad"] = v
            for a in LENGTH_VALUE_ATTRS:
                v = safe(lambda: getattr(motion, a))
                if v is not None:
                    m[a + "_m"] = v * CM
            d["motion"] = m
        else:
            self.warn("joint %s: no joint motion" % j.name)
        return d

    def collect_joints(self, occs):
        joints, groups = [], []

        def add_joint(j, kind, occ):
            ctx = None
            if occ is not None:
                ctx = occ.fullPathName
                proxy = safe(lambda: j.createForAssemblyContext(occ))
                if proxy is None:
                    self.warn("joint %s in %s: could not get assembly-context "
                              "proxy; geometry is in component coordinates"
                              % (j.name, ctx))
                else:
                    j = proxy
            try:
                joints.append(self.joint_dict(j, kind, ctx))
            except Exception as exc:
                self.warn("joint %s: export failed: %s" % (safe(lambda: j.name), exc))

        def add_group(g, occ):
            if occ is not None:
                g = safe(lambda: g.createForAssemblyContext(occ)) or g
            groups.append({
                "name": g.name,
                "context": occ_path(occ),
                "suppressed": safe(lambda: g.isSuppressed),
                "occurrences": [occ_path(o) for o in items(safe(lambda: g.occurrences))],
            })

        owners = [(self.root, None)]
        for o in occs:
            comp = safe(lambda: o.component)
            if comp is not None:
                owners.append((comp, o))
        for comp_owner, occ in owners:
            for j in items(safe(lambda: comp_owner.joints)):
                add_joint(j, "joint", occ)
            for j in items(safe(lambda: comp_owner.asBuiltJoints)):
                add_joint(j, "as_built", occ)
            for g in items(safe(lambda: comp_owner.rigidGroups)):
                add_group(g, occ)
        return joints, groups

    # ── extras ───────────────────────────────────────────────────────────────

    def user_parameters(self):
        out = []
        for p in items(safe(lambda: self.design.userParameters)):
            out.append({"name": p.name, "expression": safe(lambda: p.expression),
                        "unit": safe(lambda: p.unit),
                        "value_internal_units": safe(lambda: p.value),
                        "comment": safe(lambda: p.comment)})
        return out

    def export_reference_files(self):
        em = self.design.exportManager
        for label, make in (
                ("arm.step", lambda p: em.createSTEPExportOptions(p, self.root)),
                ("arm.f3z", lambda p: em.createFusionArchiveExportOptions(p, self.root))):
            try:
                em.execute(make(os.path.join(self.out, label)))
            except Exception as exc:
                self.warn("%s export failed: %s" % (label, exc))

    def screenshots(self):
        vp = safe(lambda: self.app.activeViewport)
        if vp is None:
            self.warn("no active viewport; screenshots skipped")
            return
        original = vp.camera
        VO = adsk.core.ViewOrientations
        for label, orient in (("iso", VO.IsoTopRightViewOrientation),
                              ("front", VO.FrontViewOrientation),
                              ("top", VO.TopViewOrientation),
                              ("right", VO.RightViewOrientation)):
            try:
                cam = vp.camera
                cam.viewOrientation = orient
                cam.isFitView = True
                vp.camera = cam
                adsk.doEvents()
                vp.saveAsImageFile(os.path.join(self.shot_dir, label + ".png"),
                                   1600, 1200)
            except Exception as exc:
                self.warn("screenshot %s failed: %s" % (label, exc))
        safe(lambda: setattr(vp, "camera", original))

    # ── main ─────────────────────────────────────────────────────────────────

    def walk_occurrences(self):
        """All occurrences (assembly-context proxies), depth first.

        `rootComponent.allOccurrences` fails outright ("InternalValidationError:
        occ") when one externally referenced component cannot be resolved, which
        is common in assemblies built from many linked documents. Walking the
        tree level by level lets one bad reference be skipped and reported
        instead of aborting the whole export.
        """
        found = []

        def visit(collection, parent_label, depth):
            n = safe(lambda: collection.count)
            if n is None:
                self.warn("could not list sub-parts of %s; skipped" % parent_label)
                return
            for i in range(n):
                occ = safe(lambda: collection.item(i))
                if occ is None:
                    self.warn("part #%d under %s could not be read; skipped"
                              % (i, parent_label))
                    continue
                label = safe(lambda: occ.fullPathName) or "%s/#%d" % (parent_label, i)
                if safe(lambda: occ.component) is None:
                    self.warn("%s: component could not be loaded (broken or "
                              "inaccessible reference?); skipped" % label)
                    continue
                if safe(lambda: occ.isReferencedComponent):
                    self.referenced.append(label)
                found.append(occ)
                if depth < 50:
                    visit(safe(lambda: occ.childOccurrences), label, depth + 1)

        self.referenced = []
        visit(safe(lambda: self.root.occurrences), "root", 0)
        return found

    def run(self):
        skip_patterns = load_skip_patterns()
        log("skip_parts.txt entries: %s" % skip_patterns)
        occs = self.walk_occurrences()
        log("walked %d occurrences (%d from linked documents), %d warnings so far"
            % (len(occs), len(self.referenced), len(self.warnings)))
        progress = self.ui.createProgressDialog()
        progress.isCancelButtonShown = True
        progress.show("Export for MuJoCo", "Exporting part %v of %m",
                      0, len(occs) + 1)

        links = []
        root_bodies = items(self.root.bRepBodies)
        if root_bodies:
            links.append(self.export_link(None, root_bodies, "root"))
        for i, occ in enumerate(occs):
            if progress.wasCancelled:
                self.cancelled = True
                break
            progress.progressValue = i
            label = safe(lambda: occ.fullPathName) or "part_%d" % i
            skip_reason = next((s for s in skip_patterns if s in label), None)
            if skip_reason:
                self.warn("%s: skipped (matches skip_parts.txt entry %r)"
                          % (label, skip_reason))
                log("part %d/%d SKIPPED: %s" % (i + 1, len(occs), label))
                continue
            log("part %d/%d: %s" % (i + 1, len(occs), label))
            mark_in_progress(label)
            try:
                bodies = items(safe(lambda: occ.bRepBodies))
                link = self.export_link(occ, bodies, label)
                links.append(link)
                with open(os.path.join(self.out, "links_partial.jsonl"), "a",
                          encoding="utf-8") as f:
                    f.write(json.dumps(link) + "\n")
            except Exception as exc:
                self.warn("%s: export failed, skipped: %s" % (label, exc))
                log("part %s failed:\n%s" % (label, traceback.format_exc()))
            adsk.doEvents()
        mark_in_progress(None)
        progress.message = "Joints, screenshots and reference files..."
        progress.progressValue = len(occs)
        adsk.doEvents()

        log("collecting joints")
        joints, groups = self.collect_joints(occs)
        log("%d joints, %d rigid groups" % (len(joints), len(groups)))
        if not self.cancelled:
            log("screenshots")
            self.screenshots()
            if EXPORT_REFERENCE_FILES:
                log("STEP / F3Z reference export (can take minutes on big assemblies)")
                self.export_reference_files()
        progress.hide()
        log("writing manifest")

        doc = self.app.activeDocument
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "cancelled": self.cancelled,
            "fusion_version": safe(lambda: self.app.version),
            "document": {
                "name": safe(lambda: doc.name),
                "version": safe(lambda: doc.dataFile.versionNumber),
                "design_type": safe(lambda: str(self.design.designType)),
                "root_component": self.root.name,
            },
            "units": {"length": "m", "angle": "rad", "mass": "kg",
                      "inertia": "kg*m^2 about world origin, world axes",
                      "frame": "Fusion world (root component), current pose"},
            "links": links,
            "joints": joints,
            "rigid_groups": groups,
            "linked_document_parts": self.referenced,
            "user_parameters": self.user_parameters(),
            "warnings": self.warnings,
        }
        with open(os.path.join(self.out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        n_bodies = sum(len(l["bodies"]) for l in links)
        n_mesh = sum(1 for l in links for b in l["bodies"] if b.get("mesh"))
        summary = [
            "Export folder: " + self.out,
            "Parts (occurrences): %d" % len(links),
            "Bodies: %d (meshes written: %d)" % (n_bodies, n_mesh),
            "Joints: %d  (as-built: %d)" % (
                len(joints), sum(1 for j in joints if j["kind"] == "as_built")),
            "Rigid groups: %d" % len(groups),
            "Warnings: %d" % len(self.warnings),
        ] + ["  - " + w for w in self.warnings[:40]]
        if self.cancelled:
            summary.insert(0, "CANCELLED - export is incomplete")
        with open(os.path.join(self.out, "summary.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(summary) + "\n")
        self.ui.messageBox("\n".join(summary[:7]) +
                           ("\n\nSee summary.txt for all warnings."
                            if self.warnings else ""),
                           "Export for MuJoCo")


LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "last_run_log.txt")


def log(msg):
    """Append to last_run_log.txt next to this script, so a failed run can be
    diagnosed without copying text out of Fusion dialogs."""
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write("[%s] %s\n" % (datetime.datetime.now().isoformat(timespec="seconds"), msg))
    except Exception:
        pass


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKIP_PATH = os.path.join(SCRIPT_DIR, "skip_parts.txt")
IN_PROGRESS_PATH = os.path.join(SCRIPT_DIR, "part_in_progress.txt")


def mark_in_progress(label):
    """Record the part being exported. If Fusion hangs on it and has to be
    killed, the next run finds this file and skips that part automatically."""
    try:
        if label is None:
            if os.path.exists(IN_PROGRESS_PATH):
                os.remove(IN_PROGRESS_PATH)
        else:
            with open(IN_PROGRESS_PATH, "w", encoding="utf-8") as f:
                f.write(label)
    except Exception:
        pass


def load_skip_patterns():
    """skip_parts.txt: one part path (or any substring of it) per line; '#'
    starts a comment. A part left in part_in_progress.txt by a hung run is
    appended to it first."""
    if os.path.exists(IN_PROGRESS_PATH):
        hung = open(IN_PROGRESS_PATH, encoding="utf-8").read().strip()
        if hung:
            with open(SKIP_PATH, "a", encoding="utf-8") as f:
                f.write("%s    # hung the export on a previous run\n" % hung)
            log("previous run hung on %r; added it to skip_parts.txt" % hung)
        mark_in_progress(None)
    if not os.path.exists(SKIP_PATH):
        return []
    patterns = []
    for line in open(SKIP_PATH, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if line:
            patterns.append(line)
    return patterns


def find_design(app):
    """The Design product of the active document, whatever workspace is open.

    `app.activeProduct` is only the Design when the DESIGN workspace is active;
    in Render, Simulation, Drawing, etc. it is another product, so fall back to
    looking the Design up in the document's products.
    """
    design = adsk.fusion.Design.cast(app.activeProduct)
    if design:
        return design, "activeProduct"
    doc = app.activeDocument
    if doc is None:
        return None, "no active document"
    design = adsk.fusion.Design.cast(
        safe(lambda: doc.products.itemByProductType("DesignProductType")))
    if design:
        return design, "document products"
    types = [safe(lambda: p.productType) for p in items(safe(lambda: doc.products))]
    return None, "document has products %s" % types


def run(context):
    ui = None
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write("")
    except Exception:
        pass
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        doc = app.activeDocument
        log("Fusion %s" % safe(lambda: app.version))
        log("active document: %r, type %s" % (safe(lambda: doc.name),
                                              safe(lambda: doc.objectType)))
        log("active product: %s" % safe(lambda: app.activeProduct.productType))
        log("active workspace: %s" % safe(lambda: ui.activeWorkspace.name))
        log("open documents: %s" % [safe(lambda: d.name) for d in items(app.documents)])

        design, how = find_design(app)
        log("design lookup: %s -> %s" % (how, "found" if design else "NOT found"))
        if not design:
            ui.messageBox("Could not find a Fusion design in the active document "
                          "(%s).\n\nOpen the arm design, click its tab so it is "
                          "the active document, switch to the DESIGN workspace "
                          "and run again.\n\nDetails: %s" % (
                              safe(lambda: doc.name), LOG_PATH),
                          "Export for MuJoCo")
            return
        log("root component: %r, top-level parts: %s, allOccurrences: %s" % (
            design.rootComponent.name,
            safe(lambda: design.rootComponent.occurrences.count),
            safe(lambda: design.rootComponent.allOccurrences.count, "FAILS")))

        dialog = ui.createFolderDialog()
        dialog.title = "Choose where to put the MuJoCo export"
        result = dialog.showDialog()
        log("folder dialog result: %s, folder: %r" % (result, safe(lambda: dialog.folder)))
        if result != adsk.core.DialogResults.DialogOK:
            return
        exporter = Exporter(app, design, dialog.folder)
        log("writing to %s" % exporter.out)
        exporter.run()
        log("done; %d warnings" % len(exporter.warnings))
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        if ui:
            ui.messageBox("Export failed:\n" + traceback.format_exc() +
                          "\n\nDetails: " + LOG_PATH,
                          "Export for MuJoCo")
