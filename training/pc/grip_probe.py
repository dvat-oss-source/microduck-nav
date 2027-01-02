"""Compare real lip meshes with stock contact geometry in a fixed-root CPU test.

Run from a PC study folder containing training/runs/grip_study/plain.py
and model_nb/assets/jaw_cvx_*.stl. Never edits robot files or adds a weld.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

STUDY = Path("training/runs/grip_study").resolve()
sys.path.insert(0, str(STUDY))
import plain as riglib

ROBOT = Path("../microduck_rl/src/mjlab_microduck/robot/microduck").resolve()


def make_rig(parts, pad, stiff, shape, r, mass, table=False):
    xml = ET.parse(ROBOT / "robot_allcollisions.xml").getroot()
    xml.find("compiler").set("meshdir", str(ROBOT / "assets"))
    jaw = xml.find(".//body[@name='jaw']")
    contact = jaw.find("geom[@class='collision'][@mesh='jaw']")
    if parts:
        files = sorted((STUDY / "model_nb/assets").glob("jaw_cvx_*.stl"))
        assert len(files) == 32
        jaw.remove(contact)
        for path in files:
            ET.SubElement(xml.find("asset"), "mesh", name=path.stem, file=str(path))
            ET.SubElement(jaw, "geom", {**contact.attrib, "mesh": path.stem})
    if pad:
        visual = jaw.find("geom[@mesh='jaw_soft']")
        ET.SubElement(jaw, "geom", {**visual.attrib, "class": "collision"})
    spec = mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    spec.option.timestep = 0.002 if stiff else 0.005
    spec.option.impratio = 10.0 if stiff else 1.0
    spec.option.cone = (mujoco.mjtCone.mjCONE_ELLIPTIC if stiff else mujoco.mjtCone.mjCONE_PYRAMIDAL)
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    riglib.add_object(spec, r=r, mass=mass, shape=shape)
    if table:
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[0, 0, .295], size=[.041, .07, .005])
    if stiff:
        for g in spec.geoms:
            if g.name == "object" or g.parent.name in ("jaw", "bottom_head_shell"):
                g.solref = [0.004, 1.0]
    return riglib.Rig(spec, dec=10 if stiff else 4)


def table_probe(rig, radius, pitch, dx, dy, height, closed):
    """Approach a free object on a raised surface with an upright, pinned trunk.

    Command head pitch through its actuator. Measure actual inclination at
    closure. No compensation for gravity or external force on the object.
    """
    d, m = rig.d, rig.m
    mujoco.mj_resetData(m, d)
    root = rig.root()
    root[:3] = [-.2, 0, .45]
    d.qpos[rig.rq:rig.rq+7] = root
    d.qpos[rig.oq:rig.oq+3] = [0, 0, .3 + radius + .0001]
    d.actuator("head_pitch").ctrl[0] = math.radians(pitch)
    d.ctrl[rig.ma] = .52
    d.joint("head_pitch").qpos[0] = math.radians(pitch)
    d.qpos[rig.mq] = .52

    def step():
        for _ in range(rig.dec):
            d.qpos[rig.rq:rig.rq+7] = root
            d.qvel[rig.rv:rig.rv+6] = 0
            mujoco.mj_step(m, d)

    for _ in range(40):
        step()
    start = d.qpos[rig.oq+2]
    # Compute the approach from the settled head, then descend vertically.
    root[:3] += np.array([dx, dy, .3 + height]) - d.site_xpos[rig.tip]
    low_z = root[2]
    table_id = m.geom("table").id
    both = held = on_table = 0
    max_depth = rise = 0.
    for k in range(175):
        root[2] = low_z + .04 * max(0., 1 - k / 25) + .02 * min(1., max(0., (k - 55) / 20))
        d.ctrl[rig.ma] = .52 + (closed - .52) * min(1., max(0., (k - 25) / 20))
        step()
        if k == 25:
            angle = math.degrees(math.asin(np.clip(-d.site_xmat[rig.tip, 6], -1., 1.)))
        up, lo, fu, fl = rig.touch()
        paired = up and lo and min(fu, fl) > .001
        both += int(paired)
        touching_table = False
        for c in d.contact:
            pair = (c.geom1, c.geom2)
            if table_id in pair or rig.og in pair:
                max_depth = max(max_depth, -1000 * c.dist)
            if table_id in pair and rig.og in pair:
                touching_table = True
        if k < 25:
            on_table += int(touching_table)
        rise = 1000 * (d.qpos[rig.oq+2] - start)
        near = np.linalg.norm(d.qpos[rig.oq:rig.oq+3] - d.site_xpos[rig.tip]) <= .028
        if k >= 75 and rise > 5 and paired and near and not touching_table:
            held += 1
        if k >= 25 and (rise < -30 or (k >= 80 and not held)):
            break
    return dict(dx=dx, dy=dy, height=height, pitch_deg=round(angle, 1),
                bilateral_frames=both, lifted_frames=held, supported_frames=on_table,
                rise_mm=round(float(rise), 2), depth_mm=round(float(max_depth), 3),
                held=bool(on_table and held == 100 and max_depth < 1.5))


def probe(rig, x, z, pitch, closed):
    rig.pitch = math.radians(pitch)
    closing = rig.run(x, z, closed=closed, hold=0)
    d, m = rig.d, rig.m
    start = d.qpos[rig.oq + 2]
    max_depth = closing["pen_max_mm"]
    contacts = set()
    count = both = 0
    last = 0.
    # Lift the pinned root 10 mm in 0.4 s, leave gravity on the object.
    for step in range(120):
        root = rig.root()
        root[2] += 0.01 * min(1, (step + 1) / 20)
        for _ in range(rig.dec):
            d.qpos[rig.rq:rig.rq+7] = root
            d.qvel[rig.rv:rig.rv+6] = 0
            d.xfrc_applied[rig.ob, :] = 0
            mujoco.mj_step(m, d)
        up, lo, fu, fl = rig.touch()
        if up and lo and min(fu, fl) > 0.001:
            both += 1
            for c in d.contact:
                if rig.og in (c.geom1, c.geom2):
                    g = c.geom2 if c.geom1 == rig.og else c.geom1
                    idx = m.geom_dataid[g]
                    if idx >= 0:
                        contacts.add(m.mesh(idx).name)
        max_depth = max(max_depth, -rig.pen() * 1000)
        last = (d.qpos[rig.oq+2] - start) * 1000
        if step >= 20 and last > 5 and up and lo and min(fu, fl) > 0.001:
            count += 1
        if last < -40:
            break
    return dict(x=x, z=z, bilateral_frames=both, lifted_frames=count,
                rise_mm=round(float(last), 2), depth_mm=round(max_depth, 3),
                contacts=sorted(contacts), held=bool(count == 100 and max_depth < 1.5))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--object", type=int, default=0)
    cli.add_argument("--closed", type=float, default=-0.087)
    cli.add_argument("--table", action="store_true")
    args = cli.parse_args()
    objects = (("sphere", .011, .020), ("box", .009, .010), ("cylinder", .012, .040),
               ("sphere", .013, .030), ("box", .011, .035), ("cylinder", .009, .015))
    for parts, pad, stiff in ((False,False,False), (True,False,True), (True,True,False), (True,True,True)):
        obj = objects[args.object]
        rig = make_rig(parts, pad, stiff, *obj, table=args.table)
        for pitch in ((45, 60, 75) if args.table else (0, 60)):
            if args.table:
                rows = [table_probe(rig, obj[1], pitch, x/1000, y/1000, h/1000, args.closed)
                        for x in (4, 10, 16, 22, 28) for y in (0, 7) for h in (8, 14, 20, 26)]
            else:
                rows = [probe(rig, x/1000, z/1000, pitch, args.closed)
                        for x in (-22,-18,-14,-10,-6,-2,2,6) for z in (-22,-18,-14,-10)]
            best = max(rows, key=lambda a:(a["held"], a["lifted_frames"],a["bilateral_frames"],-a["depth_mm"]))
            print(json.dumps(dict(parts=parts,pad=pad,stiff=stiff,pitch=pitch,table=args.table,
                                  paired=sum(r["bilateral_frames"] > 0 for r in rows),
                                  held=sum(r["held"] for r in rows),trials=len(rows),best=best)),flush=True)


if __name__ == "__main__":
    main()
