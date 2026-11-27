"""Player body meshes (female or male) and the player rig, for fitting gear against. REFERENCE ONLY: the meshes are
the game's, so the files stay in the scratch folder and never go into a mod or a repo.

  py -3.12 export_body_ref.py <player bundle dir> <rig.json | -> <out dir> [female|male]
Writes <sex>_body.obj, <sex>_hands.obj, <sex>_feet.obj (as UnityPy exports them: x negated), <sex>_body_bind.csv and
(unless the rig is "-": one rig serves both sexes)
player_rig.csv: name,parent,lx,ly,lz,qx,qy,qz,qw,sx,sy,sz,wx,wy,wz (world position from the rest pose).
"""
import json
import os
import sys
import numpy as np
import UnityPy


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def qrot(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    v = np.array(v)
    return 2 * u.dot(v) * u + (w * w - u.dot(u)) * v + 2 * w * np.cross(u, v)


def main():
    base, rig_json, out = sys.argv[1:4]
    sex = sys.argv[4] if len(sys.argv) > 4 else "female"
    os.makedirs(out, exist_ok=True)
    env = UnityPy.load(os.path.join(base, sex, "common.bundle"))
    for obj in env.objects:
        if obj.type.name != "Mesh":
            continue
        mesh = obj.read()
        if mesh.m_Name not in ("body", "hands", "feet"):
            continue
        text = mesh.export()
        with open(os.path.join(out, f"{sex}_{mesh.m_Name}.obj"), "w", encoding="utf-8") as f:
            f.write(text)
        v = np.array([[float(x) for x in line.split()[1:4]] for line in text.splitlines() if line.startswith("v ")])
        nn = sum(1 for line in text.splitlines() if line.startswith("vn "))
        print(mesh.m_Name, "verts", len(v), "normals", nn, "min", v.min(0).round(3), "max", v.max(0).round(3))

    # The body's bind pose: each bone's bindpose matrix (mesh space, x NOT negated), by bone name.
    for obj in env.objects:
        if obj.type.name != "SkinnedMeshRenderer":
            continue
        smr = obj.read()
        if smr.m_GameObject.read().m_Name != "body":
            continue
        mesh = smr.m_Mesh.read()
        names = [b.read().m_GameObject.read().m_Name for b in smr.m_Bones]
        with open(os.path.join(out, f"{sex}_body_bind.csv"), "w", encoding="utf-8") as f:
            for name, m in zip(names, mesh.m_BindPose):
                e = [getattr(m, f"e{r}{c}") for r in range(4) for c in range(4)]
                f.write(name + "," + ",".join(repr(float(x)) for x in e) + "\n")
                if name in ("Hips", "Head", "LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftFoot"):
                    mm = np.array(e).reshape(4, 4)
                    print(" bind", name, "at", np.round(np.linalg.inv(mm)[:3, 3], 4))
        print("bind bones", len(names))
        break

    if rig_json == "-":
        return
    rig = json.load(open(rig_json, encoding="utf-8"))["baseRig"]
    rows = []

    def walk(node, parent, pw, pq, ps):
        lp, lq, ls = node["pos"], node["rot"], node["scale"]
        wp = pw + qrot(pq, np.array(lp) * ps)
        wq = qmul(pq, lq)
        rows.append([node["name"], parent] + lp + lq + ls + list(wp))
        for c in node["children"]:
            walk(c, node["name"], wp, wq, ps * np.array(ls))

    walk(rig, "", np.zeros(3), (0, 0, 0, 1), np.ones(3))
    with open(os.path.join(out, "player_rig.csv"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(",".join(str(x) if isinstance(x, str) else repr(float(x)) for x in r) + "\n")
    print("rig bones", len(rows))
    for r in rows:
        if any(k in r[0] for k in ("Hips", "Spine", "Neck", "Head", "Shoulder", "Arm", "Hand", "UpLeg", "Leg", "Foot", "Toe")) \
                and not any(k in r[0] for k in ("Pinky", "Middle", "Index", "Ring", "Thumb")):
            print(" %-22s parent %-18s world %s rot %s" % (r[0], r[1], np.round(r[12:15], 4), np.round(r[5:9], 3)))


main()
