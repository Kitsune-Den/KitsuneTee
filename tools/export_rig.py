"""The player rig (bone names and rest pose) from the game's player bundle, as JSON for export_body_ref.py.
REFERENCE ONLY: keep the output with the other reference files, out of the mod and out of the repo.

  py -3.12 export_rig.py <player bundle dir> <out rig.json>

One rig serves both sexes: the GameObject `baseRigPrefab` in <player bundle dir>/common.bundle.
Writes {"baseRig": node}, where node = {name, pos, rot, scale, children} with local position, rotation (x, y, z, w)
and scale for every transform under it.
"""
import json
import os
import sys
import UnityPy


def transform_of(go):
    for c in go.m_Component:
        ptr = c.component if hasattr(c, "component") else c[1]
        comp = ptr.read()
        if type(comp).__name__ == "Transform":
            return comp
    return None


def walk(tr):
    go = tr.m_GameObject.read()
    p, r, s = tr.m_LocalPosition, tr.m_LocalRotation, tr.m_LocalScale
    return {
        "name": go.m_Name,
        "pos": [p.x, p.y, p.z],
        "rot": [r.x, r.y, r.z, r.w],
        "scale": [s.x, s.y, s.z],
        "children": [walk(ch.read()) for ch in tr.m_Children],
    }


def main():
    base, out = sys.argv[1:3]
    env = UnityPy.load(os.path.join(base, "common.bundle"))
    for obj in env.objects:
        if obj.type.name != "GameObject":
            continue
        go = obj.read()
        if go.m_Name != "baseRigPrefab":
            continue
        tr = transform_of(go)
        if tr is None or tr.m_Father.path_id != 0:
            continue
        rig = walk(tr)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"baseRig": rig}, f, indent=1)

        def count(n):
            return 1 + sum(count(c) for c in n["children"])
        print("baseRigPrefab:", count(rig), "transforms ->", out)
        return
    sys.exit("baseRigPrefab not found in common.bundle")


main()
