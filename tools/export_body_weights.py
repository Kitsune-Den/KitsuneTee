"""Per-vertex bone weights of the player body, same vertex order as <sex>_body.obj. REFERENCE ONLY.
  py -3.12 export_body_weights.py <player bundle dir> <out dir> [female|male]
Writes <sex>_body_weights.csv: i0,i1,i2,i3,w0,w1,w2,w3 per vertex (indices into <sex>_body_bind.csv rows)
and <sex>_body_verts.csv (mesh-space positions, x NOT negated) to check the order against the OBJ.
"""
import os
import sys
import numpy as np
import UnityPy
from UnityPy.helpers.MeshHelper import MeshHandler

base, out = sys.argv[1:3]
sex = sys.argv[3] if len(sys.argv) > 3 else "female"
env = UnityPy.load(os.path.join(base, sex, "common.bundle"))
for obj in env.objects:
    if obj.type.name != "Mesh":
        continue
    mesh = obj.read()
    if mesh.m_Name != "body":
        continue
    h = MeshHandler(mesh)
    h.process()
    bi = np.array(h.m_BoneIndices)
    bw = np.array(h.m_BoneWeights)
    v = np.array(h.m_Vertices)
    print("verts", h.m_VertexCount, "idx", bi.shape, "w", bw.shape, "v", v.shape)
    v = v.reshape(-1, 3)
    bi = bi.reshape(len(v), -1)
    bw = bw.reshape(len(v), -1)
    np.savetxt(os.path.join(out, f"{sex}_body_weights.csv"), np.hstack([bi, bw]), delimiter=",", fmt="%.6g")
    np.savetxt(os.path.join(out, f"{sex}_body_verts.csv"), v, delimiter=",", fmt="%.6f")
    print("weight sums", bw.sum(1).min(), bw.sum(1).max(), "max bone index", bi.max())
    break
