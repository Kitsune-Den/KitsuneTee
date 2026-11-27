"""Kitsune tee, v1 by script: a fitted short-sleeve T-shirt for the 7D2D female player body.

    py -3.12 tools/make_tee.py <ref dir> [print.png | -] [female|male] [fitted|loose]

<ref dir> holds the game's player body (female or male) for fitting against (REFERENCE ONLY, never shipped, never committed):
<sex>_body.obj (triangles), <sex>_body_verts.csv (Unity-space positions, bind pose), <sex>_body_weights.csv
(bone indices + weights per vertex), <sex>_body_bind.csv (bone names + bind matrices, in skin order).
Nothing of the body goes into the output except bone names and weights copied from the nearest skin.

How the shape is made (all ours, nothing of the game's topology is kept):
  1. Signed distance D to the body on a 5 mm grid.
  2. A "closing" of the body by a ball of radius R: the shell a cloth would make if it could not follow
     dips narrower than R (cleavage, under the bust, the spine groove), offset GAP off the skin.
  3. Marching cubes -> a closed shell, smoothed and simplified.
  4. Cut open at the hem, the sleeve ends and the neck (exact cuts along scalar fields).
  5. UVs: a front projection (the print sits on the chest); everything else maps to plain tee colour.
  6. Weights: blended from the nearest body vertices, then smoothed over the shirt.
Writes build/tee_<sex>.txt (for the Unity builder), build/tee_<sex>.obj (to look at) and preview PNGs.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree
from skimage import measure
import fast_simplification

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build"

H = 0.005          # grid step (m)
GAP = 0.006        # cloth off the skin
R = 0.025          # closing radius: dips narrower than this get bridged
TRIS = 9000        # triangle budget for the closed shell before the cuts
HEM_Y = 0.985      # hem height (hips at 0.974, crotch lower)
SLEEVE = 0.45      # sleeve length as a fraction of the upper arm (shoulder joint to elbow)
SLEEVE_R = 0.085   # the sleeve cut only reaches this far from the arm's axis
# Neck opening: a cut volume, round below (yc) and straight up above it.
NECK = dict(yc=1.525, zc=-0.02, a=0.082, b_front=0.115, b_back=0.095, c=0.095)
FP_TOP, FP_HALF = 1.38, 0.27   # first person: hide what the camera would cut into (as the game's own gear)
# Front projection for UVs: x and y (m) to u and v.
UV_X0, UV_Y0, UV_K = -0.36, 0.88, 1 / 0.75
PRINT_W, PRINT_TOP = 0.20, 1.43   # print width (m, square) and its top edge


def load_ref(ref, sex="female"):
    v = np.loadtxt(ref / f"{sex}_body_verts.csv", delimiter=",")
    tris = []
    for line in open(ref / f"{sex}_body.obj", encoding="utf-8"):
        if line.startswith("f "):
            tris.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    f = np.array(tris)
    wt = np.loadtxt(ref / f"{sex}_body_weights.csv", delimiter=",")
    names = [line.split(",")[0] for line in open(ref / f"{sex}_body_bind.csv", encoding="utf-8")]
    joints = {}
    for line in open(ref / f"{sex}_body_bind.csv", encoding="utf-8"):
        p = line.split(",")
        m = np.array([float(x) for x in p[1:17]]).reshape(4, 4)
        joints[p[0]] = np.linalg.inv(m)[:3, 3]
    if signed_volume(v, f) < 0:
        f = f[:, ::-1]
    return v, f, wt[:, :4].astype(int), wt[:, 4:], names, joints


def signed_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def vertex_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def sample_surface(v, f, step):
    """Dense points on the triangles, with interpolated normals."""
    vn = vertex_normals(v, f)
    pts, nrm = [], []
    for tri in f:
        a, b, c = v[tri]
        n = max(2, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step)) + 1)
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        keep = i + j < n
        s, t = i[keep] / (n - 1), j[keep] / (n - 1)
        w = np.stack([1 - s - t, s, t], 1)
        pts.append(w @ v[tri])
        nrm.append(w @ vn[tri])
    nrm = np.concatenate(nrm)
    return np.concatenate(pts), nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def adjacency(nv, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    a = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    a.data[:] = 1
    deg = np.asarray(a.sum(1)).ravel()
    return sparse.diags(1 / np.maximum(deg, 1)) @ a


def taubin(v, f, it=10, lam=0.5, mu=-0.53, fixed=None):
    L = adjacency(len(v), f)
    for _ in range(it):
        for k in (lam, mu):
            d = L @ v - v
            if fixed is not None:
                d[fixed] = 0
            v = v + k * d
    return v


def clip(v, f, fval):
    """Keep the part of the mesh where fval < 0, cutting triangles exactly along fval = 0."""
    v = list(v)
    keep = fval < 0
    cache = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            t = fval[a] / (fval[a] - fval[b])
            cache[key] = len(v)
            v.append(v[a] + t * (v[b] - v[a]))
        return cache[key]

    out = []
    for tri in f:
        k = keep[tri]
        n = k.sum()
        if n == 3:
            out.append(tri)
        elif n == 0:
            continue
        else:
            r = int(np.argmax(k)) if n == 1 else int(np.argmin(k))   # the odd one out goes first
            a, b, c = tri[r], tri[(r + 1) % 3], tri[(r + 2) % 3]
            if n == 1:
                out.append([a, mid(a, b), mid(a, c)])
            else:   # a is out, b and c are kept
                ab, ac = mid(a, b), mid(a, c)
                out.append([ab, b, c])
                out.append([ab, c, ac])
    v = np.array(v)
    f = np.array(out)
    used = np.unique(f)
    remap = -np.ones(len(v), int)
    remap[used] = np.arange(len(used))
    return v[used], remap[f]


def largest_component(v, f):
    n, lab = sparse.csgraph.connected_components(adjacency(len(v), f) != 0, directed=False)
    big = np.bincount(lab).argmax()
    keepf = lab[f[:, 0]] == big
    f = f[keepf]
    used = np.unique(f)
    remap = -np.ones(len(v), int)
    remap[used] = np.arange(len(used))
    return v[used], remap[f]


def boundary_vertices(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return np.unique(u[c == 1])


def signed_distance(P, sp, sn, tree=None):
    tree = tree or cKDTree(sp)
    d, i = tree.query(P, workers=-1)
    sign = np.sign(np.einsum("ij,ij->i", P - sp[i], sn[i]))
    return d * np.where(sign == 0, 1, sign)


def hang(D, lo, from_y, k):
    """Let cloth hang: below from_y, each horizontal slice of the field is at most the slice above plus k per metre
    dropped, so the shell can only come in slowly as it falls (k = 0 is a straight drop). D is indexed [x, y, z]."""
    out = D.copy()
    j0 = int(np.floor((from_y - lo[1]) / H))
    for j in range(min(j0, D.shape[1] - 1) - 1, -1, -1):
        out[:, j, :] = np.minimum(out[:, j, :], out[:, j + 1, :] + k * H)
    return out


def arm_dominant(bidx, bw, names):
    dom = bidx[np.arange(len(bidx)), bw.argmax(1)]
    return np.array(["arm" in names[d].lower() or "hand" in names[d].lower() for d in dom])


# Loose fit (relaxed tee): more ease, a bigger closing, and the body below the chest hangs straight down.
LOOSE = dict(GAP=0.012, R=0.04, HEM_Y=0.955, HANG_FROM=1.32, HANG_K=0.15, EASE=0.022, BLUR=0.012)


def main():
    global GAP, R, HEM_Y
    ref = Path(sys.argv[1])
    print_png = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    sex = sys.argv[3] if len(sys.argv) > 3 else "female"
    fit = sys.argv[4] if len(sys.argv) > 4 else "fitted"
    if fit == "loose":
        GAP, R, HEM_Y = LOOSE["GAP"], LOOSE["R"], LOOSE["HEM_Y"]
    OUT.mkdir(parents=True, exist_ok=True)
    bv, bf, bidx, bw, names, J = load_ref(ref, sex)
    band = (bv[:, 1] > 1.24) & (bv[:, 1] < 1.32) & (np.abs(bv[:, 0]) < 0.12)
    print("chest band z", bv[band, 2].min().round(3), bv[band, 2].max().round(3), "(spine z", J["Spine2"][2].round(3), ")")

    lo = np.array([-0.37, HEM_Y - 0.06, -0.23])
    hi = np.array([0.37, 1.575, 0.21])
    shape = np.ceil((hi - lo) / H).astype(int) + 1
    print("grid", shape, shape.prod())

    sel = np.all((bv[bf].min(1) < hi + 0.08) & (bv[bf].max(1) > lo - 0.08), axis=1)
    sp, sn = sample_surface(bv, bf[sel], 0.0015)
    print("body samples", len(sp))
    tree = cKDTree(sp)
    gx, gy, gz = [lo[i] + H * np.arange(shape[i]) for i in range(3)]
    P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    d, i = tree.query(P, workers=-1)
    sign = np.sign(np.einsum("ij,ij->i", P - sp[i], sn[i]))
    D = (d * np.where(sign == 0, 1, sign)).reshape(shape)

    # Closing: erode the R-dilated body by R. F < 0 inside the cloth shell.
    vd, _, _, _ = measure.marching_cubes(D, GAP + R, spacing=(H, H, H))
    vd += lo
    inside = D.ravel() < GAP + R
    F = (D.ravel() - GAP).copy()
    dd, _ = cKDTree(vd).query(P[inside], workers=-1)
    F[inside] = R - dd
    F = F.reshape(shape)
    if fit == "loose":
        # The torso without the arms, hung from the chest down, with ease: a shirt that falls instead of clinging.
        arm = arm_dominant(bidx, bw, names)
        torso = sel & ~arm[bf].any(1)
        tp, _ = sample_surface(bv, bf[torso], 0.0015)
        # The torso alone is an open surface (holes where the arms were), and a signed distance to an open surface
        # leaks "inside" out through the holes. So take the sign from the whole body: inside counts only when the
        # nearest body point is torso, never arm.
        ptorso = (~arm[bf[sel]].any(1))
        lab = np.repeat(ptorso, [(n * (n + 1)) // 2 for n in
                                 [max(2, int(np.ceil(max(np.linalg.norm(bv[t[1]] - bv[t[0]]), np.linalg.norm(bv[t[2]] - bv[t[0]]),
                                                         np.linalg.norm(bv[t[2]] - bv[t[1]])) / 0.0015)) + 1) for t in bf[sel]]])
        assert len(lab) == len(sp)
        dt, _ = cKDTree(tp).query(P, workers=-1)
        Dt = np.where(lab[i] & (D.ravel() < 0), D.ravel(), dt).reshape(shape)
        print("loose: torso samples", len(tp))
        F = np.minimum(F, hang(Dt, lo, LOOSE["HANG_FROM"], LOOSE["HANG_K"]) - LOOSE["EASE"])
        # Cloth bridges small dips (between the pecs, the abs): blur the field so the muscles don't show through.
        F = ndimage.gaussian_filter(F, LOOSE["BLUR"] / H)
        F = np.minimum(F, D - GAP)   # the blur rounds bulges inward: never let it come closer than the gap

    v, f, _, _ = measure.marching_cubes(F, 0.0, spacing=(H, H, H))
    v += lo
    f = f.astype(int)
    if signed_volume(v, f) < 0:
        f = f[:, ::-1]
    v, f = largest_component(v, f)
    print("shell", len(v), "verts", len(f), "tris", "(fit %s)" % fit)
    v = taubin(v, f, it=8)
    v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=TRIS)
    v, f = v.astype(float), f.astype(int)
    print("simplified", len(v), "verts", len(f), "tris")

    # ---- Cuts. Each field is < 0 where the cloth stays.
    v, f = clip(v, f, HEM_Y - v[:, 1])
    for side in ("Left", "Right"):
        a, b = J[side + "Arm"], J[side + "ForeArm"]
        L = np.linalg.norm(b - a)
        d_ = (b - a) / L
        s = (v - a) @ d_
        rad = np.linalg.norm((v - a) - np.outer(s, d_), axis=1)
        # cut region: past the sleeve end AND near the arm's axis
        g = np.maximum(SLEEVE * L - s, rad - SLEEVE_R)
        v, f = clip(v, f, -g)
    n = NECK
    zc = n["zc"]
    b = np.where(v[:, 2] > zc, n["b_front"], n["b_back"])
    q = (v[:, 0] / n["a"]) ** 2 + ((v[:, 2] - zc) / b) ** 2 + (np.minimum(0, v[:, 1] - n["yc"]) / n["c"]) ** 2
    v, f = clip(v, f, -(np.sqrt(q) - 1))   # cut inside the volume (q < 1)
    v, f = clip(v, f, v[:, 1] - (n["yc"] + 0.03))   # nothing above the shoulders
    v, f = largest_component(v, f)
    # Smooth the cut edges a little along the surface, keep the shirt itself as it is.
    edge = boundary_vertices(f)
    fixed = np.ones(len(v), bool)
    fixed[edge] = False
    v = taubin(v, f, it=4, fixed=fixed)
    print("cut", len(v), "verts", len(f), "tris,", len(edge), "edge verts")

    # Keep it outside the skin (smoothing can pull it in).
    for _ in range(3):
        d, i = tree.query(v, workers=-1)
        inner = np.einsum("ij,ij->i", v - sp[i], sn[i])
        push = np.maximum(0, GAP * 0.6 - inner)
        v = v + sn[i] * push[:, None]
    print("pushed out", int((push > 0).sum()), "verts on the last pass")

    vn = vertex_normals(v, f)

    # ---- Weights: blend the nearest body vertices, then smooth over the shirt.
    nb = len(names)
    btree = cKDTree(bv)
    dist, nn = btree.query(v, k=8, workers=-1)
    inv = 1 / np.maximum(dist, 1e-4) ** 2
    W = np.zeros((len(v), nb))
    for k in range(8):
        for j in range(4):
            np.add.at(W, (np.arange(len(v)), bidx[nn[:, k], j]), inv[:, k] * bw[nn[:, k], j])
    W /= W.sum(1, keepdims=True)
    Lw = adjacency(len(v), f)
    for _ in range(6):
        W = 0.5 * W + 0.5 * (Lw @ W)
    top = np.argsort(-W, 1)[:, :4]
    tw = np.take_along_axis(W, top, 1)
    tw /= tw.sum(1, keepdims=True)
    used = sorted({names[t] for t in np.unique(top[tw > 0.001])})
    print("bones", " ".join(used))

    # ---- UVs per triangle: front-facing triangles take the front projection, the rest plain colour.
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    front = fn[:, 2] > 0
    new_index = {}
    ov, ouv, osrc, of = [], [], [], []
    for t, tri in enumerate(f):
        row = []
        for vi in tri:
            key = (vi, bool(front[t]))
            if key not in new_index:
                new_index[key] = len(ov)
                ov.append(vi)
                if front[t]:
                    # Seen from the front (+z) the player's +x is on the viewer's LEFT (Unity is left-handed),
                    # so u runs along -x or the print comes out mirrored.
                    ouv.append(((-v[vi, 0] - UV_X0) * UV_K, 0.05 + (v[vi, 1] - UV_Y0) * UV_K))
                else:
                    ouv.append((0.995, 0.015))
            row.append(new_index[key])
        of.append(row)
    ov = np.array(ov)
    ouv = np.array(ouv)
    of = np.array(of)
    print("final", len(ov), "verts", len(of), "tris (one side)")

    hide = (v[ov, 1] > FP_TOP) & (np.abs(v[ov, 0]) < FP_HALF)
    with open(OUT / f"tee_{sex}.txt", "w", encoding="utf-8") as fo:
        fo.write(f"# Kitsune tee ({sex}), generated by tools/make_tee.py. Unity space, bind pose, metres.\n")
        fo.write("bones " + " ".join(names[t] for t in range(nb)) + "\n")
        for k, vi in enumerate(ov):
            p, n_ = v[vi], vn[vi]
            fo.write("v %.6f %.6f %.6f %.5f %.5f %.5f %.5f %.5f %d %s\n" % (
                *p, *n_, *ouv[k], int(hide[k]),
                " ".join("%d %.5f" % (top[vi, j], tw[vi, j]) for j in range(4))))
        for tri in of:
            fo.write("f %d %d %d\n" % tuple(tri))
    with open(OUT / f"tee_{sex}.obj", "w", encoding="utf-8") as fo:
        for p in v:
            fo.write("v %.6f %.6f %.6f\n" % (-p[0], p[1], p[2]))
        for tri in f:
            fo.write("f %d %d %d\n" % (tri[0] + 1, tri[2] + 1, tri[1] + 1))
    print("wrote", OUT / f"tee_{sex}.txt")

    if print_png is not None:   # the texture is the same for both sexes (same front projection)
        make_texture(print_png)
    preview(bv, bf, v, f, "preview.png" if sex == "female" else f"preview_tee_{sex}.png")


TEE_RGB = (38, 38, 44)   # charcoal


def make_texture(print_png, size=2048):
    from PIL import Image
    img = Image.new("RGB", (size, size), TEE_RGB)
    if print_png is not None and print_png.exists():
        pr = Image.open(print_png).convert("RGB")
        w = int(round(PRINT_W * UV_K * size))
        pr = pr.resize((w, w), Image.LANCZOS)
        cx = int(round((0 - UV_X0) * UV_K * size))
        # v up in Unity, rows down in the image
        top_v = 0.05 + (PRINT_TOP - UV_Y0) * UV_K
        img.paste(pr, (cx - w // 2, int(round((1 - top_v) * size))))
        print("print", print_png.name, "at", w, "px")
    img.save(OUT / "T_KitsuneTee_BaseColor.png")


def preview(bv, bf, v, f, name="preview.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    keepb = bv[bf].mean(1)[:, 1] > 0.75
    views = [("front", 90, 0), ("three-quarter", 55, 10), ("side", 0, 0), ("back", -90, 0)]
    fig = plt.figure(figsize=(16, 5), dpi=120)
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    for k, (title, az, el) in enumerate(views):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        tris, cols = [], []
        for verts, faces, col in ((bv, bf[keepb], (0.85, 0.72, 0.62)), (v, f, (0.25, 0.45, 0.85))):
            tri = verts[faces][:, :, [0, 2, 1]]   # plot with y up
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            shade = 0.35 + 0.65 * np.abs(n @ np.array([light[0], light[2], light[1]]))
            tris.append(tri)
            cols.append(np.clip(np.outer(shade, col), 0, 1))
        # one collection, so faces of both meshes are depth-sorted together
        ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=np.concatenate(cols), edgecolors="none"))
        ax.set_xlim(-0.3, 0.3)
        ax.set_ylim(-0.3, 0.3)
        ax.set_zlim(0.9, 1.6)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / name)
    print("preview", OUT / name)


if __name__ == "__main__":
    main()
