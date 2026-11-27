"""Kitsune jeans, v1 by script: fitted jeans for the 7D2D female player body, worn with the tee as ONE outfit.

    py -3.12 tools/make_jeans.py <ref dir> [female|male] [fitted|loose]

The game has no legs slot: an outfit (shirt and trousers) is one Chest item whose `body` part holds both.
So these jeans are not an item of their own. The Unity builder puts them in the same `body` part as the tee
(a second sub-mesh with its own material) in the prefab gear{sex}KitsuneTeeJeans.
The texture is shared by both sexes; only the female run writes it (the legs sit within a few mm of each other).

Same method as make_tee.py (signed distance, closing, marching cubes, exact cuts, weights from the nearest skin),
with a smaller closing radius so the legs stay apart below the crotch, and a smaller gap so the tee's hem sits
over the waistband. Writes build/jeans_<sex>.txt, build/jeans_<sex>.obj, build/T_KitsuneJeans_BaseColor.png
and build/preview_jeans.png (female) or build/preview_jeans_<sex>.png.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
import fast_simplification

from make_tee import (OUT, load_ref, sample_surface, signed_volume, largest_component, taubin, clip,
                      boundary_vertices, vertex_normals, adjacency, hang, HEM_Y as TEE_HEM_Y)

H = 0.005
GAP = 0.003        # under the tee's 6 mm, so the tee hem lies over the waistband
R = 0.012          # closing radius: bridges the crotch, keeps the legs apart lower down
TRIS = 9000
WAIST_Y = 1.03     # waistband top (tee hem at 0.985, so 4.5 cm sit under the tee)
CUFF_Y = 0.115     # leg ends just above the ankle (LeftFoot joint at 0.095)


# Loose fit (straight leg): hang each leg from just below the crotch, ease from the waistband down to the knee.
LOOSE = dict(HANG_FROM=0.78, HANG_K=0.06, EASE_TOP=0.004, EASE_LEG=0.016, EASE_FROM=0.97, EASE_TO=0.80,
             APART=0.008, BLUR=0.008)


def main():
    ref = Path(sys.argv[1])
    sex = sys.argv[2] if len(sys.argv) > 2 else "female"
    fit = sys.argv[3] if len(sys.argv) > 3 else "fitted"
    OUT.mkdir(parents=True, exist_ok=True)
    bv, bf, bidx, bw, names, J = load_ref(ref, sex)

    lo = np.array([-0.27, CUFF_Y - 0.05, -0.20])
    hi = np.array([0.27, WAIST_Y + 0.05, 0.20])
    shape = np.ceil((hi - lo) / H).astype(int) + 1
    print("grid", shape, shape.prod())
    sel = np.all((bv[bf].min(1) < hi + 0.05) & (bv[bf].max(1) > lo - 0.05), axis=1)
    sp, sn = sample_surface(bv, bf[sel], 0.0015)
    tree = cKDTree(sp)
    gx, gy, gz = [lo[i] + H * np.arange(shape[i]) for i in range(3)]
    P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    d, i = tree.query(P, workers=-1)
    sign = np.sign(np.einsum("ij,ij->i", P - sp[i], sn[i]))
    D = (d * np.where(sign == 0, 1, sign)).reshape(shape)

    vd, _, _, _ = measure.marching_cubes(D, GAP + R, spacing=(H, H, H))
    vd += lo
    inside = D.ravel() < GAP + R
    F = (D.ravel() - GAP).copy()
    dd, _ = cKDTree(vd).query(P[inside], workers=-1)
    F[inside] = R - dd
    F = F.reshape(shape)
    if fit == "loose":
        # Straight-leg: each leg hangs from the top of the thigh, tapering only a little, with ease that grows from
        # the waistband (still fitted) to the knee. The legs are hung apart so they can't merge into a skirt.
        Xs = gx[:, None, None] + 0 * gy[None, :, None] + 0 * gz[None, None, :]
        Ys = 0 * gx[:, None, None] + gy[None, :, None] + 0 * gz[None, None, :]
        ease = LOOSE["EASE_TOP"] + (LOOSE["EASE_LEG"] - LOOSE["EASE_TOP"]) * np.clip(
            (LOOSE["EASE_FROM"] - Ys) / (LOOSE["EASE_FROM"] - LOOSE["EASE_TO"]), 0, 1)
        legs = np.full(shape, 1.0)
        for side in (-1, 1):
            Ds = np.where(Xs * side > 0, D, 1.0)
            legs = np.minimum(legs, hang(Ds, lo, LOOSE["HANG_FROM"], LOOSE["HANG_K"]))
        legs = legs - ease
        below = Ys < LOOSE["HANG_FROM"]
        legs = np.where(below, np.maximum(legs, LOOSE["APART"] - np.abs(Xs)), legs)
        F = np.minimum(F, legs)
        F = ndimage.gaussian_filter(F, LOOSE["BLUR"] / H)   # denim bridges the knee and calf, it doesn't trace them
        F = np.minimum(F, D - GAP)   # the blur rounds bulges inward: never let it come closer than the gap

    v, f, _, _ = measure.marching_cubes(F, 0.0, spacing=(H, H, H))
    v += lo
    f = f.astype(int)
    if signed_volume(v, f) < 0:
        f = f[:, ::-1]
    v, f = largest_component(v, f)
    v = taubin(v, f, it=8)
    v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=TRIS)
    v, f = v.astype(float), f.astype(int)
    print("shell", len(v), "verts", len(f), "tris")

    v, f = clip(v, f, v[:, 1] - WAIST_Y)
    v, f = clip(v, f, CUFF_Y - v[:, 1])
    v, f = largest_component(v, f)
    edge = boundary_vertices(f)
    fixed = np.ones(len(v), bool)
    fixed[edge] = False
    v = taubin(v, f, it=4, fixed=fixed)

    for _ in range(3):
        d, i = tree.query(v, workers=-1)
        inner = np.einsum("ij,ij->i", v - sp[i], sn[i])
        push = np.maximum(0, GAP * 0.6 - inner)
        v = v + sn[i] * push[:, None]
    vn = vertex_normals(v, f)
    print("cut", len(v), "verts", len(f), "tris,", len(edge), "edge verts")

    # Weights, as the tee. Below the crotch each leg only takes its own side's bones.
    nb = len(names)
    dist, nn = cKDTree(bv).query(v, k=8, workers=-1)
    inv = 1 / np.maximum(dist, 1e-4) ** 2
    W = np.zeros((len(v), nb))
    for k in range(8):
        for j in range(4):
            np.add.at(W, (np.arange(len(v)), bidx[nn[:, k], j]), inv[:, k] * bw[nn[:, k], j])
    W /= W.sum(1, keepdims=True)
    Lw = adjacency(len(v), f)
    for _ in range(6):
        W = 0.5 * W + 0.5 * (Lw @ W)
    low = v[:, 1] < 0.86
    for side, other in (("Left", "Right"), ("Right", "Left")):
        # the player's Left bones sit at -x
        mine = low & ((v[:, 0] < 0) if side == "Left" else (v[:, 0] > 0))
        cols = [t for t, nm in enumerate(names) if nm.startswith(other)]
        W[np.ix_(mine, cols)] = 0
    W /= W.sum(1, keepdims=True)
    top = np.argsort(-W, 1)[:, :4]
    tw = np.take_along_axis(W, top, 1)
    tw /= tw.sum(1, keepdims=True)
    print("bones", " ".join(sorted({names[t] for t in np.unique(top[tw > 0.001])})))

    # UVs: a box projection per triangle into four quarters of the texture (front, back, and each side),
    # so pockets and seams can be painted where they belong. v follows the height in every quarter.
    fnrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    region = np.where(np.abs(fnrm[:, 2]) >= np.abs(fnrm[:, 0]),
                      np.where(fnrm[:, 2] > 0, 0, 1),           # front, back
                      np.where(fnrm[:, 0] < 0, 2, 3))           # faces looking to -x, to +x
    new_index, ov, ouv, of = {}, [], [], []
    for t, tri in enumerate(f):
        row = []
        for vi in tri:
            key = (vi, int(region[t]))
            if key not in new_index:
                new_index[key] = len(ov)
                ov.append(vi)
                ouv.append(region_uv(int(region[t]), v[vi]))
            row.append(new_index[key])
        of.append(row)
    ov, ouv, of = np.array(ov), np.array(ouv), np.array(of)
    print("faces per quarter (front, back, -x, +x):", np.bincount(region, minlength=4))
    print("final", len(ov), "verts", len(of), "tris (one side)")

    with open(OUT / f"jeans_{sex}.txt", "w", encoding="utf-8") as fo:
        fo.write(f"# Kitsune jeans ({sex}), generated by tools/make_jeans.py. Unity space, bind pose, metres.\n")
        fo.write("bones " + " ".join(names[t] for t in range(nb)) + "\n")
        for k, vi in enumerate(ov):
            fo.write("v %.6f %.6f %.6f %.5f %.5f %.5f %.5f %.5f 0 %s\n" % (
                *v[vi], *vn[vi], *ouv[k], " ".join("%d %.5f" % (top[vi, j], tw[vi, j]) for j in range(4))))
        for tri in of:
            fo.write("f %d %d %d\n" % tuple(tri))
    with open(OUT / f"jeans_{sex}.obj", "w", encoding="utf-8") as fo:
        for p in v:
            fo.write("v %.6f %.6f %.6f\n" % (-p[0], p[1], p[2]))
        for tri in f:
            fo.write("f %d %d %d\n" % (tri[0] + 1, tri[2] + 1, tri[1] + 1))
    # Where the legs are, for seams and fades: per height, each leg's middle in x and the middle of its depth in z.
    ys = np.arange(CUFF_Y, 0.88, 0.02)
    legx, legz = [], []
    for y in ys:
        s = (np.abs(v[:, 1] - y) < 0.012) & (v[:, 0] > 0)
        legx.append(v[s, 0].mean())
        legz.append((v[s, 2].min() + v[s, 2].max()) / 2)
    print("leg middle x", np.round(legx[::8], 3), "z", np.round(legz[::8], 3))
    if sex == "female":
        make_texture(ys, np.array(legx), np.array(legz))
    preview(bv, bf, v, f, "preview_jeans.png" if sex == "female" else f"preview_jeans_{sex}.png")


# ---- Texture layout: four quarters, each N x N px. h is the horizontal coordinate in metres within a quarter.
#   0 front (top left, h = -x: the player's +x is on the viewer's left), 1 back (top right, h = x),
#   2 faces looking to -x (bottom left, h = -z), 3 faces looking to +x (bottom right, h = z).
H_RANGE = (-0.30, 0.30)
Y_RANGE = (CUFF_Y - 0.03, WAIST_Y + 0.03)
QUARTER = {0: (0.0, 0.5), 1: (0.5, 0.5), 2: (0.0, 0.0), 3: (0.5, 0.0)}


def region_h(r, p):
    return (-p[0], p[0], -p[2], p[2])[r]


def region_uv(r, p):
    u0, v0 = QUARTER[r]
    hu = (region_h(r, p) - H_RANGE[0]) / (H_RANGE[1] - H_RANGE[0])
    hv = (p[1] - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0])
    return (u0 + 0.5 * hu, v0 + 0.5 * hv)


class Canvas:
    """One quarter of the texture, painted in metres: colour (N, N, 3) and a height map for the normals."""
    THREAD = np.array([206, 152, 64], float)   # orange-gold denim topstitch

    def __init__(self, n):
        self.n = n
        self.h = H_RANGE[0] + (np.arange(n) + 0.5) / n * (H_RANGE[1] - H_RANGE[0])
        self.y = Y_RANGE[1] - (np.arange(n) + 0.5) / n * (Y_RANGE[1] - Y_RANGE[0])   # row 0 is the top
        self.px = (H_RANGE[1] - H_RANGE[0]) / n                                     # metres per pixel across
        self.H, self.Y = np.meshgrid(self.h, self.y)
        self.col = np.zeros((n, n, 3))
        self.ht = np.zeros((n, n))

    def stroke(self, pts, half_w, dash=None):
        """Coverage (0..1) of a polyline of (h, y) points, half_w wide; dash=(period, on) in metres."""
        pts = np.asarray(pts, float)
        cov = np.zeros((self.n, self.n))
        s0 = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            L = np.hypot(*d)
            if L < 1e-9:
                continue
            lo_h, hi_h = min(a[0], b[0]) - half_w - 0.002, max(a[0], b[0]) + half_w + 0.002
            lo_y, hi_y = min(a[1], b[1]) - half_w - 0.002, max(a[1], b[1]) + half_w + 0.002
            ci = np.where((self.h >= lo_h) & (self.h <= hi_h))[0]
            ri = np.where((self.y >= lo_y) & (self.y <= hi_y))[0]
            if len(ci) == 0 or len(ri) == 0:
                s0 += L
                continue
            Ph, Py = np.meshgrid(self.h[ci], self.y[ri])
            t = np.clip(((Ph - a[0]) * d[0] + (Py - a[1]) * d[1]) / L ** 2, 0, 1)
            dist = np.hypot(Ph - a[0] - t * d[0], Py - a[1] - t * d[1])
            c = np.clip((half_w - dist) / self.px + 0.5, 0, 1)
            if dash is not None:
                c = c * (((s0 + t * L) % dash[0]) < dash[1])
            sub = cov[np.ix_(ri, ci)]
            cov[np.ix_(ri, ci)] = np.maximum(sub, c)
            s0 += L
        return cov

    def paint(self, cov, rgb, height=None):
        self.col += (np.asarray(rgb, float) - self.col) * cov[..., None]
        if height is not None:
            self.ht += height * cov

    def seam(self, pts, double=True, gap=0.0055):
        """A sewn seam: a dark groove on the line, a row (or two) of raised gold stitches beside it."""
        groove = self.stroke(pts, 0.0007)
        self.paint(groove, self.col.mean((0, 1)) * 0.55, height=-0.9)
        pts = np.asarray(pts, float)
        offs = (gap * 0.5, gap * 1.5) if double else (gap * 0.6,)
        for o in offs:
            self.paint(self.stroke(offset(pts, o), 0.00055, dash=(0.0042, 0.0029)), self.THREAD, height=0.7)

    def dot(self, hc, yc, r, rgb, ring=None):
        d = np.hypot(self.H - hc, self.Y - yc)
        c = np.clip((r - d) / self.px + 0.5, 0, 1)
        self.paint(c, rgb, height=1.2)
        self.ht += 0.8 * c * np.clip(1 - d / r, 0, 1)
        if ring is not None:
            self.paint(np.clip(0.8 - np.abs(d - r * 0.75) / self.px, 0, 1) * c, ring)


def offset(pts, o):
    """Shift a polyline sideways by o metres (to the left of its direction)."""
    pts = np.asarray(pts, float)
    d = np.gradient(pts, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return pts + o * n


def arc(c, r, a0, a1, k=40):
    t = np.linspace(a0, a1, k)
    return np.stack([c[0] + r[0] * np.cos(t), c[1] + r[1] * np.sin(t)], 1)


def denim_base(cv, rng, fades):
    """Indigo twill: diagonal weft lines, slubby vertical streaks, low-frequency wash, and light fades."""
    n = cv.n
    yy, xx = np.mgrid[0:n, 0:n]
    twill = 0.5 + 0.5 * np.sin((xx * 1.0 + yy * 0.55) * 2 * np.pi / 3.2)
    streak = np.repeat(rng.normal(0, 1, (1, n)), n, 0)
    streak = 0.6 * streak + 0.4 * rng.normal(0, 1, (n, n))
    from scipy.ndimage import gaussian_filter
    wash = gaussian_filter(rng.normal(0, 1, (n, n)), 26)
    wash /= wash.std() + 1e-9
    fade = np.zeros((n, n))
    for (hc, yc, sh, sy, k) in fades:
        fade += k * np.exp(-0.5 * (((cv.H - hc) / sh) ** 2 + ((cv.Y - yc) / sy) ** 2))
    fade = np.clip(fade, 0, 1)
    dark = np.array([30, 47, 84], float)
    light = np.array([96, 122, 160], float)
    t = np.clip(0.18 + 0.10 * twill + 0.05 * streak + 0.035 * wash + 0.55 * fade, 0, 1)
    cv.col = dark + (light - dark) * t[..., None]
    cv.ht = 0.25 * twill + 0.05 * streak


def make_texture(ys, legx, legz, n=1024):
    """Denim with the details jeans have: waistband, belt loops, fly, button, scoop pockets, rivets, back yoke,
    patch pockets with a fox-tail stitch, side seams, hem. Albedo and a normal map, both 2n x 2n."""
    from PIL import Image
    rng = np.random.default_rng(7)
    W_TOP, W_BOT = WAIST_Y, WAIST_Y - 0.038
    xl = lambda y: np.interp(y, ys, legx)
    zl = lambda y: np.interp(y, ys, legz)
    brass, copper = (186, 150, 72), (156, 96, 52)
    quarters = {}
    for r in range(4):
        cv = Canvas(n)
        if r in (0, 1):
            fades = []
            for s in (-1, 1):
                # thigh front (or seat) wear, knee wear, lighter down the middle of each leg
                fades += [(s * xl(0.72), 0.72, 0.035, 0.11, 0.55 if r == 0 else 0.35),
                          (s * xl(0.50), 0.51, 0.03, 0.04, 0.35),
                          (s * xl(0.40), 0.38, 0.025, 0.18, 0.15)]
                if r == 1:
                    fades += [(s * 0.08, 0.86, 0.05, 0.05, 0.30)]
        else:
            fades = [(0.0, 0.70, 0.05, 0.15, 0.15)]
        denim_base(cv, rng, fades)
        band = (cv.Y > W_BOT) & (cv.Y <= W_TOP + 0.03)
        cv.col[band] *= 0.85
        cv.ht[band] += 0.5
        cv.seam([(H_RANGE[0], W_BOT), (H_RANGE[1], W_BOT)], double=False)
        cv.paint(cv.stroke([(H_RANGE[0], W_TOP - 0.006), (H_RANGE[1], W_TOP - 0.006)], 0.00055, dash=(0.0042, 0.0029)),
                 Canvas.THREAD, height=0.7)
        # hem: folded cuff with a stitch
        cv.col[cv.Y < CUFF_Y + 0.012] *= 0.9
        cv.seam([(H_RANGE[0], CUFF_Y + 0.012), (H_RANGE[1], CUFF_Y + 0.012)], double=False)
        loops = {0: (-0.10, 0.10), 1: (-0.06, 0.0, 0.06), 2: (-0.06,), 3: (-0.06,)}[r]
        for hl in loops:
            cov = np.clip(1 - np.maximum(np.abs(cv.H - hl) - 0.005, np.abs(cv.Y - (W_TOP - 0.019)) - 0.021) / cv.px, 0, 1)
            cv.paint(cov, cv.col.mean((0, 1)) * 0.9, height=1.0)
            cv.paint(cv.stroke([(hl - 0.006, W_TOP - 0.004), (hl + 0.006, W_TOP - 0.004)], 0.0006), Canvas.THREAD, 0.6)
            cv.paint(cv.stroke([(hl - 0.006, W_BOT + 0.002), (hl + 0.006, W_BOT + 0.002)], 0.0006), Canvas.THREAD, 0.6)
        if r == 0:   # front: fly, button, scoop pockets, rivets, whiskers
            fly =[(0.034, W_BOT)] + [tuple(p) for p in arc((0.0, 0.885), (0.034, 0.022), 0.0, -np.pi / 2, 16)]
            cv.seam(fly, double=True, gap=0.005)
            cv.paint(cv.stroke([(0.0, W_BOT), (0.0, 0.863)], 0.0008), cv.col.mean((0, 1)) * 0.5, height=-1.0)
            cv.dot(0.0, (W_TOP + W_BOT) / 2, 0.0085, brass, ring=(120, 92, 40))
            for s in (-1, 1):
                pocket = arc((s * 0.165, W_BOT), (s * 0.085, 0.085), np.pi, 1.5 * np.pi, 30)
                cv.paint(cv.stroke(pocket, 0.0012), cv.col.mean((0, 1)) * 0.45, height=-1.4)
                cv.seam(offset(pocket, -0.004 * s), double=False)
                cv.dot(pocket[-1][0] + s * 0.006, pocket[-1][1] - 0.004, 0.0032, copper)
                cv.dot(pocket[0][0] + s * 0.004, W_BOT - 0.006, 0.0032, copper)
                from scipy.ndimage import gaussian_filter
                wh = np.zeros((n, n))
                for k in range(4):
                    # whiskers: faint fanned creases from the crotch out over the top of the thigh
                    wh = np.maximum(wh, cv.stroke([(s * 0.045, 0.872 - 0.007 * k),
                                                   (s * (0.10 + 0.012 * k), 0.866 - 0.022 * k)], 0.0022))
                cv.paint(gaussian_filter(wh, 2.0) * 0.22, (120, 146, 182), height=0.4)
        if r == 1:   # back: yoke, centre seam, patch pockets with a fox-tail stitch
            yoke = [(-0.20, 0.955), (0.0, 0.925), (0.20, 0.955)]
            cv.seam(yoke, double=True)
            cv.seam([(0.0, 0.925), (0.0, 0.86)], double=True)
            for s in (-1, 1):
                cx, top, w = s * 0.085, 0.915, 0.12
                pts = [(cx - w / 2, top), (cx + w / 2, top), (cx + w / 2, 0.815), (cx, 0.795), (cx - w / 2, 0.815),
                       (cx - w / 2, top)]
                from matplotlib.path import Path as MPath
                inside = MPath(pts).contains_points(np.stack([cv.H.ravel(), cv.Y.ravel()], 1)).reshape(n, n)
                cv.ht[inside] += 0.6
                cv.col[inside] *= 0.97
                cv.paint(cv.stroke(pts, 0.0009), cv.col.mean((0, 1)) * 0.5, height=-1.0)
                cv.seam(offset(pts, -0.004), double=True, gap=0.004)   # same winding both sides: inward
                cv.paint(cv.stroke([(cx - w / 2, top - 0.012), (cx + w / 2, top - 0.012)], 0.00055, dash=(0.0042, 0.0029)),
                         Canvas.THREAD, 0.7)
                # a fox tail: a crescent from the pocket's lower inner corner sweeping up to a tip near the top
                t = np.linspace(0, 1, 40)
                base = np.array([cx - s * 0.035, 0.828])
                tip = np.array([cx + s * 0.038, 0.893])
                chord = tip - base
                nrm = np.array([chord[1], -chord[0]]) * s / np.linalg.norm(chord)
                outer = base + np.outer(t, chord) + np.outer(0.030 * np.sin(np.pi * t), nrm)
                inner = base + np.outer(t, chord) + np.outer(0.010 * np.sin(np.pi * t), nrm)
                tail = np.concatenate([outer, inner[::-1]])
                cv.paint(cv.stroke(tail, 0.0006, dash=(0.0042, 0.0029)), Canvas.THREAD, 0.7)
                cv.paint(cv.stroke(base + np.outer(t[:24], chord) + np.outer(0.020 * np.sin(np.pi * t[:24]), nrm),
                                   0.0005, dash=(0.0042, 0.0029)), Canvas.THREAD, 0.7)
                cv.dot(cx + s * w / 2, top - 0.003, 0.0028, copper)
                cv.dot(cx - s * w / 2, top - 0.003, 0.0028, copper)
        if r in (2, 3):   # sides: outseam and inseam run down the middle of the leg's depth
            sgn = -1 if r == 2 else 1   # h = -z on quarter 2, z on quarter 3
            line = [(sgn * zl(y), y) for y in np.linspace(CUFF_Y, 0.95, 50)] + [(sgn * zl(0.86) * 0.6, W_BOT)]
            cv.seam(line, double=True)
        quarters[r] = cv

    img = np.zeros((2 * n, 2 * n, 3))
    ht = np.zeros((2 * n, 2 * n))
    for r, cv in quarters.items():
        u0, v0 = QUARTER[r]
        c0, r0 = int(u0 * 2 * n), int((0.5 - v0) * 2 * n)
        img[r0:r0 + n, c0:c0 + n] = cv.col
        ht[r0:r0 + n, c0:c0 + n] = cv.ht
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(OUT / "T_KitsuneJeans_BaseColor.png")
    # Normal map (tangent space, +u right, +v up = up the image), from the height map's slopes.
    gy, gx = np.gradient(ht)
    k = 0.35
    nx, ny = -gx * k, gy * k      # rows go down the image, v goes up
    nz = np.ones_like(nx)
    nl = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    nrm = np.stack([nx / nl, ny / nl, nz / nl], -1) * 0.5 + 0.5
    Image.fromarray((nrm * 255).round().astype(np.uint8)).save(OUT / "T_KitsuneJeans_Normal.png")
    print("textures", OUT / "T_KitsuneJeans_BaseColor.png", OUT / "T_KitsuneJeans_Normal.png")


def preview(bv, bf, v, f, name="preview_jeans.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    keepb = bv[bf].mean(1)[:, 1] < 1.2
    views = [("front", 90, 0), ("three-quarter", 55, 10), ("side", 0, 0), ("back", -90, 0)]
    fig = plt.figure(figsize=(16, 7), dpi=110)
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    for k, (title, az, el) in enumerate(views):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        tris, cols = [], []
        for verts, faces, col in ((bv, bf[keepb], (0.85, 0.72, 0.62)), (v, f, (0.25, 0.4, 0.75))):
            tri = verts[faces][:, :, [0, 2, 1]]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            shade = 0.35 + 0.65 * np.abs(n @ np.array([light[0], light[2], light[1]]))
            tris.append(tri)
            cols.append(np.clip(np.outer(shade, col), 0, 1))
        ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=np.concatenate(cols), edgecolors="none"))
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(-0.55, 0.55)
        ax.set_zlim(0.0, 1.1)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / name)
    print("preview", OUT / name)


if __name__ == "__main__":
    main()
