#!/usr/bin/env python3
"""Female skeleton, lower zone (bony pelvis + lower limbs): fix module for asset_patch.py.

    ~/.venvs/atlas/bin/python scripts/asset_patch.py apply --src assets/female --out <dir> fix_female_skeleton_inferior
    (deterministic, ~8 min: per-bone ICP, the fibula fit and the implicit toe cuts dominate)

- femur, patella, tibia, fibula and hip bone become the real BoneHub (Visible Human Female) bones, each brought
  rigidly (trimmed ICP, no scaling) onto the HRA bone it replaces (median surface distance 0.5-1.3 mm), so the
  soft tissue fitted on the HRA bones stays valid. The HRA femur had been cut into the femur proper plus six
  patches (patellar surface, intercondylar fossa, four entheses) that left holes in the condyles: they go.
- the hip bone is one closed bone per side (`hip-bone-l/r`, a group until now, becomes a physical row) instead
  of the six HRA compact/trabecular ilium/ischium/pubis shells; the ilium/ischium/pubis groups and the
  duplicate pelvis groups go; `bony-pelvis` = both hip bones + sacrum + coccyx (as in the male body).
- joints: tibia shortened along its axis (1-2 %) and locally cleared so the plafond faces the talus; fibula
  turned about its head so the lateral malleolus articulates with the talus (HRA left it 7-8 mm away);
  acetabulum cleared around the femoral head; pubic bodies bent toward the midline (symphysis 9 -> 3.5 mm);
  the HRA sacrum is kept (BoneHub's has the coccyx fused to it) and cleared from the L5 facet.
  Soft tissue near the moved bone surfaces follows them (rigid at the bone, zero 4 cm away).
- toes: the Z-Anatomy phalanges (bent male toes, tangled) are replaced by BoneHub's one-piece toes cut into
  phalanges with spherical joint caps and 1 mm joint spaces; the hallux sesamoids are taken out of the
  first metatarsal head; small toe structures buried in the new phalanges are pushed out.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from asset_patch import (Ctx, Patch, SOURCES, ROOT, weld, to_soup, open_edges, orient_outward, decimate, taubin,
                         load_stl, rigid_fit)
from asset_patch import load as load_body

STL = SOURCES / 'bonehub-female' / 'stl'
BONEHUB = 'bonehub-visible-human-female'

FEMUR_PATCHES = ('patellar-surface-of-femur', 'intercondylar-fossa-of-femur', 'anterior-cruciate-enthesis',
                 'posterior-cruciate-enthesis', 'lateral-epicondylar-enthesis', 'medial-epicondylar-enthesis')
HIP_PIECES = tuple(f'{t}-bone-tissue-of-{p}' for p in ('ilium', 'ischium', 'pubis') for t in ('compact', 'trabecular'))
PELVIS_GROUPS_GONE = ('ilium-l', 'ilium-r', 'ilium', 'ischium', 'pubis', 'pelvis', 'pelvis-vh-f-pelvis')

# id -> (STL file, HRA rows that define where the bone sits, target triangle count)
def big_bones() -> dict:
    out = {}
    for s, S in (('l', 'LEFT'), ('r', 'RIGHT')):
        L = f'LOWER_EXTREMITY_{S}/'
        out[f'femur-{s}'] = (L + f'FEMUR_{S}', [f'femur-{s}'] + [f'{p}-{s}' for p in FEMUR_PATCHES], 9000)
        out[f'tibia-{s}'] = (L + f'TIBIA_{S}', [f'tibia-{s}'], 6000)
        out[f'fibula-{s}'] = (L + f'FIBULA_{S}', [f'fibula-{s}'], 2400)
        out[f'patella-{s}'] = (L + f'PATELLA_{S}', [f'patella-{s}'], 1200)
        out[f'hip-bone-{s}'] = (L + f'HIP_{S}', [f'compact-bone-tissue-of-{p}-{s}' for p in ('ilium', 'ischium', 'pubis')], 10000)
    return out


# ---------------------------------------------------------------- mesh helpers

def stl_atlas_axes(V: np.ndarray) -> np.ndarray:
    """BoneHub scan (mm, z up) -> HRA/atlas axes (m, y up, +z anterior), before the per-bone fit."""
    return V[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0]) / 1000.0


def largest_component(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    A = sp.coo_matrix((np.ones(len(F) * 3), (F.ravel(), np.roll(F, 1, axis=1).ravel())), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    big = np.bincount(lab[F[:, 0]]).argmax()
    F = F[lab[F[:, 0]] == big]
    used = np.unique(F)
    remap = -np.ones(n, np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[F]


def sample_surface(V: np.ndarray, F: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    fi = rng.choice(len(F), n, p=a / a.sum())
    u = rng.random((n, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
    return V[F[fi, 0]] + u[:, :1] * (V[F[fi, 1]] - V[F[fi, 0]]) + u[:, 1:] * (V[F[fi, 2]] - V[F[fi, 0]])


def fit_rigid(src: np.ndarray, dst: np.ndarray, iters: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Trimmed point-to-point ICP src -> dst (two clouds), rigid. Coarse-to-fine trimming."""
    R, t = np.eye(3), dst.mean(0) - src.mean(0)
    tree = cKDTree(dst)
    for trim in (0.8, 0.9, 0.95):
        prev = np.inf
        for _ in range(iters):
            d, j = tree.query(src @ R.T + t)
            keep = d <= np.quantile(d, trim)
            _, R, t = rigid_fit(src[keep], dst[j[keep]])
            rms = float(np.sqrt((d[keep] ** 2).mean()))
            if abs(prev - rms) < 1e-9:
                break
            prev = rms
    return R, t


def decimate_closed(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Decimate, trying a few nearby targets until the result is closed and manifold."""
    best = None
    for dt in (0, 16, -16, 32, -32, 48, -48, 64, 96, 128):
        v, f = decimate(V, F, target + dt)
        v, f = weld(v[f].reshape(-1, 3).astype('<f4').astype('f8'), 1e-5)   # as the packed body will weld
        v, f = largest_component(v, f)
        if open_edges(v, f) == (0, 0):
            return v, orient_outward(v, f)
        best = best or (v, orient_outward(v, f))
    return best


def ensure_closed(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """After a deformation: if welding as the packed body will (float32, 0.1 um) pinches an edge, re-decimate
    a few faces away so the bone stays closed and manifold."""
    v, f = weld(V[F].reshape(-1, 3).astype('<f4').astype('f8'), 1e-5)
    if open_edges(v, f) == (0, 0):
        return V, F
    for relax in (0, 1, 2, 4):
        W = taubin(V, F, iters=relax) if relax else V
        v, f = decimate_closed(W, F, len(F) - 8)
        w, g = weld(v[f].reshape(-1, 3).astype('<f4').astype('f8'), 1e-5)
        if open_edges(w, g) == (0, 0):
            return v, f
    # last resort: rebuild the surface (zero level of its winding-number distance) and decimate it again
    import igl
    Vw, Fw = weld(V[F].reshape(-1, 3), 1e-9)
    Fw = Fw.astype(np.int64)
    h = max(float(np.ptp(Vw, 0).min()) / 60, 0.00008)
    Vi, Fi = implicit_mesh(lambda X: igl.signed_distance(X, Vw, Fw, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0],
                           Vw.min(0) - 3 * h, Vw.max(0) + 3 * h, h)
    Vi, Fi = weld(Vi[Fi].reshape(-1, 3), 1e-9)
    Vi, Fi = largest_component(Vi, Fi)
    return decimate_closed(taubin(Vi, Fi, iters=3), orient_outward(Vi, Fi), len(F))


def clean_closed(V: np.ndarray, F: np.ndarray, target: int, smooth: int = 6) -> tuple[np.ndarray, np.ndarray]:
    V, F = largest_component(V, F)
    if smooth:
        V = taubin(V, F, iters=smooth)
    return decimate_closed(V, F, target)


def ctx_mesh(ctx: Ctx, ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return weld(np.concatenate([ctx.soup(i) for i in ids]), 1e-6)


# ---------------------------------------------------------------- joint tools

def igl_dist(P: np.ndarray, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    import igl
    return igl.point_mesh_squared_distance(np.asarray(P, 'f8'), np.asarray(V, 'f8'), np.asarray(F, np.int64))[0]


def signed(P: np.ndarray, V: np.ndarray, F: np.ndarray, patch: bool = False):
    """Signed distance (outside > 0), closest points and outward normals at them. `patch`: V, F is a piece
    of a closed surface (the skin around a bone): sign from the pseudo-normal of the closest point."""
    import igl
    kind = igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL if patch else igl.SIGNED_DISTANCE_TYPE_DEFAULT
    s, i, c, _ = igl.signed_distance(np.asarray(P, 'f8'), np.asarray(V, 'f8'), np.asarray(F, np.int64), sign_type=kind)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    return s, c, fn[i]


def spread(V: np.ndarray, idx: np.ndarray, vec: np.ndarray, sigma: float, reach: float) -> np.ndarray:
    """Smooth displacement field on the vertices V from prescribed displacements vec at V[idx]:
    gaussian-weighted average of the sources, faded to zero at `reach` from the nearest source."""
    if len(idx) == 0:
        return np.zeros_like(V)
    S = V[idx]
    tree = cKDTree(S)
    near, _ = tree.query(V)
    out = np.zeros_like(V)
    live = np.where(near < reach)[0]
    k = min(64, len(S))
    d, j = tree.query(V[live], k=k)
    d = d.reshape(len(live), -1); j = j.reshape(len(live), -1)
    w = np.exp(-0.5 * (d / sigma) ** 2) + 1e-12
    avg = (w[..., None] * vec[j]).sum(1) / w.sum(1, keepdims=True)
    t = np.clip(near[live] / reach, 0, 1)
    out[live] = avg * (1 - t * t * (3 - 2 * t))[:, None]
    return out


def push_clear(V: np.ndarray, F: np.ndarray, other: tuple, gap: float, sigma: float = 0.006,
               reach: float = 0.025, iters: int = 12, region=None) -> np.ndarray:
    """Deform the closed mesh (V, F) smoothly so that it stays at least `gap` outside `other` (V2, F2)."""
    V = V.copy()
    Vo = np.asarray(other[0], 'f8')
    for _ in range(iters):
        s, _, n = signed(V, *other)
        bad = s < gap
        if region is not None:
            bad &= region(V)
        idx = list(np.where(bad)[0]); vec = list((gap + 0.0003 - s[bad])[:, None] * n[bad])
        # the other way round too: tips of the other mesh poking into this one (no vertex of ours inside it)
        so, c, no = signed(Vo, V, F)
        poke = so < gap
        if region is not None:
            poke &= region(Vo)
        if poke.any():
            j = cKDTree(V).query(c[poke])[1]
            idx += list(j); vec += list(-(gap + 0.0003 - so[poke])[:, None] * no[poke])
        if not idx:
            break
        V += spread(V, np.asarray(idx), np.asarray(vec), sigma, reach)
    return V


def skin_patch(skin: tuple, V: np.ndarray, pad: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    """The faces of the skin within `pad` of the box of V."""
    Vs, Fs = skin
    lo, hi = V.min(0) - pad, V.max(0) + pad
    keep = np.all((Vs[Fs].min(1) < hi) & (Vs[Fs].max(1) > lo), axis=1)
    return Vs, Fs[keep]


def slide_clear(V: np.ndarray, F: np.ndarray, prev: tuple, axis: np.ndarray, gap: float,
                limit: float = 0.008) -> np.ndarray:
    """Slide a bone rigidly along `axis` (away from `prev`) just enough to face `prev` across `gap`."""
    axis = axis / np.linalg.norm(axis)
    if (V.mean(0) - prev[0].mean(0)) @ axis < 0:
        axis = -axis

    def clear(t):
        W = V + t * axis
        return min(signed(W, *prev)[0].min(), signed(prev[0], W, F)[0].min())
    if clear(0.0) >= gap:
        return V
    lo, hi = 0.0, limit
    if clear(hi) < gap:
        return V + hi * axis
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if clear(mid) >= gap else (mid, hi)
    return V + hi * axis


def fit_between(V: np.ndarray, F: np.ndarray, prev: tuple, skin: tuple, gap: float = 0.0009,
                margin: float = 0.0008) -> np.ndarray:
    """Seat a phalanx after `prev` without bending it: slide it along its axis (<= 3 mm); while it still
    overlaps `prev`, shorten it along its axis (about its tip); while it leaves the skin, shorten it about its
    base (down to 85 %), then thin its section (down to 85 %): the bone keeps its length/thickness logic
    instead of shrinking as a whole. Only what is left (< ~1 mm) is cleared by a local deformation."""
    axis = own_axis(V, V.mean(0) - prev[0].mean(0))
    V = slide_clear(V, F, prev, axis, gap, limit=0.003)
    V = slide_close(V, F, prev, axis, gap + 0.0004)          # and not farther than ~1.3 mm either
    h = (V - V.mean(0)) @ axis
    tip, base = V[h > np.quantile(h, 0.97)].mean(0), V[h < np.quantile(h, 0.03)].mean(0)
    sk = skin_patch(skin, V, 0.01)

    def scale(W, origin, along, across):
        r = W - origin
        a = (r @ axis)[:, None] * axis
        return origin + along * a + across * (r - a)

    def overlap(W):
        return min(signed(W, *prev)[0].min(), signed(prev[0], W, F)[0].min()) < gap

    for _ in range(8):
        if not overlap(V):
            break
        V = scale(V, tip, 0.97, 1.0)
    for along, across in [(1.0, 0.97)] * 5 + [(0.97, 1.0)] * 5:
        if signed(V, *sk, patch=True)[0].max() <= -margin:
            break
        V = scale(V, base, along, across)
    V = slide_close(V, F, prev, axis, gap + 0.0004)          # shortening may have opened the joint again
    V = push_clear(V, F, prev, gap, sigma=0.003, reach=0.008)
    return keep_inside(V, skin, margin=margin, sigma=0.002, reach=0.006)


def slide_close(V: np.ndarray, F: np.ndarray, prev: tuple, axis: np.ndarray, gap: float,
                limit: float = 0.008) -> np.ndarray:
    """Slide a bone back along `axis` toward `prev` until the joint space is `gap` (never closer)."""
    axis = axis / np.linalg.norm(axis)
    if (V.mean(0) - prev[0].mean(0)) @ axis < 0:
        axis = -axis

    def clear(t):
        W = V - t * axis
        return min(signed(W, *prev)[0].min(), signed(prev[0], W, F)[0].min())
    if clear(0.0) <= gap:
        return V
    ts = np.linspace(0.0, limit, 17)
    cs = np.array([clear(t) for t in ts])
    if (cs > gap).all():                                   # never reaches the joint along this axis:
        k = int(np.argmin(cs))                             # just take the closest position
        return V - ts[k] * axis if cs[k] < cs[0] - 1e-5 else V
    i = int(np.argmax(cs <= gap))
    lo, hi = ts[i - 1], ts[i]
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if clear(mid) > gap else (lo, mid)
    return V - lo * axis


def keep_inside(V: np.ndarray, skin: tuple, margin: float = 0.001, sigma: float = 0.003,
                reach: float = 0.012, iters: int = 8) -> np.ndarray:
    """Pull the parts of a bone that reach the skin back under it by `margin` (smooth, local)."""
    V = V.copy()
    Vs, Fs = skin_patch(skin, V)
    if not len(Fs):
        return V
    for _ in range(iters):
        s, _, n = signed(V, Vs, Fs, patch=True)
        bad = s > -margin
        if not bad.any():
            break
        idx = np.where(bad)[0]
        V += spread(V, idx, -(s[idx] + margin + 0.0002)[:, None] * n[idx], sigma, reach)
    return V


def follow_field(points: np.ndarray, before: np.ndarray, after: np.ndarray, full: float = 0.003,
                 zero: float = 0.04) -> np.ndarray:
    """Displacement for soft tissue near a bone that moved from `before` to `after` (same vertices):
    the bone's own displacement (inverse-distance blend of the nearest bone vertices) at the surface,
    faded smoothly to zero `zero` metres away from it."""
    disp = after - before
    moving = np.linalg.norm(disp, axis=1) > 1e-6
    if not moving.any():
        return np.zeros_like(points)
    tree = cKDTree(before)
    d, j = tree.query(points, k=8)
    w = 1.0 / np.maximum(d, 1e-4) ** 2
    u = (w[..., None] * disp[j]).sum(1) / w.sum(1, keepdims=True)
    t = np.clip((d[:, 0] - full) / (zero - full), 0, 1)
    return u * (1 - t * t * (3 - 2 * t))[:, None]


# ---------------------------------------------------------------- toes

ORD = ('first', 'second', 'third', 'fourth', 'fifth')
REGISTERED = SOURCES / 'bonehub-female' / 'registered'
# Relative phalanx lengths of a toe (proximal, [middle,] distal), from the Z-Anatomy male phalanges.
TOE_SPLIT = {1: (36.2, 27.7), 2: (30.4, 16.5, 13.3), 3: (29.6, 16.8, 11.8), 4: (27.3, 14.1, 11.3), 5: (27.1, 9.0, 11.0)}


def phalanx_ids(d: int, s: str) -> list[str]:
    kinds = ('proximal', 'distal') if d == 1 else ('proximal', 'middle', 'distal')
    return [f'{k}-phalanx-of-{ORD[d - 1]}-finger-of-foot-{s}' for k in kinds]


def surface_param(V: np.ndarray, F: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Geodesic (edge-graph) distance of every vertex from the seed vertices."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    G = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    return dijkstra(G, directed=False, indices=seeds, min_only=True)


def implicit_mesh(fn, lo: np.ndarray, hi: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed surface {fn < 0} by marching cubes on a regular grid of step h."""
    import igl
    n = np.ceil((hi - lo) / h).astype(int) + 1
    g = [lo[k] + h * np.arange(n[k]) for k in range(3)]
    X, Y, Z = np.meshgrid(*g, indexing='ij')
    GV = np.c_[X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')]
    S = fn(GV)
    V, F, _ = igl.marching_cubes(S, GV, int(n[0]), int(n[1]), int(n[2]), 0.0)
    return V, F.astype(np.int64)


def split_toe(ctx: Ctx, d: int, s: str, gap: float = 0.0012, h: float = 0.00025) -> tuple[list, list]:
    """Cut BoneHub's one-piece toe d into its phalanges. The joints are spherical caps (convex head of the
    proximal bone, concave base of the next) with `gap` of joint space; the base of the proximal phalanx is
    hollowed to the metatarsal head with the same space."""
    z = np.load(REGISTERED / f'foot-phalanges-{d}-{s}.npz')
    V, F = weld(z['points'].astype('f8')[z['faces']].reshape(-1, 3), 1e-7)
    V, F = largest_component(V, F)
    F = orient_outward(V, F)
    Vm, Fm = ctx_mesh(ctx, [f'{ORD[d - 1]}-metatarsal-bone-{s}'])
    dm = signed(V, Vm, Fm)[0]
    seeds = np.where(dm < dm.min() + 0.002)[0]
    tg = surface_param(V, F, seeds)
    # centre line: centroids of geodesic bands, then arc length along it
    edges = np.linspace(0, tg.max(), 24)
    C = np.array([V[(tg >= edges[i]) & (tg <= edges[i + 1])].mean(0) for i in range(len(edges) - 1)])
    for _ in range(3):
        C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]

    def param(X):
        """Arc-length parameter of the closest point of the centre line."""
        A, B = C[:-1], C[1:]
        AB = B - A
        best = np.full(len(X), np.inf); out = np.zeros(len(X))
        for i in range(len(A)):
            u = np.clip(((X - A[i]) @ AB[i]) / (AB[i] @ AB[i]), 0, 1)
            dd = np.linalg.norm(X - (A[i] + u[:, None] * AB[i]), axis=1)
            m = dd < best
            best[m] = dd[m]; out[m] = arc[i] + u[m] * seg[i]
        return out

    def at(tt):
        i = int(np.clip(np.searchsorted(arc, tt) - 1, 0, len(seg) - 1))
        u = (tt - arc[i]) / seg[i]
        return C[i] + u * (C[i + 1] - C[i]), (C[i + 1] - C[i]) / seg[i]
    T = arc[-1]
    lengths = np.array(TOE_SPLIT[d]); cuts = T * np.cumsum(lengths)[:-1] / lengths.sum()
    tv = param(V)
    joints = []
    for tc in cuts:
        c, tan = at(tc)
        ring = V[np.abs(tv - tc) < 0.0015]
        half = np.median(np.linalg.norm((ring - c) - np.outer((ring - c) @ tan, tan), axis=1))
        r = 1.4 * half
        joints.append((tc, c - r * tan, r))
    win = 0.45 * float(np.min(np.diff(np.r_[0, cuts, T])))

    def piece_fn(k):
        def fn(X):
            out = signed(X, V, F)[0]
            tx = param(X)
            if k == 0:
                out = np.maximum(out, -(signed(X, Vm, Fm)[0] - gap))
            for j, (tc, o, r) in enumerate(joints):
                phi = np.linalg.norm(X - o, axis=1) - r            # < 0: proximal side of joint j
                phi = np.where(tx < tc - win, np.minimum(phi, -0.002), np.where(tx > tc + win, np.maximum(phi, 0.002), phi))
                if j == k - 1:
                    out = np.maximum(out, -phi + gap / 2)
                elif j == k:
                    out = np.maximum(out, phi + gap / 2)
            return out
        return fn
    pieces = []
    lo, hi = V.min(0) - 0.001, V.max(0) + 0.001
    for k in range(len(lengths)):
        Vp, Fp = implicit_mesh(piece_fn(k), lo, hi, h)
        Vp, Fp = weld(Vp[Fp].reshape(-1, 3), 1e-9)
        Vp, Fp = largest_component(Vp, Fp)
        Vp = taubin(Vp, Fp, iters=12)
        pieces.append(decimate_closed(Vp, Fp, (700, 600)[k] if d == 1 else (500, 360, 360)[k]))
    ends = np.r_[0.0, cuts, T]
    axes = []
    for k in range(len(lengths)):
        a = at(min(ends[k + 1], T - 1e-6))[0] - at(ends[k])[0]
        axes.append(a / np.linalg.norm(a))
    return pieces, axes


def smooth_male(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Z-Anatomy phalanges are ~150 faceted triangles: loop-subdivide twice, relax, decimate to `target`."""
    import igl
    V, F = weld(V[F].reshape(-1, 3), 1e-5)              # (one has two vertices 10 um apart: a pinch)
    V, F = largest_component(V, F)
    F = orient_outward(V, F)
    V, F = igl.loop(V, F.astype(np.int64), 2)
    V = taubin(V, F, iters=6)
    return decimate_closed(V, F, target)


def male_bone(male: Ctx, sid: str) -> tuple[np.ndarray, np.ndarray]:
    """A male bone as a closed mesh; if it is not closed (one Z-Anatomy phalanx has a pinched edge), its
    mirror twin from the other side is used instead."""
    V, F = weld(male.soup(sid), 1e-7)
    if open_edges(V, F) == (0, 0):
        return V, F
    twin = sid[:-1] + ('r' if sid.endswith('l') else 'l')
    V, F = weld(male.soup(twin) * np.array([-1.0, 1.0, 1.0]), 1e-7)
    ctr = male.soup(sid).mean(0) - male.soup(twin).mean(0) * np.array([-1.0, 1.0, 1.0])
    return V + ctr, F[:, ::-1]


def frame(axis: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Columns u (along the bone, distal), v (= w x u), w (dorsal)."""
    u = axis / np.linalg.norm(axis)
    w = np.asarray(up, 'f8') - (np.asarray(up, 'f8') @ u) * u
    w /= np.linalg.norm(w)
    return np.c_[u, np.cross(w, u), w]


def own_axis(P: np.ndarray, fallback: np.ndarray, ratio: float = 1.35) -> np.ndarray:
    """The long axis of a bone if it is clearly elongated, else `fallback`; pointing like `fallback`."""
    c = P.mean(0)
    _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
    a = vt[0] if sv[0] / sv[1] > ratio else fallback / np.linalg.norm(fallback)
    return a if a @ fallback >= 0 else -a


def extents(P: np.ndarray, R: np.ndarray, lo: float = 1.0, hi: float = 99.0):
    q = P @ R
    a, b = np.percentile(q, lo, axis=0), np.percentile(q, hi, axis=0)
    return R @ ((a + b) / 2), b - a


def male_phalanges(male: Ctx, mctx_ids: list, mt_id: str):
    """Smoothed male phalanges of one ray + the ray's frame (straight male toe)."""
    meshes = []
    for k, sid in enumerate(mctx_ids):
        V, F = male_bone(male, sid)
        meshes.append(smooth_male(V, F, 800 if 'first-finger' in sid else (620, 480, 480)[k]))
    allp = np.concatenate([m[0] for m in meshes])
    c = allp.mean(0)
    axis = np.linalg.svd(allp - c)[2][0]
    if (allp.mean(0) - male.soup(mt_id).mean(0)) @ axis < 0:
        axis = -axis
    return meshes, frame(axis)


def place_phalanges(male: Ctx, d: int, s: str, targets: list, axes: list, width_scale: float = 0.85,
                    length_scale: float = 0.88):
    """Each Z-Anatomy male phalanx of toe d, smoothed, placed on its BoneHub segment: rigid onto the segment's
    axis (dorsum up) + anisotropic scale (length along the segment, width / height from its section).
    Returns the new meshes and the affine maps (A, b): x_female = A x_male + b."""
    ids = phalanx_ids(d, s)
    meshes, Rray = male_phalanges(male, ids, f'{ORD[d - 1]}-metatarsal-bone-{s}')
    out, maps = [], []
    for (Vm, Fm), (Vt, Ft), ax in zip(meshes, targets, axes):
        Rf = frame(own_axis(Vt, ax))
        Rm = frame(own_axis(Vm, Rray[:, 0]))
        cm, em = extents(Vm, Rm)
        cf, ef = extents(Vt, Rf)
        scale = ef / em
        scale[0] *= length_scale        # leave room for the head sitting in the next base (joint space ~1 mm)
        # keep the male bone's proportions (BoneHub's blurred toe sections would make boxes): the section scale
        # follows the BoneHub one only within +-20 % of the length scale
        sec = width_scale * float(np.sqrt(scale[1] * scale[2]))
        scale[1:] = np.clip(sec, 0.85 * scale[0], 1.0 * scale[0])
        A = Rf @ np.diag(scale) @ Rm.T
        b = cf - A @ cm
        out.append((Vm @ A.T + b, Fm))
        maps.append((A, b))
    return out, maps


# ---------------------------------------------------------------- the bones

def load_big_bone(ctx: Ctx, sid: str, spec) -> tuple[np.ndarray, np.ndarray]:
    path, targets, n_faces = spec
    V, F = load_stl(STL / (path + '.stl'))
    V = stl_atlas_axes(V)
    Va, Fa = ctx_mesh(ctx, targets)
    R, t = fit_rigid(sample_surface(V, F, 20000, 1), sample_surface(Va, Fa, 40000, 2))
    V = V @ R.T + t
    return clean_closed(V, F, n_faces)


FOOT_BONES = ('talus', 'calcaneus', 'navicular-bone', 'cuboid-bone', 'medial-cuneiform-bone',
              'intermediate-cuneiform-bone', 'lateral-cuneiform-bone')


def tibia_clear_talus(V: np.ndarray, F: np.ndarray, talus: tuple, gap: float = 0.0015) -> np.ndarray:
    """The BoneHub tibia is a few mm longer than the space HRA leaves between the femur and the (BoneHub,
    skin-fitted) talus: shorten it along its axis about the tibial plateau until the plafond clears the
    talar trochlea by `gap`, then clear what is left (medial malleolus) locally."""
    c = V.mean(0)
    ax = np.linalg.svd(V - c)[2][0]
    ax = ax if ax[1] > 0 else -ax
    h = (V - c) @ ax
    top = V[h > h.max() - 0.01].mean(0)
    need = gap + 0.0005 - signed(talus[0], V, F)[0].min()
    length = ((top - V) @ ax).max()
    k = 1 - max(0.0, need) / length
    rel = V - top
    along = rel @ ax
    V = top + rel + ((k - 1) * along)[:, None] * ax
    ytop = talus[0][:, 1].max()
    return push_clear(V, F, talus, gap, sigma=0.004, reach=0.02, region=lambda X: X[:, 1] < ytop + 0.03)


def seat_fibula(V: np.ndarray, F: np.ndarray, talus: tuple, calcaneus: tuple, tibia: tuple) -> np.ndarray:
    """Turn the fibula about its head (plus a small slide) so that the lateral malleolus faces the talus
    across ~2 mm, without touching the tibia or the calcaneus. HRA leaves it 7-8 mm away and behind."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    head = V[V[:, 1] > V[:, 1].max() - 0.012].mean(0)
    low = V[V[:, 1] < V[:, 1].min() + 0.06][::2]
    whole = V[::6]

    def move(x, P):
        return (P - head) @ Rotation.from_rotvec(x[:3]).as_matrix().T + head + x[3:]

    def energy(x):
        Q = move(x, low)
        dt = signed(Q, *talus)[0]; dc = signed(Q, *calcaneus)[0]; db = signed(move(x, whole), *tibia)[0]
        near = np.sort(dt)[:30]
        e = 1e7 * (np.sum(np.maximum(0, 0.0015 - dt) ** 2) + np.sum(np.maximum(0, 0.0015 - dc) ** 2)
                   + np.sum(np.maximum(0, 0.001 - db) ** 2))
        return e + 1e6 * np.mean((near - 0.0025) ** 2) + 30 * np.sum(x[:3] ** 2) + 1e4 * np.sum(x[3:] ** 2)
    x = minimize(energy, np.zeros(6), method='Powell', options={'maxiter': 3000, 'xtol': 1e-5, 'ftol': 1e-10}).x
    return move(x, V)


def close_symphysis(L: tuple, R: tuple, gap: float = 0.0035) -> tuple[np.ndarray, np.ndarray]:
    """Each hip bone fitted on its own leaves 9 mm between the symphyseal faces (HRA's pubes overlapped):
    bend the pubic bodies toward the midline (smooth field, zero 4.5 cm away) to leave `gap` for the disc."""
    VL, FL = L; VR, FR = R
    for _ in range(6):
        sl = signed(VL, VR, FR)[0]; sr = signed(VR, VL, FL)[0]
        now = min(sl.min(), sr.min())
        if now < gap + 0.0003:
            break
        il = np.where(sl < now + 0.003)[0]; ir = np.where(sr < now + 0.003)[0]
        step = (now - gap) / 2
        VL = VL + spread(VL, il, np.tile([-step, 0, 0], (len(il), 1)), 0.008, 0.045)
        VR = VR + spread(VR, ir, np.tile([step, 0, 0], (len(ir), 1)), 0.008, 0.045)
    return VL, VR


def seat_sesamoids(ctx: Ctx, sid: str, mt1: tuple, skin: tuple, gap: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """The two hallux sesamoids (one row) sat 3-4 mm inside the first metatarsal head. Slide each one out of
    the head (along its normal) but keep it under the plantar skin; where the room between head and skin is
    too small for the Z-Anatomy sesamoid, shrink it a little about its centre."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    V, F = weld(ctx.soup(sid), 1e-7)
    n = len(V)
    A = sp.coo_matrix((np.ones(F.size), (F.ravel(), np.roll(F, 1, axis=1).ravel())), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    V = V.copy()
    sk = skin_patch(skin, V)
    for c in np.unique(lab):
        m = lab == c
        for _ in range(60):
            s, _, nm = signed(V[m], *mt1)
            k, _, ns = signed(V[m], *sk, patch=True)
            ok_mt, ok_skin = s.min() >= gap * 0.9, k.max() <= -gap * 0.9
            if ok_mt and ok_skin:
                break
            step = np.zeros(3)
            if not ok_mt:
                i = np.argmin(s); step += (gap - s[i]) * nm[i]
            if not ok_skin:
                i = np.argmax(k); step += -(k[i] + gap) * ns[i]
            if not ok_mt and not ok_skin:
                ctr = V[m].mean(0); V[m] = ctr + 0.92 * (V[m] - ctr)
            V[m] += 0.6 * step
    return V, F


def tuck_soft_tissue(ctx: Ctx, bones: dict, current: dict, margin: float = 0.0003) -> dict:
    """Small structures fitted on the old toe bones (capsules, digital ligaments, vessels, nerves) that now
    end up inside the new phalanges / sesamoids: push the buried vertices just outside, smoothly."""
    if not bones:
        return {}
    meshes = [(V, F, V.min(0) - 0.003, V.max(0) + 0.003) for V, F in bones.values()]
    lo = np.min([m[2] for m in meshes], axis=0); hi = np.max([m[3] for m in meshes], axis=0)
    out = {}
    for r in ctx.cat['structures']:
        if not r.get('count') or r.get('system') in SOFT_SKIP_SYSTEMS:
            continue
        P = np.asarray(current[r['id']][0], 'f8') if r['id'] in current else ctx.soup(r['id'])
        if not (np.all(P.max(0) > lo) and np.all(P.min(0) < hi)):
            continue
        W, inv = np.unique(np.round(P / 1e-7).astype(np.int64), axis=0, return_inverse=True)
        W = np.zeros((len(W), 3)); np.add.at(W, inv.ravel(), P); W /= np.bincount(inv.ravel())[:, None]
        U = W.copy()
        for _ in range(4):
            idx, vec = [], []
            for V, F, a, b in meshes:
                m = np.where(np.all((U > a) & (U < b), axis=1))[0]
                if not len(m):
                    continue
                s, _, nrm = signed(U[m], V, F)
                bad = s < margin
                idx.append(m[bad]); vec.append((margin + 0.0001 - s[bad])[:, None] * nrm[bad])
            idx = np.concatenate(idx) if idx else np.zeros(0, int)
            if not len(idx):
                break
            U += spread(U, idx, np.concatenate(vec), 0.0015, 0.004)
        if np.linalg.norm(U - W, axis=1).max() > 1e-5:
            nrm = current[r['id']][1] if r['id'] in current else ctx.normals(r['id'])
            out[r['id']] = (U[inv.ravel()], nrm)
    return out


# ---------------------------------------------------------------- soft tissue rebuilt in round 2

def smooth_curve(y: np.ndarray, X: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of samples X(y) along y (rows of X), edges preserved by normalisation."""
    W = np.exp(-0.5 * ((y[:, None] - y[None, :]) / sigma) ** 2)
    return (W @ X) / W.sum(1, keepdims=True)


def calcaneal_tendon(calc: tuple, soleus: np.ndarray, gastro: np.ndarray, skin: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Achilles tendon: wide thin aponeurosis at the gastrocnemius ends, narrowing to ~1.4 cm x 5.6 mm 4 cm
    above the calcaneus, flaring a little onto the lower half of the posterior face of the calcaneal
    tuberosity; along the posterior midline of the leg, behind the soleus and under the skin."""
    from scipy.interpolate import PchipInterpolator
    Vc, Fc = calc
    post = Vc[Vc[:, 2] < Vc[:, 2].min() + 0.006]
    y0, y1 = post[:, 1].min(), post[:, 1].max()
    y_ins = y0 + 0.3 * (y1 - y0)                            # lower half of the posterior face
    band = post[np.abs(post[:, 1] - y_ins) < 0.003]
    x_ins, z_face = band[:, 0].mean(), band[:, 2].min()
    y_top = gastro[:, 1].min() + 0.012
    ys = np.arange(y_ins, y_top + 1e-9, 0.004)
    knots = np.array([y_ins, y_ins + 0.015, y_ins + 0.04, y_ins + 0.09, y_top - 0.06, y_top])
    knots = np.maximum.accumulate(np.clip(knots, y_ins, y_top) + np.arange(6) * 1e-6)
    half_w = PchipInterpolator(knots, [0.011, 0.0085, 0.0068, 0.0078, 0.0130, 0.0200])(ys)
    half_t = PchipInterpolator(knots, [0.0022, 0.0026, 0.0028, 0.0026, 0.0018, 0.0012])(ys)
    Vs, Fs = skin_patch(skin, np.array([[x_ins - 0.07, y_ins - 0.02, z_face - 0.08], [x_ins + 0.07, y_top + 0.02, z_face + 0.16]]), 0.0)
    sk = Vs[np.unique(Fs)]
    zb, zf, xs = np.zeros(len(ys)), np.full(len(ys), np.inf), np.zeros(len(ys))
    for i, (y, th) in enumerate(zip(ys, half_t)):
        ring = sk[np.abs(sk[:, 1] - y) < 0.003]
        ring = ring[np.abs(ring[:, 0] - x_ins) < 0.05]
        cx = 0.5 * (ring[:, 0].min() + ring[:, 0].max())
        back = ring[np.abs(ring[:, 0] - cx) < 0.012]
        z_skin = back[:, 2].min() if len(back) else ring[:, 2].min()
        so = soleus[np.abs(soleus[:, 1] - y) < 0.004]
        so = so[np.abs(so[:, 0] - cx) < 0.02]
        zf[i] = so[:, 2].min() - th + 0.0015 if len(so) else np.inf   # behind the soleus (1.5 mm of fusion)
        zb[i] = z_skin + th + 0.0025                                   # under the skin
        xs[i] = cx
    # as straight as the skin and the soleus allow: the line from the insertion to the top, bent only
    # where it would leave the skin or sink into the soleus
    z0 = z_face - half_t[0] * 0.7
    # the tendon lies on the back of the soleus (where the muscle is) and runs straight from where the soleus
    # ends to the insertion; never out of the skin
    have = np.isfinite(zf)
    j = int(np.argmax(have)) if have.any() else len(ys) - 1
    z = np.where(have, zf, np.nan)
    z[:j + 1] = z0 + (ys[:j + 1] - ys[0]) / max(ys[j] - ys[0], 1e-6) * ((zf[j] if have.any() else zb[-1]) - z0)
    z = np.where(np.isnan(z), zb, z)
    z = np.maximum(z, zb)
    xl = x_ins + (ys - ys[0]) / (ys[-1] - ys[0]) * (xs[-1] - x_ins)
    C = np.c_[xl, ys, z]
    C[:, [0, 2]] = smooth_curve(ys, C[:, [0, 2]], 0.018)
    C[0] = (x_ins, y_ins, z_face - half_t[0] * 0.7)
    return loft(C, half_w, half_t, up=np.array([0.0, 0.0, -1.0]))


def loft(C: np.ndarray, half_w: np.ndarray, half_t: np.ndarray, up: np.ndarray, sides: int = 18):
    """Closed elliptical tube along C (widths along the binormal, thicknesses along `up`), capped."""
    tang = np.gradient(C, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    w = up[None, :] - (tang @ up)[:, None] * tang; w /= np.linalg.norm(w, axis=1, keepdims=True)
    b = np.cross(tang, w)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    R = C[:, None, :] + half_w[:, None, None] * np.cos(ang)[None, :, None] * b[:, None, :] \
        + half_t[:, None, None] * np.sin(ang)[None, :, None] * w[:, None, :]
    V = np.r_[R.reshape(-1, 3), C[:1], C[-1:]]
    n, F = len(C), []
    for i in range(n - 1):
        for j in range(sides):
            a, bb, c, d = i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j
            F += [(a, bb, c), (a, c, d)]
    c0, c1 = len(V) - 2, len(V) - 1
    for j in range(sides):
        F += [(c0, (j + 1) % sides, j), (c1, (n - 1) * sides + j, (n - 1) * sides + (j + 1) % sides)]
    F = np.array(F)
    return V, orient_outward(V, F)


def interosseous_membrane(tib: tuple, fib: tuple, y_top_tib: float, y_top_fib: float, y_bot: float,
                          rows: int = 70, cols: int = 9, thick: float = 0.0008):
    """A thin smooth lamina between the interosseous borders of tibia and fibula (closed slab, `thick`)."""
    Vt, Vf = tib[0], fib[0]
    ys = np.linspace(y_bot, max(y_top_tib, y_top_fib), 90)
    BT, BF = [], []
    for y in ys:
        st = Vt[np.abs(Vt[:, 1] - y) < 0.002]; sf = Vf[np.abs(Vf[:, 1] - y) < 0.002]
        d, j = cKDTree(sf).query(st)
        i = int(np.argmin(d))
        BT.append(st[i]); BF.append(sf[j[i]])
    BT = smooth_curve(ys, np.array(BT), 0.01); BF = smooth_curve(ys, np.array(BF), 0.01)
    span = BF - BT; span /= np.linalg.norm(span, axis=1, keepdims=True)
    BT = BT - 0.0006 * span; BF = BF + 0.0006 * span           # anchored 0.6 mm into each border

    def border(B, y):
        return np.array([np.interp(y, ys, B[:, k]) for k in range(3)])
    G = np.zeros((rows, cols, 3))
    for jv, v in enumerate(np.linspace(0, 1, cols)):
        top = (1 - v) * y_top_tib + v * y_top_fib
        for it, t in enumerate(np.linspace(0, 1, rows)):
            y = y_bot + t * (top - y_bot)
            G[it, jv] = (1 - v) * border(BT, y) + v * border(BF, y)
    du = np.gradient(G, axis=0); dv = np.gradient(G, axis=1)
    N = np.cross(du, dv); N /= np.linalg.norm(N, axis=2, keepdims=True)
    A, B = G + N * thick / 2, G - N * thick / 2
    V = np.r_[A.reshape(-1, 3), B.reshape(-1, 3)]
    idx = np.arange(rows * cols).reshape(rows, cols); off = rows * cols
    F = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a, b, c, d = idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]
            F += [(a, b, c), (a, c, d), (off + a, off + c, off + b), (off + a, off + d, off + c)]
    loop = list(idx[0, :]) + list(idx[1:, -1]) + list(idx[-1, -2::-1]) + list(idx[-2:0:-1, 0])
    for k in range(len(loop)):
        p, q = loop[k], loop[(k + 1) % len(loop)]
        F += [(p, off + q, q), (p, off + p, off + q)]
    F = np.array(F)
    return V, orient_outward(V, F)


def interpubic_disc(L: tuple, R: tuple, reach: float = 0.003, h: float = 0.0003):
    """The fibrocartilaginous disc filling the space between the two symphyseal faces: the points outside
    both hip bones whose distances to them add up to at most (gap + reach), slightly sunk into each face."""
    VL, FL = L; VR, FR = R
    sl = signed(VL, VR, FR)[0]; sr = signed(VR, VL, FL)[0]
    gap = min(sl.min(), sr.min())
    seeds = np.r_[VL[sl < gap + reach + 0.002], VR[sr < gap + reach + 0.002]]
    lo, hi = seeds.min(0) - 0.003, seeds.max(0) + 0.003

    i, j = np.argmin(sl), np.argmin(sr)
    mid = 0.5 * (VL[i] + VR[j]); nrm = (VL[i] - VR[j]) / np.linalg.norm(VL[i] - VR[j])

    def fn(X):
        a = signed(X, VL, FL)[0]; b = signed(X, VR, FR)[0]
        slab = np.abs((X - mid) @ nrm) - (gap / 2 + 0.0008)
        return np.maximum.reduce([a + b - (gap + reach), -(a + 0.0004), -(b + 0.0004), slab])
    V, F = implicit_mesh(fn, lo, hi, h)
    V, F = weld(V[F].reshape(-1, 3), 1e-9)
    V, F = largest_component(V, F)
    V = taubin(V, F, iters=6)
    return decimate_closed(V, orient_outward(V, F), 600)


def pubic_symphysis(male: Ctx, hips: tuple, disc: np.ndarray, sid: str = 'pubic-symphysis') -> np.ndarray:
    """The Z-Anatomy symphysis (the ligaments wrapping the joint) was stretched to 6 cm and sat 1-2 cm off the
    joint: carry the male one over with the male->female bony-pelvis similarity, centred on the new disc."""
    from asset_patch import icp
    Pm = np.r_[male.soup('hip-bone-l'), male.soup('hip-bone-r')]
    Pf = np.r_[hips[0][0], hips[1][0]]
    rng = np.random.default_rng(3)
    src = Pm[rng.choice(len(Pm), min(len(Pm), 20000), replace=False)]
    dst = Pf[rng.choice(len(Pf), min(len(Pf), 30000), replace=False)]
    sc, R, t, _ = icp(src, dst, iters=80, scale=True, trim=0.9, init=(1.0, np.eye(3), dst.mean(0) - src.mean(0)))
    S = sc * male.soup(sid) @ R.T + t
    D = sc * male.soup('interpubic-disc') @ R.T + t
    return S + (disc.mean(0) - D.mean(0))


def push_out_of(P: np.ndarray, bone: tuple, toward, margin: float = 0.0006, sigma: float = 0.006,
                reach: float = 0.025, iters: int = 4) -> np.ndarray:
    """Soft tissue (welded vertices P) buried in a bone: each buried vertex leaves the bone toward
    `toward(x)` (unit directions) unless the nearest-surface way out is much shorter; the displacements
    are spread smoothly over the structure so it is not torn from its attachments."""
    V, F = bone
    P = P.copy()
    lo, hi = V.min(0) - 0.002, V.max(0) + 0.002
    for _ in range(iters):
        live = np.where(np.all((P > lo) & (P < hi), axis=1))[0]
        if not len(live):
            break
        s, _, n = signed(P[live], V, F)
        bad = s < margin
        if not bad.any():
            break
        idx = live[bad]; X = P[idx]
        if toward is None:                                   # straight out through the nearest surface
            P += spread(P, idx, (margin + 0.0002 - s[bad])[:, None] * n[bad], sigma, reach)
            continue
        d = toward(X)
        steps = np.arange(1, 61) * 0.0005
        best = np.full(len(X), np.nan)
        todo = np.ones(len(X), bool)
        for st in steps:
            if not todo.any():
                break
            q = X[todo] + st * d[todo]
            ok = signed(q, V, F)[0] >= margin
            k = np.where(todo)[0][ok]
            best[k] = st; todo[k] = False
        vec = np.where(np.isnan(best)[:, None], (margin + 0.0002 - s[bad])[:, None] * n[bad], 0)
        short = (margin + 0.0002 - s[bad])
        use_dir = ~np.isnan(best) & (best < 2 * short + 0.003)
        vec[use_dir] = (best[use_dir] + 0.0002)[:, None] * d[use_dir]
        alt = ~np.isnan(best) & ~use_dir
        vec[alt] = short[alt][:, None] * n[bad][alt]
        P += spread(P, idx, vec, sigma, reach)
    return P


TOE_SOFT = ('articular-capsule-of-interphalangeal-joint-of-great-toe', 'articular-capsules-of-distal-interphalangeal-joints-of-foot',
            'articular-capsules-of-metatarsophalangeal-joints', 'articular-capsules-of-proximal-interphalangeal-joints-of-foot',
            'collateral-interphalangeal-ligaments-of-foot', 'collateral-metatarsophalangeal-ligaments',
            'plantar-interphalangeal-ligaments', 'plantar-metatarsophalangeal-ligaments',
            'deep-transverse-metatarsal-ligament', 'intersesamoid-ligament')


def bone_affine(Pm: np.ndarray, Pf: np.ndarray, ray_m: np.ndarray, ray_f: np.ndarray):
    """Affine map male bone -> female bone from their frames and extents (as for the phalanges)."""
    Rm = frame(own_axis(Pm, ray_m)); Rf = frame(own_axis(Pf, ray_f))
    cm, em = extents(Pm, Rm); cf, ef = extents(Pf, Rf)
    A = Rf @ np.diag(ef / em) @ Rm.T
    return A, cf - A @ cm


def transfer_toe_soft(male: Ctx, s: str, maps: dict, female_bones: dict) -> dict:
    """Capsules and ligaments of the toes, rebuilt from the male ones: each vertex is carried by the affine
    maps (male bone -> female bone) of the two male bones nearest to it, blended by inverse distance."""
    bones = {}
    for d in range(1, 6):
        mt = f'{ORD[d - 1]}-metatarsal-bone-{s}'
        Pm, Pf = male.soup(mt), female_bones[mt][0]
        ray_m = male.soup(phalanx_ids(d, s)[0]).mean(0) - Pm.mean(0)
        ray_f = female_bones[phalanx_ids(d, s)[0]][0].mean(0) - Pf.mean(0)
        bones[mt] = (Pm, *bone_affine(Pm, Pf, ray_m, ray_f))
        for sid in phalanx_ids(d, s):
            bones[sid] = (male.soup(sid), *maps[sid])
    ses = f'sesamoid-bones-of-foot-{s}'
    A1, b1 = bones[f'first-metatarsal-bone-{s}'][1:]
    Pm = male.soup(ses)
    bones[ses] = (Pm, A1, female_bones[ses][0].mean(0) - A1 @ Pm.mean(0))
    names = list(bones)
    trees = [cKDTree(bones[k][0]) for k in names]
    out = {}
    for base in TOE_SOFT:
        sid = f'{base}-{s}'
        if sid not in male.by_id:
            continue
        X = male.soup(sid)
        D = np.stack([t.query(X)[0] for t in trees], axis=1)
        order = np.argsort(D, axis=1)[:, :2]
        Y = np.zeros_like(X); W = np.zeros(len(X))
        for k in range(2):
            j = order[:, k]
            w = 1.0 / (D[np.arange(len(X)), j] + 0.0005) ** 2
            for bi in np.unique(j):
                m = j == bi
                _, A, b = bones[names[bi]]
                Y[m] += w[m, None] * (X[m] @ A.T + b); W[m] += w[m]
        Y /= W[:, None]
        V, F = weld(Y, 1e-7)
        out[sid] = to_soup(V, F, crease_deg=70)
    return out


def anterior_tibial_crossing(artery: np.ndarray, tib: tuple, fib: tuple) -> float:
    """Height at which the anterior tibial artery passes forward between tibia and fibula (over the upper
    margin of the interosseous membrane)."""
    best, y_best = np.inf, -0.44
    for y in np.arange(artery[:, 1].max(), artery[:, 1].max() - 0.06, -0.002):
        a = artery[np.abs(artery[:, 1] - y) < 0.002]
        st = tib[0][np.abs(tib[0][:, 1] - y) < 0.002]; sf = fib[0][np.abs(fib[0][:, 1] - y) < 0.002]
        if not (len(a) and len(st) and len(sf)):
            continue
        d, j = cKDTree(sf).query(st); i = int(np.argmin(d))
        p, q = st[i], sf[j[i]]
        u = q - p; u /= np.linalg.norm(u)
        c = a.mean(0)
        off = np.linalg.norm((c - p) - ((c - p) @ u) * u)          # distance of the artery from the tib-fib line
        if off < best:
            best, y_best = off, y
    return float(y_best)


def free_pelvic_muscles(ctx: Ctx, current, L: tuple, R: tuple) -> dict:
    """Obturator internus toward the pelvic cavity (it lies on the pelvic face of the obturator membrane,
    its tendon leaves through the lesser sciatic notch: those parts are outside the bone and stay), then out
    of obturator externus; iliacus forward-medially into the iliac fossa, then laterally out of psoas."""
    out = {}
    xm = 0.5 * (L[0][:, 0].min() + R[0][:, 0].max())
    for s, B in (('l', L), ('r', R)):
        sg = 1.0 if s == 'l' else -1.0
        cz = B[0][:, 2].mean()

        def med(X, cz=cz):
            d = np.c_[xm - X[:, 0], np.zeros(len(X)), (cz + 0.01) - X[:, 2]]
            return d / np.linalg.norm(d, axis=1, keepdims=True)

        def antmed(X, sg=sg):
            d = np.tile([-0.5 * sg, 0.0, 1.0], (len(X), 1)); return d / np.linalg.norm(d, axis=1, keepdims=True)

        def antlat(X, sg=sg):
            d = np.tile([0.6 * sg, 0.0, 1.0], (len(X), 1)); return d / np.linalg.norm(d, axis=1, keepdims=True)
        for sid, way, other, away in ((f'obturator-internus-{s}', med, f'obturator-externus-{s}', med),
                                      (f'iliacus-{s}', antmed, f'psoas-major-{s}', antlat)):
            P = current(sid)
            W, inv = np.unique(np.round(P / 1e-7).astype(np.int64), axis=0, return_inverse=True)
            W = np.zeros((len(W), 3)); np.add.at(W, inv.ravel(), P); W /= np.bincount(inv.ravel())[:, None]
            W = push_out_of(W, B, way, iters=6)
            W = push_out_of(W, ctx_mesh(ctx, [other]), away, iters=4, sigma=0.005, reach=0.02)
            W = push_out_of(W, B, way, iters=3)
            out[sid] = (W[inv.ravel()], ctx.normals(sid))
    return out


# ---------------------------------------------------------------- round 3: tendons of the leg muscles

LEG_TENDONS = {   # female (Andreassen) muscle -> male (Z-Anatomy) muscle that has the tendon
    'tibialis-anterior': 'tibialis-anterior-muscle', 'extensor-hallucis-longus': 'extensor-hallucis-longus',
    'extensor-digitorum-longus': 'extensor-digitorum-longus', 'fibularis-longus': 'fibularis-longus-muscle',
    'tibialis-posterior': 'tibialis-posterior-muscle', 'flexor-digitorum-longus': 'flexor-digitorum-longus',
    'flexor-hallucis-longus': 'flexor-hallucis-longus', 'plantaris': 'plantaris-muscle',
}
FOOT_SKELETON = ('tibia', 'fibula', 'talus', 'calcaneus', 'navicular-bone', 'cuboid-bone', 'medial-cuneiform-bone',
                 'intermediate-cuneiform-bone', 'lateral-cuneiform-bone')


def similarity_map(Pm: np.ndarray, Pf: np.ndarray, init=None, seed: int = 0):
    """Similarity (as an affine A, b) taking male bone points onto the female bone (trimmed ICP)."""
    from asset_patch import icp
    rng = np.random.default_rng(seed)
    src = Pm[rng.choice(len(Pm), min(len(Pm), 6000), replace=False)]
    dst = Pf[rng.choice(len(Pf), min(len(Pf), 12000), replace=False)]
    if init is None:
        init = (1.0, np.eye(3), dst.mean(0) - src.mean(0))
    sc, R, t, _ = icp(src, dst, iters=60, scale=True, trim=0.9, init=init)
    return sc * R, t


def leg_bone_maps(male: Ctx, female_bone, s: str, phalanx_maps: dict) -> dict:
    """male bone id -> (male points, A, b) for the leg and foot skeleton of side s."""
    names = [f'{b}-{s}' for b in FOOT_SKELETON] + [f'{ORD[d - 1]}-metatarsal-bone-{s}' for d in range(1, 6)]
    Pm_all = np.concatenate([male.soup(n) for n in names[2:]])
    Pf_all = np.concatenate([female_bone(n) for n in names[2:]])
    A0, b0 = similarity_map(Pm_all, Pf_all)                       # the whole foot first
    sc0 = np.cbrt(np.linalg.det(A0))
    out = {}
    for k, n in enumerate(names):
        Pm, Pf = male.soup(n), female_bone(n)
        init = (sc0, A0 / sc0, b0) if k >= 2 else None
        if k < 2:                                                   # tibia / fibula: from their own centroids
            init = (sc0, A0 / sc0, Pf.mean(0) - sc0 * (A0 / sc0) @ Pm.mean(0))
        A, b = similarity_map(Pm, Pf, init, seed=k)
        out[n] = (Pm, A, b)
    for sid, (A, b) in phalanx_maps.items():
        out[sid] = (male.soup(sid), A, b)
    return out


def carry(X: np.ndarray, bones: dict, eps: float = 0.002) -> np.ndarray:
    """Male points carried into the female body by the maps of their two nearest male bones."""
    names = list(bones)
    D = np.stack([cKDTree(bones[k][0]).query(X)[0] for k in names], axis=1)
    order = np.argsort(D, axis=1)[:, :2]
    Y = np.zeros_like(X); W = np.zeros(len(X))
    for k in range(2):
        j = order[:, k]
        w = 1.0 / (D[np.arange(len(X)), j] + eps) ** 2
        for bi in np.unique(j):
            m = j == bi
            _, A, b = bones[names[bi]]
            Y[m] += w[m, None] * (X[m] @ A.T + b); W[m] += w[m]
    return Y / W[:, None]


def add_tendon(fem: np.ndarray, male_soup: np.ndarray, bones: dict, overlap: float = 0.02):
    """The male muscle below the female belly's distal end, carried into the female foot, bent at its top so
    that it leaves the female belly's end (fading over 6 cm). Returns (V, F) of the tendon part."""
    y_end = fem[:, 1].min()
    Vm, Fm = weld(male_soup, 1e-7)
    Y = carry(Vm, bones)
    keep = (Y[Fm][:, :, 1].max(1) < y_end + overlap)
    F = Fm[keep]
    used = np.unique(F)
    remap = -np.ones(len(Y), np.int64); remap[used] = np.arange(len(used))
    V, F = Y[used], remap[F]
    if not len(F):
        return V, F
    top_t = V[V[:, 1] > y_end + overlap - 0.008]
    top_f = fem[fem[:, 1] < y_end + overlap]
    if len(top_t) and len(top_f):
        shift = top_f.mean(0) - top_t.mean(0); shift[1] = 0.0
        w = np.clip((V[:, 1] - (y_end - 0.06)) / (overlap + 0.06), 0, 1)
        V = V + (w * w * (3 - 2 * w))[:, None] * shift
    return V, F


def dorsal_point(V: np.ndarray, f: float, axis: np.ndarray, lift: float) -> np.ndarray:
    """Point `lift` above the dorsal surface of a bone, at fraction f along its long axis."""
    h = (V - V.mean(0)) @ axis
    t = h.min() + f * (h.max() - h.min())
    band = V[np.abs(h - t) < 0.15 * (h.max() - h.min()) + 0.001]
    top = band[np.argmax(band[:, 1])]
    return np.array([band[:, 0].mean(), top[1] + lift, top[2]])


def edl_tendons(belly: np.ndarray, talus: np.ndarray, rays: dict) -> list:
    """The four tendons of extensor digitorum longus (the Z-Anatomy male muscle has none): from the end of the
    belly, under the extensor retinaculum in front of the talus, along the dorsum of metatarsals II-V to the
    middle and distal phalanges. rays[d] = [metatarsal, proximal, middle, distal] vertex arrays."""
    y_end = belly[:, 1].min()
    start = belly[belly[:, 1] < y_end + 0.012].mean(0)
    tal_top = talus[np.argmax(talus[:, 1])]
    out = []
    for d in (2, 3, 4, 5):
        mt, pp, mp, dp = rays[d]
        ax = pp.mean(0) - mt.mean(0); ax /= np.linalg.norm(ax)
        pts = [start, 0.5 * (start + tal_top) + np.array([0, 0.004, 0.012]),
               dorsal_point(mt, 0.15, ax, 0.0025), dorsal_point(mt, 0.55, ax, 0.0022),
               dorsal_point(mt, 0.92, ax, 0.0022)]
        for bone in (pp, mp):
            a = own_axis(bone, ax)
            pts += [dorsal_point(bone, 0.3, a, 0.0016), dorsal_point(bone, 0.8, a, 0.0016)]
        pts.append(dorsal_point(dp, 0.15, own_axis(dp, ax), 0.0008))
        P = np.array(pts)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        s = np.linspace(0, seg[-1], max(12, int(seg[-1] / 0.003)))
        C = np.c_[[np.interp(s, seg, P[:, k]) for k in range(3)]].T
        C = smooth_curve(s, C, 0.006); C[0], C[-1] = P[0], P[-1]
        u = s / s[-1]
        half_w = 0.0018 - 0.0006 * u                       # 3.6 -> 2.4 mm wide, flattened on the dorsum
        half_t = 0.0010 - 0.0004 * u
        out.append(loft(C, half_w, half_t, up=np.array([0.0, 1.0, 0.0]), sides=10))
    return out


SKIP_BURIED = ('intervertebral', 'nucleus-pulposus', 'spinal-cord', 'cauda-equina', 'lumbar-vertebra', 'lumbar-spinal')


def free_buried(ctx: Ctx, current, solids: dict, margin: float = 0.0006) -> dict:
    """Every soft structure of the lower body with vertices more than `margin` inside one of `solids`: pushed
    out through the nearest surface (smooth field, so attachments stay). Returns id -> (positions, normals)."""
    boxes = {k: (V.min(0) - 0.002, V.max(0) + 0.002) for k, (V, F) in solids.items()}
    out = {}
    for r in ctx.cat['structures']:
        sid = r['id']
        if not r.get('count') or r.get('system') in SOFT_SKIP_SYSTEMS or any(k in sid for k in SKIP_BURIED):
            continue
        P = current(sid)
        if P[:, 1].min() > 0.2:
            continue
        W, inv = np.unique(np.round(P / 1e-7).astype(np.int64), axis=0, return_inverse=True)
        W = np.zeros((len(W), 3)); np.add.at(W, inv.ravel(), P); W /= np.bincount(inv.ravel())[:, None]
        W0 = W.copy()
        for _ in range(3):
            for k, (lo, hi) in boxes.items():
                if np.any(np.all((W > lo) & (W < hi), axis=1)):
                    W = push_out_of(W, solids[k], None, margin=margin, sigma=0.004, reach=0.015, iters=5)
        if np.abs(W - W0).max() > 1e-6:
            out[sid] = (W[inv.ravel()], ctx.normals(sid))
    return out


SOFT_SKIP_SYSTEMS = ('skeletal', 'integumentary')


def follow_soft_tissue(ctx: Ctx, moved: dict, mine: set) -> dict:
    """Soft tissue near the bones whose surface moved (moved[id] = (before, after) vertices) follows them:
    rigidly at the surface, fading to zero 4 cm away. Returns id -> (positions, normals)."""
    if not moved:
        return {}
    B = np.concatenate([b for b, a in moved.values()]); A = np.concatenate([a for b, a in moved.values()])
    keep = np.linalg.norm(A - B, axis=1) > 2e-4
    B, A = B[keep], A[keep]
    lo, hi = B.min(0) - 0.045, B.max(0) + 0.045
    out = {}
    for r in ctx.cat['structures']:
        if not r.get('count') or r.get('system') in SOFT_SKIP_SYSTEMS or r['id'] in mine:
            continue
        P = ctx.soup(r['id'])
        if not (np.all(P.max(0) > lo) and np.all(P.min(0) < hi)):
            continue
        u = follow_field(P, B, A)
        if np.linalg.norm(u, axis=1).max() < 3e-4:
            continue
        out[r['id']] = (P + u, ctx.normals(r['id']))
    return out


def big_bones_and_joints(ctx: Ctx, skin: tuple):
    """BoneHub bones fitted on HRA, then the joint corrections. Returns meshes and moved (for soft tissue)."""
    meshes = {sid: load_big_bone(ctx, sid, spec) for sid, spec in big_bones().items()}
    fitted = {sid: V.copy() for sid, (V, F) in meshes.items()}

    # ---- joints
    for s in 'lr':
        talus = ctx_mesh(ctx, [f'talus-{s}']); calc = ctx_mesh(ctx, [f'calcaneus-{s}'])
        V, F = meshes[f'tibia-{s}']
        meshes[f'tibia-{s}'] = (tibia_clear_talus(V, F, talus), F)
        V, F = meshes[f'fibula-{s}']
        V = seat_fibula(V, F, talus, calc, meshes[f'tibia-{s}'])
        V = push_clear(V, F, meshes[f'tibia-{s}'], 0.001, sigma=0.005, reach=0.02)
        V = push_clear(V, F, talus, 0.0012, sigma=0.004, reach=0.015)
        meshes[f'fibula-{s}'] = (keep_inside(V, skin), F)
        V, F = meshes[f'hip-bone-{s}']
        meshes[f'hip-bone-{s}'] = (push_clear(V, F, meshes[f'femur-{s}'], 0.0015, sigma=0.006, reach=0.025), F)
    # soft tissue follows the joint corrections (the symphysis bend below is not followed: it brings the
    # pubic bodies back toward where the HRA pubes were, i.e. where the soft tissue already is)
    moved = {sid: (fitted[sid], meshes[sid][0].copy()) for sid in meshes}
    VL, VR = close_symphysis(meshes['hip-bone-l'], meshes['hip-bone-r'])
    meshes['hip-bone-l'] = (VL, meshes['hip-bone-l'][1]); meshes['hip-bone-r'] = (VR, meshes['hip-bone-r'][1])
    return meshes, moved


def cached(name: str, fn):
    """Development only: with INFERIOR_CACHE=<dir> set, expensive deterministic stages are pickled there."""
    import os
    import pickle
    d = os.environ.get('INFERIOR_CACHE')
    if not d:
        return fn()
    path = os.path.join(d, name + '.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    out = fn()
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return out


def build(ctx: Ctx) -> Patch:
    p = Patch()
    rows = ctx.by_id
    skin = ctx_mesh(ctx, ['skin'])
    meshes, moved = cached('bones', lambda: big_bones_and_joints(ctx, skin))
    p.replace.update(follow_soft_tissue(ctx, moved, set()))

    # ---- sacrum (HRA, kept: closed, sacral foramina clear; BoneHub's has the coccyx fused to it): its right
    # superior articular process overlapped the L5 inferior one by 3 mm -> clear it locally (L5 is not ours)
    Vs, Fs = ctx_mesh(ctx, ['sacrum'])
    Vs2 = push_clear(Vs, Fs, ctx_mesh(ctx, ['lumbar-vertebra-5']), 0.001, sigma=0.003, reach=0.012,
                     region=lambda X: X[:, 2] < -0.115)
    if np.abs(Vs2 - Vs).max() > 1e-5:
        p.replace['sacrum'] = to_soup(*ensure_closed(Vs2, Fs), crease_deg=60)

    # ---- big bones into the patch
    for sid, (V, F) in meshes.items():
        V, F = ensure_closed(V, F)
        pos, nrm = to_soup(V, F, crease_deg=60)
        if sid.startswith('hip-bone'):
            row = {k: v for k, v in rows[sid].items() if k not in ('start', 'count', 'members')}
            row.update(source=BONEHUB, sourceObject=f'02_Female/{spec_path(sid)}.stl')
            al = row.get('aliases', [])
            row['aliases'] = al + [a for a in ('ilion', 'ischion', 'pubis', 'acetabul') if a not in al]
            p.remove.append(sid)
            p.add.append((row, pos, nrm, 'coccyx'))
        else:
            p.replace[sid] = (pos, nrm)
            p.update[sid] = {'source': BONEHUB, 'sourceObject': f'02_Female/{spec_path(sid)}.stl'}

    # ---- toes: BoneHub's one-piece toes give the pose (segment axes, lengths, sections); the bones are the
    # Z-Anatomy male phalanges (smoothed) placed on those segments; sesamoids off the first metatarsal head
    male = load_body(ROOT / 'assets')

    def current(sid):
        return np.asarray(p.replace[sid][0], 'f8') if sid in p.replace else ctx.soup(sid)
    all_maps, all_toes = {}, {}
    for s in 'lr':
        toe_meshes, maps = {}, {}
        all_maps[s], all_toes[s] = maps, toe_meshes
        for d in range(1, 6):
            pieces, axes = cached(f'toe{d}{s}', lambda: split_toe(ctx, d, s))
            chain, mp = place_phalanges(male, d, s, pieces, axes)
            prev = ctx_mesh(ctx, [f'{ORD[d - 1]}-metatarsal-bone-{s}'])
            for k, (sid, (V, F)) in enumerate(zip(phalanx_ids(d, s), chain)):
                V = fit_between(V, F, prev, skin)
                V, F = ensure_closed(V, F)
                prev = (V, F)
                toe_meshes[sid] = (V, F); maps[sid] = mp[k]
                p.replace[sid] = to_soup(V, F, crease_deg=60)
                p.update[sid] = {'source': 'Z-Anatomy (adaptat)', 'sourceObject': f'Z-Anatomy {sid} (așezată pe degetul BoneHub)'}
        sid = f'sesamoid-bones-of-foot-{s}'
        V, F = seat_sesamoids(ctx, sid, ctx_mesh(ctx, [f'first-metatarsal-bone-{s}']), skin)
        toe_meshes[sid] = (V, F)
        p.replace[sid] = to_soup(V, F, crease_deg=60)
        fb = dict(toe_meshes)
        for d in range(1, 6):
            mt = f'{ORD[d - 1]}-metatarsal-bone-{s}'
            fb[mt] = ctx_mesh(ctx, [mt])
        p.replace.update(transfer_toe_soft(male, s, maps, fb))           # capsules + ligaments, rebuilt
        p.replace.update(tuck_soft_tissue(ctx, fb, p.replace))           # then nothing stays buried

    # ---- the leg muscles stopped above the ankle (Andreassen bellies only): each gets its tendon, carried over
    # from the Z-Anatomy male muscle by the male->female bone maps of the leg and foot (EDL: modelled, the
    # male one has no tendons), joined to the end of its belly, out of the bones, under the skin
    for s in 'lr':
        def female_bone(n, s=s):
            return meshes[n][0] if n in meshes else ctx.soup(n)
        bones = leg_bone_maps(male, female_bone, s, all_maps[s])
        solids = {n: (meshes[n] if n in meshes else all_toes[s].get(n) or ctx_mesh(ctx, [n])) for n in bones}
        for fid, mid in LEG_TENDONS.items():
            sid = f'{fid}-{s}'
            fem, fem_n = current(sid), (p.replace[sid][1] if sid in p.replace else ctx.normals(sid))
            V, F = add_tendon(fem, male.soup(f'{mid}-{s}'), bones)
            if not len(F):
                continue
            lo, hi = V.min(0) - 0.003, V.max(0) + 0.003
            for Vb, Fb in solids.values():
                if np.all(Vb.max(0) > lo) and np.all(Vb.min(0) < hi):
                    V = push_out_of(V, (Vb, Fb), None, margin=0.0005, sigma=0.003, reach=0.012)
            V = keep_inside(V, skin, margin=0.0012, sigma=0.004, reach=0.012)
            pos, nrm = to_soup(V, F, crease_deg=70)
            p.replace[sid] = (np.r_[fem, pos], np.r_[fem_n, nrm])
        sid = f'extensor-digitorum-longus-{s}'
        rays = {d: [female_bone(f'{ORD[d - 1]}-metatarsal-bone-{s}')] + [all_toes[s][i][0] for i in phalanx_ids(d, s)]
                for d in (2, 3, 4, 5)}
        P = [current(sid)]; N = [p.replace[sid][1] if sid in p.replace else ctx.normals(sid)]
        for V, F in edl_tendons(P[0], female_bone(f'talus-{s}'), rays):
            pos, nrm = to_soup(keep_inside(V, skin, margin=0.001, sigma=0.004, reach=0.012), F, crease_deg=70)
            P.append(pos); N.append(nrm)
        p.replace[sid] = (np.concatenate(P), np.concatenate(N))

    # ---- calcaneal tendon (was a wavy ribbon with a kink: the old script missed the female muscle ids)
    for s in 'lr':
        gast = np.r_[current(f'medial-head-of-gastrocnemius-{s}'), current(f'lateral-head-of-gastrocnemius-{s}')]
        calc = ctx_mesh(ctx, [f'calcaneus-{s}'])
        V, F = calcaneal_tendon(calc, current(f'soleus-{s}'), gast, skin)
        V = push_out_of(V, calc, lambda X: np.tile([0.0, 0.0, -1.0], (len(X), 1)), margin=-0.0005,
                        sigma=0.003, reach=0.012)           # on the bone, not through it
        V = keep_inside(V, skin, margin=0.0015, sigma=0.006, reach=0.02)
        p.replace[f'calcaneal-tendon-{s}'] = to_soup(V, F, crease_deg=70)

    # ---- interosseous membranes on the new tibia / fibula, upper opening under the anterior tibial vessels
    for s in 'lr':
        tib, fib = meshes[f'tibia-{s}'], meshes[f'fibula-{s}']
        y_cross = anterior_tibial_crossing(current(f'anterior-tibial-artery-{s}'), tib, fib)
        y_bot = ctx.soup(f'interosseous-membrane-of-leg-{s}')[:, 1].min()
        vessels = np.r_[current(f'anterior-tibial-artery-{s}'), current(f'anterior-tibial-veins-{s}')]
        top_t, top_f = y_cross + 0.012, y_cross - 0.008
        for _ in range(6):                                  # the vessels must pass above the upper margin
            V, F = interosseous_membrane(tib, fib, top_t, top_f, y_bot)
            d = np.sqrt(igl_dist(vessels, V, F))
            hit = vessels[d < 0.0012]
            hit = hit[hit[:, 1] > y_cross - 0.025]      # only where they pass forward (lower down the
            #                                             anterior tibial vessels rightly lie on the membrane)
            if not len(hit):
                break
            low = hit[:, 1].min() - 0.005
            top_t, top_f = min(top_t, low + 0.02), min(top_f, low)
        p.replace[f'interosseous-membrane-of-leg-{s}'] = to_soup(V, F, crease_deg=70)
        p.update[f'interosseous-membrane-of-leg-{s}'] = {'source': 'Modelat'}

    # ---- pubic symphysis: disc rebuilt in the joint space, the Z-Anatomy ligament sleeve re-centred on it
    L, R = meshes['hip-bone-l'], meshes['hip-bone-r']
    V, F = interpubic_disc(L, R)
    p.replace['interpubic-disc'] = to_soup(V, F, crease_deg=70)
    p.update['interpubic-disc'] = {'source': 'Modelat'}
    for sid in ('pubic-symphysis', 'superior-pubic-ligament', 'inferior-pubic-ligament'):
        S = pubic_symphysis(male, (L, R), V, sid)
        W, inv = np.unique(np.round(S / 1e-7).astype(np.int64), axis=0, return_inverse=True)
        W = np.zeros((len(W), 3)); np.add.at(W, inv.ravel(), S); W /= np.bincount(inv.ravel())[:, None]
        for B in (L, R):
            W = push_out_of(W, B, None, sigma=0.003, reach=0.01)
        p.replace[sid] = (W[inv.ravel()], male.normals(sid))

    # ---- obturator internus and iliacus lay up to 1 cm inside the hip bone (already in HRA): out, smoothly
    p.replace.update(free_pelvic_muscles(ctx, current, L, R))

    # ---- soft tissue of the lower limb buried in its bones (vasti, adductors, tibialis anterior... already so
    # in the source): out through the nearest surface, smoothly
    solids = dict(meshes)
    for s in 'lr':
        solids.update(all_toes[s])
        for b in FOOT_SKELETON[2:]:
            solids[f'{b}-{s}'] = ctx_mesh(ctx, [f'{b}-{s}'])
        for d in range(1, 6):
            solids[f'{ORD[d - 1]}-metatarsal-bone-{s}'] = ctx_mesh(ctx, [f'{ORD[d - 1]}-metatarsal-bone-{s}'])
    solids['sacrum'] = ctx_mesh(ctx, ['sacrum'])
    solids['coccyx'] = ctx_mesh(ctx, ['coccyx'])
    for sid, (P, N) in free_buried(ctx, current, solids).items():
        p.replace[sid] = (P, p.replace[sid][1] if sid in p.replace else N)

    # ---- nothing that moved may stick out of the skin (lateral malleolus, toes)
    for sid in list(p.replace):
        if rows[sid].get('system') in SOFT_SKIP_SYSTEMS:
            continue
        P = np.asarray(p.replace[sid][0], 'f8')
        if P[:, 1].min() > -0.3:
            continue
        W, inv = np.unique(np.round(P / 1e-7).astype(np.int64), axis=0, return_inverse=True)
        W = np.zeros((len(W), 3)); np.add.at(W, inv.ravel(), P); W /= np.bincount(inv.ravel())[:, None]
        W2 = keep_inside(W, skin, margin=0.0005, sigma=0.003, reach=0.01)
        if np.abs(W2 - W).max() > 1e-6:
            p.replace[sid] = (W2[inv.ravel()], p.replace[sid][1])

    for s in 'lr':
        p.remove += [f'{x}-{s}' for x in FEMUR_PATCHES + HIP_PIECES]
    p.remove += list(PELVIS_GROUPS_GONE)
    p.update['bony-pelvis'] = {'members': ['hip-bone-l', 'hip-bone-r', 'sacrum', 'coccyx']}
    return p


def spec_path(sid: str) -> str:
    return big_bones()[sid][0]
