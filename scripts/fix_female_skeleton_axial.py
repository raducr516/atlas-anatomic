#!/usr/bin/env python3
"""Female axial skeleton (skull, spine, thorax) repair for the packed female body.

    ~/.venvs/atlas/bin/python scripts/asset_patch.py apply --src assets/female --out <dir> fix_female_skeleton_axial

What it does (details and measurements in the agent report of 2026-12-04):

Skull
  The 21 cranial bones were the male Z-Anatomy bones warped onto the BoneHub (Visible Human Female, CT)
  cranium: low-poly, non-manifold, with gaps; and the BoneHub cranium itself had been placed only from the
  cervical vertebrae, ~6 degrees too "chin down" for the HRA head (HRA upper teeth 4 mm off, eyeballs inside the
  supra-orbital rim, Allen brain through the vault). Here:
  1. the BoneHub cranium is re-posed (rotation about the occipital condyles) so that its crowns fit the HRA
     (Visible Human Female) upper teeth, the eyeballs clear the orbit walls and the scalp stays >= ~4 mm, with
     the condyles kept on the atlas;
  2. the Z-Anatomy bones are fitted non-rigidly onto that cranium and only serve as labels: the CT solid is split
     between them (narrow-band Voronoi partition + marching cubes + manifold decimation), so the 13 large bones
     are real CT geometry, closed, and meet each other at the sutures; the maxillae get back the thin alveolar
     bone around the Z-Anatomy tooth roots that the CT does not resolve;
  3. thin inner bones (ethmoid, lacrimals, conchae, vomer, palatines) stay Z-Anatomy, moved by the same field
     and re-surfaced (closed, manifold);
  4. mandible, teeth, ossicles and the 3D sutures move with the cranium (pose + field); the mandible is hinged
     ~1 degree about the lower incisors so that the condyles are not pressed into the CT fossae;
  5. head soft tissue follows: the brain (Allen atlas, ~10 % too large for the CT cavity) is scaled by 0.92 and
     pushed locally to stay >= 2.5 mm under the inner table; each eyeball is moved into its orbit (corneal apex
     16 mm in front of the lateral orbital rim); Z-Anatomy muscles, vessels, nerves, sutures and fasciae follow
     through a multi-source (Shepard) field — bone, mandible, brain, eyes moving, skin fixed — plus a scalp-shell
     mapping on the calvaria so that the galea and epicranial muscles stay layered between bone and skin;
     HRA mouth / pharynx / gland rows are not moved (they already fit the HRA teeth, i.e. the re-posed skull).
Spine
  HRA vertebrae (5500 triangles each, ~1 mm inflated, facet joints nearly closed) are fitted onto the BoneHub
  vertebrae of the same woman (displacement clamped to 2.5 mm), decimated (2200-3000 triangles), closed; the
  intervertebral discs (except L5-S1) follow the end plates.
Thorax
  sternum pieces closed; floating heads of ribs 10-12 brought to their vertebrae; costal cartilages joined to
  the rib ends (end blended onto the rib section) and to the sternum.
Joint spaces
  atlanto-occipital, temporomandibular (condylar heads only), L1/L2 and C2/C3 are opened to >= 1-1.5 mm by a
  small local reshaping of the lower bone.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_patch import (Ctx, Patch, SOURCES, WORK, weld, open_edges, orient_outward, decimate, taubin,  # noqa: E402
                         to_soup, icp, face_normals, load_stl)
import igl  # noqa: E402

BONEHUB = SOURCES / 'bonehub-female'
CACHE = os.environ.get('AXIAL_CACHE')     # developer cache directory (never set by the coordinator)
LOG = print


# ============================================================ mesh utilities

def clean(V, F):
    """Drop degenerate faces and duplicated faces (one copy kept)."""
    F = np.asarray(F, np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    _, first = np.unique(np.sort(F, 1), axis=0, return_index=True)
    return V, F[np.sort(first)]


def keep_big(V, F, min_frac=0.02, min_faces=40):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    if len(F) == 0:
        return V, F
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    _, lab = connected_components(A, directed=False)
    fl = lab[F[:, 0]]
    cnt = np.bincount(fl)
    F = F[cnt[fl] >= max(min_faces, min_frac * len(F))]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[F]


def midpoint_subdivide(V, F, max_edge):
    V = np.asarray(V, 'f8'); F = np.asarray(F, np.int64)
    for _ in range(5):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        if np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).max() <= max_edge:
            break
        u, inv = np.unique(np.sort(e, 1), axis=0, return_inverse=True)
        mid = len(V) + inv.reshape(3, -1).T
        V = np.vstack([V, (V[u[:, 0]] + V[u[:, 1]]) / 2])
        a, b, c = F.T; m01, m12, m20 = mid.T
        F = np.vstack([np.c_[a, m01, m20], np.c_[m01, b, m12], np.c_[m20, m12, c], np.c_[m01, m12, m20]])
    return V, F


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


def surface_samples(V, F, spacing):
    """Deterministic samples: vertices + a barycentric grid on every face (~`spacing` apart)."""
    A = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    k = np.clip(np.ceil(np.sqrt(A / (spacing ** 2 / 2))).astype(int), 1, 12)
    out = [V]
    for kk in np.unique(k):
        f = F[k == kk]
        if kk == 1:
            out.append(V[f].mean(1)); continue
        w = np.array([(i / kk, j / kk, 1 - (i + j) / kk) for i in range(kk + 1) for j in range(kk + 1 - i)])
        out.append(np.einsum('wk,fkd->fwd', w, V[f]).reshape(-1, 3))
    return np.concatenate(out)


def smooth_field(P, D, w, Q, sigma, k=48):
    """Gaussian-weighted average at Q of displacements D given at P with weights w.
    Returns (field, summed kernel weight) — the weight tells how well Q is covered by samples."""
    m = w > 0
    P, D, w = P[m], D[m], w[m]
    if len(P) == 0:
        return np.zeros_like(Q), np.zeros(len(Q))
    key = np.floor(P / (sigma / 3)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel(); n = inv.max() + 1
    W = np.bincount(inv, w, n)
    Pc = np.stack([np.bincount(inv, w * P[:, i], n) for i in range(3)], 1) / W[:, None]
    Dc = np.stack([np.bincount(inv, w * D[:, i], n) for i in range(3)], 1) / W[:, None]
    kk = min(k, len(Pc))
    d, j = cKDTree(Pc).query(Q, kk)
    if kk == 1:
        d, j = d[:, None], j[:, None]
    g = np.exp(-d ** 2 / (2 * sigma ** 2)) * W[j]
    tw = g.sum(1)
    return (g[:, :, None] * Dc[j]).sum(1) / np.maximum(tw, 1e-12)[:, None], tw


def _mc(values, G, n):
    """igl marching cubes on a grid built with meshgrid(indexing='ij') (x slowest)."""
    S = values.reshape(n[0], n[1], n[2]).transpose(2, 1, 0).ravel().astype('f8')
    GG = G.reshape(n[0], n[1], n[2], 3).transpose(2, 1, 0, 3).reshape(-1, 3)
    out = igl.marching_cubes(S, GG, int(n[0]), int(n[1]), int(n[2]), 0.0)
    return np.asarray(out[0], 'f8'), np.asarray(out[1], np.int64)


def remesh(V, F, voxel, offset=0.0, pad=4):
    """Closed manifold re-surfacing of a (possibly broken) mesh: level set {distance = offset} outside the solid
    given by the fast winding number, coarse-to-fine narrow band, marching cubes."""
    V = np.asarray(V, 'f8'); F = np.asarray(F, np.int64)
    lo = V.min(0) - pad * voxel - offset; hi = V.max(0) + pad * voxel + offset
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    S, SF = midpoint_subdivide(V.copy(), F.copy(), voxel * 0.6)
    S = np.vstack([S, S[SF].mean(1)])
    tree = cKDTree(S)
    c = 4; nc = (n - 1) // c + 2
    Gc = lo + voxel * c * np.stack(np.meshgrid(*[np.arange(k) for k in nc], indexing='ij'), -1).reshape(-1, 3)
    udc = tree.query(Gc)[0].reshape(nc)
    wnc = igl.fast_winding_number(V, F, Gc).reshape(nc)
    idx = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)
    ci = np.minimum(np.rint(idx / c).astype(int), nc - 1)
    band = udc[ci[:, 0], ci[:, 1], ci[:, 2]] < voxel * c * 0.9 + 3 * voxel + offset
    G = lo + voxel * idx
    big = 3 * voxel + offset
    sd = np.full(len(G), big)
    inside = wnc[ci[:, 0], ci[:, 1], ci[:, 2]] > 0.5
    if band.any():
        sd[band] = np.minimum(tree.query(G[band], distance_upper_bound=big)[0], big)
        inside[band] = igl.fast_winding_number(V, F, G[band]) > 0.5
    sd = np.where(inside, -sd, sd) - offset
    return _mc(sd + 1e-7, G, n)


def _boundary_loops(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = {(int(a), int(b)) for a, b in e}
    bd = sorted((a, b) for a, b in key if (b, a) not in key)
    nxt = {}
    for a, b in bd:
        nxt.setdefault(a, []).append(b)
    loops, used = [], set()
    for a, b in bd:
        if (a, b) in used:
            continue
        loop, cur, ok = [a], (a, b), True
        while True:
            used.add(cur); loop.append(cur[1])
            if cur[1] == loop[0]:
                break
            cands = [c for c in nxt.get(cur[1], []) if (cur[1], c) not in used]
            if not cands or len(loop) > 20000:
                ok = False; break
            cur = (cur[1], cands[0])
        if ok:
            loops.append(loop[:-1])
    return loops


def repair(V, F, max_iter=10):
    """Closed, edge-manifold, outward: drop duplicates, peel faces on non-manifold edges, fill holes with
    centroid fans, drop tiny components."""
    V = np.asarray(V, 'f8'); F = np.asarray(F, np.int64)
    for _ in range(max_iter):
        V, F = clean(V, F)
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        bad = cnt[inv.ravel()] > 2
        if bad.any():
            fb = np.zeros(len(F), bool); fb[np.flatnonzero(bad) % len(F)] = True
            F = F[~fb]
        V, F = keep_big(V, F, min_frac=0.0, min_faces=8)
        if open_edges(V, F) == (0, 0):
            break
        add, newV = [], []
        for lp in _boundary_loops(F):
            if len(lp) < 3:
                continue
            if len(lp) == 3:
                add.append([lp[2], lp[1], lp[0]]); continue
            cidx = len(V) + len(newV); newV.append(V[lp].mean(0))
            add += [[lp[(i + 1) % len(lp)], lp[i], cidx] for i in range(len(lp))]
        if newV:
            V = np.vstack([V, np.array(newV)])
        if add:
            F = np.vstack([F, np.array(add)])
    return V, orient_outward(V, F)


def finish(V, F, target, smooth=0, crease=60.0):
    """Light smoothing, decimation to `target` faces, repair; returns (soup positions, soup normals, V, F)."""
    V = np.asarray(V, 'f8'); F = np.asarray(F, np.int64)
    if smooth:
        V = taubin(V, F, smooth)
    if len(F) > target:
        done = False
        if open_edges(V, F) != (0, 0):
            V, F = repair(V, F)
        if open_edges(V, F) == (0, 0):
            r = igl.decimate(V, F.astype(np.int32), int(target))
            U, G = np.asarray(r[0]), np.asarray(r[1])          # (V, F, J, I)
            if G.ndim == 2 and len(G) and open_edges(U, G) == (0, 0):
                V, F = U.astype('f8'), G.astype(np.int64); done = True
        if not done:
            V, F = decimate(V, F, target)
    V, F = repair(V, F)
    V, F = keep_big(V, F, min_frac=0.0, min_faces=8)
    V, F = repair(V, F)
    pos, nrm = to_soup(V, F, crease)
    return pos, nrm, V, F


def soup_mesh(ctx, sid):
    V, F = weld(ctx.soup(sid), 1e-6)
    return clean(V, F)


def cached(name, fn):
    """Developer cache (only when AXIAL_CACHE is set)."""
    if not CACHE:
        return fn()
    import pickle
    p = Path(CACHE) / f'{name}.pkl'
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = fn()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(out))
    return out


# ============================================================ ids

CRANIAL = ['ethmoid-bone', 'frontal-bone', 'inferior-nasal-concha-bone-l', 'inferior-nasal-concha-bone-r',
           'lacrimal-bone-l', 'lacrimal-bone-r', 'maxilla-l', 'maxilla-r', 'nasal-bone-l', 'nasal-bone-r',
           'occipital-bone', 'palatine-bone-l', 'palatine-bone-r', 'parietal-bone-l', 'parietal-bone-r',
           'sphenoid-bone', 'temporal-bone-l', 'temporal-bone-r', 'vomer', 'zygomatic-bone-l', 'zygomatic-bone-r']
# cut out of the BoneHub CT solid (triangle targets)
CT_BONES = {'frontal-bone': 9000, 'parietal-bone-l': 7500, 'parietal-bone-r': 7500, 'occipital-bone': 8000,
            'temporal-bone-l': 6500, 'temporal-bone-r': 6500, 'sphenoid-bone': 6000, 'maxilla-l': 3800,
            'maxilla-r': 3800, 'zygomatic-bone-l': 1600, 'zygomatic-bone-r': 1600, 'nasal-bone-l': 400,
            'nasal-bone-r': 400}
# too thin for the CT: Z-Anatomy bone moved by the skull field and re-surfaced
THIN_BONES = {'ethmoid-bone': 3200, 'lacrimal-bone-l': 300, 'lacrimal-bone-r': 300,
              'inferior-nasal-concha-bone-l': 400, 'inferior-nasal-concha-bone-r': 400, 'vomer': 500,
              'palatine-bone-l': 700, 'palatine-bone-r': 700}
OSSICLES = ['incus-l', 'incus-r', 'malleus-l', 'malleus-r', 'stapes-l', 'stapes-r']
VERTEBRAE = {'C1': 'vertebral-bone-1', 'C2': 'vertebral-bone-2',
             **{f'C{i}': f'mammalian-cervical-vertebra-{i}' for i in range(3, 8)},
             **{f'T{i}': f'thoracic-vertebra-{i}' for i in range(1, 13)},
             **{f'L{i}': f'lumbar-vertebra-{i}' for i in range(1, 6)}}
RIB_NUM = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth',
           'eleventh', 'twelfth']
STERNUM = ['manubrium', 'body-of-sternum', 'xiphoid-process']

# rigid motion of the clavicles made by the `superior` zone (ICP of their new mesh onto the published one)
CLAVICLE_POSE = {
    'l': ([[0.993112, 0.019281, 0.115573], [-0.019678, 0.999804, 0.002289], [-0.115506, -0.004548, 0.993296]],
          [-0.001208, 0.004308, 0.006533]),
    'r': ([[0.996146, 0.017557, -0.085937], [-0.006904, 0.992417, 0.122726], [0.08744, -0.121659, 0.988713]],
          [-0.015122, 0.010151, 0.063238]),
}


# ============================================================ skull

def bonehub_cranium():
    """Registered BoneHub cranium, lightly smoothed; the CT stair-steps on the calvaria top get more smoothing."""
    z = np.load(BONEHUB / 'registered' / 'cranium-and-maxilla.npz')
    V, F = z['points'].astype('f8'), z['faces'].astype(np.int64)
    V = taubin(V, F, 8)
    import scipy.sparse as sp
    n = len(V)
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    W = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr(); W.data[:] = 1
    deg = np.maximum(np.asarray(W.sum(1)).ravel(), 1)
    m = np.clip((V[:, 1] - 0.80) / 0.02, 0, 1)[:, None]
    for _ in range(80):
        for f in (0.5, -0.53):
            V = V + f * m * (W @ V / deg[:, None] - V)
    return V, F


def grid_sd(V, F, lo, hi, h):
    """Signed distance (negative inside the solid) on a regular grid, via winding number + EDT."""
    n = np.ceil((hi - lo) / h).astype(int) + 1
    G = lo + h * np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)
    solid = (igl.fast_winding_number(V, F, G) > 0.5).reshape(n)
    sd = np.where(solid, -ndimage.distance_transform_edt(solid), ndimage.distance_transform_edt(~solid)) * h
    return solid, sd.astype('f4')


def sampler(grid, lo, h):
    return lambda P: ndimage.map_coordinates(grid, ((np.asarray(P) - lo) / h).T, order=1, mode='nearest')


def hra_meshes(names):
    from female_glb import Glb
    g = Glb(SOURCES / 'atlas-woman' / 'hra-v110.glb')
    out = {}
    for node, path, T in g.scene():
        if 'mesh' in node and path[-1][1] in names:
            out[path[-1][1]] = g.mesh(node, T)
    return out


class Pose:
    """Rigid motion about a pivot: x -> R (x - piv) + piv + t."""
    def __init__(self, piv, R, t):
        self.piv, self.R, self.t = np.asarray(piv, 'f8'), np.asarray(R, 'f8'), np.asarray(t, 'f8')

    def __call__(self, P):
        return (np.asarray(P) - self.piv) @ self.R.T + self.piv + self.t

    def inv(self, P):
        return (np.asarray(P) - self.piv - self.t) @ self.R + self.piv


def skull_pose(ctx, BV, BF, solid_sd, lo, h):
    """Re-pose the BoneHub cranium about the occipital condyles: its crowns onto the HRA (VHF) upper teeth,
    eyeballs clear of the orbit walls, scalp >= 4 mm under the fixed skin, condyles kept on the atlas."""
    fs = sampler(solid_sd, lo, h)
    hra = hra_meshes({'VH_F_set_of_upper_jaw_teeth'})
    U = np.asarray(hra['VH_F_set_of_upper_jaw_teeth'][0], 'f8')
    crowns = BV[(BV[:, 1] < 0.709) & (BV[:, 2] > -0.03)]
    skin = ctx.soup('skin'); skt = cKDTree(skin[skin[:, 1] > 0.62])
    vn = vertex_normals(BV, BF); cc = np.array([-0.008, 0.78, -0.055])
    rad = (BV - cc) / np.linalg.norm(BV - cc, axis=1, keepdims=True)
    OV = BV[((vn * rad).sum(1) > 0.6) & (BV[:, 1] > 0.75)][::4]
    eyes = np.concatenate([ctx.soup('sclera-l')[::6], ctx.soup('sclera-r')[::6]])
    c1 = ctx.soup('vertebral-bone-1')
    m = (np.abs(BV[:, 0] + 0.008) < 0.03) & (BV[:, 2] < -0.04) & (BV[:, 2] > -0.085)
    cand = BV[m]; cond = []
    for sg in (1, -1):
        p = cand[sg * (cand[:, 0] + 0.008) > 0.008]; cond.append(p[np.argsort(p[:, 1])[:60]].mean(0))
    cond = np.array(cond); piv = cond.mean(0)
    c1top = []
    for k in range(2):
        p = c1[np.linalg.norm(c1[:, [0, 2]] - cond[k, [0, 2]], axis=1) < 0.008]
        c1top.append(p[p[:, 1] > np.quantile(p[:, 1], 0.7)].mean(0))
    c1top = np.array(c1top)
    Ut = cKDTree(U)

    def terms(x):
        P = Pose(piv, Rotation.from_rotvec(np.radians(x[:3])).as_matrix(), x[3:6] * 1e-3)
        return (Ut.query(P(crowns))[0], skt.query(P(OV))[0], fs(P.inv(eyes)),
                np.linalg.norm(P(cond) - c1top - np.array([0, 0.003, 0]), axis=1))

    def cost(x):
        dt, ds, de, cd = terms(x)
        return ((np.minimum(dt, 0.006) ** 2).mean() * 2e6 + (np.maximum(0.004 - ds, 0) ** 2).mean() * 2e7
                + (np.maximum(0.0015 - de, 0) ** 2).mean() * 3e6 + (cd ** 2).mean() * 1e6)
    x = minimize(cost, np.zeros(6), method='Powell', options={'maxiter': 20000, 'xtol': 1e-4, 'ftol': 1e-10}).x
    for name, xx in (('înainte', np.zeros(6)), ('după', x)):
        dt, ds, de, cd = terms(xx)
        LOG(f'  poză craniu {name}: dinți→HRA mediană {np.median(dt) * 1e3:.1f} mm, scalp <4 mm {(ds < 0.004).mean() * 100:.1f}% '
            f'(mediană {np.median(ds) * 1e3:.1f}), sclera în os {(de < 0).mean() * 100:.1f}%, condil–C1 {np.round(cd * 1e3, 1)} mm')
    LOG(f'  rotație {np.round(x[:3], 2)}°, translație {np.round(x[3:6], 2)} mm, pivot {np.round(piv, 4)}')
    return Pose(piv, Rotation.from_rotvec(np.radians(x[:3])).as_matrix(), x[3:6] * 1e-3)


def edge_samples(V, F):
    vn = vertex_normals(V, F); fn = face_normals(V, F)
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    en = vn[e[:, 0]] + vn[e[:, 1]]; en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-12)
    return np.vstack([V, V[F].mean(1), V[e].mean(1)]), np.vstack([vn, fn, en])


def fit_field(ctx, pose, TV, TF):
    """Non-rigid ICP of the posed Z-Anatomy cranial bones onto the posed BoneHub cranium. Returns sample points
    (old positions) and their total displacement (pose + fit)."""
    TN = face_normals(TV, TF)
    SP = [edge_samples(*soup_mesh(ctx, s)) for s in CRANIAL]
    P0 = np.concatenate([a for a, _ in SP]); N0 = np.concatenate([b for _, b in SP])
    X = pose(P0); N = N0 @ pose.R.T
    for sigma, it in [(0.012, 3), (0.007, 3), (0.004, 3), (0.0025, 3)]:
        for _ in range(it):
            d2, fi, C = igl.point_mesh_squared_distance(X, TV, TF)
            ok = (np.sqrt(d2) < 0.007) & ((TN[fi] * N).sum(1) > 0.5)
            u, W = smooth_field(X, C - X, ok.astype('f8'), X, sigma)
            X = X + u * np.clip(W / np.quantile(W[W > 0], 0.5), 0, 1)[:, None]
    d = np.sqrt(igl.point_mesh_squared_distance(X, TV, TF)[0])
    LOG(f'  potrivire Z→BoneHub: {ok.mean() * 100:.0f}% din probe pe suprafață, distanță mediană {np.median(d[ok]) * 1e3:.2f} mm')
    return P0, X - P0


class SkullGrid:
    """Narrow-band voxels of a solid and of a labelled Voronoi partition (labels = nearest site)."""
    def __init__(self, SV, SF, sites, lab, lo, hi, h, c=4):
        self.h, self.lo = h, np.asarray(lo, 'f8')
        n = np.ceil((np.asarray(hi) - self.lo) / h).astype(int) + 1; self.n = n
        nc = (n - 1) // c + 2
        Gc = self.lo + h * c * np.stack(np.meshgrid(*[np.arange(k) for k in nc], indexing='ij'), -1).reshape(-1, 3)
        d2 = igl.point_mesh_squared_distance(Gc, SV, SF)[0]
        ins = igl.fast_winding_number(SV, SF, Gc) > 0.5
        sdc = np.where(ins, -np.sqrt(d2), np.sqrt(d2)).reshape(nc)
        idx = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3).astype(np.int32)
        ci = np.minimum(np.rint(idx / c).astype(np.int32), nc - 1)
        sc = sdc[ci[:, 0], ci[:, 1], ci[:, 2]]
        band = (np.abs(sc) < h * c * 0.9 + 2 * h) | (sc < 0)
        self.band_idx = idx[band]; self.flat = np.ravel_multi_index(self.band_idx.T, n)
        del idx, ci, sc
        G = self.lo + h * self.band_idx
        d2 = igl.point_mesh_squared_distance(G, SV, SF)[0]
        ins = igl.fast_winding_number(SV, SF, G) > 0.5
        self.sd = np.where(ins, -np.sqrt(d2), np.sqrt(d2)).astype('f4')
        d, j = cKDTree(sites).query(G, 24)
        L = lab[j]
        self.l1 = L[:, 0]
        other = L != L[:, :1]; has = other.any(1); first = np.argmax(other, 1)
        r = np.arange(len(L))
        self.l2 = np.where(has, L[r, first], -1)

        def soft(mask):     # mean of the 3 nearest sites of one label: a smoother bisector than the nearest site
            dd = np.where(mask, d, np.nan)
            dd = np.sort(dd, 1)[:, :5]
            return np.nanmean(dd, 1)
        self.d1 = soft(L == self.l1[:, None]).astype('f4')
        d2 = soft(L == self.l2[:, None])
        self.d2 = np.where(has & np.isfinite(d2), d2, d[:, -1] + 0.01).astype('f4')

    def mesh(self, label):
        h = self.h
        in1 = self.l1 == label; in2 = self.l2 == label
        g = np.where(in1, (self.d1 - self.d2) / 2, np.where(in2, (self.d2 - self.d1) / 2, 3 * h))
        sel = np.maximum(self.sd, g) < 0
        if not sel.any():
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        bi = self.band_idx[sel]; a = np.maximum(bi.min(0) - 5, 0); b = np.minimum(bi.max(0) + 6, self.n)
        fs = np.full(int(np.prod(self.n)), 3 * h, 'f4'); fs[self.flat] = self.sd
        fg = np.full(int(np.prod(self.n)), 3 * h, 'f4'); fg[self.flat] = g
        cut = (slice(a[0], b[0]), slice(a[1], b[1]), slice(a[2], b[2]))
        # the suture line (label bisector) is smoothed more than the bone surface: fine serration, no voxel steps
        sub = np.maximum(ndimage.gaussian_filter(fs.reshape(self.n)[cut], 0.6),
                         ndimage.gaussian_filter(fg.reshape(self.n)[cut], 1.8))
        m = np.array(sub.shape)
        G = self.lo + h * (a + np.stack(np.meshgrid(*[np.arange(k) for k in m], indexing='ij'), -1).reshape(-1, 3))
        return _mc(sub.ravel() + 1e-7, G, m)


def union_box(A, B, lo, hi, voxel=0.4e-3):
    """Closed surface of  solid(A) ∪ (solid(B) ∩ box[lo, hi])  — used to give back to the CT maxilla the thin
    alveolar bone around the tooth roots, which the CT segmentation does not resolve."""
    (AV, AF), (BV_, BF_) = A, B
    lo = np.asarray(lo); hi = np.asarray(hi)
    glo = np.minimum(AV.min(0), lo) - 4 * voxel; ghi = np.maximum(AV.max(0), hi) + 4 * voxel
    n = np.ceil((ghi - glo) / voxel).astype(int) + 1
    G = glo + voxel * np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)

    def sd(V, F):
        d = np.sqrt(igl.point_mesh_squared_distance(G, V, F)[0])
        return np.where(igl.fast_winding_number(V, F, G) > 0.5, -d, d)
    box = np.max(np.stack([lo - G, G - hi], 0), 0).max(1)
    f = np.minimum(sd(AV, AF), np.maximum(sd(BV_, BF_), box))
    f = ndimage.gaussian_filter(f.reshape(n), 0.6).ravel()
    return _mc(f + 1e-7, G, n)


def build_skull(ctx):
    """Returns (geometry {id: (pos, nrm)}, sources {id: source}, motion) where motion carries what the soft
    tissue warp needs: pose, cranial field samples, cavity/solid grids in the BoneHub frame."""
    BV, BF = cached('bh_cranium', bonehub_cranium)
    lo = BV.min(0) - 0.012; hi = BV.max(0) + 0.012; h = 1e-3
    solid, solid_sd = cached('bh_solid', lambda: grid_sd(BV, BF, lo, hi, h))
    pose = cached('pose', lambda: skull_pose(ctx, BV, BF, solid_sd, lo, h))
    TV = pose(BV)
    FP, FD = cached('field', lambda: fit_field(ctx, pose, TV, BF))

    def cran(Q):
        return Q + smooth_field(FP, FD, np.ones(len(FP)), Q, 0.002)[0]

    # mandible: same pose, then a small hinge about the lower incisors so that the condyles sit ~1.3 mm lower
    # in the (CT) mandibular fossae instead of touching them; the incisors keep their contact
    mV0 = pose(soup_mesh(ctx, 'mandible')[0])
    inc = np.concatenate([pose(ctx.soup(t)) for t in ('lower-medial-incisor-l', 'lower-medial-incisor-r')])
    hinge = inc[inc[:, 1] > np.quantile(inc[:, 1], 0.9)].mean(0)
    cx = np.median(mV0[:, 0])
    conds = [mV0[sg * (mV0[:, 0] - cx) > 0.03] for sg in (1, -1)]
    cond = np.mean([c[c[:, 1] > np.quantile(c[:, 1], 0.985)].mean(0) for c in conds], 0)
    ang = -0.0013 / max(abs(hinge[2] - cond[2]), 0.05)
    Rm = Rotation.from_rotvec([ang, 0, 0]).as_matrix()

    def mpose(Q):
        return (pose(Q) - hinge) @ Rm.T + hinge
    geo, src = {}, {}
    teeth = ctx.ids(category='tooth')
    upper = [t for t in teeth if t.startswith('upper')]
    names = CRANIAL + ['mandible'] + teeth

    def grid():
        S, lab = [], []
        for i, s in enumerate(names):
            V, F = soup_mesh(ctx, s)
            X = surface_samples(V, F, 1.5e-3)
            if s in upper:      # only the crown: the CT alveolar bone around the roots stays with the maxilla
                X = X[X[:, 1] < X[:, 1].min() + 0.45 * np.ptp(X[:, 1])]
            X = cran(X) if (s in CRANIAL or s in upper) else mpose(X)
            S.append(X); lab.append(np.full(len(X), i))
        S = np.concatenate(S); lab = np.concatenate(lab)
        G = SkullGrid(TV, BF, S, lab, TV.min(0) - 0.003, TV.max(0) + 0.003, 0.5e-3)
        return {s: keep_big(*G.mesh(names.index(s)), min_frac=0.0, min_faces=300) for s in CT_BONES}
    raw = cached('ct_raw', grid)

    def alveolar():
        out = {}
        for side, sg in (('l', 1), ('r', -1)):
            tv = np.concatenate([cran(ctx.soup(t)) for t in upper if t.endswith('-' + side)])
            h_ = np.ptp(tv[:, 1])
            lo_ = np.array([tv[:, 0].min() - 0.003, tv[:, 1].min() + 0.35 * h_, tv[:, 2].min() - 0.004])
            hi_ = np.array([tv[:, 0].max() + 0.003, tv[:, 1].max() + 0.002, tv[:, 2].max() + 0.004])
            if sg > 0:
                lo_[0] = max(lo_[0], -0.0085)
            else:
                hi_[0] = min(hi_[0], -0.0085)
            ZV, ZF = soup_mesh(ctx, f'maxilla-{side}')
            ZV, ZF = repair(cran(ZV), ZF)
            V, F = union_box(raw[f'maxilla-{side}'], (ZV, ZF), lo_, hi_)
            out[f'maxilla-{side}'] = keep_big(V, F, min_frac=0.0, min_faces=300)
        return out
    raw = {**raw, **cached('alveolar', alveolar)}
    for s, target in CT_BONES.items():
        pos, nrm, V, F = finish(*raw[s], target, smooth=2)
        geo[s] = (pos, nrm); src[s] = 'bonehub-visible-human-female'
        LOG(f'  {s}: {len(F)} triunghiuri din CT, muchii {open_edges(V, F)}')
    # neighbouring CT bones share the bisector surface: after decimation they overlap by a fraction of a mm
    names_ct = list(CT_BONES)
    box = {s: (np.asarray(geo[s][0]).min(0), np.asarray(geo[s][0]).max(0)) for s in names_ct}
    for i, a_ in enumerate(names_ct):
        for b_ in names_ct[i + 1:]:
            if (box[a_][0] < box[b_][1]).all() and (box[b_][0] < box[a_][1]).all():
                BVb, BFb = weld(np.asarray(geo[b_][0], 'f8'), 1e-7)
                Pa = np.asarray(geo[a_][0], 'f8')
                if (igl.fast_winding_number(BVb, BFb, Pa) > 0.5).any():
                    for x_, y_ in ((a_, b_), (b_, a_)):
                        newpos, _ = clearance(geo[x_][0], geo[y_][0], 0.0, sigma=0.001, cap=0.0015, iters=6)
                        Vx, Fx = weld(newpos, 1e-7); geo[x_] = to_soup(Vx, Fx, 60.0)

    def thin():
        out = {}
        for s, target in THIN_BONES.items():
            V, F = soup_mesh(ctx, s)
            X = cran(V)
            ext = np.ptp(X, 0).max()
            Vr, Fr = remesh(X, F, 0.3e-3 if ext > 0.025 else 0.22e-3, offset=0.1e-3)
            Vr, Fr = keep_big(Vr, Fr, min_frac=0.0, min_faces=60)
            out[s] = finish(Vr, Fr, target, smooth=3)
        return out
    for s, (pos, nrm, V, F) in cached('thin_bones', thin).items():
        geo[s] = (pos, nrm)
        LOG(f'  {s}: {len(F)} triunghiuri (Z-Anatomy re-suprafațat), muchii {open_edges(V, F)}')

    def mand():
        V, F = soup_mesh(ctx, 'mandible')
        Vr, Fr = remesh(mpose(V), F, 0.5e-3, offset=0.1e-3)
        Vr, Fr = keep_big(Vr, Fr, min_frac=0.0, min_faces=100)
        return finish(Vr, Fr, 6500, smooth=3)
    pos, nrm, V, F = cached('mandible', mand)
    geo['mandible'] = (pos, nrm)
    LOG(f'  mandible: {len(F)} triunghiuri, muchii {open_edges(V, F)}')
    for s in teeth + OSSICLES:
        V, F = soup_mesh(ctx, s)
        X = cran(V) if (s in upper or s in OSSICLES) else mpose(V)
        V2, F2 = repair(X, F)
        geo[s] = to_soup(V2, F2, 60.0)
    motion = dict(pose=pose, mpose=mpose, FP=FP, FD=FD, cran=cran, BV=BV, BF=BF, TV=TV, lo=lo, h=h, solid=solid,
                  solid_sd=solid_sd)
    return geo, src, motion


# ============================================================ spine

def _prep_stl(p):
    """BoneHub STL (mm, scanner frame) -> atlas axes (m), before registration."""
    return p[:, [0, 2, 1]] * np.array([1, 1, -1]) / 1000.0


def build_spine(ctx, limit=0.0025):
    """HRA vertebrae fitted onto the BoneHub vertebrae of the same woman. Returns geometry and the displacement
    samples (for the discs and ligaments that follow)."""
    V, _ = load_stl(BONEHUB / 'stl' / 'SKULL' / 'SKULL_CRANIAL_MAXILLA.stl')
    reg = np.load(BONEHUB / 'registered' / 'cranium-and-maxilla.npz')['points'].astype('f8')
    _, Rh, th, _ = icp(_prep_stl(V), reg, iters=100, trim=0.95)     # the head registration (exact, rms ~0)
    geo, samples = {}, []
    for key, sid in VERTEBRAE.items():
        v, f = load_stl(BONEHUB / 'stl' / 'SPINAL_COLUMN' / f'VERTEBRA_{key}.stl')
        p = _prep_stl(v) @ Rh.T + th
        QV, QF = soup_mesh(ctx, sid)
        QV, QF = repair(QV, QF)
        s1, R1, t1, rms = icp(p, QV, iters=80, trim=0.85, init=(1.0, np.eye(3), QV.mean(0) - p.mean(0)))
        BVv = taubin(s1 * p @ R1.T + t1, f, 10); BN = face_normals(BVv, f)
        vn = vertex_normals(QV, QF); X = QV.copy()
        for sigma, it in [(0.006, 3), (0.004, 3), (0.003, 3)]:
            for _ in range(it):
                d2, fi, C = igl.point_mesh_squared_distance(X, BVv, f)
                ok = (np.sqrt(d2) < 0.005) & ((BN[fi] * vn).sum(1) > 0.3)
                u, W = smooth_field(X, C - X, ok.astype('f8'), X, sigma)
                X = X + u * np.clip(W / np.quantile(W[W > 0], 0.5), 0, 1)[:, None]
        D = X - QV; n = np.linalg.norm(D, axis=1, keepdims=True)
        D = D * np.minimum(1, limit / np.maximum(n, 1e-12))
        X = QV + D
        target = 2200 if key.startswith('C') else (2400 if key.startswith('T') else 3000)
        pos, nrm, Vf, Ff = finish(X, QF, target, smooth=0)
        geo[sid] = (pos, nrm)
        samples.append((QV, D))
        LOG(f'  {key} ({sid}): rms rigid {rms * 1e3:.2f} mm, deplasare mediană {np.median(np.linalg.norm(D, axis=1)) * 1e3:.2f} '
            f'max {np.linalg.norm(D, axis=1).max() * 1e3:.2f} mm, {len(QF)}→{len(Ff)} tri, muchii {open_edges(Vf, Ff)}')
    P = np.concatenate([a for a, _ in samples]); D = np.concatenate([b for _, b in samples])
    return geo, (P, D)


# ============================================================ thorax

def geodesic(V, F, src):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    G = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    return dijkstra(G + G.T, indices=np.flatnonzero(src), min_only=True)


def _area(points, axis):
    """Effective section size: sqrt of the product of the two in-plane standard deviations."""
    q = points - points.mean(0); q = q - np.outer(q @ axis, axis)
    s = np.linalg.svd(q, compute_uv=False) / np.sqrt(len(q))
    return np.sqrt(s[0] * s[1])


def join_cartilage(CV, CF, RV, RF, sternum_tree=None, L=0.011, max_shift=0.005):
    """Translate (and rescale in section) the lateral end of a costal cartilage onto the rib's anterior end,
    blended over L along the cartilage; optionally bring the medial end onto the sternum."""
    dr = cKDTree(RV).query(CV)[0]
    src = dr < np.quantile(dr, 0.03) + 0.0005
    g = geodesic(CV, CF, src)
    end_c = CV[g < 0.003]; c0 = end_c.mean(0)
    nxt = CV[(g > 0.006) & (g < 0.010)]
    ax = c0 - nxt.mean(0); ax /= np.linalg.norm(ax)                    # cartilage axis, pointing to the rib
    da = np.linalg.norm(RV - c0, axis=1)
    gr = geodesic(RV, RF, da <= np.sort(da)[3])
    ring = RV[(gr > 0.0015) & (gr < 0.006)]
    tip = RV[gr < 0.0015].mean(0)
    target = ring.mean(0) * 0.5 + tip * 0.5                            # cartilage end sits inside the rib end
    shift = target - c0
    n = np.linalg.norm(shift)
    if n > max_shift:
        shift *= max_shift / n
    scale = np.clip(_area(ring, ax) / max(_area(end_c, ax), 1e-6), 0.85, 1.3)
    w = np.clip(1 - g / L, 0, 1); w = w * w * (3 - 2 * w)
    q = CV - c0; qa = np.outer(q @ ax, ax); qr = q - qa
    X = CV + w[:, None] * (shift + qr * (scale - 1))
    moved = [np.linalg.norm(shift), scale]
    if sternum_tree is not None:
        ds, k = sternum_tree.query(X)
        gm = geodesic(CV, CF, ds < np.quantile(ds, 0.03) + 0.0003)
        if ds.min() > 0.0004:
            j = np.argmin(ds)
            s = sternum_tree.data[k[j]] - X[j]
            s = s * (1 + 0.0008 / np.linalg.norm(s))
            if np.linalg.norm(s) > 0.004:
                s *= 0.004 / np.linalg.norm(s)
            ww = np.clip(1 - gm / 0.010, 0, 1); ww = ww * ww * (3 - 2 * ww)
            X = X + ww[:, None] * s
            moved.append(np.linalg.norm(s))
    return X, moved


def build_thorax(ctx, spine_geo):
    geo = {}
    for s in STERNUM:
        V, F = soup_mesh(ctx, s)
        V2, F2 = repair(V, F)
        geo[s] = to_soup(V2, F2, 60.0)
        LOG(f'  {s}: muchii {open_edges(V, F)} -> {open_edges(V2, F2)}')
    st = cKDTree(np.concatenate([geo[s][0] for s in STERNUM]).astype('f8'))
    # rib heads that float away from the spine (11th, 12th): rotate the rib about its anterior tip
    vert = {k: weld(np.asarray(spine_geo[sid][0], 'f8'), 1e-7) for k, sid in VERTEBRAE.items() if k.startswith('T')}
    for side in 'lr':
        for i, n in enumerate(RIB_NUM):
            sid = f'{n}-rib-{side}'
            V, F = soup_mesh(ctx, sid)
            near = [vert[f'T{k}'][0] for k in (i, i + 1, i + 2) if 1 <= k <= 12]
            T = cKDTree(np.concatenate(near))
            d, j = T.query(V)
            head = np.argmin(d)
            changed = False
            if d[head] > 0.003:
                d_before = d[head]
                for _ in range(6):
                    d, j = T.query(V); head = np.argmin(d)
                    if d[head] < 0.0025:
                        break
                    tipi = np.argmax(np.linalg.norm(V - V[head], axis=1))
                    a = V[head] - V[tipi]; b = T.data[j[head]] + (V[head] - T.data[j[head]]) * (0.002 / d[head]) - V[tipi]
                    axis = np.cross(a, b); ang = np.arctan2(np.linalg.norm(axis), a @ b)
                    R = Rotation.from_rotvec(axis / max(np.linalg.norm(axis), 1e-12) * ang).as_matrix()
                    V = (V - V[tipi]) @ R.T + V[tipi]
                d, j = T.query(V); head = np.argmin(d)
                if d[head] > 0.003:      # still floating: slide the whole rib (at most 4 mm)
                    v = T.data[j[head]] - V[head]; v *= min(d[head] - 0.0022, 0.008) / d[head]
                    V = V + v
                changed = True
                LOG(f'  {sid}: capul era la {d_before * 1e3:.1f} mm de vertebră -> {T.query(V)[0].min() * 1e3:.1f} mm '
                    f'(rotație în jurul vârfului anterior)')
            V2, F2 = repair(V, F)
            if changed or open_edges(V, F) != (0, 0):
                geo[sid] = to_soup(V2, F2, 60.0)
            ribs = (V2, F2)
            if i < 10:
                cid = f'costal-cartilage-of-{n}-rib-{side}'
                CV, CF = soup_mesh(ctx, cid)
                CV, CF = repair(CV, CF)
                X, moved = join_cartilage(CV, CF, ribs[0], ribs[1], st if i < 7 else None)
                Vc, Fc = repair(X, CF)
                if open_edges(Vc, Fc) != (0, 0):
                    Vr, Fr = remesh(Vc, Fc, 0.3e-3)
                    _, _, Vc, Fc = finish(*keep_big(Vr, Fr, 0.0, 50), max(len(CF), 300), smooth=2)
                geo[cid] = to_soup(Vc, Fc, 60.0)
                LOG(f'  {cid}: capăt lateral mutat {moved[0] * 1e3:.1f} mm, secțiune ×{moved[1]:.2f}'
                    + (f', capăt sternal {moved[2] * 1e3:.1f} mm' if len(moved) > 2 else ''))
    return geo


# ============================================================ head content: brain, eyes, soft-tissue warp

EYE_KEYS = ('sclera', 'cornea', 'lens', 'retina', 'choroid', 'iris', 'pupil', 'ciliary', 'vitreous', 'aqueous',
            'ora-serrata', 'optic-disc', 'macula', 'fovea', 'scleral-venous', 'trabecular', 'corneoscleral',
            'conjunctiva', 'suspensory-ligament-of-lens')
# neck/shoulder rows that other zones may move (attached to clavicle/scapula/thorax): never touched here
FOREIGN = ('trapezius', 'sternocleidomastoid', 'omohyoid', 'levator-scapulae', 'rhomboid', 'serratus', 'platysma',
           'pectoral', 'deltoid', 'subclav', 'scalene', 'clavic', 'scapul', 'brachial-plexus', 'axillary')


def cranial_cavity(motion, close=0.018):
    """Signed distance inside the cranial cavity (positive inside), BoneHub frame, 1 mm grid."""
    solid, lo, h = motion['solid'], motion['lo'], motion['h']
    dist_out = ndimage.distance_transform_edt(~solid) * h
    seed = tuple(np.floor((np.array([-0.008, 0.79, -0.06]) - lo) / h).astype(int))
    core = dist_out > close
    lab, _ = ndimage.label(core); core = lab == lab[seed]
    cav = (ndimage.distance_transform_edt(~core) * h <= close + h) & ~solid
    sd = np.where(cav, ndimage.distance_transform_edt(cav), -ndimage.distance_transform_edt(~cav)) * h
    LOG(f'  cavitatea craniană: {cav.sum() * h ** 3 * 1e6:.0f} cm³')
    return sd.astype('f4')


def fit_brain(ctx, motion, cav_sd, smin=0.92, margin=0.0025):
    pose, lo, h = motion['pose'], motion['lo'], motion['h']
    f = sampler(cav_sd, lo, h)
    gx = np.gradient(cav_sd, h)

    def sdf(P):
        return f(pose.inv(P))

    def grad(P):
        g = np.stack([ndimage.map_coordinates(c, ((pose.inv(P) - lo) / h).T, order=1, mode='nearest') for c in gx], 1)
        return g @ pose.R.T
    rows = [r['id'] for r in ctx.cat['structures'] if r.get('count') and r['category'] == 'brain']
    B = np.concatenate([ctx.soup(b) for b in rows]); S = B[::5]; c0 = S.mean(0)
    d0 = sdf(S)

    def T(x, P):
        return c0 + (P - c0) * np.exp(x[:3]) + x[3:6] * 0.01

    def cost(x):
        return (np.maximum(margin - sdf(T(x, S)), 0) ** 2).mean() * 1e6 - 0.05 * x[:3].sum()
    b = np.log(smin)
    best = min((minimize(cost, np.array(i, 'f8'), method='Powell', bounds=[(b, 0.0)] * 3 + [(-1.5, 1.5)] * 3,
                         options={'maxiter': 4000, 'xtol': 1e-4, 'ftol': 1e-9})
                for i in ([0, 0, 0, 0, 0, 0], [b / 2] * 3 + [0, -0.4, 0.3])), key=lambda r: r.fun)
    x = best.x
    X = T(x, S); P1 = X.copy()
    for _ in range(14):
        need = np.maximum(margin - sdf(X), 0)
        if not (need > 0).any():
            break
        g = grad(X); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        u, W = smooth_field(X, g * need[:, None], (need > 0).astype('f8'), X, 0.008)
        k = np.clip(W / max(np.quantile(W[W > 0], 0.9), 1e-12), 0, 1)
        X = X + u * 1.3 * k[:, None]
    push = X - P1
    d1 = sdf(X)
    LOG(f'  creier: scară {np.round(np.exp(x[:3]), 3)}, translație {np.round(x[3:] * 10, 1)} mm; sub 2,5 mm de tabla '
        f'internă înainte {(d0 < margin).mean() * 100:.1f}% (min {d0.min() * 1e3:.1f} mm), după {(d1 < margin).mean() * 100:.2f}% '
        f'(min {d1.min() * 1e3:.1f} mm); împingere locală mediană {np.median(np.linalg.norm(push, axis=1)) * 1e3:.2f}, '
        f'max {np.linalg.norm(push, axis=1).max() * 1e3:.1f} mm')

    def brain_map(P):
        Q = T(x, P)
        u, W = smooth_field(P1, push, np.ones(len(P1)), Q, 0.004)
        k = np.clip(W / np.quantile(W, 0.5), 0, 1)
        return Q + u * k[:, None]
    return rows, brain_map, S


def fit_eyes(ctx, motion, protrusion=0.016):
    """Translate each eyeball (with its content) so that it clears the orbit walls by >= 1.5 mm and the corneal apex
    lies ~16 mm in front of the lateral orbital rim (normal exophthalmometry 12-18 mm)."""
    pose, lo, h = motion['pose'], motion['lo'], motion['h']
    fs = sampler(motion['solid_sd'], lo, h)
    TV = motion['TV']
    shifts = {}
    for side, sg in (('l', 1), ('r', -1)):
        S = ctx.soup(f'sclera-{side}')[::3]
        c = (S.min(0) + S.max(0)) / 2
        apex = ctx.soup(f'cornea-{side}')[:, 2].max()

        def rim_z(t):
            cc = c + t
            m = (sg * (TV[:, 0] - cc[0]) > 0.012) & (sg * (TV[:, 0] - cc[0]) < 0.030) & (np.abs(TV[:, 1] - cc[1]) < 0.005)
            return TV[m][:, 2].max() if m.any() else apex - protrusion
        d0 = fs(pose.inv(S)); p0 = apex - rim_z(np.zeros(3))

        def cost(t):
            pen = (np.maximum(0.0015 - fs(pose.inv(S + t)), 0) ** 2).mean() * 1e6
            pr = ((apex + t[2] - rim_z(t)) - protrusion) ** 2 * 1e6
            return pen + 0.3 * pr + 0.0005 * (t @ t) * 1e6
        t = minimize(cost, np.array([0, 0, -(p0 - protrusion)]), method='Powell',
                     options={'xtol': 1e-5, 'ftol': 1e-10, 'maxiter': 5000}).x
        d1 = fs(pose.inv(S + t)); p1 = apex + t[2] - rim_z(t)
        shifts[side] = t
        LOG(f'  globul ocular {side}: sclera–os min {d0.min() * 1e3:.1f} -> {d1.min() * 1e3:.1f} mm, apex cornee în fața '
            f'rebordului orbitar lateral {p0 * 1e3:.1f} -> {p1 * 1e3:.1f} mm, deplasare {np.round(t * 1e3, 1)} mm')
    return shifts


def eye_side(ctx, sid):
    c = ctx.soup(sid).mean(0)
    cl = ctx.soup('sclera-l').mean(0); cr = ctx.soup('sclera-r').mean(0)
    return 'l' if np.linalg.norm(c - cl) < np.linalg.norm(c - cr) else 'r'


class Shepard:
    """Displacement field from several moving surfaces (bone, mandible, brain, eyes, spine) and fixed ones (skin):
    every source gives its own locally smoothed displacement, mixed with weights 1/(d^2 + e^2) where d is the
    distance to that source. A point lying on a bone surface therefore moves exactly with the bone, a point on the
    skin does not move, and points in between are interpolated by their relative distances."""
    def __init__(self, sources, eps=0.0007, k=8, sigma=0.002):
        self.src = []
        for P, D in sources:
            self.src.append((cKDTree(P), np.asarray(D, 'f8')))
        self.eps, self.k, self.sigma = eps, k, sigma

    def __call__(self, Q):
        num = np.zeros((len(Q), 3)); den = np.zeros(len(Q))
        for tree, D in self.src:
            d, j = tree.query(Q, self.k)
            g = np.exp(-(d - d[:, :1]) ** 2 / (2 * self.sigma ** 2))
            u = (g[:, :, None] * D[j]).sum(1) / g.sum(1)[:, None]
            w = 1.0 / (d[:, 0] ** 2 + self.eps ** 2)
            num += w[:, None] * u; den += w
        return Q + num / den[:, None]


def head_warp(ctx, motion, brain_old, brain_new, eye_shift, spine_samples, skip):
    """Moves every soft structure of the head with the bones / brain / eyes, the skin staying fixed."""
    def thin(P, D, step):
        key = np.floor(P / step).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        return P[first], D[first]
    FP, FD = motion['FP'], motion['FD']
    mV, _ = soup_mesh(ctx, 'mandible')
    sources = [thin(FP, FD, 0.0012), thin(mV, motion['mpose'](mV) - mV, 0.0012),
               thin(brain_old, brain_new - brain_old, 0.0015)]
    eye_P = np.concatenate([ctx.soup(f'sclera-{s}') for s in 'lr'])
    eye_D = np.concatenate([np.tile(eye_shift[s], (len(ctx.soup(f'sclera-{s}')), 1)) for s in 'lr'])
    sources.append(thin(eye_P, eye_D, 0.0012))
    sk = ctx.soup('skin'); sk = sk[sk[:, 1] > 0.50]
    sources.append(thin(sk, np.zeros_like(sk), 0.0015))
    sp, sd = spine_samples
    m = sp[:, 1] < 0.72
    sources.append(thin(sp[m], sd[m], 0.0015))
    warp = Shepard(sources)
    # HRA mouth (tongue, floor, gingivae, palate, glands, pharynx) was built around the HRA (VHF) teeth, not around
    # the Z-Anatomy jaws: it follows the rigid motion that takes the HRA upper / lower teeth onto the new upper /
    # lower Z-Anatomy arches, fixed skin, still neck
    hra = hra_meshes({'VH_F_set_of_upper_jaw_teeth', 'VH_F_set_of_lower_jaw_teeth'})
    teeth = ctx.ids(category='tooth')
    arch = {}
    for key, pre, move in (('VH_F_set_of_upper_jaw_teeth', 'upper', motion['cran']),
                           ('VH_F_set_of_lower_jaw_teeth', 'lower', motion['mpose'])):
        H = np.asarray(hra[key][0], 'f8')
        Z = np.concatenate([move(ctx.soup(t)) for t in teeth if t.startswith(pre)])
        _, R, t, rms = icp(H[::3], Z, iters=80, trim=0.8, init=(1.0, np.eye(3), Z.mean(0) - H.mean(0)))
        arch[pre] = (H, H @ R.T + t - H)
        LOG(f'  dinți HRA {pre} -> arcada nouă: deplasare mediană {np.median(np.linalg.norm(arch[pre][1], axis=1)) * 1e3:.1f} mm, '
            f'rms {rms * 1e3:.1f} mm')
    mouth_src = [thin(*arch['upper'], 0.001), thin(*arch['lower'], 0.001),
                 thin(mV, motion['mpose'](mV) - mV, 0.0015), sources[4], sources[5]]
    warp_mouth = Shepard(mouth_src)
    # scalp shell (calvaria): a point between the old outer table and the skin keeps its relative depth between the
    # moved outer table and the (fixed) skin, so galea, epicranial muscles and temporal fascia stay layered
    OV, OF = _union([ctx.soup(s) for s in ('frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone',
                                           'temporal-bone-l', 'temporal-bone-r', 'sphenoid-bone')])
    ON = face_normals(OV, OF)
    skin_tree = cKDTree(sk)
    cran = motion['cran']

    def shell(p, q):
        reg = np.clip((p[:, 1] - 0.755) / 0.02, 0, 1)
        reg = np.maximum(reg, np.clip((-0.03 - p[:, 2]) / 0.02, 0, 1) * np.clip((p[:, 1] - 0.70) / 0.02, 0, 1))
        idx = np.flatnonzero(reg > 0)
        if not len(idx):
            return q
        P = p[idx]
        d2, fi, B0 = igl.point_mesh_squared_distance(P, OV, OF)
        db = np.sqrt(d2)
        outside = ((P - B0) * ON[fi]).sum(1) > 0
        ds, j = skin_tree.query(P); S0 = sk[j]
        ok = outside & (db < 0.015) & (ds < 0.02)
        if not ok.any():
            return q
        t = db / np.maximum(db + ds, 1e-9)
        axis = S0 - B0
        along = B0 + t[:, None] * axis
        resid = P - along
        Bn = cran(B0)
        new = Bn + t[:, None] * (S0 - Bn) + resid
        w = reg[idx] * np.clip((0.015 - db) / 0.005, 0, 1) * ok
        q = q.copy()
        q[idx] = q[idx] + w[:, None] * (new - q[idx])
        return q
    out = {}
    lo = np.array([-0.12, 0.60, -0.20]); hi = np.array([0.11, 0.90, 0.12])
    for r in ctx.cat['structures']:
        sid = r['id']
        if not r.get('count') or sid in skip or r.get('system') in ('integumentary', 'skeletal'):
            continue
        if any(k in sid for k in FOREIGN):
            continue
        mouth = r.get('source', '').startswith('hra') and r.get('system') in ('digestive', 'respiratory', 'endocrine',
                                                                                  'lymphatic')
        p = ctx.soup(sid)
        if not ((p > lo) & (p < hi)).all(1).any() or p[:, 1].min() < 0.45:
            continue
        q = warp_mouth(p) if mouth else shell(p, warp(p))
        # fade out towards the neck (below the skull base the head motion must vanish)
        f = np.clip((p[:, 1] - 0.62) / 0.05, 0, 1)[:, None]
        q = p + (q - p) * f
        if np.linalg.norm(q - p, axis=1).max() > 1.5e-4:
            out[sid] = (q, ctx.normals(sid))
    return out, warp


def clearance(A_pos, B_pos, gap, sigma=0.003, iters=8, region=None, cap=0.0025):
    """Locally reshape mesh A (soup) so that it stays >= gap away from mesh B: the vertices of A that are too close
    get a smooth push along B's surface normal (Gaussian field, fades within ~3 sigma). Returns new soup positions."""
    BV, BF = weld(np.asarray(B_pos, 'f8'), 1e-7); BN = face_normals(BV, BF)
    AV, AF = weld(np.asarray(A_pos, 'f8'), 1e-7)
    X = AV.copy()
    for _ in range(iters):
        d2, fi, C = igl.point_mesh_squared_distance(X, BV, BF)
        d = np.sqrt(d2)
        inside = igl.fast_winding_number(BV, BF, X) > 0.5
        sd = np.where(inside, -d, d)
        need = np.maximum(gap - sd, 0)
        if region is not None:
            need = need * region(AV)
        if not (need > 1e-5).any():
            break
        D = BN[fi] * need[:, None]
        u, W = smooth_field(X, D, (need > 0).astype('f8'), X, sigma)
        k = np.clip(W / max(np.quantile(W[W > 0], 0.9), 1e-12), 0, 1)
        X = X + u * 1.2 * k[:, None]
        Dt = X - AV; nt = np.linalg.norm(Dt, axis=1, keepdims=True)
        X = AV + Dt * np.minimum(1, cap / np.maximum(nt, 1e-12))
    q = cKDTree(AV).query(np.asarray(A_pos, 'f8'))[1]
    return X[q], AF


def build(ctx: Ctx) -> Patch:
    patch = Patch()
    LOG('[axial] craniu')
    geo, src, motion = build_skull(ctx)
    skin = _skin_head(ctx)
    scalp_inset(geo, ['frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone',
                      'temporal-bone-l', 'temporal-bone-r'], skin, cap=0.0095)
    LOG('[axial] coloană')
    spine_geo, spine_samples = cached('spine', lambda: build_spine(ctx))
    geo.update(spine_geo)
    LOG('[axial] torace')
    geo.update(build_thorax(ctx, spine_geo))
    LOG('[axial] creier și ochi')
    cav = cached('cavity', lambda: cranial_cavity(motion))
    brain_rows, brain_map, bS = fit_brain(ctx, motion, cav)
    eyes = fit_eyes(ctx, motion)
    soft = {}
    for sid in brain_rows:
        soft[sid] = (brain_map(ctx.soup(sid)), ctx.normals(sid))
    eye_rows = [r['id'] for r in ctx.cat['structures'] if r.get('count') and r['source'].startswith('hra')
                and any(k in r['id'] for k in EYE_KEYS) and ctx.soup(r['id'])[:, 1].mean() > 0.72]
    for sid in eye_rows:
        soft[sid] = (ctx.soup(sid) + eyes[eye_side(ctx, sid)], ctx.normals(sid))
    LOG(f'  {len(brain_rows)} rânduri de creier, {len(eye_rows)} rânduri ale globilor oculari')
    # cranial sutures ride on the bones
    sutures = [r['id'] for r in ctx.cat['structures'] if r.get('count') and r['category'] == 'joint'
               and 'suture' in r['id']]
    for sid in sutures:
        geo[sid] = (motion['cran'](ctx.soup(sid)), ctx.normals(sid) @ motion['pose'].R.T)
    # discs follow the vertebral end plates (L5–S1 disc left to the pelvis zone)
    sp, sd = spine_samples
    for r in ctx.cat['structures']:
        sid = r['id']
        if r.get('count') and 'intervertebral-disc' in sid and 'fifth-lumbar' not in sid:
            p = ctx.soup(sid)
            u, w = smooth_field(sp, sd, np.ones(len(sp)), p, 0.003)
            q = p + u * np.clip(w / np.quantile(w, 0.5), 0, 1)[:, None]
            c = q.mean(0)
            near = sorted(VERTEBRAE.values(), key=lambda v: np.linalg.norm(np.asarray(geo[v][0]).mean(0) - c))[:2]
            for _ in range(2):
                for v in near:   # the HRA discs overlapped the (inflated) end plates: keep them just outside
                    q, _ = clearance(q, geo[v][0], 0.0002, sigma=0.0025, cap=0.004)
            soft[sid] = (q, ctx.normals(sid))
    LOG('[axial] câmp de deformare pentru țesuturile capului')
    skip = set(geo) | set(soft)
    warped, warp = head_warp(ctx, motion, bS, brain_map(bS), eyes, spine_samples, skip)
    soft.update(warped)
    hy = ctx.soup('hyoid-bone'); fy = np.clip((hy[:, 1] - 0.62) / 0.05, 0, 1)[:, None]
    geo['hyoid-bone'] = (hy + (warp(hy) - hy) * fy, ctx.normals('hyoid-bone'))
    LOG(f'  {len(warped)} structuri moi ale capului urmează oasele')
    orbit_cone(ctx, soft, motion, eyes, warp)
    pharynx_tube(ctx, soft)
    musc = [r['id'] for r in ctx.cat['structures'] if r.get('count') and r.get('system') == 'muscular']
    fro = [s for s in musc if 'frontalis' in s or 'frontal-belly' in s]
    occ = [s for s in musc if 'occipitalis' in s]
    gal = build_galea(geo, skin, np.concatenate([soft[s][0] if s in soft else ctx.soup(s) for s in fro]) if fro else [],
                      np.concatenate([soft[s][0] if s in soft else ctx.soup(s) for s in occ]))
    soft['epicranial-aponeurosis'] = gal
    head_bones = [geo[s][0] for s in list(CT_BONES) + list(THIN_BONES) + ['mandible']]
    mouth_rows = {sid for sid in soft if (ctx.by_id[sid].get('source', '').startswith('hra')
                  and ctx.by_id[sid].get('system') in ('digestive', 'respiratory') and sid not in brain_rows
                  and soft[sid][0][:, 1].mean() < 0.74)
                  or any(k in sid for k in ('mylohyoid-muscle', 'geniohyoid', 'muscle-of-tongue', 'genioglossus',
                                            'hyoglossus', 'oropharynx'))}
    rest = {k: v for k, v in soft.items() if k not in mouth_rows}
    n = push_out(rest, head_bones, old=(ctx, list(CT_BONES) + list(THIN_BONES) + ['mandible']))
    # the mouth must be inside the new arches: out of the jaws everywhere, tongue / floor / glands also out of the teeth
    mouth = {k: soft[k] for k in mouth_rows}
    n += push_out(mouth, head_bones)
    inner = {k: v for k, v in mouth.items() if any(w in k for w in ('tongue', 'papilla', 'mouth-floor', 'sublingual'))}
    jaw_teeth = [geo['mandible'][0]] + [geo[t][0] for t in ctx.ids(category='tooth')]
    for _ in range(3):
        n += push_out(inner, jaw_teeth)          # one solid: no ping-pong between roots and bone
        n += push_out(mouth, head_bones)
    mouth.update(inner)
    soft.update(rest); soft.update(mouth)
    LOG(f'  {n} vârfuri de țesut moale rămase în os au fost scoase la suprafața osului')
    vault = [geo[s][0] for s in ('frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone',
                                  'temporal-bone-l', 'temporal-bone-r', 'sphenoid-bone', 'zygomatic-bone-l',
                                  'zygomatic-bone-r')]
    for sid in ('temporalis-muscle-l', 'temporalis-muscle-r', 'temporal-fascia-l', 'temporal-fascia-r',
                'temporoparietalis-muscle-l', 'temporoparietalis-muscle-r', 'occipitalis-muscle-l',
                'occipitalis-muscle-r', *fro):
        if sid not in soft and sid in ctx.by_id:
            soft[sid] = (ctx.soup(sid), ctx.normals(sid))
    for side in 'lr':
        sg = 1 if side == 'l' else -1
        tm = np.asarray(soft[f'temporalis-muscle-{side}'][0], 'f8')
        arch = np.concatenate([geo[f'zygomatic-bone-{side}'][0], geo[f'temporal-bone-{side}'][0]]).astype('f8')
        arch = arch[(arch[:, 1] < 0.75) & (sg * arch[:, 0] > (sg * tm[:, 0]).max() - 0.010)
                    & (arch[:, 2] > tm[:, 2].min()) & (arch[:, 2] < tm[:, 2].max())]
        y_arch = float(np.quantile(arch[:, 1], 0.95)) if len(arch) else float(np.quantile(tm[:, 1], 0.15))
        fid = f'temporal-fascia-{side}'
        soft[fid] = cover_sheet(tm, side, skin, y_lo=y_arch, offset=0.0009, thickness=0.0011)
        ms = np.concatenate([np.asarray(soft[m][0] if m in soft else ctx.soup(m), 'f8')
                             for m in (f'superficial-part-of-masseter-{side}', f'deep-part-of-masseter-{side}')])
        soft[f'masseteric-fascia-{side}'] = cover_sheet(ms, side, skin, offset=0.0008, thickness=0.0011, nz=18, ny=16)
        LOG(f'  fascia temporală {side}: foaie nouă de la arcada zigomatică (y={y_arch:.3f}) la linia temporală; '
            f'fascia maseterină {side}: foaie subțire peste maseter')
    layer(soft, vault, skin, [['temporalis-muscle-l', 'temporalis-muscle-r'], ['temporal-fascia-l', 'temporal-fascia-r']],
          gap=0.0008)
    # temporoparietalis: a continuous muscular sheet on the temporal fascia (the per-vertex layering of the thin
    # Z-Anatomy shell folded it into holes and strips): outline of the original muscle, laid 0.8 mm outside the
    # fascia / vault, under the skin
    vault_pts = np.concatenate([np.asarray(v, 'f8') for v in vault])
    for side in 'lr':
        tp = f'temporoparietalis-muscle-{side}'
        if tp not in ctx.by_id:
            continue
        sg = 1 if side == 'l' else -1
        outline = ctx.soup(tp) if tp not in warped else np.asarray(warped[tp][0], 'f8')
        fas = np.asarray(soft[f'temporal-fascia-{side}'][0], 'f8')
        gal = np.asarray(soft['epicranial-aponeurosis'][0], 'f8')
        base = np.concatenate([fas, gal[sg * gal[:, 0] > 0], vault_pts[sg * vault_pts[:, 0] > 0.02]])
        soft[tp] = cover_sheet(outline, side, skin, offset=0.0008, thickness=0.0014, nz=26, ny=20, base=base)
        LOG(f'  {tp}: refăcut ca foaie musculară continuă peste fascia temporală')
    layer(soft, vault, skin, [['occipitalis-muscle-l', 'occipitalis-muscle-r', *fro], ['epicranial-aponeurosis']],
          gap=0.0003)
    LOG('  straturi: os → temporal → fascia temporală → temporoparietal / galea; occipital și frontal sub galea')
    cav = [s for s in soft if s.startswith('cauda-equina')]
    if 'cauda-equina' in ctx.by_id and 'cauda-equina' not in soft:
        soft['cauda-equina'] = (ctx.soup('cauda-equina'), ctx.normals('cauda-equina')); cav = ['cauda-equina']
    if cav:
        ce = {k: soft[k] for k in cav}
        push_out(ce, [ctx.soup('sacrum')] + [geo[v][0] for v in VERTEBRAE.values() if v.startswith('lumbar')],
                 clearance=0.0005)
        soft.update(ce)
    # joint spaces: atlanto-occipital, temporomandibular, and the tight lumbar / cervical pairs
    for side in 'lr':
        geo['mandible'] = condyle_space(geo['mandible'][0], geo[f'temporal-bone-{side}'][0], side)
    for a, b, g in (('vertebral-bone-1', 'occipital-bone', 0.0015), ('lumbar-vertebra-2', 'lumbar-vertebra-1', 0.0010),
                    ('mammalian-cervical-vertebra-3', 'vertebral-bone-2', 0.0010)):
        region = None
        if a == 'mandible':      # only the condylar heads (not the coronoid against the zygomatic arch)
            mv = np.asarray(geo[a][0], 'f8')
            sgn = 1 if b.endswith('-l') else -1; cxm = np.median(mv[:, 0])
            cnd = mv[sgn * (mv[:, 0] - cxm) > 0.03]; ctop = cnd[cnd[:, 1] > np.quantile(cnd[:, 1], 0.985)].mean(0)
            region = lambda P, c=ctop: (np.linalg.norm(P - c, axis=1) < 0.012).astype('f8')
        newpos, _ = clearance(geo[a][0], geo[b][0], g, region=region, cap=0.0035 if a == 'mandible' else 0.0025)
        moved = np.linalg.norm(newpos - np.asarray(geo[a][0], 'f8'), axis=1).max()
        V2, F2 = weld(newpos, 1e-7)
        geo[a] = to_soup(V2, F2, 60.0)
        LOG(f'  spațiu articular {a} / {b}: ≥ {g * 1e3:.1f} mm (deformare locală max {moved * 1e3:.1f} mm)')
    # TMJ discs between condyle and fossa
    for side in 'lr':
        did = f'articular-disc-of-temporomandibular-joint-{side}'
        if did not in ctx.by_id:
            continue
        D = np.asarray(soft[did][0] if did in soft else ctx.soup(did), 'f8')
        top = condyle_top(np.asarray(geo['mandible'][0], 'f8'), 1 if side == 'l' else -1)
        TV_, TF_ = weld(np.asarray(geo[f'temporal-bone-{side}'][0], 'f8'), 1e-7)
        up = top + np.array([0, 0.006, 0])
        _, _, fz = igl.point_mesh_squared_distance(up[None], TV_, TF_)
        mid = (top + fz[0]) / 2
        D = D + (mid - D.mean(0))
        D, _ = clearance(D, geo[f'temporal-bone-{side}'][0], 0.0002, sigma=0.002, cap=0.002)
        D, _ = clearance(D, geo['mandible'][0], 0.0002, sigma=0.002, cap=0.002)
        soft[did] = (D, ctx.normals(did))
    # first rib / first costal cartilage / manubrium against the clavicles as moved by the `superior` zone
    # (rigid fit of their new clavicle onto the published one, rms ~1.1 mm, hence the 2 mm margin)
    for side, (R, t) in CLAVICLE_POSE.items():
        clav = ctx.soup(f'clavicle-{side}') @ np.asarray(R).T + np.asarray(t)
        rib_one(geo, ctx, side, clav)
        for a, g, cap in ((f'first-rib-{side}', 0.002, 0.003), (f'costal-cartilage-of-first-rib-{side}', 0.002, 0.004),
                          ('manubrium', 0.0012, 0.0025)):
            base = geo[a][0] if a in geo else ctx.soup(a)
            newpos, _ = clearance(base, clav, g, sigma=0.005, cap=cap)
            V2, F2 = weld(newpos, 1e-7); geo[a] = to_soup(V2, F2, 60.0)
            LOG(f'  {a} degajat de clavicula {side}: deformare locală max '
                f'{np.linalg.norm(newpos - np.asarray(base, "f8"), axis=1).max() * 1e3:.1f} mm')
    # L5–S1 disc out of the sacrum
    for d in ('intervertebral-disc-of-fifth-lumbar-vertebra',
              'nucleus-pulposus-of-intervertebral-disc-of-fifth-lumbar-vertebra'):
        if d in ctx.by_id:
            newpos, _ = clearance(ctx.soup(d), ctx.soup('sacrum'), 0.0003, sigma=0.004, cap=0.003)
            soft[d] = (newpos, ctx.normals(d))
    # never touch rows that another zone replaces
    foreign = set()
    for f in list(WORK.glob('*/tesuturi-moi-inlocuite.txt')):
        foreign |= {x.strip() for x in f.read_text().split() if x.strip()}
    for sid in sorted(foreign & set(soft)):
        LOG(f'  {sid}: lăsat zonei care îl înlocuiește'); soft.pop(sid)
    for sid, (pos, nrm) in {**geo, **soft}.items():
        patch.replace[sid] = (np.asarray(pos, 'f4'), np.asarray(nrm))
    for sid, s in src.items():
        patch.update[sid] = {'source': s}
    return patch


def _union(meshes):
    V = []; F = []; o = 0
    for pos in meshes:
        v, f = weld(np.asarray(pos, 'f8'), 1e-7); V.append(v); F.append(f + o); o += len(v)
    return np.concatenate(V), np.concatenate(F)


def push_out(soft, bones, clearance=0.0004, old=None):
    """Soft-tissue vertices that ended inside the new skull bones are moved to the nearest bone surface (+clearance).
    `old` = (ctx, old bone ids): vertices that were already inside the old bones (canals, mucosa drawn into the
    bone in the source models) are left alone."""
    V, F = _union(bones)
    if old is not None:
        ctx0, ids0 = old
        OV, OF = _union([ctx0.soup(s) for s in ids0])
    lo, hi = V.min(0) - 0.002, V.max(0) + 0.002
    moved = 0; counts = {}
    for sid, (pos, nrm) in soft.items():
        p = np.asarray(pos, 'f8')
        m = ((p > lo) & (p < hi)).all(1)
        if not m.any():
            continue
        idx = np.flatnonzero(m)
        ins = igl.fast_winding_number(V, F, p[idx]) > 0.5
        if old is not None and ins.any() and len(ctx0.soup(sid)) == len(p):
            p0 = ctx0.soup(sid)[idx[ins]]
            was = igl.fast_winding_number(OV, OF, p0) > 0.5
            ins[np.flatnonzero(ins)[was]] = False
        if not ins.any():
            continue
        q = p[idx[ins]]
        _, fi, C = igl.point_mesh_squared_distance(q, V, F)
        n = face_normals(V, F)[fi]
        p[idx[ins]] = C + n * clearance
        soft[sid] = (p, nrm); moved += int(ins.sum()); counts[sid] = int(ins.sum())
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:12]
    LOG('  cele mai multe vârfuri scoase din os: ' + ', '.join(f'{k} {v}' for k, v in top))
    return moved


# ============================================================ round 3: layering, orbit, pharynx, joints

def _skin_head(ctx):
    sk = ctx.soup('skin'); sn = ctx.normals('skin')
    m = np.repeat((sk[:, 1].reshape(-1, 3) > 0.58).all(1), 3)      # whole triangles: stays a soup
    sk, sn = sk[m], sn[m]
    sn = sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
    return sk, sn, cKDTree(sk)


def scalp_inset(geo, ids, skin, gap=0.002, cap=0.002):
    """Calvaria vertices closer than `gap` to the (fixed) skin are pressed inward along the skin normal,
    smoothly (the vault keeps its shape, only the outer table under a thin scalp is lowered)."""
    sk, sn, tree = skin
    SV, SF = weld(sk, 1e-7)
    for s in ids:
        P = np.asarray(geo[s][0], 'f8')
        V, F = weld(P, 1e-7)
        d, j = tree.query(V, 6)
        d2, _, C = igl.point_mesh_squared_distance(V, SV, SF)
        sign = np.where(igl.fast_winding_number(SV, SF, V) > 0.5, 1.0, -1.0)     # -1: bone outside the skin
        dist = np.sqrt(d2) * sign
        need = np.clip(gap + 0.0003 - dist, 0, cap)
        if not (need > 1e-5).any():
            continue
        inward = sign[:, None] * (V - C) / np.maximum(np.abs(dist), 1e-9)[:, None]
        u, W = smooth_field(V, inward * need[:, None], (need > 0).astype('f8'), V, 0.006)
        k = np.clip(W / np.quantile(W[W > 0], 0.9), 0, 1)
        X = V + u * 1.15 * k[:, None]
        geo[s] = to_soup(X, F, 60.0)
        LOG(f'  {s}: tabla externă coborâtă local sub pielea subțire (max {np.linalg.norm(X - V, axis=1).max() * 1e3:.1f} mm)')


def build_galea(geo, skin, frontalis, occipitalis):
    """Epicranial aponeurosis rebuilt on the new calvaria (same grid as fix_galea_corrugator.py), long enough to
    overlap the upper borders of the frontal and occipital bellies."""
    from add_papilian_locomotor import grid_sheet
    calv = np.concatenate([np.asarray(geo[s][0], 'f8') for s in
                           ('frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone')])
    cc = calv.mean(0)
    rel = calv - cc; dist = np.linalg.norm(rel, axis=1); unit = rel / dist[:, None]; tree = cKDTree(unit)

    def theta(P):      # angle in the sagittal plane from +z (front) over the vertex to the back, in [0, 2π)
        r = np.asarray(P) - cc
        return np.mod(np.arctan2(r[:, 1], r[:, 2]), 2 * np.pi)
    # the sheet overlaps the upper border of the frontal bellies and of the occipital bellies by ~0.12 rad
    def phi(P):
        r = np.asarray(P) - cc
        return np.arcsin(np.clip(r[:, 0] / np.linalg.norm(r, axis=1), -1, 1))
    nu, nv = 21, 26
    us = np.linspace(-1.0, 1.0, nu)

    def border(P, th, pick, default, overlap):
        # per column: upper border of the belly (θ max for the frontal, θ min for the occipital), 2 mm overlap
        out = np.full(nu, np.nan)
        if len(P):
            ph = phi(P)
            for i, a in enumerate(us):
                m = np.abs(ph - a) < 0.09
                if m.sum() > 3:
                    out[i] = pick(th[m]) + overlap
        ok = np.isfinite(out)
        out = np.interp(us, us[ok], out[ok]) if ok.any() else np.full(nu, default)
        for _ in range(3):
            out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        return out
    tf = theta(frontalis) if len(frontalis) else np.zeros(0)
    tf = np.where(tf > np.pi, tf - 2 * np.pi, tf)          # the frontal bellies straddle θ = 0
    t_front = np.clip(border(frontalis, tf, np.max, 0.55, -0.022), 0.2, 0.9)
    t_back = np.clip(border(occipitalis, theta(occipitalis) if len(occipitalis) else np.zeros(0), np.min, 2.38,
                            0.022), 2.4, 3.7)
    grid = np.zeros((nu, nv, 3))
    for iu, a in enumerate(us):
        for iv, t in enumerate(np.linspace(t_front[iu], t_back[iu], nv)):
            f = (iv / (nv - 1) - 0.5) * 2.0
            a_ = a * 1.02 * (1.0 - 0.22 * f * f)
            ray = np.array([np.sin(a_), np.cos(a_) * np.sin(t), np.cos(a_) * np.cos(t)])
            near = tree.query_ball_point(ray, 0.05) or [int(tree.query(ray)[1])]
            grid[iu, iv] = cc + ray * float(np.max(dist[near]))
    for _ in range(3):
        g = grid.copy()
        g[1:-1, 1:-1] = 0.5 * grid[1:-1, 1:-1] + 0.125 * (grid[:-2, 1:-1] + grid[2:, 1:-1] + grid[1:-1, :-2] + grid[1:-1, 2:])
        grid = g
    rad = grid - cc; rad /= np.linalg.norm(rad, axis=2, keepdims=True)
    grid = grid + rad * 0.0028
    sk, sn, stree = skin
    flat = grid.reshape(-1, 3)
    _, j = stree.query(flat, 8)
    d = -((sk[j] - flat[:, None]) * sn[j]).sum(2).mean(1)            # >0 above skin
    over = d > -0.0012
    flat[over] -= sn[j[over, 0]] * (d[over] + 0.0012)[:, None]
    v, n = grid_sheet(flat.reshape(nu, nv, 3), thickness=0.0011, normal_out=[0.0, 1.0, 0.0])
    LOG(f'  galea refăcută pe calota nouă, marginile urmează pântecele frontale (θ {t_front.min():.2f}–{t_front.max():.2f}) '
        f'și occipitale (θ {t_back.min():.2f}–{t_back.max():.2f}), suprapunere ~2 mm')
    return np.asarray(v, 'f8'), n


def layer(soft, bones, skin, order, gap=0.0007, up=False):
    """Keep scalp layers in order between bone and skin: `order` = [(ids, ...)] from deep to superficial.
    Depth t = d_bone / (d_bone + d_skin); a deeper layer is kept at least `gap` under the next one."""
    BV, BF = _union(bones)
    sk, sn, stree = skin

    def depth(P):
        d2, _, B = igl.point_mesh_squared_distance(P, BV, BF)
        db = np.sqrt(d2); ds, j = stree.query(P); S = sk[j]
        L = np.maximum(db + ds, 1e-6)
        return B, S, db / L, L
    info = {}
    for ids in order:
        for s in ids:
            if s in soft:
                P = np.asarray(soft[s][0], 'f8'); info[s] = (P,) + depth(P)
    # superficial-most layer under the skin
    for s in order[-1]:
        if s in info:
            P, B, S, t, L = info[s]
            t2 = np.minimum(t, 1 - 0.0010 / L)
            info[s] = (P + (t2 - t)[:, None] * (S - B), B, S, t2, L)
    if up:       # move the superficial layer outward over the deep one (the deep one stays)
        for lo_ids, hi_ids in zip(order[:-1], order[1:]):
            lo = [s for s in lo_ids if s in info]
            if not lo:
                continue
            LP = np.concatenate([info[s][0] for s in lo]); Lt = np.concatenate([info[s][3] for s in lo])
            lt = cKDTree(LP)
            for s in hi_ids:
                if s not in info:
                    continue
                P, B, S, t, L = info[s]
                dd, j = lt.query(P, 6)
                near = dd[:, 0] < 0.012
                tl = np.minimum(Lt[j].mean(1) + gap / L, 1 - 0.0010 / L)
                t2 = np.where(near, np.maximum(t, tl), t)
                info[s] = (P + (t2 - t)[:, None] * (S - B), B, S, t2, L)
        for s, v in info.items():
            soft[s] = (v[0], soft[s][1])
        return
    for lo_ids, hi_ids in reversed(list(zip(order[:-1], order[1:]))):
        hi = [s for s in hi_ids if s in info]
        if not hi:
            continue
        HP = np.concatenate([info[s][0] for s in hi]); Ht = np.concatenate([info[s][3] for s in hi])
        ht = cKDTree(HP)
        for s in lo_ids:
            if s not in info:
                continue
            P, B, S, t, L = info[s]
            dd, j = ht.query(P, 6)
            near = dd[:, 0] < 0.012
            tl = Ht[j].mean(1) - gap / L
            t2 = np.where(near, np.maximum(np.minimum(t, tl), 0.02), t)
            info[s] = (P + (t2 - t)[:, None] * (S - B), B, S, t2, L)
    for s, v in info.items():
        soft[s] = (v[0], soft[s][1])


def orbit_cone(ctx, soft, motion, eyes, warp):
    """Orbit content (recti, obliques, levator, ophthalmic vessels, optic nerve): mapped along the orbital axis
    from (old optic-canal point, old globe centre) to (moved canal point, moved globe centre), so that it fills the
    cone behind the moved eyeball instead of being pressed onto the orbit walls."""
    keys = ('rectus-', 'oblique-', 'levator-palpebrae', 'ophthalmic-vein', 'ophthalmic-artery', 'optic-nerve',
            'ciliary-arter', 'central-retinal', 'lacrimal-artery', 'supraorbital', 'abducens', 'trochlear',
            'oculomotor', 'nasociliary')
    out = 0
    for side in 'lr':
        sc = ctx.soup(f'sclera-{side}'); G0 = (sc.min(0) + sc.max(0)) / 2; G1 = G0 + eyes[side]
        on = ctx.soup(f'optic-nerve-{side}')
        dd = np.linalg.norm(on - G0, axis=1)
        A0 = on[(dd > 0.040) & (dd < 0.046)].mean(0)
        A1 = motion['cran'](A0[None])[0]
        u0 = G0 - A0; L0 = np.linalg.norm(u0); u0 /= L0
        u1 = G1 - A1; L1 = np.linalg.norm(u1); u1 /= L1
        v = np.cross(u0, u1); c = u0 @ u1
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K / (1 + c)
        for r in ctx.cat['structures']:
            sid = r['id']
            if not r.get('count') or not sid.endswith('-' + side) or not any(k in sid for k in keys):
                continue
            if any(k in sid for k in EYE_KEYS):
                continue
            p = ctx.soup(sid)
            if np.linalg.norm(p.mean(0) - G0) > 0.045:
                continue
            rel = p - A0; s = rel @ u0 / L0; rad = rel - np.outer(s * L0, u0)
            q = A1 + np.outer(s * L1, u1) + rad @ R.T
            w = np.clip((s + 0.25) / 0.2, 0, 1) * np.clip((1.45 - s) / 0.2, 0, 1) * \
                np.clip((0.028 - np.linalg.norm(rad, axis=1)) / 0.008, 0, 1)
            base = soft[sid][0] if sid in soft else warp(p)
            soft[sid] = (base + w[:, None] * (q - base), ctx.normals(sid))
            out += 1
    LOG(f'  {out} rânduri din orbită așezate în conul orbitar (canal optic → glob)')


def pharynx_tube(ctx, soft, seg=20, rings=14):
    """The Z-Anatomy oropharynx had a flat wing reaching the lips: rebuilt as a tube lofted between the lower
    ring of the nasopharynx and the upper ring of the laryngopharynx (closed, smooth)."""
    def get(s):
        return np.asarray(soft[s][0] if s in soft else ctx.soup(s), 'f8')
    na, la, oro = get('nasopharynx'), get('laryngopharynx'), get('oropharynx')
    top = na[na[:, 1] < na[:, 1].min() + 0.004]
    bot = la[la[:, 1] > la[:, 1].max() - 0.004]
    old = oro[oro[:, 2] < np.quantile(oro[:, 2], 0.6)]      # posterior part = the real pharyngeal tube

    def ell(P):
        c = P.mean(0); q = P - c; q[:, 1] = 0
        w, V = np.linalg.eigh(q.T @ q / len(q))
        return c, V, np.sqrt(np.maximum(w, 1e-10)) * 1.35
    (c0, _, s0), (c1, _, s1) = ell(top), ell(bot)
    cm, _, sm = ell(old[np.abs(old[:, 1] - old[:, 1].mean()) < 0.006])
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    pts = []
    for i, a in enumerate(np.linspace(0, 1, rings)):
        if a < 0.5:
            b = a / 0.5; c = (1 - b) * c0 + b * cm; sx = (1 - b) * s0 + b * sm
        else:
            b = (a - 0.5) / 0.5; c = (1 - b) * cm + b * c1; sx = (1 - b) * sm + b * s1
        ex, ez = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        rx = max(sx[2], 0.006); rz = max(sx[1], 0.005)   # eigenvalues ascending: [y=0, minor, major]
        ring = c + np.outer(np.cos(th) * rx, ex) + np.outer(np.sin(th) * rz, ez)
        y = c0[1] + 0.002 + (c1[1] - 0.002 - c0[1] - 0.002) * a
        ring[:, 1] = y
        pts.append(ring)
    V = np.concatenate(pts + [pts[0].mean(0, keepdims=True), pts[-1].mean(0, keepdims=True)])
    F = []
    for i in range(rings - 1):
        for k in range(seg):
            a_ = i * seg + k; b_ = i * seg + (k + 1) % seg
            F += [[a_, b_, b_ + seg], [a_, b_ + seg, a_ + seg]]
    s0_, s1_ = rings * seg, rings * seg + 1
    for k in range(seg):
        F.append([s0_, (k + 1) % seg, k]); F.append([s1_, (rings - 1) * seg + k, (rings - 1) * seg + (k + 1) % seg])
    F = orient_outward(V, np.array(F))
    soft['oropharynx'] = to_soup(taubin(V, F, 3), F, 70.0)
    LOG('  orofaringele refăcut ca tub între nazofaringe și laringofaringe')


def rib_one(geo, ctx, side, clav, gap=0.002):
    """Rotate rib I about its head (costovertebral joint) until it clears the clavicle; its costal cartilage
    follows with a weight that fades to zero at the manubrium."""
    sid = f'first-rib-{side}'; cid = f'costal-cartilage-of-first-rib-{side}'
    P = np.asarray(geo[sid][0] if sid in geo else ctx.soup(sid), 'f8')
    C = np.asarray(geo[cid][0], 'f8')
    CV, CF = weld(clav, 1e-7)
    head = P[np.argmin(P[:, 2])]                         # most posterior point ~ the head (costovertebral joint)
    tip = P[np.argmax(np.linalg.norm(P - head, axis=1))]
    axis = np.cross(tip - head, [0, 1.0, 0]); axis /= np.linalg.norm(axis)

    def pen(Q):
        d = np.sqrt(igl.point_mesh_squared_distance(Q, CV, CF)[0])
        ins = igl.fast_winding_number(CV, CF, Q) > 0.5
        return np.where(ins, -d, d).min()
    best = 0.0
    for sgn in (1, -1):
        for ang in np.radians(np.arange(0.5, 20.1, 0.5)):
            Rr = Rotation.from_rotvec(sgn * ang * axis).as_matrix()
            if pen((P - head) @ Rr.T + head) >= gap:
                if best == 0.0 or ang < abs(best):
                    best = sgn * ang
                break
    if best == 0.0:
        cand = [(pen((P - head) @ Rotation.from_rotvec(sg * a * axis).as_matrix().T + head), sg * a)
                for sg in (1, -1) for a in np.radians(np.arange(1, 20.1, 1.0))]
        best = max(cand)[1]
    Rr = Rotation.from_rotvec(best * axis).as_matrix()
    P2 = (P - head) @ Rr.T + head
    # cartilage: full rotation at the rib end, none at the sternum
    dr = cKDTree(P).query(C)[0]
    w = np.clip(1 - dr / 0.03, 0, 1)
    C2 = C + w[:, None] * (((C - head) @ Rr.T + head) - C)
    V, F = weld(P2, 1e-7); geo[sid] = to_soup(V, F, 60.0)
    V, F = weld(C2, 1e-7); V, F = repair(V, F); geo[cid] = to_soup(V, F, 60.0)
    LOG(f'  coasta I {side}: rotită {np.degrees(best):.1f}° în jurul capului ca să ocolească clavicula '
        f'(distanță {pen(P2) * 1e3:.1f} mm)')


def condyle_space(mand, temporal, side, gap=0.0014, iters=12):
    """TMJ: lower the condylar head (smooth local field, fades out within 16 mm) until it is >= gap from the
    temporal bone; teeth and the rest of the mandible do not move."""
    V, F = weld(np.asarray(mand, 'f8'), 1e-7)
    TV, TF = weld(np.asarray(temporal, 'f8'), 1e-7)
    top = condyle_top(V, 1 if side == 'l' else -1)
    r = np.linalg.norm(V - top, axis=1)
    w = np.clip((0.016 - r) / 0.010, 0, 1); w = w * w * (3 - 2 * w)
    near = (r < 0.006) & (V[:, 1] > top[1] - 0.004)      # the articular head only (not the neck near the styloid)
    total = 0.0

    def gap_of(X):
        d = np.sqrt(igl.point_mesh_squared_distance(X[near], TV, TF)[0])
        ins = igl.fast_winding_number(TV, TF, X[near]) > 0.5
        return np.where(ins, -d, d).min()
    g = gap_of(V)
    for _ in range(iters):            # lower the head while it helps (roof of the fossa)
        if total >= 0.0025 or g >= gap:
            break
        step = min(gap - g + 0.0002, 0.0008)
        V2 = V - np.outer(w, [0, step, 0]); g2 = gap_of(V2)
        if g2 < g + 0.00005:
            break
        V, g, total = V2, g2, total + step
    if g < gap:                       # remaining contact on the walls of the fossa: push the head away locally
        head = lambda P: (np.linalg.norm(P - top, axis=1) < 0.011).astype("f8")
        P2, _ = clearance(V[F].reshape(-1, 3), temporal, gap, sigma=0.0025, iters=10, region=head, cap=0.003)
        V, F = weld(P2, 1e-7)
        g = gap_of(V) if len(V) == len(w) else g
    LOG(f'  ATM {side}: condilul coborât {total * 1e3:.1f} mm și degajat local (spațiu min {g * 1e3:.1f} mm)')
    return to_soup(V, F, 60.0)


def condyle_top(V, sg):
    """Top of the condylar head of one side (the posterior of the two mandibular processes, not the coronoid)."""
    cx = np.median(V[:, 0])
    c = V[sg * (V[:, 0] - cx) > 0.03]
    hi = c[c[:, 1] > np.quantile(c[:, 1], 0.9)]
    post = hi[hi[:, 2] < hi[:, 2].min() + 0.012]
    return post[post[:, 1] > np.quantile(post[:, 1], 0.7)].mean(0)


# ============================================================ round 4: fascia sheets over temporalis / masseter

def cover_sheet(muscle, side, skin, y_lo=None, offset=0.0009, thickness=0.0006, nz=24, ny=18, cell=0.003, base=None):
    """A smooth fascia sheet over the lateral face of a muscle: lateral height field x(y, z) = outermost muscle
    surface + offset, on a grid whose outline follows the muscle (per column z: from y_lo / the muscle's lowest
    point to its highest point), kept >= 1 mm under the skin."""
    from add_papilian_locomotor import grid_sheet
    sg = 1.0 if side == 'l' else -1.0
    M = np.asarray(muscle, 'f8')
    if y_lo is not None:
        M = M[M[:, 1] > y_lo - 0.002]
    z0, z1 = np.quantile(M[:, 2], [0.005, 0.995])
    zs = np.linspace(z0, z1, nz)
    lo = np.zeros(nz); hi = np.zeros(nz)
    for i, z in enumerate(zs):
        col = M[np.abs(M[:, 2] - z) < max(cell, (z1 - z0) / nz)]
        if len(col) < 3:
            lo[i] = hi[i] = np.nan; continue
        lo[i] = max(col[:, 1].min(), y_lo) if y_lo is not None else col[:, 1].min()
        hi[i] = col[:, 1].max()
    ok = np.isfinite(lo)
    lo = np.interp(zs, zs[ok], lo[ok]); hi = np.interp(zs, zs[ok], hi[ok])
    for _ in range(4):                                     # smooth outline
        lo[1:-1] = 0.25 * lo[:-2] + 0.5 * lo[1:-1] + 0.25 * lo[2:]
        hi[1:-1] = 0.25 * hi[:-2] + 0.5 * hi[1:-1] + 0.25 * hi[2:]
    H = M if base is None else np.asarray(base, 'f8')     # surface the sheet lies on (default: the muscle itself)
    tree = cKDTree(H[:, 1:])
    grid = np.zeros((ny, nz, 3))
    for i, z in enumerate(zs):
        for j, y in enumerate(np.linspace(lo[i], hi[i], ny)):
            nb = tree.query_ball_point([y, z], 0.004) or [int(tree.query([y, z])[1])]
            grid[j, i] = [sg * (np.max(sg * H[nb, 0]) + offset), y, z]
    # smooth the height field, keep it outside the muscle
    x = grid[:, :, 0].copy()
    for _ in range(10):
        xs = x.copy()
        xs[1:-1, 1:-1] = 0.5 * x[1:-1, 1:-1] + 0.125 * (x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:])
        x = sg * np.maximum(sg * xs, sg * grid[:, :, 0])
    grid[:, :, 0] = x
    sk, sn, stree = skin
    flat = grid.reshape(-1, 3)
    _, jj = stree.query(flat, 8)
    d = -((sk[jj] - flat[:, None]) * sn[jj]).sum(2).mean(1)            # > 0: outside the skin
    over = d > -0.0010
    flat[over] -= sn[jj[over, 0]] * (d[over] + 0.0010)[:, None]
    v, n = grid_sheet(flat.reshape(ny, nz, 3), thickness=thickness, normal_out=[sg, 0.0, 0.0])
    return np.asarray(v, 'f8'), n
