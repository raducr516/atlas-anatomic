#!/usr/bin/env python3
"""Female skeleton, zone `superior`: shoulder girdle, arm, forearm and hand (fix module for asset_patch.py).

    ~/.venvs/atlas/bin/python scripts/asset_patch.py apply --src <original female body> --out <dir> fix_female_skeleton_superior

Work in progress; see build().
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_patch import (Ctx, Patch, ROOT, SOURCES, weld, open_edges, orient_outward, decimate,  # noqa: E402
                         taubin, load_stl, rigid_fit, icp, to_soup)
import igl  # noqa: E402

STL = SOURCES / 'bonehub-female' / 'stl'
SIDES = {'l': 'LEFT', 'r': 'RIGHT'}


# --------------------------------------------------------------------------- small geometry helpers

def rotvec(v) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(v, 'f8')).as_matrix()


def about(P, centre, R):
    """Rotate points P by matrix R about `centre`."""
    return (np.asarray(P) - centre) @ R.T + centre


def rot_between(a, b) -> np.ndarray:
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    ax = np.cross(a, b); s = np.linalg.norm(ax); c = float(a @ b)
    if s < 1e-12:
        return np.eye(3)
    return rotvec(ax / s * np.arctan2(s, c))


def sphere_fit(P):
    A = np.c_[2 * P, np.ones(len(P))]
    x = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    c = x[:3]
    return c, float(np.sqrt(max(x[3] + c @ c, 1e-12)))


def principal_axis(P):
    c = P.mean(0)
    return np.linalg.svd(P - c, full_matrices=False)[2][0]


def signed(P, V, F):
    return igl.signed_distance(np.asarray(P, 'f8'), V, F)[0]


class SDF:
    """Fast approximate signed distance to a closed mesh: nearest of dense surface samples, signed by that
    sample's face normal (exact enough within a few mm of the surface, where it is used)."""

    def __init__(self, V, F, spacing=.0008):
        A = V[F]
        fn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        area = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1) / 2
        k = np.maximum(1, np.ceil(np.sqrt(area) / spacing)).astype(int)
        pts, nrm = [], []
        for n in np.unique(k):
            sel = A[k == n]
            u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
            msk = u + v <= n
            w = np.c_[u[msk], v[msk]] / max(n, 1)
            bc = np.c_[1 - w.sum(1), w]
            pts.append(np.einsum('kj,fjd->fkd', bc, sel).reshape(-1, 3))
            nrm.append(np.repeat(fn[k == n], len(bc), 0))
        self.P, self.N = np.concatenate(pts), np.concatenate(nrm)
        self.tree = cKDTree(self.P)

    def __call__(self, X):
        d, j = self.tree.query(np.asarray(X, 'f8'))
        return d * np.sign(np.einsum('ij,ij->i', X - self.P[j], self.N[j]) + 1e-15)


class Rigid:
    """x -> x @ R.T + t"""

    def __init__(self, R=None, t=None):
        self.R = np.eye(3) if R is None else np.asarray(R, 'f8')
        self.t = np.zeros(3) if t is None else np.asarray(t, 'f8')

    def __call__(self, P):
        return np.asarray(P, 'f8') @ self.R.T + self.t

    def vec(self, v):
        return np.asarray(v, 'f8') @ self.R.T

    def then(self, other: 'Rigid') -> 'Rigid':
        """other ∘ self"""
        return Rigid(other.R @ self.R, self.t @ other.R.T + other.t)

    @staticmethod
    def about(centre, R) -> 'Rigid':
        centre = np.asarray(centre, 'f8')
        return Rigid(R, centre - centre @ np.asarray(R).T)

    def inv(self) -> 'Rigid':
        Ri = np.linalg.inv(self.R)            # (also used for affine maps)
        return Rigid(Ri, -self.t @ Ri.T)


def raw_bone(group: str, name: str):
    """BoneHub STL in metres (scan frame), welded (V, F), outward."""
    V, F = load_stl(STL / group / f'{name}.stl')
    V = V / 1000.0
    return V, orient_outward(V, F)


def mirror_x(V, F):
    V = V.copy(); V[:, 0] = -V[:, 0]
    return V, F[:, ::-1].copy()


def best_rigid(src, dst, iters=80):
    """Rigid ICP src -> dst trying the PCA sign combinations."""
    import itertools
    cs, cd = src.mean(0), dst.mean(0)
    As = np.linalg.svd(src - cs, full_matrices=False)[2]
    Ad = np.linalg.svd(dst - cd, full_matrices=False)[2]
    best = None
    for sg in itertools.product((1, -1), repeat=3):
        R = Ad.T @ np.diag(sg) @ As
        if np.linalg.det(R) < 0:
            continue
        s, R2, t2, rms = icp(src[::max(1, len(src) // 3000)], dst, iters=iters, init=(1.0, R, cd - cs @ R.T))
        if best is None or rms < best[3]:
            best = (s, R2, t2, rms)
    s, R, t, rms = icp(src, dst, iters=100, trim=.95, init=best[:3])
    return Rigid(R, t), rms


def clean_bone(V, F, faces, smooth=4):
    """Light Taubin smoothing (removes segmentation stair-steps) + decimation, closed (manifold), outward."""
    V = taubin(V, F, iters=smooth) if smooth else V
    V1, F1 = decimate(V, F, faces)
    V1, F1 = weld(V1[F1].reshape(-1, 3), 1e-9)
    if open_edges(V1, F1) != (0, 0):
        # quadric decimation left non-manifold edges: libigl's edge collapse keeps the mesh manifold
        V1, F1, _, _ = igl.decimate(V, F.astype(np.int64), int(faces))
        V1, F1 = weld(V1[F1].reshape(-1, 3), 1e-9)
    return V1, orient_outward(V1, F1)


# --------------------------------------------------------------------------- the scan's own elbow (hinge)

def hinge_axis(H, HF, U, R):
    """Flexion axis of the scan's (articulated) elbow: the line about which the ulna and the radius can
    turn while every point of the trochlear notch / radial head keeps its distance to the humerus.
    Starts from the trochlea and capitulum sphere centres, then refines (least squares)."""
    from scipy.optimize import least_squares
    tree = cKDTree(H)
    sdU, sdR = signed(U, H, HF), signed(R, H, HF)

    def patch(P, sd, thr, rad):
        idx = set()
        for lst in tree.query_ball_point(P[sd < thr], rad):
            idx |= set(lst)
        return H[sorted(idx)]
    cT, _ = sphere_fit(patch(U, sdU, .003, .006))
    cC, _ = sphere_fit(patch(R, sdR, .004, .008))
    a0 = (cT - cC) / np.linalg.norm(cT - cC); p0 = (cT + cC) / 2
    Un, Rn, d0U, d0R = U[sdU < .008], R[sdR < .008], sdU[sdU < .008], sdR[sdR < .008]
    e1 = np.cross(a0, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a0, e1)
    angs = np.radians([-50, -30, -15, 15, 30, 50])

    def axis(x):
        a = a0 + x[0] * e1 + x[1] * e2
        return p0 + (x[2] * e1 + x[3] * e2) * .01, a / np.linalg.norm(a)

    def res(x):
        p, a = axis(x); out = []
        for th in angs:
            M = rotvec(a * th)
            out.append((signed(about(Un, p, M), H, HF) - d0U) * 1000)
            out.append((signed(about(Rn, p, M), H, HF) - d0R) * 500)
        return np.concatenate(out)
    x = least_squares(res, np.zeros(4), diff_step=1e-3, max_nfev=200).x
    p, a = axis(x)
    # put p at the middle of the joint along the axis
    mid = np.r_[cT, cC].reshape(2, 3).mean(0)
    p = p + a * ((mid - p) @ a)
    return p, a


def elbow_complex(side: str) -> dict:
    """Humerus + radius + ulna, articulated as in the scan, in the scan frame (m). The scan's right forearm is
    cut 2-8 cm below the elbow, so the right arm is the mirrored left arm (same donor): both elbows are then
    the same, well articulated joint (the right humerus of the scan differs from the mirrored left by ~1 mm)."""
    H, HF = raw_bone('UPPER_EXTREMITY_LEFT', 'HUMERUS_LEFT')
    R, RF = raw_bone('UPPER_EXTREMITY_LEFT', 'RADIUS_LEFT')
    U, UF = raw_bone('UPPER_EXTREMITY_LEFT', 'ULNA_LEFT')
    p, a = hinge_axis(H, HF, U, R)
    if side == 'r':
        (H, HF), (R, RF), (U, UF) = mirror_x(H, HF), mirror_x(R, RF), mirror_x(U, UF)
        p, a = p * [-1, 1, 1], a * [-1, 1, 1]
    # pronation axis: centre of the radial head -> centre of the ulnar head
    axr = principal_axis(R)
    if (p - R.mean(0)) @ axr < 0:
        axr = -axr
    t = (R - R.mean(0)) @ axr
    rhead, _ = sphere_fit(R[t > t.max() - .008])
    axu = principal_axis(U)
    if (p - U.mean(0)) @ axu < 0:
        axu = -axu
    tu = (U - U.mean(0)) @ axu
    uhead, _ = sphere_fit(U[tu < tu.min() + .010])
    pa = (uhead - rhead) / np.linalg.norm(uhead - rhead)
    return dict(H=H, HF=HF, R=R, RF=RF, U=U, UF=UF, hinge=(p, a), pron=(rhead, pa), uhead=uhead)


# --------------------------------------------------------------------------- arm pose (humerus + forearm)

def head_centre(H, near_pts):
    """Humeral head sphere (centre, radius) from points near the glenoid, grown over the articular surface."""
    sd = cKDTree(near_pts).query(H)[0]
    c, r = sphere_fit(H[sd < .006])
    for _ in range(6):
        c, r = sphere_fit(H[np.abs(np.linalg.norm(H - c, axis=1) - r) < .0025])
    return c, r


def end_points(P, toward, lo, hi):
    """Points of a long bone between fractions lo..hi of its length, measured from the end away from `toward`."""
    ax = principal_axis(P)
    if (toward - P.mean(0)) @ ax < 0:
        ax = -ax
    t = (P - P.mean(0)) @ ax
    t = (t - t.min()) / np.ptp(t)
    return P[(t >= lo) & (t <= hi)]


class ArmPose:
    """Humerus about the head centre (x[0:3], rotation vector, applied in the raw frame), elbow hinge x[3],
    pronation x[4] (radians). Raw frame = scan frame of that side's humerus; `base` = current raw->atlas map."""

    def __init__(self, ec, base: Rigid, head, target_head):
        self.ec, self.base, self.c, self.T = ec, base, np.asarray(head), np.asarray(target_head)

    def hum(self, x) -> Rigid:
        M = self.base.R @ rotvec(x[:3])
        return Rigid(M, self.T - self.c @ M.T)

    def hinge(self, x) -> Rigid:
        p, a = self.ec['hinge']
        return Rigid.about(p, rotvec(a * x[3]))

    def pron(self, x) -> Rigid:
        c, a = self.ec['pron']
        return Rigid.about(c, rotvec(a * x[4]))

    def stretch(self, x) -> Rigid:
        """Forearm lengthened by x[5] along its axis about the elbow (the scan forearm is 2-3 % shorter than
        the distance from the elbow to the carpus of the present hand)."""
        k = x[5] if len(x) > 5 else 0.0
        if not hasattr(self, '_fa'):
            fa = principal_axis(np.r_[self.ec['R'], self.ec['U']])
            self._fa = fa
        p = self.ec['hinge'][0]
        A = np.eye(3) + k * np.outer(self._fa, self._fa)
        return Rigid(A, p - p @ A.T)

    def radius(self, x) -> Rigid:
        return self.pron(x).then(self.stretch(x)).then(self.hinge(x)).then(self.hum(x))

    def ulna(self, x) -> Rigid:
        return self.stretch(x).then(self.hinge(x)).then(self.hum(x))


# --------------------------------------------------------------------------- shoulder girdle

def union_mesh(meshes):
    Vs, Fs, n = [], [], 0
    for V, F in meshes:
        Vs.append(V); Fs.append(F + n); n += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def solve_girdle(C, CF, S, SF, head_now, head_target, manubrium, ribs, log=print, plane=None):
    """Move clavicle + scapula (atlas frame, as they are now) so the glenoid follows the humeral head from
    `head_now` (the scan's head position for this scapula) to `head_target`.
    Clavicle: rotation about the sternoclavicular centre + small slide (sternoclavicular space >= 1.5 mm);
    scapula: the clavicle's motion, then a rotation about the acromioclavicular joint (it glides on the thorax).
    The clavicle/first rib overlap of the present body (the rib passes through the clavicle) is only kept from
    growing. Returns (clavicle Rigid, scapula Rigid)."""
    from scipy.optimize import least_squares
    MV, MF = manubrium
    RV, RF = ribs
    dm = cKDTree(MV).query(C)[0]
    sc = C[dm < np.quantile(dm, .03)].mean(0)
    ds = cKDTree(S).query(C)[0]
    ac = C[ds < np.quantile(ds, .02)].mean(0)
    sdR, sdM = SDF(RV, RF), SDF(MV, MF)
    dr = sdR(S)
    near = dr < .015
    Sn, d0 = S[near][::2], dr[near][::2]
    Cm = C[dm < np.quantile(dm, .25)]
    Cs = C[::2]
    Sa = S[::3]
    n0 = np.linalg.svd(S - S.mean(0), full_matrices=False)[2][2]
    if plane is not None and n0 @ plane < 0:
        n0 = -n0
    dCr0 = sdR(Cs)

    def motions(x):
        Gc = Rigid.about(sc, rotvec(x[:3] * .1)).then(Rigid(None, x[6:9] * .001))
        acn = Gc(ac[None])[0]
        Gs = Gc.then(Rigid.about(acn, rotvec(x[3:6] * .1)))
        return Gc, Gs

    def res(x):
        Gc, Gs = motions(x)
        h = Gs(head_now[None])[0]
        dS = sdR(Gs(Sn))
        dSa = sdR(Gs(Sa))
        dC = sdM(Gc(Cm))
        dCr = sdR(Gc(Cs))
        return np.r_[(h - head_target) * 1000 * 3,
                     np.minimum(dSa - .003, 0) * 1000 * 5,           # no closer than 3 mm to the ribs
                     np.maximum(dS - d0 - .006, 0) * 1000 * .7,       # and do not lift off the thorax
                     np.minimum(dC - .0015, 0) * 1000 * 6,            # sternoclavicular space
                     np.minimum(dCr - np.minimum(dCr0, .0015), 0) * 1000 * 1.5,   # clavicle/rib: not worse
                     x[:3] * 1.0, x[3:6] * 1.5, x[6:9] * .5,
                     (Gs.vec(n0) - plane) * 30 if plane is not None else []]
    rng = np.random.default_rng(7)
    o = None
    for k in range(10):
        x0 = np.zeros(9) if k == 0 else rng.normal(0, 1, 9) * np.r_[[.8] * 3, [.8] * 3, [3] * 3]
        ok = least_squares(res, x0, diff_step=1e-3, max_nfev=400)
        if o is None or ok.cost < o.cost:
            o = ok
    Gc, Gs = motions(o.x)
    h = Gs(head_now[None])[0]
    log(f'  girdle: head {np.round((h - head_target) * 1000, 1)} mm from target; clavicle turned '
        f'{np.degrees(np.linalg.norm(o.x[:3] * .1)):.1f} deg, slid {np.linalg.norm(o.x[6:9]):.1f} mm; scapula turned '
        f'{np.degrees(np.linalg.norm(o.x[3:6] * .1)):.1f} deg about AC; scapula-ribs min '
        f'{signed(Gs(S), RV, RF).min() * 1000:.1f} mm (was {signed(S, RV, RF).min() * 1000:.1f}); clavicle-manubrium '
        f'{signed(Gc(C), MV, MF).min() * 1000:.1f} mm (was {signed(C, MV, MF).min() * 1000:.1f}), clavicle-ribs '
        f'{signed(Gc(C), RV, RF).min() * 1000:.1f} mm (was {signed(C, RV, RF).min() * 1000:.1f}), '
        f'AC {signed(Gc(C), Gs(S), SF).min() * 1000:.1f} mm')
    return Gc, Gs


# --------------------------------------------------------------------------- hand

ORD = ['first', 'second', 'third', 'fourth', 'fifth']
CARPALS = ['scaphoid-bone', 'lunate-bone', 'triquetrum-bone', 'pisiform-bone', 'trapezium-bone', 'trapezoid-bone',
           'capitate-bone', 'hamate-bone']
METACARPALS = [f'{o}-metacarpal-bone' for o in ORD]


def finger(o):
    parts = ('proximal', 'distal') if o == 'first' else ('proximal', 'middle', 'distal')
    return [f'{p}-phalanx-of-{o}-finger-of-hand' for p in parts]


PHALANGES = [p for o in ORD for p in finger(o)]
CMC_PARTNER = {'first-metacarpal-bone': 'trapezium-bone', 'second-metacarpal-bone': 'trapezoid-bone',
               'third-metacarpal-bone': 'capitate-bone', 'fourth-metacarpal-bone': 'hamate-bone',
               'fifth-metacarpal-bone': 'hamate-bone'}
HAND = CARPALS + METACARPALS + PHALANGES


def manifold(V, F):
    """Drop duplicated faces (some Z-Anatomy hand bones carry a face twice: 4 faces on one edge); if that
    opens the mesh, try dropping all copies."""
    key = np.sort(F, 1)
    _, first, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    if (cnt == 1).all():
        return V, F
    F1 = F[np.sort(first)]
    if open_edges(V, F1) == (0, 0):
        return V, F1
    _, inv = np.unique(key, axis=0, return_inverse=True)
    F2 = F[cnt[inv.ravel()] == 1]
    return (V, F2) if open_edges(V, F2) == (0, 0) else (V, F1)


def smooth_small_bone(V, F, target=None):
    """Low-poly Z-Anatomy hand bone -> one Loop subdivision + light Taubin (rounded, no facets)."""
    V, F = manifold(V, F)
    if len(F) < 400:
        V, F = igl.loop(V, F.astype(np.int64))
    V = taubin(V, F, iters=6, lam=.5, mu=-.53)
    if target and len(F) > target:
        V, F = decimate(V, F, target)
    V, F = weld(V[F].reshape(-1, 3), 1e-10)
    return V, orient_outward(V, F)


def similarity_icp(src, dst, iters=80, trim=.85):
    T, _ = best_rigid(src, dst)
    s, R, t, rms = icp(src, dst, iters=iters, scale=True, trim=trim, init=(1.0, T.R, T.t))
    return s, R, t, rms


def bone_end(P, toward, frac=.12):
    """Mean of the `frac` of a bone's points nearest `toward` along its principal axis."""
    ax = principal_axis(P)
    if (toward - P.mean(0)) @ ax < 0:
        ax = -ax
    t = (P - P.mean(0)) @ ax
    return P[t >= np.quantile(t, 1 - frac)].mean(0), ax


def surface_samples(V, F, spacing=.0007):
    """Dense random-free samples of a triangle mesh (vertices + barycentric grid per triangle)."""
    A = V[F]
    area = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1) / 2
    pts = [V]
    k = np.maximum(1, np.ceil(np.sqrt(area) / spacing)).astype(int)
    for n in np.unique(k):
        sel = A[k == n]
        if n <= 1:
            pts.append(sel.mean(1)); continue
        u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        m = u + v <= n
        w = np.c_[u[m], v[m]] / n
        bc = np.c_[1 - w.sum(1), w]
        pts.append(np.einsum('kj,fjd->fkd', bc, sel).reshape(-1, 3))
    return np.concatenate(pts)


def build_hand(f: Ctx, m: Ctx, side: str, radius, ulna, skin, log=print):
    """New hand bones {base id: (V, F)} for one side.

    * Carpus + metacarpals: the male Z-Anatomy hand (articulated: carpals touch, CMC joints closed) fitted as
      one block (similarity) onto the present female carpus and metacarpals, then seated on the new radius.
    * Each metacarpal turns about the centre of its base (CMC joint stays closed) so that its head comes to the
      base of the present proximal phalanx (MCP space ~1.5 mm); its length is adjusted along its axis.
    * Phalanges stay where they are (they are posed in the finger skin), only remeshed smooth.
    All bones get one Loop subdivision + Taubin smoothing."""
    sfx = '-' + side
    cur = {k: weld(f.soup(k + sfx), 1e-6) for k in HAND}
    male = {k: weld(m.soup(k + sfx), 1e-6) for k in HAND}
    block = CARPALS + METACARPALS[1:]
    src = np.concatenate([male[k][0] for k in block])
    dst = np.concatenate([cur[k][0] for k in block])
    s, R, t, rms = similarity_icp(src, dst)
    sim = lambda P: s * np.asarray(P) @ R.T + t
    new = {k: (sim(male[k][0]), male[k][1].copy()) for k in CARPALS + METACARPALS}
    log(f'  hand {side}: male palm block scale {s:.3f}, rms {rms * 1000:.1f} mm')
    # ---- seat the carpus on the radius (radiocarpal space 2 mm) by a translation along the forearm
    RV, RF = radius
    UV, UF = ulna
    fa = principal_axis(RV)
    carp = np.concatenate([new[k][0] for k in ('scaphoid-bone', 'lunate-bone')])
    if (carp.mean(0) - RV.mean(0)) @ fa < 0:
        fa = -fa                                            # forearm axis pointing into the hand
    prox = np.concatenate([new[k][0] for k in ('scaphoid-bone', 'lunate-bone', 'triquetrum-bone')])
    def gap(d):
        return signed(prox + fa * d, RV, RF).min()
    lo, hi = -.03, .03
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < .002 else (lo, mid)
    shift = fa * hi
    for k in CARPALS + METACARPALS:
        new[k] = (new[k][0] + shift, new[k][1])
    log(f'  hand {side}: carpus moved {hi * 1000:.1f} mm along the forearm to a 2 mm radiocarpal space')
    carpus_c = np.concatenate([new[k][0] for k in CARPALS]).mean(0)
    maps = {}                       # base id -> function male(atlas) points -> new points (for the sesamoids)
    for o, mc in zip(ORD, METACARPALS):
        V, F = new[mc]
        pp = cur[finger(o)[0]][0]
        pb, _ = bone_end(pp, carpus_c, .10)               # base of the proximal phalanx
        b, axb = bone_end(V, carpus_c, .10)               # base of the metacarpal
        h, _ = bone_end(V, pb, .10)
        Rm = rot_between(h - b, pb - b)
        V1 = about(V, b, Rm)
        ax = (pb - b) / np.linalg.norm(pb - b)
        # carpometacarpal space ~1 mm to its own carpal bone (after the smoothing that follows), never closer than
        # 0.3 mm to any other carpal (the turn about the base can push the base into the carpus or away from it)
        CV, CF = union_mesh([new[k] for k in CARPALS])
        base_pts = V1[(V1 - b) @ ax < .012]
        own = CMC_PARTNER[mc]
        t_own = seat_along(base_pts, *new[own], ax, .0007)
        t_all = seat_along(base_pts, CV, CF, ax, .0003)
        tb = float(np.clip(max(t_own, t_all), -.006, .006))
        V1 = V1 + ax * tb; b = b + ax * tb
        PPV, PPF = cur[finger(o)[0]]
        def stretched(lmb):
            t = (V1 - b) @ ax
            return V1 + np.outer(t * (lmb - 1), ax)
        def g(lmb):
            return signed(PPV, stretched(lmb), F).min()
        lo, hi = .75, 1.3
        if g(lo) < .0015:
            lmb = lo
        else:
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if g(mid) > .0015 else (lo, mid)
            lmb = lo
        new[mc] = (stretched(lmb), F)
        maps[mc] = (b, Rm, ax, lmb, tb)
        log(f'    {mc}: turned {np.degrees(np.arccos(np.clip((h - b) @ (pb - b) / np.linalg.norm(h - b) / np.linalg.norm(pb - b), -1, 1))):.1f} deg about its base, length x{lmb:.3f}, MCP space {g(lmb) * 1000:.1f} mm')
    # phalanges: present placement, smooth remesh
    for k in PHALANGES:
        new[k] = cur[k]
    # sesamoids of the thumb: the two male ones (as ellipsoids), carried with the first metacarpal
    S = m.soup('sesamoid-bones-of-hand' + sfx)
    SV, SF = weld(S, 1e-6)
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(SF) * 3), (SF.ravel(), np.roll(SF, 1, 1).ravel())), shape=(len(SV),) * 2)
    nc, lab = connected_components(A, directed=False)
    b, Rm, ax, lmb, tb = maps['first-metacarpal-bone']
    parts = []
    for c in range(nc):
        if (lab == c).sum() < 12:
            continue
        P = sim(SV[lab == c]) + shift
        P = about(P, b - ax * tb, Rm) + ax * tb; P = P + np.outer(((P - b) @ ax) * (lmb - 1), ax)
        EV, EF = ellipsoid(P)
        # snap onto the palmar face of the first metacarpal head (0.6 mm space): the old ones floated
        MV, MF = new['first-metacarpal-bone']
        sd, _, cp, _ = igl.signed_distance(EV, MV, MF)
        k = np.argmin(sd)
        d = cp[k] - EV[k]
        n = np.linalg.norm(d)
        if n > 1e-9:
            EV = EV + d / n * (sd[k] - .0006)
        parts.append((EV, EF))
    new['sesamoid-bones-of-hand'] = union_mesh(parts)
    return new, cur


def ellipsoid(P, sub=2):
    """Closed ellipsoid (icosphere) with the centre, axes and extent of point set P."""
    c = P.mean(0)
    U = np.linalg.svd(P - c)[2]
    ext = np.ptp((P - c) @ U.T, axis=0) / 2
    V, F = icosphere(sub)
    return c + (V * ext) @ U, F


def icosphere(sub=2):
    t = (1 + 5 ** .5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], 'f8')
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(sub):
        V, F = igl.upsample(V, F)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, orient_outward(V, F)


def fps(P, k, seed=0):
    """Farthest point sampling (deterministic)."""
    idx = [seed]
    d = np.linalg.norm(P - P[seed], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d)); idx.append(i)
        d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return np.array(idx)


class RBFWarp:
    """x -> x + sum_k w_k exp(-|x-c_k|^2 / 2 s^2), fitted by regularised least squares."""

    def __init__(self, centres, sigma):
        self.c, self.s = np.asarray(centres), float(sigma)
        self.w = np.zeros_like(self.c)

    def K(self, X):
        d2 = ((np.asarray(X)[:, None, :] - self.c[None]) ** 2).sum(2)
        return np.exp(-d2 / (2 * self.s ** 2))

    def __call__(self, X):
        X = np.asarray(X, 'f8')
        out = np.empty_like(X)
        for i in range(0, len(X), 20000):
            out[i:i + 20000] = X[i:i + 20000] + self.K(X[i:i + 20000]) @ self.w
        return out


def nonrigid_fit(src, srcF, dst, dstF, n_ctrl=60, sigma=.025, lam=(3., 1., .3), robust=.004, log=print, tag=''):
    """Smoothly deform mesh src onto dst (both already roughly aligned) keeping src's details: Gaussian RBF
    warp, symmetric nearest-surface correspondences, pairs further than `robust` (m) ignored (so a
    defect of dst, e.g. a filled fossa, does not pull src)."""
    ctrl = src[fps(src, n_ctrl)]
    W = RBFWarp(ctrl, sigma)
    Sd = surface_samples(dst, dstF, .0015)
    td = cKDTree(Sd)
    sub = src[::max(1, len(src) // 4000)]
    for it, l in enumerate(lam):
        for _ in range(3):
            cur = W(sub)
            d, j = td.query(cur)
            ok = d < robust
            Kx = W.K(sub[ok])
            # reverse pairs: dst samples -> nearest current src
            ts = cKDTree(cur)
            d2, i2 = ts.query(Sd[::3])
            ok2 = d2 < robust
            K2 = W.K(sub[i2[ok2]])
            A = np.r_[Kx, K2]
            B = np.r_[Sd[j[ok]] - sub[ok], Sd[::3][ok2] - sub[i2[ok2]]]
            W.w = np.linalg.solve(A.T @ A + l * len(A) / len(ctrl) * np.eye(len(ctrl)) * 1e-2, A.T @ B)
    out = W(src)
    d = td.query(out)[0]
    log(f'  {tag} non-rigid fit: median {np.median(d) * 1000:.2f} mm, p90 {np.quantile(d, .9) * 1000:.2f} mm, '
        f'max {d.max() * 1000:.1f} mm')
    return out


def affine_icp(src, dst, iters=30, trim=.85):
    """Trimmed affine ICP (src already roughly on dst): x -> x @ A.T + b."""
    A, b = np.eye(3), np.zeros(3)
    tree = cKDTree(dst)
    for _ in range(iters):
        cur = src @ A.T + b
        d, j = tree.query(cur)
        k = d <= np.quantile(d, trim)
        X = np.c_[src[k], np.ones(k.sum())]
        sol = np.linalg.lstsq(X, dst[j[k]], rcond=None)[0]
        A, b = sol[:3].T, sol[3]
    return A, b


# --------------------------------------------------------------------------- soft tissue that follows the bones

def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class BoneField:
    """Displacement field from moved bones: softened inverse-distance blend (w = 1 / (d^2 + soft^2)) of the
    displacements of the k nearest old-bone surface samples, so that neighbouring soft-tissue points move
    alike (no tearing where two bones move differently); full strength within r0 of a bone, fading to zero
    at r1."""

    def __init__(self, old_pts, disp, r0=.006, r1=.040, k=48, soft=.009):
        self.tree = cKDTree(old_pts); self.d = disp; self.r0, self.r1, self.k, self.soft = r0, r1, k, soft

    def __call__(self, X):
        d, j = self.tree.query(X, k=self.k)
        w = 1.0 / (d ** 2 + self.soft ** 2)
        disp = np.einsum('nk,nkd->nd', w, self.d[j]) / w.sum(1, keepdims=True)
        fall = 1 - smoothstep((d[:, 0] - self.r0) / (self.r1 - self.r0))
        return X + disp * fall[:, None], fall


def rigid_between(old, new, init: Rigid | None = None):
    """Rigid map old -> new for the same bone (trimmed ICP)."""
    if init is None:
        init = Rigid(None, new.mean(0) - old.mean(0))
    s, R, t, rms = icp(old[::max(1, len(old) // 3000)], new, iters=80, trim=.9, init=(1.0, init.R, init.t))
    return Rigid(R, t), rms


def solve_arm(P: ArmPose, cur, side, log=print):
    """Humerus rotation about the head centre + elbow hinge + pronation so that the distal forearm stays where the
    present one is (the hand and the wrist skin do not move), the humeral shaft stays near the present one, and
    the elbow flexion axis lies across the arm in the frontal plane, trochlea medial (anatomical position)."""
    from scipy.optimize import least_squares
    e = P.ec
    p_h = e['hinge'][0]
    rd = end_points(e['R'], p_h, 0, .15)[::2]
    ud = end_points(e['U'], p_h, 0, .15)[::2]
    hs = end_points(e['H'], p_h, .45, .85)[::3]
    TR, TU, TH = (cKDTree(surface_samples(*cur[k])) for k in ('radius', 'ulna', 'humerus'))
    # the proximal carpal row (scaphoid, lunate) of the present hand must sit ~2 mm from the new radius
    rv = cur['radius'][0]
    carp_pts = np.concatenate([cur[k][0] for k in ('scaphoid-bone', 'lunate-bone')])
    dcar = cKDTree(rv).query(carp_pts)[0]
    carp_pts = carp_pts[dcar < np.quantile(dcar, .25)]
    Rraw = cKDTree(surface_samples(e['R'], e['RF'], .0008))

    def carp(x):
        d = Rraw.query(P.radius(x).inv()(carp_pts))[0]
        return (d - .002) * 1000 * 1.5

    # bones stay >= 2 mm under the (fixed) skin: elbow and forearm
    KV, KF = cur['skin']
    near_pts = np.r_[cur['radius'][0], cur['ulna'][0], cur['humerus'][0]]
    kc = KV[KF].mean(1)
    keep = cKDTree(near_pts).query(kc)[0] < .06
    skin_sdf = SDF(KV, KF[keep], spacing=.0015)
    he = end_points(e['H'], p_h, .75, 1.0)[::4]
    fr, fu = e['R'][::4], e['U'][::4]

    def under_skin(x):
        d = np.r_[skin_sdf(P.hum(x)(he)), skin_sdf(P.radius(x)(fr)), skin_sdf(P.ulna(x)(fu))]
        return np.maximum(d + .002, 0) * 1000 * 3
    shaft_now = principal_axis(cur['humerus'][0])
    if shaft_now[1] < 0:
        shaft_now = -shaft_now
    medial = np.cross(shaft_now, [0, 0, 1.0]) * (1 if side == 'l' else -1)
    medial /= np.linalg.norm(medial)
    # sanity: medial points toward the body's midline
    if (medial[0] > 0) == (side == 'l'):
        medial = -medial

    # range of motion: ulna-humerus clearance as a function of the hinge angle (table, scan frame)
    Up = e['U'][cKDTree(e['H']).query(e['U'])[0] < .03]
    grid = np.radians(np.arange(-120, 121, 2.0))
    clear = np.array([signed(about(Up, e['hinge'][0], rotvec(e['hinge'][1] * g)), e['H'], e['HF']).min()
                      for g in grid])

    def res(x):
        a = P.hum(x).vec(e['hinge'][1])
        c = np.interp(x[3], grid, clear)
        return np.r_[TR.query(P.radius(x)(rd))[0] * 600, TU.query(P.ulna(x)(ud))[0] * 600,
                     TH.query(P.hum(x)(hs))[0] * 400, (a - medial) * 150, [max(0, -.0003 - c) * 3e5], carp(x), under_skin(x),
                     [x[5] / .01 * 5]]
    ax = principal_axis(e['H'])
    best = None
    for spin in np.radians(np.arange(-180, 180, 30)):
        for th in np.radians([-60, 0, 60]):
            o = least_squares(res, np.r_[ax * spin, th, 0, 0], diff_step=1e-3, max_nfev=40)
            if best is None or o.cost < best.cost:
                best = o
    o = least_squares(res, best.x, diff_step=1e-4, max_nfev=400)
    x = o.x
    r = res(x); n1, n2 = len(rd), len(ud)
    a = P.hum(x).vec(e['hinge'][1])
    log(f'  arm {side}: humerus turned {np.degrees(np.linalg.norm(x[:3])):.1f} deg about the head, hinge '
        f'{np.degrees(x[3]):.1f} deg, pronation {np.degrees(x[4]):.1f} deg, forearm x{1 + x[5]:.3f}; flexion axis {np.round(a, 2)}; '
        f'distal radius/ulna off the present ones: median {np.median(r[:n1]):.1f}/{np.median(r[n1:n1 + n2]):.1f} mm, '
        f'shaft {np.median(r[n1 + n2:n1 + n2 + len(hs)]) / .4:.1f} mm; carpus-radius {np.median(carp(x)) / 1.5 + 2:.1f} mm; ulna-humerus clearance {np.interp(x[3], grid, clear) * 1000:.2f} mm')
    return x


def arm_setup(f: Ctx, side: str):
    """Scan elbow complex of a side, its present raw->atlas placement (fit of the scan humerus on the present
    atlas humerus) and the humeral head centre (scan frame)."""
    ec = elbow_complex(side)
    cur_h = weld(f.soup('humerus-' + side), 1e-6)[0]
    base, rms = best_rigid(ec['H'], cur_h)
    SL, _ = raw_bone('UPPER_EXTREMITY_LEFT', 'SCAPULA_LEFT')
    if side == 'r':
        SL = SL * [-1, 1, 1]
    c, r = head_centre(ec['H'], SL[signed(SL, ec['H'], ec['HF']) < .006])
    return ec, base, c, r


# --------------------------------------------------------------------------- joints: final seating

def glenoid_patch(S, c, r):
    """Scapula points of the glenoid fossa facing a head of centre c, radius r."""
    d = np.linalg.norm(S - c, axis=1)
    near = S[np.argsort(d)[:max(10, len(S) // 200)]].mean(0)
    g = (near - c) / np.linalg.norm(near - c)
    cos = ((S - c) @ g) / np.maximum(d, 1e-9)
    return S[(cos > np.cos(np.radians(40))) & (d < r + .012)], g


def seat_forearm(rad, uln, hum, ulnar=.0009, radial=.0016, extra=None, limit=.002):
    """Translation (<= `limit`) of `rad` (+ `uln`) maximising the smallest of: ulna-`hum` - ulnar,
    radius-`hum` - radial and (optional) radius-extra[0] - extra[1]."""
    from scipy.optimize import minimize
    nu = uln[signed(uln, *hum) < .006] if len(uln) else uln
    nr = rad[signed(rad, *hum) < .008]
    if extra is not None:
        ne = rad[signed(rad, *extra[0]) < .008]

    def cost(t):
        t = np.asarray(t) * .001
        terms = [signed(nr + t, *hum).min() - radial]
        if len(nu):
            terms.append(signed(nu + t, *hum).min() - ulnar)
        if extra is not None and len(ne):
            terms.append(signed(ne + t, *extra[0]).min() - extra[1])
        return -min(terms) * 1000 + .08 * float(np.sum((t * 1000) ** 2))
    best = None
    for d in np.r_[np.eye(3), -np.eye(3), np.zeros((1, 3))]:
        o = minimize(cost, d, method='Nelder-Mead', options={'xatol': .05, 'fatol': .005, 'maxiter': 250})
        if best is None or o.fun < best.fun:
            best = o
    t = best.x * .001
    n = np.linalg.norm(t)
    return t if n <= limit else t * limit / n


def seat_along(moving, fixed, F_fixed, direction, gap):
    """Translation t * direction (t in [-15, 15] mm) that puts the closest point of `moving` at `gap` from the
    closed mesh `fixed`."""
    lo, hi = -.015, .015
    f = lambda t: signed(moving + direction * t, fixed, F_fixed).min()
    if f(hi) < gap:
        return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < gap else (lo, mid)
    return hi


# --------------------------------------------------------------------------- build

# Humeral head centres in the atlas, from the skin (both sides at the same depth and height, ~47 mm from the
# lateral skin of the shoulder, 39 % of the shoulder's depth from the front; male body: 52 mm / 39 %).
HEAD_TARGET = {'l': np.array([0.167, 0.556, -0.088]), 'r': np.array([-0.181, 0.556, -0.088])}
FACES = {'clavicle': 1600, 'scapula': 5500, 'humerus': 6000, 'radius': 2600, 'ulna': 2800}

SHOULDER_SOFT = ('trapezius', 'pectoralis', 'serratus-anterior', 'latissimus', 'rhomboid', 'levator-scapulae',
                 'omohyoid', 'subclavius', 'deltoid', 'coracoclavicular', 'acromioclavicular', 'sternoclavicular',
                 'coracoacromial', 'axillary', 'subclavian', 'brachial-plexus', 'suprascapular', 'thoracoacromial',
                 'costoclavicular', 'cephalic', 'conoid-ligament', 'trapezoid-ligament', 'subscapular',
                 'thoracodorsal', 'transverse-scapular', 'lateral-pectoral')


def soft_ids(f: Ctx) -> list[str]:
    out = []
    for r in f.cat['structures']:
        if not r.get('count') or r.get('system') not in ('muscular', 'connective', 'arterial', 'venous', 'nervous',
                                                         'lymphatic'):
            continue
        reg = r.get('regions') or []
        if 'upper-limb-l' in reg or 'upper-limb-r' in reg or any(k in r['id'] for k in SHOULDER_SOFT):
            out.append(r['id'])
    return out


def male_onto(m: Ctx, sid, V, F, log=print):
    """Male bone `sid` fitted onto the new female bone (similarity + affine + smooth warp): (male points,
    their places on the female bone) = a dense male->female correspondence for the soft tissue."""
    MV, MF = weld(m.soup(sid), 1e-6)
    s, R, t, _ = similarity_icp(MV, V)
    M1 = s * MV @ R.T + t
    A, b = affine_icp(M1, surface_samples(V, F, .0015))
    M2 = nonrigid_fit(M1 @ A.T + b, MF, V, F, n_ctrl=30, sigma=.03, robust=.004, log=log, tag=sid + ' (male->female)')
    return MV, M2


def build_side(f: Ctx, m: Ctx, side: str, skin, log=print) -> tuple[dict, list, list]:
    """New bones {id: (V, F)} of one side, the bone motions [(old points, None, map)] and the male->new female
    bone correspondences [(male points, female points)] for the soft tissue."""
    sfx = '-' + side
    S_ = SIDES[side]
    cur = {k: weld(f.soup(k + sfx), 1e-6) for k in ('clavicle', 'scapula', 'humerus', 'radius', 'ulna')}
    motions = []
    # ---- girdle
    S0, S0F = raw_bone(f'UPPER_EXTREMITY_{S_}', f'SCAPULA_{S_}')
    C0, C0F = raw_bone(f'UPPER_EXTREMITY_{S_}', f'CLAVICLE_{S_}')
    H0, H0F = raw_bone(f'UPPER_EXTREMITY_{S_}', f'HUMERUS_{S_}')
    Ts, rms = best_rigid(S0, cur['scapula'][0])
    log(f'  {side}: scan scapula on the atlas one: rms {rms * 1000:.1f} mm')
    c_scan, _ = head_centre(H0, S0[signed(S0, H0, H0F) < .006])
    man = weld(f.soup('manubrium'), 1e-6)
    ribs = union_mesh([weld(f.soup(r['id']), 1e-6) for r in f.cat['structures']
                       if r.get('count') and r['id'].endswith('rib' + sfx)])
    # (a prior toward the male scapular plane was tried: the female thorax does not allow the left scapula
    # to lose its ~12 deg extra anterior tilt without leaving the head target, so it is not used)
    Gc, Gs = solve_girdle(Ts(C0), C0F, Ts(S0), S0F, Ts(c_scan[None])[0], HEAD_TARGET[side], man, ribs, log)
    clav = clean_bone(Gc(Ts(C0)), C0F, FACES['clavicle'])
    scan_scap = Gs(Ts(S0))
    MS, MF = weld(m.soup('scapula' + sfx), 1e-6)
    s, R, t, _ = similarity_icp(MS, scan_scap)
    M1 = s * MS @ R.T + t
    A, b = affine_icp(M1, surface_samples(scan_scap, S0F, .0015))
    M2 = nonrigid_fit(M1 @ A.T + b, MF, scan_scap, S0F, n_ctrl=40, sigma=.035, robust=.003, log=log, tag='scapula ' + side)
    scap = clean_bone(M2, MF, FACES['scapula'], smooth=3)
    motions.append((surface_samples(*cur['clavicle'], .003), None, Gc))
    motions.append((surface_samples(*cur['scapula'], .003), None, Gs))
    # ---- arm
    ec, base, c, r = arm_setup(f, side)
    P = ArmPose(ec, base, c, HEAD_TARGET[side])
    x = solve_arm(P, {**{k: cur[k] for k in ('humerus', 'radius', 'ulna')}, 'skin': skin,
                      **{k: weld(f.soup(k + sfx), 1e-6) for k in ('scaphoid-bone', 'lunate-bone')}}, side, log)
    Th, Tr, Tu = P.hum(x), P.radius(x), P.ulna(x)
    # glenohumeral seat on the new (male-shaped) scapula: 2 mm, along the glenoid normal
    head = Th(c[None])[0]
    patch, g = glenoid_patch(scap[0], head, r)
    PV, PF = union_mesh([(Th(ec['H']), ec['HF'])])
    tt = seat_along(patch, PV, PF, g, .002)       # move the glenoid patch; the arm moves by the opposite
    shift = Rigid(None, -g * tt)
    Th, Tr, Tu = Th.then(shift), Tr.then(shift), Tu.then(shift)
    log(f'  {side}: glenohumeral space 2.0 mm (humerus moved {tt * 1000:+.1f} mm along the glenoid axis); '
        f'head centre {np.round(Th(c[None])[0], 3)}')
    hum = clean_bone(Th(ec['H']), ec['HF'], FACES['humerus'])
    # elbow: small translation of the forearm (<= 2 mm) that opens the narrowest joint space (scan: 0.2-0.4 mm)
    rad0, uln0 = Tr(ec['R']), Tu(ec['U'])
    tf = seat_forearm(rad0, uln0, hum)
    Tr, Tu = Tr.then(Rigid(None, tf)), Tu.then(Rigid(None, tf))
    uln = clean_bone(Tu(ec['U']), ec['UF'], FACES['ulna'])
    # radius clear of the ulna (radioulnar joints) without leaving the capitulum: translation <= 1.5 mm
    rad0 = Tr(ec['R'])
    tr = seat_forearm(rad0, np.zeros((0, 3)), uln, ulnar=0, radial=.0008, extra=(hum, .0015), limit=.0015)
    Tr = Tr.then(Rigid(None, tr))
    rad = clean_bone(Tr(ec['R']), ec['RF'], FACES['radius'])
    log(f'  {side}: elbow spaces: ulna-humerus {signed(uln[0], *hum).min() * 1000:.1f} mm, radius-humerus '
        f'{signed(rad[0], *hum).min() * 1000:.1f} mm, radius-ulna {signed(rad[0], *uln).min() * 1000:.1f} mm '
        f'(forearm moved {np.round(tf * 1000, 1)} mm)')
    for k, T in (('humerus', Th), ('radius', Tr), ('ulna', Tu)):
        src = ec[{'humerus': 'H', 'radius': 'R', 'ulna': 'U'}[k]]
        T_old, _ = best_rigid(src, cur[k][0])
        motions.append((surface_samples(*cur[k], .003), None, T_old.inv().then(T)))
    bones = {'clavicle': clav, 'scapula': scap, 'humerus': hum, 'radius': rad, 'ulna': uln}
    for k, (V, F) in list(bones.items()):
        V2 = tuck_bone(V, skin)
        moved = np.linalg.norm(V2 - V, axis=1).max()
        if moved > 1e-4:
            log(f'  {k}-{side}: surface pushed back under the skin locally (up to {moved * 1000:.1f} mm)')
            if k == 'scapula':
                M2 = M2 + (V2 - V)[cKDTree(V).query(M2)[1]]
        bones[k] = (V2, F)
    corr = [(MS, M2)]
    for k in ('clavicle', 'humerus', 'radius', 'ulna'):
        corr.append(male_onto(m, k + sfx, *bones[k], log=log))
    # ---- hand
    hand, curh = build_hand(f, m, side, rad, uln, skin, log)
    hand = tuck_hand(hand, skin, log, side)
    for k, (V, F) in hand.items():
        if k == 'sesamoid-bones-of-hand':
            bones[k] = (V, F)
            continue
        if k in PHALANGES:
            motions.append((surface_samples(*curh[k], .002), None, Rigid()))
            ms, fs = m.soup(k + sfx), f.soup(k + sfx)
            if len(ms) == len(fs):
                corr.append((ms, fs))
        else:
            T, _ = rigid_between(curh[k][0], V)
            motions.append((surface_samples(*curh[k], .002), None, T))
            corr.append((weld(m.soup(k + sfx), 1e-6)[0], V))
        bones[k] = smooth_small_bone(V, F)
    reseat_cmc(bones, log, side)
    open_finger_joints(bones, log, side)
    limb = {'H': Th, 'R': Tr, 'U': Tu, 'elbow': Th(ec['hinge'][0][None])[0]}
    return bones, motions, corr, limb


def reseat_cmc(bones, log, side, gap=.0012, floor=.00015, mcp_gap=.0012):
    """Carpometacarpal spaces measured on the final (subdivided, smoothed) meshes: each metacarpal is lengthened
    or shortened along its axis about its head (the MCP joint does not move) until its base is `gap` from its
    own carpal bone and at least `floor` from every carpal."""
    CV, CF = union_mesh([bones[k] for k in CARPALS])
    carp_c = CV.mean(0)
    msgs = []
    for mc in METACARPALS:
        V, F = bones[mc]
        ax = principal_axis(V)
        if (carp_c - V.mean(0)) @ ax < 0:
            ax = -ax                                  # toward the carpus
        t = (V - V.mean(0)) @ ax
        h = V[t < np.quantile(t, .05)].mean(0)        # head end
        th = (V - h) @ ax
        own = bones[CMC_PARTNER[mc]]

        def mesh(lmb):
            return V + np.outer(th * (lmb - 1), ax)

        def ok(lmb):
            W = mesh(lmb)
            base = W[th > np.quantile(th, .8)]
            return min(signed(base, *own).min() - gap, signed(base, CV, CF).min() - floor)
        lo, hi = .85, 1.15
        if ok(hi) > 0:                                # still too far even when lengthened: take the longest
            lmb = hi
        elif ok(lo) < 0:
            lmb = lo
        else:
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if ok(mid) > 0 else (lo, mid)
            lmb = lo
        V = mesh(lmb)
        # MCP: the same along the axis about the base (the CMC joint does not move), head to `mcp_gap`
        o = mc.split('-')[0]
        PP = bones[finger(o)[0]]
        b0 = V[th > np.quantile(th, .95)].mean(0)
        tb = (b0 - V) @ ax                                # >= 0, growing toward the head

        def mesh2(k):
            return V - np.outer(tb * (k - 1), ax)

        def ok2(k):
            return signed(PP[0], mesh2(k), F).min() - mcp_gap
        lo, hi = .9, 1.1
        if ok2(hi) > 0:
            k = hi
        elif ok2(lo) < 0:
            k = lo
        else:
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if ok2(mid) > 0 else (lo, mid)
            k = lo
        V2 = mesh2(k)
        bones[mc] = (V2, F)
        cmc = signed(V2[th > np.quantile(th, .8)], *own).min()
        mcp = signed(PP[0], V2, F).min()
        msgs.append(f'{o} CMC {cmc * 1000:.1f} MCP {mcp * 1000:.1f}')
    log(f'  hand {side}: carpometacarpal spaces on the final meshes (mm): ' + ', '.join(msgs))


def open_finger_joints(bones, log, side, gap=.0009):
    """Interphalangeal spaces of at least `gap`: where two phalanges come closer (the smoothing rounds them
    into each other), both are shortened at that joint along their own axis (about their far ends)."""
    msgs = []
    for o in ORD:
        ch = finger(o)
        for a, b in zip(ch[:-1], ch[1:]):
            for _ in range(3):
                Va, Fa = bones[a]; Vb, Fb = bones[b]
                g = signed(Vb, Va, Fa).min()
                if g >= gap:
                    break
                d = (gap - g) / 2 + .0001
                ca, cb = Va.mean(0), Vb.mean(0)
                for k, V, F, toward in ((a, Va, Fa, cb), (b, Vb, Fb, ca)):
                    ax = principal_axis(V)
                    if (toward - V.mean(0)) @ ax < 0:
                        ax = -ax
                    t = (V - V.mean(0)) @ ax
                    far, L = t.min(), np.ptp(t)
                    V2 = V + np.outer((t - far) * (-d / L), ax)
                    bones[k] = (V2, F)
            msgs.append(f'{b.split("-")[0]}-{o}: {signed(bones[b][0], *bones[a]).min() * 1000:.1f}')
    log(f'  hand {side}: interphalangeal spaces (mm) ' + ', '.join(msgs))


def tuck_bone(V, skin, depth=.002, sigma=.010, log=None, tag=''):
    """Local, smooth push of a bone's surface back under the skin where it comes closer than `depth` (e.g. the
    acromion or an epicondyle a few mm out of the fixed skin): Gaussian-spread inward displacement."""
    KV, KF = skin
    V = V.copy()
    for _ in range(4):
        S, I, C, _ = igl.signed_distance(V, KV, KF)
        bad = S > -depth
        if not bad.any():
            break
        n = (V[bad] - C[bad]) * np.sign(S[bad])[:, None]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        push = -n * (S[bad] + depth + .0002)[:, None]
        d, j = cKDTree(V[bad]).query(V, k=min(16, bad.sum()))
        d = d.reshape(len(V), -1); j = j.reshape(len(V), -1)
        w = np.exp(-d ** 2 / (2 * sigma ** 2))
        disp = np.einsum('nk,nkd->nd', w, push[j]) / np.maximum(w.sum(1, keepdims=True), 1e-12)
        V += disp * np.minimum(w.max(1), 1)[:, None]
    return V


def tuck_hand(hand, skin, log, side, depth=.0012):
    """Translate hand bones that come closer than `depth` to the skin (or out of it) back inside."""
    KV, KF = skin
    out = dict(hand)
    for k, (V, F) in hand.items():
        for _ in range(6):
            S, I, C, _ = igl.signed_distance(V, KV, KF)
            bad = S > -depth
            if not bad.any():
                break
            N = (V - C) * np.sign(S)[:, None]
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            n = N[bad].mean(0); n /= np.linalg.norm(n)
            V = V - n * (S[bad].max() + depth + .0002)
        if not np.allclose(V, hand[k][0]):
            log(f'    {k}{"-" + side}: moved {np.linalg.norm(V[0] - hand[k][0][0]) * 1000:.1f} mm under the skin')
        out[k] = (V, F)
    return out


def rotate_normals(N, fo, fn):
    """Rotate per-vertex normals N (soup, 3 per face) by the rotation taking each face's old normal fo to its new
    normal fn (Rodrigues), so the soft tissue keeps its own shading."""
    fo = np.repeat(fo, 3, 0); fn = np.repeat(fn, 3, 0)
    k = np.cross(fo, fn); s = np.linalg.norm(k, axis=1); c = np.einsum('ij,ij->i', fo, fn)
    k = k / np.maximum(s, 1e-12)[:, None]
    return (N * c[:, None] + np.cross(k, N) * s[:, None] + k * np.einsum('ij,ij->i', k, N)[:, None] * (1 - c)[:, None])


def soup_face_normals(P):
    T = P.reshape(-1, 3, 3)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


W_NEAR, W_FAR = .030, .060       # male re-placement weight: full within W_NEAR of an arm bone, none past W_FAR
AXIAL_HINT = ('rib', 'sternum', 'manubrium', 'vertebra', 'sacrum', 'coccyx', 'atlas', 'axis', 'cranium', 'mandible',
              'hyoid', 'hip-bone', 'ilium')


# joint ligaments / capsules that lie on the bones: re-placed wholly from the male (then lifted off the bone)
JOINT_SOFT = ('coracoclavicular', 'collateral-ligament', 'annular-ligament', 'quadrate-ligament', 'articular-capsule-of-elbow',
              'articular-capsule-of-glenohumeral', 'acromioclavicular', 'coracoclavicular', 'trapezoid-ligament',
              'conoid-ligament', 'coracoacromial', 'coracohumeral', 'glenohumeral-ligament', 'transverse-humeral',
              'oblique-cord', 'interosseous-membrane-of-forearm', 'radio-ulnar', 'radioulnar', 'glenoid-labrum',
              'superior-transverse-scapular', 'inferior-transverse-scapular')


# shoulder-girdle tissue that also belongs to the trunk: blended (male near the arm bones, present further out)
TRUNK_SOFT = ('trapezius', 'pectoralis', 'serratus', 'latissimus', 'rhomboid', 'levator-scapulae', 'omohyoid',
              'subclavian', 'axillary-lymph', 'thoracoacromial', 'lateral-thoracic', 'thoracodorsal',
              'long-thoracic', 'brachiocephalic')


THIN_SYSTEMS = ('nervous', 'arterial', 'venous', 'lymphatic')
# superficial forearm muscles thickened by 1 mm: the decimated Z-Anatomy muscles leave gaps over the ridges of
# the (real, BoneHub) ulna and epicondyles, wider than on the male
INFLATE_HINT = ('anconeus', 'extensor-carpi-ulnaris', 'extensor-digitorum', 'extensor-digiti-minimi',
                'extensor-carpi-radialis', 'brachioradialis', 'flexor-carpi-ulnaris', 'supinator')
INFLATE = ()


def inflate(V, F, d):
    """Offset a mesh outward by d along its area-weighted vertex normals (outward = positive signed volume)."""
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    if np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() < 0:
        n = -n
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return V + n * d


def soup_graph(P):
    """Welded vertices of a soup: (V, F, inverse index soup->V, neighbour lists as CSR adjacency)."""
    import scipy.sparse as sp
    q = np.round(P / 1e-7).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    F = inv.reshape(-1, 3)
    n = len(first)
    i = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return P[first], inv, A


def smooth_disp(D, A, iters=8, lam=.5, spike=.015):
    """Displacements on a mesh graph: a vertex that jumps > `spike` from the mean of its neighbours takes that
    mean (repeated), then a few Laplacian smoothing passes."""
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    for _ in range(6):
        mean = A @ D / deg
        bad = np.linalg.norm(D - mean, axis=1) > spike
        if not bad.any():
            break
        D[bad] = mean[bad]
    for _ in range(iters):
        D = D + lam * (A @ D / deg - D)
    return D


def lift_off(Vw, A, bones_sdf, clearance=.0005, iters=4, diffuse=6, rigid=False):
    """Move mesh vertices that are inside (or within `clearance` of) the bones out of them along the bone normal,
    the push diffused smoothly over the structure (no single vertices left behind)."""
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    for _ in range(iters):
        sd, n = bones_sdf(Vw)
        bad = sd < clearance
        if not bad.any():
            break
        push = np.zeros_like(Vw)
        push[bad] = n[bad] * (clearance - sd[bad] + .0002)[:, None]
        w = bad.astype(float)[:, None]
        for _ in range(diffuse):                       # spread the push to the neighbours, keep the full push
            if rigid:                                  # thin tubes (nerves, vessels): the whole section moves
                has = (np.linalg.norm(push, axis=1) > 0).astype(float)[:, None]
                cnt = A @ has
                push2 = (A @ push) / np.maximum(cnt, 1)
                push = np.where(bad[:, None], push, np.where(cnt > 0, push2, 0.0))
                continue
            push2 = A @ push / deg
            w2 = A @ w / deg
            push = np.where(bad[:, None], push, push2 * .8)
            w = np.maximum(w, w2)
        Vw = Vw + push
    return Vw


class BonesSDF:
    """Signed distance + outward normal of the union of the new bones (exact, igl), for points near them."""

    def __init__(self, V, F):
        self.V, self.F = V, F
        self.tree = cKDTree(surface_samples(V, F, .002))

    def __call__(self, X):
        sd = np.full(len(X), 1.0); n = np.zeros_like(X)
        near = self.tree.query(X)[0] < .03
        if near.any():
            S, I, C, _ = igl.signed_distance(X[near], self.V, self.F)
            nn = (X[near] - C) * np.sign(S)[:, None]
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            fn = face_normals_of(self.V, self.F, I)
            nn = np.where((np.abs(S) < 1e-5)[:, None], fn, nn)
            sd[near] = S; n[near] = nn
        return sd, n


class SkinDepth:
    """Depth under the (closed) skin and the inward normal, for points near it: same interface as BonesSDF, so
    lift_off() can keep tissue under the skin with a smooth push."""

    def __init__(self, V, F):
        self.V, self.F = V, F
        self.tree = cKDTree(surface_samples(V, F, .003))

    def __call__(self, X):
        sd = np.full(len(X), 1.0); n = np.zeros_like(X)
        near = np.ones(len(X), bool)                   # all points: tissue can lie far outside the skin
        if near.any():
            S, I, C, _ = igl.signed_distance(X[near], self.V, self.F)
            nn = (C - X[near]) * np.sign(S)[:, None]          # inward
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            fn = -face_normals_of(self.V, self.F, I)
            nn = np.where((np.abs(S) < 1e-5)[:, None], fn, nn)
            sd[near] = -S; n[near] = nn
        return sd, n


def face_normals_of(V, F, I):
    T = V[F[I]]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def male_points_for(M, P0):
    """A male position for every vertex of a female structure whose mesh is not the male one (it is the male mesh
    warped and decimated): fit the male mesh onto the present female one (similarity + smooth warp), then each
    female vertex takes the male point of its nearest fitted vertex, plus the small residual offset."""
    MV, MF = weld(M, 1e-7)
    FV, FF = weld(P0, 1e-7)
    try:
        # the two bodies stand in the same orientation: start from the identity, never from a PCA flip
        s, R, t, _ = icp(MV, FV, iters=60, trim=.9, init=(1.0, np.eye(3), FV.mean(0) - MV.mean(0)))
        s, R, t, _ = icp(MV, FV, iters=40, scale=True, trim=.9, init=(s, R, t))
        if np.degrees(Rotation.from_matrix(R).magnitude()) > 35:
            return None
        M1 = s * MV @ R.T + t
        fit = nonrigid_fit(M1, MF, FV, FF, n_ctrl=min(30, len(MV) // 4), sigma=.02, robust=.004, log=lambda *a: None)
    except Exception:
        return None
    d, j = cKDTree(fit).query(P0)
    if np.median(d) > .002:
        return None
    Q = MV[j] + (P0 - fit[j]) / max(s, 1e-6) @ R
    return Q, d


def warp_soft(f: Ctx, m: Ctx, motions, corr, new_bones, skin, log=print):
    """Soft tissue of the upper limb and shoulder girdle follows the new bones. Same topology; returns {id: (P, N)}.

    * Near the arm bones the tissue is re-placed from the male body (where it sits correctly on correctly
      oriented bones): male point + smooth male->female displacement taken from the bone correspondences;
      joint ligaments and capsules (JOINT_SOFT) wholly so. Further out it keeps its present place, moved only by
      the smooth field of the bone motions (fading to zero at 4 cm), so superficial layers stay under the skin.
    * Per structure the resulting displacement is smoothed on the mesh (isolated jumps > 1.5 cm replaced by
      their neighbours, then Laplacian passes); the parts left inside a new bone are pushed out along the bone
      normal with the push diffused over the structure; everything is kept >= 0.5 mm under the skin.
    Structures whose topology differs from the male one only get the bone-motion field."""
    old = np.concatenate([o for o, _, T in motions])
    disp = np.concatenate([T(o) - o for o, _, T in motions])
    field = BoneField(old, disp)
    mpts = np.concatenate([a for a, b in corr])
    mdisp = np.concatenate([b - a for a, b in corr])
    mfield = BoneField(mpts, mdisp, r0=1.0, r1=2.0, k=32, soft=.006)       # no fall-off: the whole male->female map
    mtree = cKDTree(mpts)
    ax = [r['id'] for r in m.cat['structures'] if r.get('count') and r.get('system') == 'skeletal'
          and any(h in r['id'] for h in AXIAL_HINT)]
    atree = cKDTree(np.concatenate([m.soup(i)[::3] for i in ax]))
    bones = BonesSDF(*union_mesh([b for k, b in new_bones.items() if not k.startswith('sesamoid')]))
    skin_depth = SkinDepth(*skin)
    out, moved = {}, []
    n_male = n_lift = n_skin = 0
    for sid in soft_ids(f):
        P0 = f.soup(sid)
        P, fall = field(P0)
        Q = None
        ok = None                                  # per-vertex trust in the male match (decimated structures)
        if sid in m.by_id and m.by_id[sid]['count'] == len(P0):
            Q = m.soup(sid)
        elif sid in m.by_id and m.by_id[sid]['count'] > 0:
            r = male_points_for(m.soup(sid), P0)
            if r is not None:
                Q, dfit = r
                ok = 1 - smoothstep((dfit - .0015) / .002)
        if Q is not None:
            pred = mfield(Q)[0]
            if np.median(np.linalg.norm(pred - P, axis=1)) > .06:      # failed male match: keep the bone field
                Q = None
        if Q is not None:
            reg = f.by_id[sid].get('regions') or []
            limb = ('upper-limb-l' in reg or 'upper-limb-r' in reg) and not any(k in sid for k in TRUNK_SOFT)
            if limb or any(k in sid for k in JOINT_SOFT):
                w = np.ones(len(Q))               # arm and forearm tissue: wholly from the male, on the new bones
            else:
                da = mtree.query(Q)[0]
                dx = atree.query(Q)[0]
                w = (1 - smoothstep((da - W_NEAR) / (W_FAR - W_NEAR))) * np.clip((dx - da) / .010 + .5, 0, 1)
            if ok is not None:
                w = w * ok
            P = P + w[:, None] * (pred - P)
            n_male += 1
        if np.abs(P - P0).max() < .0003:
            continue
        # smooth the displacement on the structure's own mesh
        V0, inv, A = soup_graph(P0)
        D = np.zeros_like(V0); cnt = np.zeros(len(V0))
        np.add.at(D, inv, P - P0); np.add.at(cnt, inv, 1)
        D = smooth_disp(D / cnt[:, None], A)
        Vw = V0 + D
        # joint ligaments / capsules hug the new bones: parts floating > 3 mm off are drawn back to ~1.5 mm
        if any(k in sid for k in JOINT_SOFT):
            sd, nb = bones(Vw)
            far = (sd > .003) & (sd < .05)
            if far.any():
                D = np.zeros_like(Vw)
                D[far] = -nb[far] * (sd[far] - .0015)[:, None]
                D = smooth_disp(D, A, iters=6, spike=1.0)
                Vw = Vw + D
        # out of the new bones
        thin = f.by_id[sid].get('system') in THIN_SYSTEMS
        if sid in INFLATE or any(k in sid for k in INFLATE_HINT):
            Vw = inflate(Vw, inv.reshape(-1, 3), .001)
        sd, _ = bones(Vw)
        if (sd < .0005).any():
            Vw = lift_off(Vw, A, bones, diffuse=12 if thin else 6, rigid=thin); n_lift += 1
        # >= 0.7 mm under the skin, smooth push (thin tubes moved whole, so they stay round)
        sk, _ = skin_depth(Vw)
        if (sk < .0007).any():
            Vw = lift_off(Vw, A, skin_depth, clearance=.0007, iters=5, diffuse=12 if thin else 8, rigid=thin)
            n_skin += 1
        P = Vw[inv]
        d = np.linalg.norm(P - P0, axis=1)
        N = rotate_normals(f.normals(sid), soup_face_normals(P0), soup_face_normals(P))
        out[sid] = (P.astype('f8'), N)
        moved.append((sid, float(d.max() * 1000), float(np.median(d) * 1000)))
    moved.sort(key=lambda r: -r[1])
    log(f'  soft tissue following the bones: {len(out)} structures ({n_male} re-placed from the male near the '
        f'bones, {n_lift} lifted off the bones, {n_skin} brought under the skin); largest moves (max/median mm): '
        + ', '.join(f'{s} {a:.0f}/{b:.0f}' for s, a, b in moved[:8]))
    return out, moved


def twin_maps(src, dst, limbs, new_bones):
    """x (the mirror image of a point of side `src`) -> side `dst`, blended over the bones like skinning: per
    bone a map (humerus/radius/ulna: exact, through the scan frame; scapula/clavicle: rigid fit of the mirrored
    `src` bone on the `dst` one), weighted by 1/(d^2 + 8 mm^2) to each mirrored `src` bone."""
    ec = elbow_complex('l')
    mir = Rigid(np.diag([-1.0, 1, 1]), np.zeros(3))
    maps, trees = [], []
    for k in ('H', 'R', 'U'):
        raw = ec[k][::3]
        maps.append(mir.then(limbs[src][k].inv()).then(mir).then(limbs[dst][k]))
        trees.append(cKDTree(mir(limbs[src][k](raw if src == 'l' else raw * [-1, 1, 1]))))
    for k in ('scapula', 'clavicle'):
        A = mir(new_bones[f'{k}-{src}'][0]); B = new_bones[f'{k}-{dst}'][0]
        _, R, t, _ = icp(A, B, iters=80, trim=.95, init=(1.0, np.eye(3), B.mean(0) - A.mean(0)))
        maps.append(Rigid(R, t)); trees.append(cKDTree(A[::2]))

    def lr(X):
        d = np.stack([t.query(X)[0] for t in trees], 1)
        w = 1.0 / (d ** 2 + .008 ** 2)
        w /= w.sum(1, keepdims=True)
        return sum(w[:, i:i + 1] * maps[i](X) for i in range(len(maps)))
    return lr


def mirrored_twin(f, soft, sid, src, lr):
    """The `src` twin of structure `sid` (final geometry), mirrored, triangles kept outward, carried by `lr`."""
    twin = sid[:-2] + '-' + src
    PL = soft[twin][0] if twin in soft else f.soup(twin)
    NL = soft[twin][1] if twin in soft else f.normals(twin)
    PM = (PL * [-1, 1, 1]).reshape(-1, 3, 3)[:, [0, 2, 1]].reshape(-1, 3)
    NM = (np.asarray(NL, 'f8') * [-1, 1, 1]).reshape(-1, 3, 3)[:, [0, 2, 1]].reshape(-1, 3)
    return lr(PM), PM, NM


def settle(f, sid, P, bones, skin_depth):
    """Keep a structure >= 0.5 mm off the bones and >= 0.7 mm under the skin (smooth pushes)."""
    V0, inv, A = soup_graph(P)
    Vw = V0.copy()
    thin = f.by_id[sid].get('system') in THIN_SYSTEMS
    if any(k in sid for k in JOINT_SOFT):                 # ligaments / capsules hug the bones
        sd, nb = bones(Vw)
        far = (sd > .003) & (sd < .05)
        if far.any():
            D = np.zeros_like(Vw)
            D[far] = -nb[far] * (sd[far] - .0015)[:, None]
            Vw = Vw + smooth_disp(D, A, iters=6, spike=1.0)
    sd, _ = bones(Vw)
    if (sd < .0005).any():
        Vw = lift_off(Vw, A, bones, diffuse=12 if thin else 6, rigid=thin)
    sk, _ = skin_depth(Vw)
    if (sk < .0007).any():
        Vw = lift_off(Vw, A, skin_depth, clearance=.0007, iters=5, diffuse=12 if thin else 8, rigid=thin)
    return Vw[inv]


# shoulder structures that are clean on one side only: replaced by the mirrored twin of the clean side
SHOULDER_FROM = {'l': ('scapular-spinal-part-of-deltoid-muscle', 'acromioclavicular-ligament',
                       'articular-capsule-of-acromioclavicular-joint', 'articular-disc-of-acromioclavicular-joint',
                       'articular-capsule-of-glenohumeral-joint', 'coracohumeral-ligament',
                       'superior-glenohumeral-ligament', 'middle-glenohumeral-ligament',
                       'inferior-glenohumeral-ligament', 'coraco-acromial-ligament'),
                 'r': ('clavicular-part-of-deltoid-muscle',)}


def draw_onto_twin(f, soft, sid, src, lr, centre, blend, bones, skin_depth):
    """Draw structure `sid` onto the surface of its mirrored `src` twin, fully within blend[0] of `centre`,
    not at all past blend[1] (smooth, same topology)."""
    cur = soft[sid][0] if sid in soft else f.soup(sid)
    T, _, _ = mirrored_twin(f, soft, sid, src, lr)
    TV, TF = weld(T, 1e-7)
    _, _, C = igl.point_mesh_squared_distance(cur, TV, TF)
    d = np.linalg.norm(cur - centre, axis=1)
    w = 1 - smoothstep((d - blend[0]) / (blend[1] - blend[0]))
    V0, inv, A = soup_graph(cur)
    D = np.zeros_like(V0); cnt = np.zeros(len(V0))
    np.add.at(D, inv, (C - cur) * w[:, None]); np.add.at(cnt, inv, 1)
    D = smooth_disp(D / cnt[:, None], A, iters=10, spike=.01)
    P = settle(f, sid, (V0 + D)[inv], bones, skin_depth)
    N0 = soft[sid][1] if sid in soft else f.normals(sid)
    return P, rotate_normals(N0, soup_face_normals(cur), soup_face_normals(P))


# right pectoralis major: its part next to the arm takes the shape of the (clean) left one; the part near the
# sternum is untouched
PECTORAL_BLEND = ('clavicular-head-of-pectoralis-major-muscle', 'sternocostal-head-of-pectoralis-major-muscle',
                  'abdominal-part-of-pectoralis-major-muscle')


def mirror_fixes(f: Ctx, soft, limbs, new_bones, skin, log=print, near=.10, frac=.3, reach=.30, shoulder=.10,
                 blend=(.07, .12)):
    """Right elbow: the right arm skeleton is the mirror of the left one, but its elbow soft tissue (re-placed from
    the male over a humerus that had to turn ~110 deg) stays ragged.
    * Structures lying mostly around the right elbow (>= `frac` of the points within `near`, none further than
      `reach`, none within `shoulder` of the humeral head) are replaced by their mirrored left twin.
    * Structures that only pass the elbow (biceps, triceps, long flexors...) are drawn, near the elbow only (full
      within blend[0], none past blend[1]), onto the surface of their mirrored left twin: no step between the
      replaced and the kept structures.
    Shoulder: the few structures clean on one side only (SHOULDER_FROM) are replaced by the mirrored twin.
    Twins may differ in vertex count (the mesh of the twin is used)."""
    bones = BonesSDF(*union_mesh([b for k, b in new_bones.items() if not k.startswith('sesamoid')]))
    skin_depth = SkinDepth(*skin)
    lr = twin_maps('l', 'r', limbs, new_bones)
    elbow = limbs['r']['elbow']
    HV = new_bones['humerus-r'][0]
    head = HV[np.argmax(np.linalg.norm(HV - elbow, axis=1))]
    out, full, part = {}, [], []
    for sid in soft_ids(f):
        if not sid.endswith('-r'):
            continue
        twin = sid[:-2] + '-l'
        if twin not in f.by_id or not f.by_id[twin].get('count') or any(k in sid for k in TRUNK_SOFT):
            continue
        cur = soft[sid][0] if sid in soft else f.soup(sid)
        d = np.linalg.norm(cur - elbow, axis=1)
        if (d < near).mean() >= frac and d.max() <= reach and np.linalg.norm(cur - head, axis=1).min() >= shoulder:
            P, PM, NM = mirrored_twin(f, soft, sid, 'l', lr)
            P = settle(f, sid, P, bones, skin_depth)
            out[sid] = (P, rotate_normals(NM, soup_face_normals(PM), soup_face_normals(P)))
            full.append(sid)
        elif (d < blend[1]).mean() > .03:
            T, _, _ = mirrored_twin(f, soft, sid, 'l', lr)
            TV, TF = weld(T, 1e-7)
            _, _, C = igl.point_mesh_squared_distance(cur, TV, TF)
            w = 1 - smoothstep((d - blend[0]) / (blend[1] - blend[0]))
            V0, inv, A = soup_graph(cur)
            D = np.zeros_like(V0); cnt = np.zeros(len(V0))
            np.add.at(D, inv, (C - cur) * w[:, None]); np.add.at(cnt, inv, 1)
            D = smooth_disp(D / cnt[:, None], A, iters=10, spike=.01)
            P = settle(f, sid, (V0 + D)[inv], bones, skin_depth)
            N0 = soft[sid][1] if sid in soft else f.normals(sid)
            out[sid] = (P, rotate_normals(N0, soup_face_normals(cur), soup_face_normals(P)))
            part.append(sid)
    log(f'  right elbow: {len(full)} structures replaced by their mirrored left twins, {len(part)} drawn onto '
        f'their twin near the elbow: ' + ', '.join(full) + ' | ' + ', '.join(part))
    done = []
    for dst, names in SHOULDER_FROM.items():
        src = 'r' if dst == 'l' else 'l'
        lr2 = twin_maps(src, dst, limbs, new_bones)
        for name in names:
            sid = f'{name}-{dst}'
            if sid not in f.by_id or f'{name}-{src}' not in f.by_id:
                continue
            P, PM, NM = mirrored_twin(f, soft, sid, src, lr2)
            P = settle(f, sid, P, bones, skin_depth)
            out[sid] = (P, rotate_normals(NM, soup_face_normals(PM), soup_face_normals(P)))
            done.append(sid)
    lr3 = twin_maps('l', 'r', limbs, new_bones)
    merged = {**soft, **out}
    blended = []
    for name in PECTORAL_BLEND:
        sid = name + '-r'
        if sid in f.by_id and name + '-l' in f.by_id:
            out[sid] = draw_onto_twin(f, merged, sid, 'l', lr3, head, (.07, .12), bones, skin_depth)
            blended.append(sid)
    log('  shoulder: replaced by the mirrored other side: ' + ', '.join(done)
        + '; drawn onto the mirrored left one next to the arm: ' + ', '.join(blended))
    return out


def build(ctx: Ctx, log=print) -> Patch:
    from asset_patch import load
    m = load(ROOT / 'assets')
    skin = weld(ctx.soup('skin'), 1e-6)
    patch = Patch()
    bones_all, motions_all = {}, []
    import os, pickle
    cache = os.environ.get('SUPERIOR_BONES_CACHE')     # development only: reuse the bones of a previous run
    if cache and Path(cache).exists():
        bones_all, motions_all, corr_all, limbs = pickle.loads(Path(cache).read_bytes())
    else:
        corr_all, limbs = [], {}
        for side in 'lr':
            log(f'superior {side}:')
            bones, motions, corr, limbs[side] = build_side(ctx, m, side, skin, log)
            motions_all += motions
            corr_all += corr
            for k, (V, F) in bones.items():
                bones_all[f'{k}-{side}'] = (V, F)
        if cache:
            Path(cache).write_bytes(pickle.dumps((bones_all, motions_all, corr_all, limbs)))
    before = after = 0
    for sid, (V, F) in bones_all.items():
        b, nm = open_edges(V, F)
        assert (b, nm) == (0, 0), f'{sid}: open mesh {b, nm}'
        P, N = to_soup(V, F, 60)
        patch.replace[sid] = (P, N)
        before += ctx.by_id[sid]['count'] // 3; after += len(F)
    patch.update['scapula-l'] = {'source': 'Z-Anatomy (adaptat)'}
    patch.update['scapula-r'] = {'source': 'Z-Anatomy (adaptat)'}
    soft, _ = warp_soft(ctx, m, motions_all, corr_all, bones_all, skin, log)
    soft.update(mirror_fixes(ctx, soft, limbs, bones_all, skin, log))
    patch.replace.update(soft)
    log(f'superior: bones {before} -> {after} triangles ({after - before:+d})')
    return patch
