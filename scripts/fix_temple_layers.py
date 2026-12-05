#!/usr/bin/env python3
"""Temple: put the superficial layers in order, with clear space between them.

From the skin inwards: auricularis anterior / superior, temporoparietalis, temporal fascia, temporalis.
In both bodies these thin sheets lay within about a millimetre of each other and their coarse triangles
cut through one another (ragged patches on the temporalis when only the muscles are shown).

Every sheet is laid at its own depth under the skin (measured to the closest skin point), thin, and the
whole stack is squeezed where there is little room down to the temporalis or the bone. Works on either
body and gives the same result when run again:

    ~/.venvs/atlas/bin/python scripts/asset_patch.py apply --src assets --out <dir> fix_temple_layers
"""
from __future__ import annotations

import igl
import numpy as np

from asset_patch import Ctx, Patch, weld

# mid depth under the skin and half thickness (m) where there is room for the full stack
LAYERS = {'auricularis-anterior': (.0007, .00025), 'auricularis-superior': (.0007, .00025),
          'temporoparietalis-muscle': (.0017, .00025), 'temporal-fascia': (.0027, .00025)}
STACK = .0036          # depth at which the temporalis may begin under the full stack
ROOM_MIN = .0026       # the temporalis is pushed in where it leaves less room than this
FOOT_IN, FOOT_OUT = .005, .012   # full correction this close to another sheet of the stack, none beyond
MAX_EDGE = .0045       # coarser sheets are subdivided once so they follow the skin


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def subdivide(soup: np.ndarray, nrm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle into four (midpoints); normals interpolated."""
    a, b, c = soup[0::3], soup[1::3], soup[2::3]
    na, nb, nc = nrm[0::3], nrm[1::3], nrm[2::3]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    nab, nbc, nca = na + nb, nb + nc, nc + na
    tris = np.stack([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], axis=1).reshape(-1, 3)
    nn = np.stack([na, nab, nca, nab, nb, nbc, nca, nbc, nc, nab, nbc, nca], axis=1).reshape(-1, 3)
    return tris, nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)


class Skin:
    """Depth under the outer skin surface, measured along a smooth outward direction.

    The closest skin point is not usable here: the male skin is a shell about 2 mm thick, and near the ear the
    closest surface is the ear canal or the back of the auricle. A ray along the outward direction of an
    ellipsoid around the head, stopped at the first skin face that looks outwards, has neither problem.
    """

    def __init__(self, ctx: Ctx, lo, hi, centre, radii):
        V, F = weld(ctx.soup('skin'))
        F = F[np.all((V[F] > lo - .03).all(axis=2) & (V[F] < hi + .03).all(axis=2), axis=1)]
        self.a = V[F[:, 0]]
        self.e1, self.e2 = V[F[:, 1]] - self.a, V[F[:, 2]] - self.a
        self.fn = np.cross(self.e1, self.e2)
        self.centre, self.radii = centre, radii

    def outward(self, P):
        g = (P - self.centre) / self.radii ** 2
        return g / np.linalg.norm(g, axis=1, keepdims=True)

    def probe(self, P, chunk=150):
        """Depth of each point (positive under the skin, negative outside it) and its outward direction."""
        G = self.outward(P)
        depth = np.full(len(P), np.nan)
        for i in range(0, len(P), chunk):
            o, g = P[i:i + chunk, None, :], G[i:i + chunk, None, :]
            h = np.cross(g, self.e2[None])
            det = (self.e1[None] * h).sum(axis=2)
            ok = np.abs(det) > 1e-14
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            sv = o - self.a[None]
            u = (sv * h).sum(axis=2) * inv
            q = np.cross(sv, self.e1[None])
            v = (g * q).sum(axis=2) * inv
            t = (self.e2[None] * q).sum(axis=2) * inv
            # only faces the ray leaves through (looking outwards) count as skin surface
            hit = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & ((g * self.fn[None]).sum(axis=2) > 0)
            ahead = np.where(hit & (t >= 0), t, np.inf).min(axis=1)
            behind = np.where(hit & (t < 0), -t, np.inf).min(axis=1)
            # already outside when an outward face lies just behind the point (and none closer ahead)
            out = (behind < .008) & (behind < ahead)
            depth[i:i + chunk] = np.where(out, -behind, ahead)
        return depth, G


def head_ellipsoid(ctx: Ctx) -> tuple[np.ndarray, np.ndarray]:
    """Centre and radii of a rough ellipsoid around the head, from the two temporal muscles."""
    both = np.concatenate([ctx.soup('temporalis-muscle-l'), ctx.soup('temporalis-muscle-r')])
    half = (both[:, 0].max() - both[:, 0].min()) / 2
    return (both.min(axis=0) + both.max(axis=0)) / 2, np.array([half, 1.35 * half, 1.25 * half])


def build(ctx: Ctx) -> Patch:
    patch = Patch()
    bones = [r['id'] for r in ctx.cat['structures'] if r.get('count', 0) > 0 and r.get('category') == 'bone'
             and 'head-neck' in (r.get('regions') or [])]
    for side in 'lr':
        tid, fid = f'temporalis-muscle-{side}', f'temporal-fascia-{side}'
        if tid not in ctx.by_id or fid not in ctx.by_id:
            continue
        T = ctx.soup(tid)
        lo, hi = T.min(axis=0), T.max(axis=0)
        skin = Skin(ctx, lo, hi, *head_ellipsoid(ctx))

        # --- temporalis: its outer face is pushed in where it leaves less than ROOM_MIN under the skin
        depth, N = skin.probe(T)
        Tn = ctx.normals(tid)
        push = np.where(np.isfinite(depth), np.clip(ROOM_MIN - depth, 0, None), 0)
        # welded vertices move together
        key = np.unique(np.round(T / 1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
        amount = np.zeros(key.max() + 1)
        np.maximum.at(amount, key, push)
        dirn = np.zeros((key.max() + 1, 3))
        np.add.at(dirn, key, N)
        dirn /= np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-9)
        T2 = T - amount[key][:, None] * dirn[key]
        if amount.max() > 1e-6:
            patch.replace[tid] = (T2.astype('<f4'), Tn)

        # --- room down to the temporalis or the skull, seen from the skin
        deep = [T2] + [ctx.soup(b) for b in bones
                       if np.all(ctx.soup(b).min(axis=0) < hi + .02) and np.all(ctx.soup(b).max(axis=0) > lo - .02)]
        Vd, Fd = weld(np.concatenate(deep))
        # each sheet is corrected wherever it lies over (or under) any other sheet of the stack
        present = [b for b in LAYERS if f'{b}-{side}' in ctx.by_id]
        others = {b: weld(np.concatenate([ctx.soup(f'{o}-{side}') for o in present
                                          if o != b and not (o.startswith('auric') and b.startswith('auric'))]))
                  for b in present}

        for base, (mid, half) in LAYERS.items():
            sid = f'{base}-{side}'
            if sid not in ctx.by_id:
                continue
            P, Pn = ctx.soup(sid), ctx.normals(sid)
            edge = np.median(np.linalg.norm(P[0::3] - P[1::3], axis=1))
            if edge > MAX_EDGE:
                P, Pn = subdivide(P, Pn)
            depth, N = skin.probe(P)
            seen = np.isfinite(depth)
            depth = np.where(seen, depth, 0)
            room = np.sqrt(igl.point_mesh_squared_distance(P + N * depth[:, None], Vd, Fd)[0])
            squeeze = np.clip((room - .0002) / (STACK - .0002), .05, 1)
            facing = np.clip((Pn * N).sum(axis=1), -1, 1)
            target = (mid - half * facing) * squeeze
            foot = np.sqrt(igl.point_mesh_squared_distance(P, *others[base])[0])
            w = (1.0 if base == 'temporal-fascia' else 1 - smoothstep(FOOT_IN, FOOT_OUT, foot)) * seen
            # welded vertices of the same face of the sheet move together
            key = np.unique(np.round(P / 1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
            cnt = np.bincount(key).astype(float)
            move = np.bincount(key, weights=(depth - target) * w) / cnt
            dirn = np.zeros((key.max() + 1, 3))
            np.add.at(dirn, key, N)
            dirn /= np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-9)
            patch.replace[sid] = ((P + move[key][:, None] * dirn[key]).astype('<f4'), Pn)
    return patch
