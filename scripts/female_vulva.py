"""Modelled female external genitalia, perineum and urethra for the HRA female body.

The HRA female reference body (v1.10) has internal genital organs, bladder and ureters, but no
urethra, vulva, clitoris, vestibular bulbs or glands, no perineal muscles, and its skin is a smooth
crotch. No open model of these parts fits this body, so they are built here procedurally (numpy,
deterministic) from standard adult anatomy and placed on this body's own landmarks:

* the midline profile of the crotch skin (a curve in the sagittal plane, `Midline`);
* the pubic symphysis and ischiopubic rami (HRA v1.5 pubis/ischium);
* the bladder neck (HRA v1.10) and the HRA vagina.

The skin is refined locally (conforming edge splits, so it stays closed) and sculpted along that
curve: labial cleft, labia majora, vestibule floor, a shallow vaginal introitus and the urethral
meatus. All other parts are closed meshes. Lengths below are in centimetres (`CM`).
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CM = .01
VERBOSE = False

# Positions of the vulvar landmarks along the crotch midline, given by the height of the
# skin curve in z (anterior +), cm. The urethral meatus lies ~2.5 cm behind the glans,
# the vaginal orifice just behind it, the fourchette ~3.5 cm in front of the anus.
Z_ANTERIOR_COMMISSURE = -0.6
Z_GLANS = -3.0
Z_URETHRAL_ORIFICE = -4.4
Z_VAGINAL_ORIFICE = -6.35
Z_POSTERIOR_COMMISSURE = -8.0
FLOOR_H = .75            # vestibule floor, inward from the original crotch skin
FLOOR_HALF = .42         # half width of the vestibule floor
LABIUM_MAJUS_U = .82     # axis of the labium majus from the midline
VAGINAL_LUMEN = (.9, .32)     # semi-axes (antero-posterior, transverse) of the introitus
VAGINAL_WALL = (1.2, .56)
URETHRA_RADIUS = .3


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def window(x, a, b, c, d):
    """0 before a, rising to 1 at b, 1 until c, falling to 0 at d."""
    return smoothstep(a, b, x) * (1 - smoothstep(c, d, x))


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def smax(a, b, k):
    return -smin(-a, -b, k)


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    return normalize(out)


def section_points(V, F, axis, value):
    T = V[F]
    d = T[:, :, axis] - value
    keep = (d.max(1) > 0) & (d.min(1) < 0)
    T, d = T[keep], d[keep]
    points = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        c = d[:, a] * d[:, b] < 0
        t = d[c, a] / (d[c, a] - d[c, b])
        points.append(T[c, a] + (T[c, b] - T[c, a]) * t[:, None])
    return np.concatenate(points)


def signed_volume(V, F):
    return np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6


def signed_volume_open(V, F, inside):
    """Orientation test for an open patch: positive when normals face away from `inside`."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return (n * (V[F].mean(1) - inside)).sum()


def outward(V, F):
    return (V, F) if signed_volume(V, F) > 0 else (V, F[:, ::-1].copy())


def merge(*meshes):
    points, faces, offset = [], [], 0
    for V, F in meshes:
        points.append(V)
        faces.append(F + offset)
        offset += len(V)
    return np.concatenate(points), np.concatenate(faces)


# ---------------------------------------------------------------- curves and lofts

def spline(points, count):
    """Smooth curve through control points, resampled evenly by arc length."""
    points = np.asarray(points, float)
    chord = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    curve = CubicSpline(chord, points, bc_type='natural')
    dense = curve(np.linspace(0, chord[-1], count * 8))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    target = np.linspace(0, length[-1], count)
    return np.stack([np.interp(target, length, dense[:, k]) for k in range(3)], axis=1)


def frames(path, up):
    """Rotation-minimising frames (double reflection) starting from a reference direction."""
    T = normalize(np.gradient(path, axis=0))
    N = np.zeros_like(path)
    n = np.asarray(up, float) - np.dot(up, T[0]) * T[0]
    N[0] = n / np.linalg.norm(n)
    for i in range(len(path) - 1):
        v1 = path[i + 1] - path[i]
        c1 = v1 @ v1
        if c1 < 1e-20:
            N[i + 1] = N[i]
            continue
        rL = N[i] - 2 / c1 * (v1 @ N[i]) * v1
        tL = T[i] - 2 / c1 * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        N[i + 1] = rL - (2 / c2 * (v2 @ rL) * v2 if c2 > 1e-20 else 0)
        N[i + 1] = normalize(N[i + 1] - (N[i + 1] @ T[i + 1]) * T[i + 1])
    return T, N, np.cross(T, N)


def ellipse(a, b, count=24, phase=0.):
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False) + phase
    return np.stack([a * np.cos(angle), b * np.sin(angle)], axis=-1)


def loft(path, sections, up, closed=False):
    """Closed tube along `path`; `sections[i]` are (K, 2) offsets along the frame N/B."""
    _, N, B = frames(path, up)
    sections = np.asarray(sections, float)
    rings = path[:, None] + sections[..., :1] * N[:, None] + sections[..., 1:] * B[:, None]
    M, K = rings.shape[:2]
    V = rings.reshape(-1, 3)
    i, k = np.meshgrid(np.arange(M if closed else M - 1), np.arange(K), indexing='ij')
    a = i * K + k
    b = ((i + 1) % M) * K + k
    c = ((i + 1) % M) * K + (k + 1) % K
    d = i * K + (k + 1) % K
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    if not closed:
        V = np.concatenate([V, rings[0].mean(0, keepdims=True), rings[-1].mean(0, keepdims=True)])
        s, e = len(V) - 2, len(V) - 1
        ring = np.arange(K)
        F = np.concatenate([F, np.stack([np.full(K, s), (ring + 1) % K, ring], -1),
                            np.stack([np.full(K, e), (M - 1) * K + ring, (M - 1) * K + (ring + 1) % K], -1)])
    return outward(V, F)


def tapered(path, a, b, up, count=20, ends=(.5, .5), phase=0.):
    """Tube with semi-axes a(s), b(s) that closes smoothly (rounded) at both ends."""
    s = np.linspace(0, 1, len(path))
    a, b = np.broadcast_to(a, s.shape), np.broadcast_to(b, s.shape)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    head = np.clip(length / max(ends[0] * CM, 1e-9), 0, 1)
    tail = np.clip((length[-1] - length) / max(ends[1] * CM, 1e-9), 0, 1)
    round_ = np.sqrt(1 - (1 - head) ** 2) * np.sqrt(1 - (1 - tail) ** 2)
    round_ = np.maximum(round_, .04)
    sections = [ellipse(a[i] * round_[i], b[i] * round_[i], count, phase) for i in range(len(path))]
    return loft(path, sections, up)


def ellipsoid(center, axes, radii, count=18):
    """Ellipsoid with orthonormal `axes` (3x3 rows) and semi-axes `radii`."""
    u, v = np.meshgrid(np.linspace(0, np.pi, count)[1:-1], np.linspace(0, 2 * np.pi, count * 2, endpoint=False), indexing='ij')
    unit = np.stack([np.cos(u), np.sin(u) * np.cos(v), np.sin(u) * np.sin(v)], -1).reshape(-1, 3)
    V = np.concatenate([unit, [[1, 0, 0], [-1, 0, 0]]]) * radii
    V = center + V @ np.asarray(axes)
    rows, K = count - 2, count * 2
    i, k = np.meshgrid(np.arange(rows - 1), np.arange(K), indexing='ij')
    a, b, c, d = i * K + k, (i + 1) * K + k, (i + 1) * K + (k + 1) % K, i * K + (k + 1) % K
    ring = np.arange(K)
    top, bottom = rows * K, rows * K + 1
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3),
                        np.stack([np.full(K, top), ring, (ring + 1) % K], -1),
                        np.stack([np.full(K, bottom), (rows - 1) * K + (ring + 1) % K, (rows - 1) * K + ring], -1)])
    return outward(V, F)


def zipper(A, B, PA, PB, match=False):
    """Triangle strip between two closed vertex loops (indices), aligned at their first vertex.

    With `match`, loop B is parametrised by its nearest points on loop A (robust when the two
    loops trace the same curve with different spacing)."""
    def param(P):
        d = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        return np.r_[0, np.cumsum(d)] / d.sum()
    pa, pb = param(PA), param(PB)
    if match:
        nearest = cKDTree(PA).query(PB)[1]
        raw = pa[nearest]
        raw[raw > .9] -= 1 * (np.arange(len(raw))[raw > .9] < len(raw) // 2)     # wrap near the start
        raw = np.maximum.accumulate(np.clip(raw, 0, 1)) + np.arange(len(raw)) * 1e-9
        pb = np.r_[raw, 1 + 1e-6]
        pb[0] = 0
    i = j = 0
    faces = []
    while i < len(A) or j < len(B):
        if j >= len(B) or (i < len(A) and pa[i + 1] <= pb[j + 1]):
            faces.append((A[i % len(A)], A[(i + 1) % len(A)], B[j % len(B)]))
            i += 1
        else:
            faces.append((A[i % len(A)], B[(j + 1) % len(B)], B[j % len(B)]))
            j += 1
    return np.array(faces)


def boundary_loops(F):
    """Ordered boundary loops (vertex index arrays) of an open triangle mesh."""
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    keys = set(map(tuple, he.tolist()))
    nxt = {}
    for a, b in he.tolist():
        if (b, a) not in keys:
            nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        while True:
            options = nxt[loop[-1]]
            b = options.pop()
            if not options:
                del nxt[loop[-1]]
            if b == start:
                break
            loop.append(b)
        loops.append(np.array(loop))
    return loops


def split_long_edges(V, F, target, passes=40):
    """Conforming refinement: split (at midpoints) every edge longer than target(midpoint)."""
    V, F = np.asarray(V, 'f8').copy(), np.asarray(F, 'i8').copy()
    for _ in range(passes):
        he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
        edges, inverse = np.unique(np.sort(he, 1), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
        ratio = length / target((V[edges[:, 0]] + V[edges[:, 1]]) / 2)
        candidates = np.where(ratio > 1)[0]
        if not len(candidates):
            break
        candidates = candidates[np.argsort(-ratio[candidates], kind='stable')]
        edge_faces = (np.argsort(inverse, kind='stable') // 3).reshape(-1, 2)
        used = np.zeros(len(F), bool)
        chosen = []
        for e in candidates:
            f1, f2 = edge_faces[e]
            if not used[f1] and not used[f2]:
                used[f1] = used[f2] = True
                chosen.append(e)
        index = len(V) + np.arange(len(chosen))
        V = np.concatenate([V, (V[edges[chosen, 0]] + V[edges[chosen, 1]]) / 2])
        added = []
        for e, m in zip(chosen, index):
            for f in edge_faces[e]:
                p, q, r = F[f]
                for _ in range(3):
                    if {p, q} == {edges[e, 0], edges[e, 1]}:
                        break
                    p, q, r = q, r, p
                F[f] = (p, m, r)
                added.append((m, q, r))
        F = np.concatenate([F, np.array(added)])
    return V, F


def ray_hits(V, F, origins, directions):
    """Distance to the first hit of each ray (Möller-Trumbore), inf when there is none."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A
    out = np.full(len(origins), np.inf)
    for start in range(0, len(origins), 64):
        o = origins[start:start + 64, None]
        d = directions[start:start + 64, None]
        p = np.cross(d, e2)
        det = (e1 * p).sum(-1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - A
        u = (s * p).sum(-1) * inv
        q = np.cross(s, e1)
        v = (d * q).sum(-1) * inv
        t = (e2 * q).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-7)
        out[start:start + 64] = np.where(hit, t, np.inf).min(1)
    return out


# ---------------------------------------------------------------- the crotch midline frame

class Midline:
    """Arc-length frame along the midline crotch skin: (t, u, h) = (along, lateral, inward)."""

    def __init__(self, V, F, x0):
        p = section_points(V, F, 0, x0)[:, [2, 1]]
        center = np.array([-.04, .03])
        angle = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
        keep = (p[:, 1] < .06) & (p[:, 0] > -.135) & (p[:, 0] < .05) & (angle < 1.) & (angle > -2.9)
        p, angle = p[keep], angle[keep]
        order = np.argsort(angle)
        radius = np.linalg.norm(p - center, axis=1)
        theta = np.linspace(angle.max(), angle.min(), 1500)
        r = gaussian_filter1d(np.interp(theta, angle[order], radius[order]), 6)
        curve = center + r[:, None] * np.stack([np.cos(theta), np.sin(theta)], -1)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        self.s = np.arange(0, length[-1], .0005)
        self.C = np.stack([np.interp(self.s, length, curve[:, k]) for k in range(2)], -1)
        T = normalize(np.gradient(self.C, axis=0))
        self.T = T
        self.N = np.stack([T[:, 1], -T[:, 0]], -1)
        if self.N[len(self.N) // 2, 1] < 0:
            self.N = -self.N
        self.tree = cKDTree(self.C)
        self.x0 = x0

    def project(self, P):
        q = P[:, [2, 1]]
        _, i = self.tree.query(q)
        d = q - self.C[i]
        return self.s[i] + (d * self.T[i]).sum(1), (P[:, 0] - self.x0), (d * self.N[i]).sum(1)

    def t_at_z(self, z_cm):
        z = np.minimum.accumulate(self.C[:, 0])
        return float(np.interp(-z_cm * CM, -z, self.s))

    def _interp(self, t, array):
        t = np.atleast_1d(t)
        return np.stack([np.interp(t, self.s, array[:, k]) for k in range(2)], -1)

    def point(self, t, u=0., h=0.):
        """World point at arc length t (m), lateral u (m) and inward offset h (m)."""
        c, n = self._interp(t, self.C), normalize(self._interp(t, self.N))
        t = np.atleast_1d(t)
        u, h = np.broadcast_to(u, t.shape), np.broadcast_to(h, t.shape)
        return np.stack([self.x0 + u, c[:, 1] + h * n[:, 1], c[:, 0] + h * n[:, 0]], -1)

    def inward(self, t):
        n = normalize(self._interp(t, self.N))
        return np.stack([np.zeros(len(n)), n[:, 1], n[:, 0]], -1)

    def along(self, t):
        d = normalize(self._interp(t, self.T))
        return np.stack([np.zeros(len(d)), d[:, 1], d[:, 0]], -1)


# ---------------------------------------------------------------- landmarks from the skeleton

class Landmarks:
    def __init__(self, pubis, ischium, bladder_neck):
        """pubis/ischium: dict side -> (V, F) of the compact bone; bladder_neck: (V, F)."""
        self.pubis, self.ischium = pubis, ischium
        right, left = pubis['r'][0], pubis['l'][0]
        self.x0 = (right[:, 0].max() + left[:, 0].min()) / 2
        self.bone_points = np.concatenate([pubis['r'][0], pubis['l'][0], ischium['r'][0], ischium['l'][0]])
        self.bone_tree = cKDTree(self.bone_points)
        self.neck = bladder_neck[0].mean(0)
        # Inferior end of the symphysis: lowest medial point of the pubic bodies.
        medial = self.bone_points[np.abs(self.bone_points[:, 0] - self.x0) < .006]
        self.subpubic = medial[medial[:, 1].argmin()]

    def ramus_edge(self, side, z):
        """Inferior-medial border of the ischiopubic ramus at height z (m)."""
        pts = self.bone_points[np.abs(self.bone_points[:, 2] - z) < .003]
        sign = 1 if side == 'l' else -1
        pts = pts[(pts[:, 0] - self.x0) * sign > .004]
        score = -pts[:, 1] - .9 * np.abs(pts[:, 0] - self.x0)
        return pts[score.argmax()]

    def clearance(self, P):
        return self.bone_tree.query(P)[0]


# ---------------------------------------------------------------- the sculpted skin

class Vulva:
    def __init__(self, skin, landmarks):
        V, F = skin
        self.marks = landmarks
        self.frame = Midline(V, F, landmarks.x0)
        f = self.frame
        self.t_ac = f.t_at_z(Z_ANTERIOR_COMMISSURE)
        self.t_gl = f.t_at_z(Z_GLANS)
        self.t_uo = f.t_at_z(Z_URETHRAL_ORIFICE)
        self.t_vo = f.t_at_z(Z_VAGINAL_ORIFICE)
        self.t_pc = f.t_at_z(Z_POSTERIOR_COMMISSURE)
        self.skin = self._sculpt(V, F)
        self.parts = []

    # The sculpted crotch is the zero set of an implicit function (negative inside):
    # original skin  ∪ two labial lobes (smooth union: genitocrural folds)  minus the cleft
    # (slanted walls, vestibule floor), the introitus and the urethral meatus.
    def floor_h(self, t):
        """Inward depth (cm) of the vestibule floor below the original crotch skin."""
        t = np.asarray(t) / CM
        ac, gl, pc = self.t_ac / CM, self.t_gl / CM, self.t_pc / CM
        return -1.8 + (1.8 + FLOOR_H) * window(t, ac - .4, gl - .3, pc - .6, pc + .8)

    def floor_half(self, t):
        """Half width (m) of the vestibule floor: narrow at the clitoris, widest at the introitus."""
        t = np.asarray(t) / CM
        ac, gl, uo, vo, pc = (x / CM for x in (self.t_ac, self.t_gl, self.t_uo, self.t_vo, self.t_pc))
        half = (.12 + .2 * smoothstep(ac + .3, gl - .3, t) + .12 * window(t, uo - .6, vo - .7, vo + .5, pc + .2)
                - .2 * smoothstep(vo + .6, pc + .5, t))
        return CM * half

    def lobe(self, t):
        t = np.asarray(t) / CM
        ac, gl, vo, pc = self.t_ac / CM, self.t_gl / CM, self.t_vo / CM, self.t_pc / CM
        size = window(t, ac - .8, ac + 2.4, vo + .6, pc + 1.4)
        u = LABIUM_MAJUS_U - .3 * (1 - smoothstep(ac - .5, gl + .5, t))
        return size, u

    def implicit(self, P, skin_distance):
        t, u, h = self.frame.project(P)
        t, u, h = t / CM, np.abs(u) / CM, h / CM
        d = skin_distance(P) / CM
        size, uc = self.lobe(t * CM)
        a, b, hc = .8, 1.0, -.3
        e = np.sqrt(((u - uc) / a) ** 2 + ((h - hc) / b) ** 2)
        lobe = (e - np.maximum(size, .03)) * .8 + (1 - size) * .6
        phi = smin(d, lobe, .45)
        floor = self.floor_h(t * CM)
        half = self.floor_half(t * CM) / CM + .08 * np.maximum(floor - h, 0)
        slot = np.maximum(u - half, h - floor)
        phi = smax(phi, -slot, .25)
        av, bv = VAGINAL_LUMEN
        vo, uo = self.t_vo / CM, self.t_uo / CM
        pocket = (np.sqrt(((t - vo) / (av - .1)) ** 2 + (u / (bv - .08)) ** 2 + ((h - floor) / .55) ** 2) - 1) * .25
        phi = smax(phi, -pocket, .08)
        meatus = (np.sqrt(((t - uo) / .2) ** 2 + (u / .13) ** 2 + ((h - floor) / .3) ** 2) - 1) * .13
        phi = smax(phi, -meatus, .05)
        return phi * CM

    def _region(self, P):
        """Inside (< 1) the ellipsoidal zone, in frame coordinates, that is rebuilt."""
        t, u, h = self.frame.project(P)
        mid = (self.t_ac + self.t_pc) / 2
        half = (self.t_pc - self.t_ac) / 2 + 3.2 * CM
        return ((t - mid) / half) ** 2 + (u / (3.4 * CM)) ** 2 + ((h + .4 * CM) / (3.6 * CM)) ** 2

    def _sculpt(self, V, F, voxel=.0012):
        """Rebuild the crotch skin as the zero set of `implicit` and splice it into the skin."""
        import igl
        import fast_simplification
        skin_V = np.ascontiguousarray(V, dtype='f8')
        skin_F = np.ascontiguousarray(F, dtype='i8')

        def skin_distance(P):
            return igl.signed_distance(np.ascontiguousarray(P, dtype='f8'), skin_V, skin_F,
                                       sign_type=igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
        self._skin_distance = skin_distance

        # Grid around the zone.
        near = skin_V[self._region(skin_V) < 1.6]
        lo, hi = near.min(0) - 3 * voxel, near.max(0) + 3 * voxel
        n = np.ceil((hi - lo) / voxel).astype(int) + 1
        axes = [lo[k] + voxel * np.arange(n[k]) for k in range(3)]
        Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
        grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        phi = np.empty(len(grid))
        for start in range(0, len(grid), 400_000):
            chunk = grid[start:start + 400_000]
            phi[start:start + 400_000] = self.implicit(chunk, skin_distance)
        MV, MF, _ = igl.marching_cubes(phi, grid, int(n[0]), int(n[1]), int(n[2]), 0.)
        MV, MF = np.asarray(MV), np.asarray(MF)
        MV, MF = fast_simplification.simplify(np.asarray(MV), np.asarray(MF).astype('i4'), target_reduction=.62, agg=6)
        MV, MF = np.asarray(MV, 'f8'), np.asarray(MF, 'i8')
        # Patch: the part of the new surface inside the zone, connected to the vulva.
        inside = self._region(MV[MF].mean(1)) < 1
        MF = MF[inside]
        label = _components(MF, len(MV))
        anchor = label[MF[np.argmin(np.linalg.norm(MV[MF].mean(1) - self.frame.point(self.t_vo)[0], axis=1)), 0]]
        MF = MF[label[MF[:, 0]] == anchor]
        used = np.unique(MF)
        remap = np.full(len(MV), -1)
        remap[used] = np.arange(len(used))
        MV, MF = MV[used], remap[MF]
        # Orient like the original skin where both surfaces coincide (near the zone border).
        centers = MV[MF].mean(1)
        rim = self._region(centers) > .8
        n = np.cross(MV[MF[rim, 1]] - MV[MF[rim, 0]], MV[MF[rim, 2]] - MV[MF[rim, 0]])
        reference = vertex_normals(skin_V, skin_F)[cKDTree(skin_V).query(centers[rim])[1]]
        if (n * reference).sum() < 0:
            MF = MF[:, ::-1]
        # Fine original triangles along the seam so that the stitch strip is narrow.
        skin_V, skin_F = split_long_edges(skin_V, skin_F, lambda P: np.where(
            np.abs(self._region(P) - 1) < .25, .2 * CM, np.inf))
        # Hole in the original skin.
        keep = self._region(skin_V[skin_F].mean(1)) >= 1
        SF = skin_F[keep]
        hole = [l for l in boundary_loops(SF)]
        patch = [l for l in boundary_loops(MF)]
        if len(hole) != 1 or len(patch) != 1:
            raise ValueError(f'Vulva splice expects one loop each, got {len(hole)} and {len(patch)}')
        hole, patch = hole[0], patch[0][::-1]
        offset = len(skin_V)
        A, B = skin_V[hole], MV[patch]
        a0 = np.argmax(A[:, 2])
        b0 = np.argmin(np.linalg.norm(B - A[a0], axis=1))
        hole, A = np.roll(hole, -a0), np.roll(A, -a0, axis=0)
        patch, B = np.roll(patch, -b0), np.roll(B, -b0, axis=0)
        strip = zipper(list(hole), list(patch + offset), A, B, match=True)
        V = np.concatenate([skin_V, MV])
        F = np.concatenate([SF, MF + offset, strip])
        used = np.unique(F)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        seam = remap[np.unique(strip)]
        V, F = V[used], remap[F]
        F, _ = igl.bfs_orient(F)
        if signed_volume(V, F) < 0:
            F = F[:, ::-1]
        # Relax the stitch: Taubin smoothing in a narrow band around the seam.
        distance = cKDTree(V[seam]).query(V)[0]
        weight = 1 - smoothstep(.3 * CM, .9 * CM, distance)
        rows = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
        cols = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
        neighbours = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(V), len(V))).tocsr()
        neighbours.data[:] = 1
        degree = np.asarray(neighbours.sum(1)).ravel()
        for factor in (.5, -.53) * 8:
            V = V + factor * weight[:, None] * (neighbours @ V / degree[:, None] - V)
        return V, np.ascontiguousarray(F, dtype='i4')

    # ------------------------------------------------------------ helpers on the sculpted skin

    def surface(self, t, u, h_start=3.5):
        """Point of the sculpted skin met from inside along the frame normal at (t, u)."""
        t, u = np.atleast_1d(t).astype(float), np.broadcast_to(u, np.shape(np.atleast_1d(t))).astype(float)
        origin = self.frame.point(t, u, h_start * CM)
        direction = -self.frame.inward(t)
        V, F = self.skin
        if not hasattr(self, '_local'):
            c = V[F].mean(1)
            tt, uu, hh = self.frame.project(c)
            keep = (tt > self.t_ac - .06) & (tt < self.t_pc + .06) & (np.abs(uu) < .05) & (np.abs(hh) < .05)
            self._local = F[keep]
        distance = ray_hits(V, self._local, origin, direction)
        return origin + direction * distance[:, None]

    # ------------------------------------------------------------ modelled structures

    def outward(self, t):
        return -self.frame.inward(np.atleast_1d(t))

    def deep(self, t, u, h):
        """Point in the frame at lateral u (cm) and inward depth h (cm) below the *unsculpted* skin."""
        return self.frame.point(t, u * CM, h * CM)

    def keep_off_bone(self, path, radius, margin=.12):
        """Push a centre line away from the pubic bones where it would touch them."""
        path = path.copy()
        for _ in range(6):
            distance, index = self.marks.bone_tree.query(path)
            short = (radius + margin) * CM - distance
            if (short <= 0).all():
                break
            away = normalize(path - self.marks.bone_points[index])
            path += away * np.maximum(short, 0)[:, None] * 1.05
            path = gaussian_filter1d(path, 1.5, axis=0, mode='nearest')
        return path

    def add(self, english, category, V, F, side=None, depth=3, surface=False):
        self.parts.append(dict(english=english, category=category, side=side, points=V, faces=F,
                               depth=depth, surface=surface))

    def solid(self, implicit, center, size, voxel=.0011, keep=.35):
        """Closed surface of {implicit < 0} inside a cube around `center` (marching cubes)."""
        import igl
        import fast_simplification
        lo = center - size / 2
        n = int(np.ceil(size / voxel)) + 1
        axis = np.arange(n) * voxel
        Z, Y, X = np.meshgrid(lo[2] + axis, lo[1] + axis, lo[0] + axis, indexing='ij')
        grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        phi = np.concatenate([implicit(grid[i:i + 300_000]) for i in range(0, len(grid), 300_000)])
        V, F, _ = igl.marching_cubes(phi, grid, n, n, n, 0.)
        V, F = np.asarray(V), np.asarray(F)
        label = _components(F, len(V))
        F = F[label[F[:, 0]] == np.bincount(label[F[:, 0]]).argmax()]
        used = np.unique(F)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        V, F = V[used], remap[F]
        V, F = fast_simplification.simplify(V, F.astype('i4'), target_reduction=1 - keep, agg=6)
        return outward(np.asarray(V, 'f8'), np.asarray(F, 'i8'))

    def thicken(self, mask, thickness, gap=.06):
        """Closed shell under the part of the sculpted skin selected by `mask` (faces)."""
        V, F = self.skin
        normals = vertex_normals(V, F)
        sub = F[mask]
        label = _components(sub, len(V))
        largest = np.bincount(label[sub[:, 0]]).argmax()
        sub = sub[label[sub[:, 0]] == largest]
        used = np.unique(sub)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        sub, P, N = remap[sub], V[used], normals[used]
        loops = boundary_loops(sub)
        rim = np.concatenate(loops)
        distance = cKDTree(P[rim]).query(P)[0]
        th = np.maximum(thickness(P) * smoothstep(0, .6 * CM, distance), .05 * CM)
        outer = P - N * gap * CM
        inner = outer - N * th[:, None]
        n = len(P)
        faces = [sub, sub[:, ::-1] + n]
        for loop in loops:
            a, b = loop, np.roll(loop, -1)
            faces += [np.stack([b, a, a + n], -1), np.stack([b, a + n, b + n], -1)]
        return outward(np.concatenate([outer, inner]), np.concatenate(faces))

    def build(self):
        f, L = self.frame, self.marks
        x0 = L.x0
        # Mons pubis and labia majora: the subcutaneous parts of the sculpted surface itself,
        # cut by smooth regions (zero sets extracted like the skin, 1 mm under it).
        tm, half_t = self.t_ac - 2.4 * CM, 3.4 * CM

        def mons(P):
            t, u, h = f.project(P)
            region = (np.sqrt(((t - tm) / half_t) ** 2 + (u / (3.6 * CM)) ** 2 + ((h - 1. * CM) / (2.1 * CM)) ** 2) - 1) * CM
            skin = self.implicit(P, self._skin_distance)
            return np.maximum.reduce([skin + .1 * CM, region, -(skin + 2.1 * CM), .3 * CM - L.clearance(P)])
        self.add('Mons pubis', 'adipose', *self.solid(mons, self.frame.point(tm, 0, 1. * CM)[0], 9.5 * CM, voxel=.0014), depth=1)
        for side, sign in (('r', -1), ('l', 1)):
            def labium(P, sign=sign):
                t, u, h = f.project(P)
                size, uc = self.lobe(t)
                t0, t1 = self.t_ac + .3 * CM, self.t_pc + 1.1 * CM
                along = np.abs((t - (t0 + t1) / 2) / ((t1 - t0) / 2)) ** 6
                e = np.sqrt(((u * sign / CM - uc) / 1.) ** 2 + ((h / CM + .35) / 1.05) ** 2 + along)
                region = (e - 1) * CM
                return np.maximum.reduce([self.implicit(P, self._skin_distance) + .1 * CM, region, -u * sign])
            center = self.frame.point((self.t_ac + self.t_pc) / 2 + .4 * CM, sign * .9 * CM, -.4 * CM)[0]
            self.add('Labium majus', 'organ', *self.solid(labium, center, 10. * CM, voxel=.0012), side=side, depth=1)

        # Glans, body and crura of the clitoris.
        out_gl = self.outward(self.t_gl)[0]
        floor_gl = self.surface(self.t_gl, 0)[0]
        glans_center = floor_gl - out_gl * .05 * CM
        junction = np.array([x0, L.subpubic[1] - .8 * CM, L.subpubic[2] - .25 * CM])
        knee = np.array([x0, L.subpubic[1] - .65 * CM, L.subpubic[2] + 1.95 * CM])
        glans_axis = normalize(glans_center - (knee + np.array([0, -.55, -.12]) * CM))
        glans_base = glans_center - glans_axis * .3 * CM
        body_path = spline([junction, (junction + knee) / 2 + np.array([0, -.08, 0]) * CM, knee,
                            knee + np.array([0, -.45, -.18]) * CM, glans_base], 40)
        body_path = self.keep_off_bone(body_path, .42)
        s = np.linspace(0, 1, len(body_path))
        self.add('Body of clitoris', 'organ', *tapered(body_path, (.42 - .1 * s) * CM, (.4 - .1 * s) * CM,
                                                        [0, 1, 0], ends=(.35, .2)))
        e_lat = normalize(np.cross(glans_axis, [1., 0, 0]))
        axes = np.array([glans_axis, [1., 0, 0], normalize(np.cross(glans_axis, [1., 0, 0]))])
        self.add('Glans of clitoris', 'organ', *ellipsoid(glans_center, axes, np.array([.38, .29, .27]) * CM),
                 surface=True)
        crus_paths = {}
        for side, sign in (('r', -1), ('l', 1)):
            pts = [junction + np.array([sign * .25, 0, -.15]) * CM]
            for z in (-5.6, -6.3, -7.0, -7.7, -8.4, -9.0):
                edge = L.ramus_edge(side, z * CM)
                toward = normalize(np.array([x0 - edge[0], -.9 * abs(x0 - edge[0]), 0]))
                pts.append(edge + toward * .5 * CM)
            path = self.keep_off_bone(spline(pts, 40), .4, .06)
            crus_paths[side] = path
            s = np.linspace(0, 1, len(path))
            self.add('Crus of clitoris', 'organ', *tapered(path, (.42 - .2 * s) * CM, (.36 - .16 * s) * CM,
                                                           [0, -1, 0], ends=(.3, .5)), side=side)
            # Ischiocavernosus: a sheath on the superficial (inferomedial) face of the crus.
            muscle = path[3:].copy()
            muscle = spline(np.concatenate([muscle, [muscle[-1] + normalize(muscle[-1] - muscle[-6]) * .6 * CM]]), 40)
            shift = normalize(np.array([sign * -.6, -1, 0]))
            s = np.linspace(0, 1, len(muscle))
            radius = (.44 - .12 * s) * CM
            self.add('Ischiocavernosus muscle', 'muscle',
                     *tapered(muscle + shift * .14 * CM, radius, radius * .85, [0, -1, 0], ends=(.9, .6)),
                     side=side, depth=2)

        # Prepuce: a hood over the front of the glans, opening toward the vestibule.
        hood_axis = glans_axis
        hood_path = np.array([glans_center - hood_axis * .3 * CM + h * hood_axis * CM for h in np.linspace(0, .62, 12)])
        angle = np.linspace(-2.1, 2.1, 14)
        arc_out = np.stack([np.cos(angle), np.sin(angle)], -1)
        sections = []
        for i in range(len(hood_path)):
            k = np.sin(np.pi * (i + .5) / len(hood_path)) ** .35
            r1, r2 = .43 * CM * (1 - .2 * i / len(hood_path)), .33 * CM * (1 - .2 * i / len(hood_path))
            ring = np.concatenate([arc_out * r1, arc_out[::-1] * (r1 - (r1 - r2) * k)])
            sections.append(ring)
        # Frame normal N starts toward the anterior-outward side, away from the vestibule.
        away = normalize(-self.frame.along(self.t_gl)[0] + out_gl * .3)
        self.add('Prepuce of clitoris', 'organ', *loft(hood_path, sections, away), surface=True)

        # Vestibule with the vaginal and urethral orifices.
        self._vestibule()
        # Labia minora.
        t = np.linspace(self.t_gl - .3 * CM, self.t_pc - .35 * CM, 44)
        s = (t - t[0]) / (t[-1] - t[0])
        height = (.5 + .55 * np.sin(np.pi * np.clip(s / .45, 0, 1) / 2) ** 1.5 - .7 * smoothstep(.45, 1, s)) * CM
        for side, sign in (('r', -1), ('l', 1)):
            u = sign * np.maximum(self.floor_half(t) - .13 * CM, .12 * CM)
            u[:6] = sign * np.linspace(.3, 1, 6) * np.abs(u[6])
            base = self.surface(t, u)
            base = gaussian_filter1d(base, 1.5, axis=0, mode='nearest')
            out = self.outward(t)
            lateral = np.array([sign, 0, 0.])
            ends = np.clip(np.minimum(s / .06, (1 - s) / .12), 0, 1)
            round_ = np.maximum(np.sqrt(1 - (1 - ends) ** 2), .05)
            rings = []
            for i in range(len(t)):
                a, b = (height[i] / 2 + .15 * CM) * round_[i], .13 * CM * round_[i] * (1 - .3 * s[i])
                angle = np.linspace(0, 2 * np.pi, 18, endpoint=False)
                tilt = normalize(out[i] + lateral * .08)
                c = base[i] + tilt * (height[i] / 2 - .15 * CM) * round_[i]
                rings.append(c + a * np.cos(angle)[:, None] * tilt + b * np.sin(angle)[:, None] * lateral)
            self.add('Labium minus', 'organ', *_rings_mesh(np.array(rings)), side=side, surface=True)

        # Vestibular bulbs and greater vestibular glands (frame coordinates in cm).
        for side, sign in (('r', -1), ('l', 1)):
            tb = np.linspace(self.t_gl + .15 * CM, self.t_vo + .75 * CM, 36)
            s = (tb - tb[0]) / (tb[-1] - tb[0])
            u = sign * (.3 + .76 * smoothstep(0, .35, s))
            h = FLOOR_H + .75 - .2 * smoothstep(.3, 1, s)
            path = self.deep(tb, u, h)
            width = (.1 + .24 * smoothstep(0, .55, s)) * CM
            tall = (.12 + .43 * smoothstep(0, .6, s)) * CM
            self.add('Bulb of vestibule', 'organ',
                     *tapered(path, tall, width, self.frame.inward(tb[:1])[0], ends=(.3, .5)), side=side)
            gland = self.deep(self.t_vo + 1.05 * CM, sign * .8, FLOOR_H + .45)[0]
            axes = np.array([self.frame.along(self.t_vo + 1.05 * CM)[0], [1., 0, 0], self.frame.inward(self.t_vo)[0]])
            axes[2] = normalize(np.cross(axes[0], axes[1]))
            g = ellipsoid(gland, axes, np.array([.48, .3, .34]) * CM, 14)
            duct_end = self.surface(self.t_vo + .7 * CM, sign * .4 * CM)[0] + self.frame.inward([self.t_vo])[0] * .05 * CM
            duct = spline([gland - axes[0] * .3 * CM, (gland + duct_end) / 2 + axes[2] * .1 * CM, duct_end], 12)
            d = tapered(duct, .055 * CM, .055 * CM, [1, 0, 0], 10, ends=(.05, .05))
            self.add('Greater vestibular gland', 'organ', *merge(g, d), side=side)
            # Bulbospongiosus: a band on the lateral, superficial face of the bulb.
            tm = np.linspace(self.t_gl + .25 * CM, self.t_pc + .55 * CM, 40)
            s = (tm - tm[0]) / (tm[-1] - tm[0])
            um = sign * (.45 + 1. * smoothstep(0, .3, s) - 1. * smoothstep(.72, 1, s))
            hm = FLOOR_H + .55 - .3 * smoothstep(.55, 1, s)
            path = self.deep(tm, um, hm)
            self.add('Bulbospongiosus muscle', 'muscle',
                     *tapered(path, (.25 + .3 * window(s, 0, .3, .7, 1)) * CM, .14 * CM,
                              self.frame.inward(tm[:1])[0], ends=(.4, .4)), side=side, depth=2)
        # Perineal body and superficial transverse perineal muscles.
        body_center = self.deep(self.t_pc + .95 * CM, 0, .95)[0]
        axes = np.array([self.frame.along(self.t_pc + .95 * CM)[0], [1., 0, 0], self.frame.inward([self.t_pc])[0]])
        axes[2] = normalize(np.cross(axes[0], axes[1]))
        self.add('Perineal body', 'muscle', *ellipsoid(body_center, axes, np.array([.7, .62, .62]) * CM, 16), depth=2)
        for side, sign in (('r', -1), ('l', 1)):
            isch = L.ischium[side][0]
            tuber = isch[isch[:, 1].argmin()]
            start = np.array([tuber[0] - sign * .9 * CM, tuber[1] + .25 * CM, tuber[2] + .3 * CM])
            end = body_center + np.array([sign * .45, .05, 0]) * CM
            path = self.keep_off_bone(spline([start, (start + end) / 2 + np.array([0, -.15, .1]) * CM, end], 30), .25, .05)
            self.add('Superficial transverse perineal muscle', 'muscle',
                     *tapered(path, .36 * CM, .11 * CM, [0, 0, 1], ends=(.3, .3)), side=side, depth=2)

        # Female urethra: bladder neck -> behind the symphysis -> external orifice.
        meatus = self.surface(self.t_uo, 0)[0] + self.outward(self.t_uo)[0] * .03 * CM
        start = L.neck + np.array([0, .25, 0]) * CM
        sub = L.subpubic
        middle = np.array([(start[0] + x0) / 2, sub[1] - .35 * CM, sub[2] - .95 * CM])
        lower = meatus + self.frame.inward([self.t_uo])[0] * 1.1 * CM - self.frame.along(self.t_uo)[0] * .25 * CM
        path = self.keep_off_bone(spline([start, middle, lower, meatus], 44), URETHRA_RADIUS, .1)
        s = np.linspace(0, 1, len(path))
        r = (URETHRA_RADIUS - .07 * s) * CM
        self.add('Female urethra', 'organ', *tapered(path, r, r, [0, 0, 1], ends=(.15, .05)))
        self.urethra_path = path
        return self.parts

    def _vestibule(self):
        dt_front = self.t_gl + .32 * CM - self.t_vo
        dt_back = self.t_pc - .28 * CM - self.t_vo
        center, half = (dt_front + dt_back) / 2, (dt_back - dt_front) / 2
        width, p = .5 * CM, 2.6
        hole = np.array(VAGINAL_LUMEN) * CM + np.array([.1, .08]) * CM
        K, M = 72, 12
        theta = np.linspace(0, 2 * np.pi, K, endpoint=False)
        d = np.stack([np.cos(theta), np.sin(theta)], -1)
        r_in = 1 / np.sqrt((d[:, 0] / hole[0]) ** 2 + (d[:, 1] / hole[1]) ** 2)
        r_out = np.empty(K)
        for k in range(K):
            lo, hi = r_in[k], 6 * CM
            for _ in range(40):
                mid = (lo + hi) / 2
                q = mid * d[k]
                inside = abs((q[0] - center) / half) ** p + abs(q[1] / width) ** p < 1
                lo, hi = (mid, hi) if inside else (lo, mid)
            r_out[k] = lo
        s = np.linspace(0, 1, M) ** 1.3
        r = r_in[None] + s[:, None] * (r_out - r_in)[None]
        dt, u = r * d[None, :, 0], r * d[None, :, 1]
        t = self.t_vo + dt
        # narrow the plate where the floor narrows
        u = u * np.minimum(1, (self.floor_half(t) + .1 * CM) / width)
        top = self.surface(t.ravel(), u.ravel()) + self.outward(t.ravel()) * .04 * CM
        bottom = top - self.outward(t.ravel()) * .1 * CM
        n = M * K
        V = np.concatenate([top, bottom])
        i, k = np.meshgrid(np.arange(M - 1), np.arange(K), indexing='ij')
        a, b, c, e = i * K + k, (i + 1) * K + k, (i + 1) * K + (k + 1) % K, i * K + (k + 1) % K
        quads = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, e], -1).reshape(-1, 3)]
        F = np.concatenate(quads + [q[:, ::-1] + n for q in quads])
        ring = np.arange(K)
        for row in (0, M - 1):
            a, b = row * K + ring, row * K + (ring + 1) % K
            F = np.concatenate([F, np.stack([a, b + n, b], -1), np.stack([a, a + n, b + n], -1)])
        self.add('Vestibule of vagina', 'organ', V, _orient_like(V, F, self.outward(self.t_vo)[0], top=n), surface=True)
        # Hymenal ring around the vaginal orifice and the external urethral orifice.
        ring_t = self.t_vo + hole[0] * .93 * np.cos(theta)
        ring_u = hole[1] * .93 * np.sin(theta)
        ring_u = ring_u * np.minimum(1, (self.floor_half(ring_t) + .1 * CM) / width)
        path = self.surface(ring_t, ring_u) + self.outward(ring_t) * .06 * CM
        tube = .085 * CM * (1 + .3 * np.sin(7 * theta) ** 2)
        sections = [ellipse(tube[i], tube[i], 10) for i in range(K)]
        self.add('Vaginal orifice', 'organ', *loft(path, sections, self.outward([self.t_vo])[0], closed=True), surface=True)
        theta = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        ring_t = self.t_uo + .2 * CM * np.cos(theta)
        path = self.surface(ring_t, .12 * CM * np.sin(theta)) + self.outward(ring_t) * .07 * CM
        sections = [ellipse(.065 * CM, .065 * CM, 8) for _ in theta]
        self.add('External urethral orifice', 'organ',
                 *loft(path, sections, self.outward([self.t_uo])[0], closed=True), surface=True)
        self.vaginal_orifice = (self.t_vo, hole)


def _rings_mesh(rings):
    """Closed mesh from stacked rings (M, K, 3), capped at both ends."""
    M, K = rings.shape[:2]
    V = np.concatenate([rings.reshape(-1, 3), rings[0].mean(0, keepdims=True), rings[-1].mean(0, keepdims=True)])
    i, k = np.meshgrid(np.arange(M - 1), np.arange(K), indexing='ij')
    a, b, c, d = i * K + k, (i + 1) * K + k, (i + 1) * K + (k + 1) % K, i * K + (k + 1) % K
    ring = np.arange(K)
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3),
                        np.stack([np.full(K, M * K), (ring + 1) % K, ring], -1),
                        np.stack([np.full(K, M * K + 1), (M - 1) * K + ring, (M - 1) * K + (ring + 1) % K], -1)])
    return outward(V, F)


def _orient_like(V, F, direction, top):
    """Orient a thin plate so that its first `top` vertices face `direction`."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    upper = (F < top).all(1)
    return F if (n[upper] @ direction).sum() > 0 else F[:, ::-1].copy()


def _components(F, count):
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    return connected_components(graph, directed=False)[1]


def remodel_vagina(vulva, V, F, cut=-.030, rings=12, K=56):
    """Open the lower end of the HRA vagina (two nested walls, closed below) onto the vestibule.

    Both walls are cut at `cut` (m); a lofted lower third leads them down and slightly forward to
    the introitus on the vestibule floor, where the walls join in a rounded rim.
    """
    import igl
    V, F = np.asarray(V, 'f8'), np.asarray(F, 'i8')
    label = _components(F, len(V))
    sizes = [np.ptp(V[label == c], axis=0).prod() for c in range(label.max() + 1)]
    outer_label = int(np.argmax(sizes))
    keep = V[F].mean(1)[:, 1] >= cut
    F = F[keep]
    t0 = vulva.t_vo
    e_t = vulva.frame.along([t0])[0]
    e_u = np.array([1., 0, 0])
    inward = vulva.frame.inward([t0])[0]
    theta = np.linspace(0, 2 * np.pi, K, endpoint=False)

    def end_ring(a, b, lift):
        t = t0 + a * CM * np.cos(theta)
        u = b * CM * np.sin(theta)
        return vulva.deep(t, u / CM, vulva.floor_h(t) + lift)

    ends = {'outer': end_ring(*VAGINAL_WALL, .1), 'inner': end_ring(*VAGINAL_LUMEN, .1)}
    lip = end_ring((VAGINAL_WALL[0] + VAGINAL_LUMEN[0]) / 2, (VAGINAL_WALL[1] + VAGINAL_LUMEN[1]) / 2, -.04)
    orifice = end_ring(.001, .001, .1).mean(0)
    loops = boundary_loops(F)
    new_points, new_faces, end_index = [], [], {}
    count = len(V)
    for loop in loops:
        if V[loop, 1].mean() > cut + .01:
            continue                                          # the open top, joined to the fornix
        which = 'outer' if label[loop[0]] == outer_label else 'inner'
        P = V[loop]
        c0 = P.mean(0)
        rel = P - c0
        area = np.sum(np.cross(rel, np.roll(rel, -1, axis=0)) @ np.cross(e_t, e_u))
        if area < 0:
            loop, P, rel = loop[::-1], P[::-1], rel[::-1]
        start = np.argmax(rel @ e_t)
        loop, P = np.roll(loop, -start), np.roll(P, -start, axis=0)
        # Resample the cut loop by arc length to K points.
        closed = np.concatenate([P, P[:1]])
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        target = np.linspace(0, length[-1], K, endpoint=False)
        R0 = np.stack([np.interp(target, length, closed[:, k]) for k in range(3)], -1)
        above = V[(V[:, 1] > cut) & (V[:, 1] < cut + .015) & (label == outer_label)].mean(0)
        down = normalize(c0 - above)
        end = ends[which]
        c1 = orifice
        L = np.linalg.norm(c1 - c0)
        s = np.linspace(0, 1, rings + 1)[1:]
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        path = (h00[:, None] * c0 + h10[:, None] * down * L + h01[:, None] * c1 + h11[:, None] * (-inward) * L)
        w = smoothstep(0, .7, s)[:, None, None]
        ring = path[:, None] + (1 - w) * (R0 - c0)[None] + w * (end - c1)[None]
        base = count + sum(len(p) for p in new_points)
        new_points.append(ring.reshape(-1, 3))
        index = base + np.arange(rings * K).reshape(rings, K)
        new_faces.append(zipper(list(loop), list(index[0]), P, ring[0]))
        i, k = np.meshgrid(np.arange(rings - 1), np.arange(K), indexing='ij')
        a, b, c, d = index[i, k], index[i + 1, k], index[i + 1, (k + 1) % K], index[i, (k + 1) % K]
        new_faces += [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
        end_index[which] = index[-1]
    base = count + sum(len(p) for p in new_points)
    new_points.append(lip)
    lip_index = base + np.arange(K)
    for which in ('outer', 'inner'):
        e = end_index[which]
        k = np.arange(K)
        new_faces += [np.stack([e[k], lip_index[k], lip_index[(k + 1) % K]], -1),
                      np.stack([e[k], lip_index[(k + 1) % K], e[(k + 1) % K]], -1)]
    V = np.concatenate([V] + new_points)
    F = np.concatenate([F] + [np.asarray(f, 'i8') for f in new_faces])
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    F, _ = igl.bfs_orient(F)
    # Outer wall normals point away from the vaginal axis.
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    c = V[F].mean(1)
    axis = V.mean(0)
    outer = _components(F, len(V))[F[:, 0]] == _components(F, len(V))[F[:, 0]][np.argmax(np.abs(c[:, 0] - axis[0]))]
    if (n[outer] * (c[outer] - axis) * [1, 0, 1]).sum() < 0:
        F = F[:, ::-1]
    return V, np.ascontiguousarray(F, dtype='i4')
