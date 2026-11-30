"""Modelled female internal genital organs, bladder, ureters and pelvic floor for the HRA body.

The HRA female reference body places the uterus, tubes, ovaries, vagina, bladder and ureters
correctly but as coarse, low-resolution shells (an 8 mm ovary mesh, a vertical tube for the
vagina, a flat bladder). They are rebuilt here as smooth closed surfaces, procedurally (numpy,
deterministic), on this body's own landmarks:

* the HRA organs themselves give position, size and orientation (ovaries, tubes, cornua,
  round/ovarian/suspensory ligaments, renal pelvis and upper ureter, bladder neck);
* the vulva model (female_vulva.py) gives the vaginal introitus on the vestibule;
* the pubic bones, ischial spines, sacrum/coccyx and the HRA rectum bound the pelvic organs.

Solid organs are zero sets of implicit functions (sweeps with varying elliptical sections,
smooth unions, sculpted detail such as vaginal rugae, follicles, cervical os), extracted with
marching cubes, Taubin-smoothed and decimated. Tubes and cords are lofted along splines.
Lengths are in centimetres (`CM`) unless stated otherwise.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from female_vulva import (CM, _components, ellipse, ellipsoid as _ellipsoid, frames, loft, merge, normalize, outward, smax, smin,
                          smoothstep, spline, tapered, window)

# HRA nodes rebuilt here (their geometry is not emitted; the modelled parts take their names).
REPLACED = {
    'VH_F_vagina', 'VH_F_cervicovaginal_junction',
    'VH_F_abdominal_ostium_of_uterine_tube', 'VH_F_body_of_uterus', 'VH_F_fundus_of_uterus', 'VH_F_cornua',
    'VH_F_lower_uterine_segment', 'VH_F_posterior_wall_of_uterus', 'VH_F_anterior_wall_of_uterus', 'VH_F_cervix',
    'VH_F_internal_cervical_os', 'VH_F_external_cervical_os',
    'VH_F_ampulla_of_uterine_tube_R', 'VH_F_isthmus_of_fallopian_tube_R', 'VH_F_fibria_of_uterine_tube_R',
    'VH_F_uterine_tube_infundibulum_R', 'VH_F_ampulla_of_uterine_tube_L', 'VH_F_isthmus_of_fallopian_tube_L',
    'VH_F_fibria_of_uterine_tube_L', 'VH_F_uterine_tube_infundibulum_L',
    'VH_F_left_ovary', 'VH_F_right_ovary',
    'VH_F_right_round_ligament_of_uterus', 'VH_F_left_round_ligament_of_uterus',
    'VH_F_suspensory_ligament_of_ovary_R', 'VH_F_suspensory_ligament_of_ovary_L',
    'VH_F_ovarian_ligament_L', 'VH_F_ovarian_ligament_R',
    'VH_F_fundus_of_urinary_bladder_dome', 'VH_F_urinary_bladder_neck_smooth_muscle',
    'VH_F_fundus_of_urinary_bladder_base', 'VH_F_trigone_of_urinary_bladder',
    'VH_F_ureteral_orifice_R', 'VH_F_ureteral_orifice_L',
    'VH_F_right_ureter', 'VH_F_left_ureter',
    # peritoneum shaped on the HRA uterus and bladder: no longer fits the rebuilt organs
    'VH_F_uterovesical_pouch', 'VH_F_broad_ligament',
    'VH_F_mesosalpinx_R', 'VH_F_mesosalpinx_L', 'VH_F_mesovarium_R', 'VH_F_mesovarium_L',
}
# HRA meshes read as landmarks (raw node name -> (V, F) in metres).
LANDMARK_NODES = REPLACED | {
    'VH_F_rectum', 'VH_F_sacrum', 'VH_F_coccyx', 'VH_F_renal_pelvis_R', 'VH_F_renal_pelvis_L',
    'VH_F_left_uterine_artery', 'VH_F_right_uterine_artery', 'VH_F_left_common_iliac_vein',
    'VH_F_right_common_iliac_vein', 'VH_F_sigmoid_colon',
    'VH_F_pubis_compact_bone_R', 'VH_F_pubis_compact_bone_L', 'VH_F_ischium_compact_bone_R',
    'VH_F_ischium_compact_bone_L', 'VH_F_ilium_compact_bone_R', 'VH_F_ilium_compact_bone_L',
}
SIDES = (('r', -1), ('l', 1))


# ---------------------------------------------------------------- meshing implicit functions

def _taubin(V, F, passes=6, weight=None):
    rows = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
    cols = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(V), len(V))).tocsr()
    A.data[:] = 1
    degree = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    w = 1. if weight is None else weight[:, None]
    for _ in range(passes):
        for factor in (.5, -.53):
            V = V + factor * w * (A @ V / degree[:, None] - V)
    return V


def extract(field, lo, hi, voxel, target, smooth=6, keep_all=False):
    """Closed surface {field < 0} in the box [lo, hi] (metres), about `target` triangles."""
    import igl
    import fast_simplification
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    axes = [lo[k] + voxel * np.arange(n[k]) for k in range(3)]
    Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
    grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    phi = np.concatenate([field(grid[i:i + 250_000]) for i in range(0, len(grid), 250_000)])
    # the box border is outside: closed surfaces even where the field is cut by the box
    phi = phi.reshape(n[2], n[1], n[0])
    phi[[0, -1]] = phi[:, [0, -1]] = phi[:, :, [0, -1]] = np.abs(phi).max() + 1
    V, F, _ = igl.marching_cubes(phi.ravel(), grid, int(n[0]), int(n[1]), int(n[2]), 0.)
    V, F = np.asarray(V, 'f8'), np.asarray(F, 'i8')
    if not len(F):
        raise ValueError('empty implicit surface')
    label = _components(F, len(V))
    if not keep_all:
        F = F[label[F[:, 0]] == np.bincount(label[F[:, 0]]).argmax()]
    else:   # drop crumbs only
        counts = np.bincount(label[F[:, 0]])
        F = F[counts[label[F[:, 0]]] > 40]
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    V = _taubin(V, F, smooth)
    if len(F) > target:
        V, F = fast_simplification.simplify(V, F.astype('i4'), target_count=target, agg=6)
        V, F = np.asarray(V, 'f8'), np.asarray(F, 'i8')
        V = _taubin(V, F, 2)
    return outward(V, F)


class Sweep:
    """Generalised cylinder field around a centre line: local (s, lateral, normal, overshoot)."""

    def __init__(self, points, side_hint, step=.0005):
        path = spline(points, max(16, int(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)) / step)))
        self.path = path
        self.T, self.N, self.B = frames(path, side_hint)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        self.length = self.s[-1]
        self.tree = cKDTree(path)

    def local(self, P):
        _, i = self.tree.query(P)
        d = P - self.path[i]
        along = (d * self.T[i]).sum(1)
        s = self.s[i] + np.where((i == 0) | (i == len(self.s) - 1), 0, along)
        over = np.where(i == 0, np.minimum(along, 0), np.where(i == len(self.s) - 1, np.maximum(along, 0), 0))
        return s, (d * self.N[i]).sum(1), (d * self.B[i]).sum(1), over

    def at(self, s):
        s = np.clip(np.atleast_1d(s), 0, self.length)
        return np.stack([np.interp(s, self.s, self.path[:, k]) for k in range(3)], -1)

    def tangent(self, s):
        s = np.clip(np.atleast_1d(s), 0, self.length)
        return normalize(np.stack([np.interp(s, self.s, self.T[:, k]) for k in range(3)], -1))


def ellipse_field(u, v, a, b, p=2.):
    """Approximate signed distance (m) to an (super)ellipse with semi-axes a, b."""
    r = (np.abs(u / a) ** p + np.abs(v / b) ** p) ** (1 / p)
    return (r - 1) * np.minimum(a, b)


def _capsule(P, a, b, r):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - r


def noise3(P, scale, seed=0):
    """Smooth value noise in [-1, 1] (deterministic), P in metres, scale = feature size (m)."""
    rng = np.random.default_rng(seed)
    table = rng.uniform(-1, 1, 4096)
    q = P / scale
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)

    def h(dx, dy, dz):
        k = (i[:, 0] + dx) * 73856093 ^ (i[:, 1] + dy) * 19349663 ^ (i[:, 2] + dz) * 83492791
        return table[k & 4095]
    x00 = h(0, 0, 0) * (1 - f[:, 0]) + h(1, 0, 0) * f[:, 0]
    x10 = h(0, 1, 0) * (1 - f[:, 0]) + h(1, 1, 0) * f[:, 0]
    x01 = h(0, 0, 1) * (1 - f[:, 0]) + h(1, 0, 1) * f[:, 0]
    x11 = h(0, 1, 1) * (1 - f[:, 0]) + h(1, 1, 1) * f[:, 0]
    y0 = x00 * (1 - f[:, 1]) + x10 * f[:, 1]
    y1 = x01 * (1 - f[:, 1]) + x11 * f[:, 1]
    return y0 * (1 - f[:, 2]) + y1 * f[:, 2]


def cord(points, radius, up, count=14, ends=(.3, .3), samples=None, flat=1.):
    """Closed, round-ended cord along a smooth curve through `points` (metres); radius (cm) may vary."""
    pts = np.asarray(points, float)
    length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
    path = spline(pts, samples or max(12, int(length / .0015)))
    s = np.linspace(0, 1, len(path))
    r = np.asarray(radius(s) if callable(radius) else np.full(len(s), radius), float) * CM
    return tapered(path, r, r * flat, up, count, ends=ends)


def pca(V):
    c = V.mean(0)
    w, U = np.linalg.eigh(np.cov((V - c).T))
    return c, U[:, ::-1].T, np.sqrt(np.maximum(w[::-1], 0))


def centreline(V, axis, count=40, trim=.04):
    """Centre line of a tube-like mesh by slicing along `axis` (unit); returns ordered points."""
    t = V @ axis
    lo, hi = np.quantile(t, [trim, 1 - trim])
    edges = np.linspace(lo, hi, count + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() > 3:
            out.append(V[m].mean(0))
    return np.array(out)


def _vertex_normals(V, F):
    tri = V[F]
    area_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], area_n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


def _part_normals(P, Fp, n_surf, surf_N):
    vn = _vertex_normals(P, Fp)
    vn[:n_surf] = surf_N
    return vn


def _cut(V, F, value, threshold, N=None):
    """Split the triangles crossed by the level set value == threshold (per-vertex scalar)."""
    d = value - threshold
    side = d >= 0
    mixed = side[F].any(1) & ~side[F].all(1)
    keep = F[~mixed]
    newV, newN, newval, cache = [], [], [], {}

    def point(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            t = d[a] / (d[a] - d[b])
            cache[key] = len(V) + len(newV)
            newV.append(V[a] + t * (V[b] - V[a]))
            if N is not None:
                nn = N[a] + t * (N[b] - N[a])
                newN.append(nn / max(np.linalg.norm(nn), 1e-20))
            newval.append(threshold)
        return cache[key]
    out = []
    for f in F[mixed]:
        s = side[f]
        lone = int(np.flatnonzero(s == (s.sum() == 1))[0])     # the vertex alone on its side
        a, b, c = f[lone], f[(lone + 1) % 3], f[(lone + 2) % 3]
        p, q = point(a, b), point(a, c)
        out += [(a, p, q), (p, b, c), (p, c, q)]
    if newV:
        V = np.concatenate([V, np.array(newV)])
        if N is not None:
            N = np.concatenate([N, np.array(newN)])
        value = np.concatenate([value, np.array(newval)])
    F_out = np.concatenate([keep, np.array(out, dtype=F.dtype).reshape(-1, 3)])
    return (V, F_out, value, N) if N is not None else (V, F_out, value)


def split_closed(V, F, cuts, label, count):
    """Cut a closed surface along level sets (cuts: [(function of points, threshold)]) and return the
    `count` bands given by label(face centres), each closed with flat caps over the cut loops,
    preserving continuous pre-cut outer normals across the boundaries."""
    from female_vulva import boundary_loops
    N = _vertex_normals(V, F)
    for function, threshold in cuts:
        V, F, _, N = _cut(V, F, function(V), threshold, N)
    bands = label(V[F].mean(1))
    parts = []
    for k in range(count):
        sub = F[bands == k]
        if not len(sub):
            parts.append(None)
            continue
        used = np.unique(sub)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        P, surf_N, sub = V[used], N[used], remap[sub]
        n_surf = len(P)
        faces = [sub]
        extra = []
        for loop in boundary_loops(sub):
            # caps get their own vertices: the outer surface keeps smooth normals up to the cut
            base = len(P) + len(extra)
            extra.extend(P[loop])
            extra.append(P[loop].mean(0))
            ring = base + np.arange(len(loop))
            centre = base + len(loop)
            faces.append(np.stack([np.full(len(loop), centre), np.roll(ring, -1), ring], -1))
        P = np.concatenate([P, np.array(extra).reshape(-1, 3)])
        P, Fp = outward(P, np.concatenate(faces))
        parts.append((P, Fp, _part_normals(P, Fp, n_surf, surf_N)))
    return parts


def split_shell(V, F, cuts, label, count):
    """Like split_closed, for a hollow organ (outer + inner surface): each cut through the wall is
    closed by an annular strip between its outer and inner loops, preserving pre-cut surface normals."""
    import igl
    from female_vulva import boundary_loops, zipper
    N = _vertex_normals(V, F)
    for function, threshold in cuts:
        V, F, _, N = _cut(V, F, function(V), threshold, N)
    bands = label(V[F].mean(1))
    parts = []
    for k in range(count):
        sub = F[bands == k]
        if not len(sub):
            parts.append(None)
            continue
        used = np.unique(sub)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        P, surf_N, sub = V[used], N[used], remap[sub]
        n_surf = len(P)
        loops = boundary_loops(sub)
        faces, extra, relink = [sub], [], []
        centres = np.array([P[l].mean(0) for l in loops])
        size = np.array([np.linalg.norm(P[l] - P[l].mean(0), axis=1).mean() for l in loops])
        done = set()
        for i in np.argsort(-size):
            if i in done:
                continue
            others = [j for j in range(len(loops)) if j != i and j not in done and size[j] < size[i]]
            j = min(others, key=lambda j: np.linalg.norm(centres[j] - centres[i]), default=None)
            if j is not None and np.linalg.norm(centres[j] - centres[i]) < size[i] * .6:
                A, B = loops[i], loops[j][::-1]
                b0 = np.argmin(np.linalg.norm(P[B] - P[A[0]], axis=1))
                B = np.roll(B, -b0)
                base = len(P) + len(extra)
                extra.extend(P[A])
                extra.extend(P[B])
                copy = dict(zip(np.r_[A, B].tolist(), (base + np.arange(len(A) + len(B))).tolist()))
                strip = zipper(list(A), list(B), P[A], P[B], match=True)
                relink.append((sum(len(f) for f in faces), len(strip), copy))
                faces.append(strip)
                done |= {i, j}
            else:      # no partner: flat cap
                base = len(P) + len(extra)
                extra.extend(P[loops[i]])
                extra.append(P[loops[i]].mean(0))
                ring = base + np.arange(len(loops[i]))
                faces.append(np.stack([np.full(len(ring), base + len(ring)), np.roll(ring, -1), ring], -1))
                done.add(i)
        P = np.concatenate([P, np.array(extra).reshape(-1, 3)])
        Fp = np.concatenate(faces).astype('i8')
        Fp, _ = igl.bfs_orient(Fp)
        Fp = np.asarray(Fp, 'i8').copy()
        for start, count_s, copy in relink:
            Fp[start:start + count_s] = np.vectorize(copy.get)(Fp[start:start + count_s])
        P, Fp = outward(P, np.asarray(Fp, 'i8'))
        parts.append((P, Fp, _part_normals(P, Fp, n_surf, surf_N)))
    return parts


def plate(corners, project, thickness, n=14):
    """Thin closed plate over a curved triangle (3 corners), `project` maps points onto the surface
    and returns (points, normals) with normals pointing to the side the plate stands on."""
    rows = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            a, b = i / n, j / n
            rows.append(corners[0] * (1 - a - b) + corners[1] * a + corners[2] * b)
    P, N = project(np.array(rows))
    index, k = {}, 0
    for i in range(n + 1):
        for j in range(n + 1 - i):
            index[i, j] = k
            k += 1
    F = []
    for i in range(n):
        for j in range(n - i):
            F.append((index[i, j], index[i + 1, j], index[i, j + 1]))
            if j < n - i - 1:
                F.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
    F = np.array(F)
    m = len(P)
    edge = [index[i, 0] for i in range(n + 1)] + [index[n - j, j] for j in range(1, n + 1)] + \
        [index[0, j] for j in range(n - 1, 0, -1)]
    # taper the rim to zero thickness
    rim = np.zeros(m)
    rim[edge] = 1
    t = thickness * (1 - .85 * rim)
    top, bottom = P + N * t[:, None], P
    e = np.array(edge)
    side = np.concatenate([np.stack([e, np.roll(e, -1), np.roll(e, -1) + m], -1), np.stack([e, np.roll(e, -1) + m, e + m], -1)])
    return outward(np.concatenate([top, bottom]), np.concatenate([F, F[:, ::-1] + m, side]))


def sheet(grid, thickness, up_hint):
    """Closed slab from a (n, m, 3) grid surface; thickness (n, m) in m, tapering at the edges."""
    n, m = grid.shape[:2]
    du = np.gradient(grid, axis=0)
    dv = np.gradient(grid, axis=1)
    N = normalize(np.cross(du, dv))
    if (N.reshape(-1, 3) @ np.asarray(up_hint, float)).mean() < 0:
        N = -N
    top = (grid + N * thickness[..., None] / 2).reshape(-1, 3)
    bottom = (grid - N * thickness[..., None] / 2).reshape(-1, 3)
    idx = np.arange(n * m).reshape(n, m)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    quads = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    F = quads + [q[:, ::-1] + n * m for q in quads]
    rim = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    r0, r1 = rim, np.roll(rim, -1)
    F += [np.stack([r0, r1, r1 + n * m], -1), np.stack([r0, r1 + n * m, r0 + n * m], -1)]
    return outward(np.concatenate([top, bottom]), np.concatenate(F))


def smooth_grid(grid, sigma=1.):
    return gaussian_filter1d(gaussian_filter1d(grid, sigma, axis=0, mode='nearest'), sigma, axis=1, mode='nearest')


def funnel(path, radius, thickness, up, count=28, inner_from=.35, lip=None):
    """Closed, thick-walled funnel open at the end of `path` (radius, thickness: arrays in m)."""
    _, N, B = frames(path, up)
    M = len(path)
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    ring = np.stack([np.cos(angle), np.sin(angle)], -1)
    if lip is not None:      # irregular rim (fimbriated edge)
        radius = radius[:, None] * (1 + lip[None])
    else:
        radius = np.broadcast_to(radius[:, None], (M, count))
    outer = path[:, None] + radius[..., None] * (ring[None, :, :1] * N[:, None] + ring[None, :, 1:] * B[:, None])
    start = int(inner_from * (M - 1))
    rin = np.maximum(radius[start:] - thickness[start:, None], radius[start:] * .25)
    inner = path[start:, None] + rin[..., None] * (ring[None, :, :1] * N[start:, None] + ring[None, :, 1:] * B[start:, None])
    rim = (outer[-1] + inner[-1]) / 2 + (path[-1] - path[-2]) / np.linalg.norm(path[-1] - path[-2]) \
        * thickness[-1] * .45
    rings = np.concatenate([outer, rim[None], inner[::-1]])
    K = count
    R = len(rings)
    V = rings.reshape(-1, 3)
    i, k = np.meshgrid(np.arange(R - 1), np.arange(K), indexing='ij')
    a, b, c, d = i * K + k, (i + 1) * K + k, (i + 1) * K + (k + 1) % K, i * K + (k + 1) % K
    F = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    V = np.concatenate([V, outer[0].mean(0, keepdims=True), inner[0].mean(0, keepdims=True)])
    s, e = len(V) - 2, len(V) - 1
    r = np.arange(K)
    F += [np.stack([np.full(K, s), (r + 1) % K, r], -1), np.stack([np.full(K, e), (R - 1) * K + r, (R - 1) * K + (r + 1) % K], -1)]
    return outward(V, np.concatenate(F))


def wiggle(path, amplitude, wavelength, seed=0, fade=(.15, .15)):
    """Add a gentle 3D meander to a path (amplitude, wavelength in m)."""
    T, N, B = frames(path, [0, 0, 1.])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    u = s / s[-1]
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    w = smoothstep(0, fade[0], u) * (1 - smoothstep(1 - fade[1], 1, u))
    off = (N * np.sin(2 * np.pi * s / wavelength + p1)[:, None]
           + B * .7 * np.sin(2 * np.pi * s / (wavelength * 1.37) + p2)[:, None]) * (amplitude * w)[:, None]
    return path + off


# ---------------------------------------------------------------- the organs

class Pelvis:
    def __init__(self, vulva, hra):
        self.vulva = vulva
        self.hra = hra
        self.parts = []
        marks = vulva.marks
        self.x0 = marks.x0
        self.bone_tree = marks.bone_tree
        self.bone_points = marks.bone_points
        # Uterine midline: halfway between the HRA ovaries (the HRA pelvis is slightly asymmetric).
        ovary = {side: hra[f'VH_F_{"right" if side == "r" else "left"}_ovary'][0] for side, _ in SIDES}
        self.xu = (ovary['r'][:, 0].mean() + ovary['l'][:, 0].mean()) / 2
        self.hra_ovary = ovary
        bones = [hra[f'VH_F_{bone}_compact_bone_{side}'] for bone in ('pubis', 'ischium') for side in 'RL']
        offset = np.cumsum([0] + [len(V) for V, _ in bones])
        self.bone_mesh = (np.concatenate([V for V, _ in bones]).astype('f8'),
                          np.concatenate([F + o for (_, F), o in zip(bones, offset)]).astype('i8'))
        self.rectum = hra['VH_F_rectum']
        self.rectum_tree = cKDTree(self.rectum[0])
        self._design()

    def bone_distance(self, P):
        import igl
        return igl.signed_distance(np.ascontiguousarray(P, 'f8'), *self.bone_mesh,
                                   sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]

    def add(self, english, category, V, F, N=None, *, side=None, depth=3, organ=None):
        self.parts.append(dict(english=english, category=category, side=side, points=np.asarray(V, 'f8'),
                               faces=np.asarray(F, 'i4'), normals=None if N is None else np.asarray(N, 'f8'),
                               depth=depth, organ=organ))

    def P(self, y, z, x=None):
        """World point (m) from midsagittal coordinates in cm."""
        return np.array([self.xu if x is None else x, y * CM, z * CM])

    # ------------------------------------------------------------ uterus and vagina
    def _design(self):
        v = self.vulva
        # Introitus: centre of the vaginal orifice, just under the vestibule floor.
        self.introitus = v.deep(v.t_vo, 0, v.floor_h(v.t_vo) + .15)[0]
        intro = self.introitus.copy()
        intro[0] = self.x0
        # External os at the top of the vagina, ~2 cm below the ischial spines; the vault is limited
        # behind by the rectum (rectovaginal septum, the rectum is eased back a little, see `rectum_edit`).
        os_ = self.P(1.15, -10.2)
        A = normalize(os_ - intro)
        self.vagina_axis = A
        top = os_ - A * .3 * CM
        top[0] = (self.x0 + self.xu) / 2
        self.vagina_points = np.array([intro - A * .6 * CM, intro + A * 2.2 * CM, top])
        # Cervix and body: anteverted (~42 degrees above horizontal, ~90 degrees to the vagina) and
        # anteflexed (~30 degrees), the body lying on the bladder, the fundus below the sigmoid colon.
        C = np.array([0, np.sin(np.radians(42)), np.cos(np.radians(42))])
        B = np.array([0, np.sin(np.radians(12)), np.cos(np.radians(12))])
        isthmus = os_ + C * 2.8 * CM
        fundus = isthmus + B * 4.25 * CM
        self.os = os_
        self.cervix_axis = C
        self.uterus_points = np.array([os_, os_ + C * 1.4 * CM, isthmus, isthmus + normalize(C + B) * 1.0 * CM,
                                       isthmus + B * 2.6 * CM, fundus])
        self.uterus = Sweep(self.uterus_points, [1, 0, 0])
        self.vagina = Sweep(self.vagina_points, [1, 0, 0])
        s_cx, s_is, s_body = 2.8 * CM, 3.35 * CM, 5.95 * CM
        self.s_marks = (s_cx, s_is, s_body)

    def uterus_field(self, P):
        s, _, b, over = self.uterus.local(P)
        n = -b          # antero-posterior offset, anterior positive
        S = self.uterus.length
        c = s / CM
        lat = P[:, 0] - self.xu
        # lateral (a) and antero-posterior (bb) semi-axes along the axis (cm): pear shape with distinct isthmus waist
        cervix_bulge = .12 * window(c, .25, .95, 1.85, 2.55)
        isthmus_waist = -.13 * window(c, 2.35, 2.75, 3.35, 3.85)
        a = (1.06 + cervix_bulge + .5 * isthmus_waist + 1.34 * smoothstep(2.6, 6.7, c) ** 1.3)
        bb = (.92 + cervix_bulge + isthmus_waist + .48 * smoothstep(3.0, 6.4, c) ** 1.15)
        # ends: rounded portio below, broad convex fundus above
        cap = np.where(over < 0, .85, 1.05)
        a, bb = a * CM, bb * CM
        # fundus: lateral dome so the corners (cornua) are rounded shoulders
        top = smoothstep(5.2 * CM, S + .6 * CM, s)
        a = a * (1 - .12 * top ** 2)
        e = np.sqrt((lat / a) ** 2 + (n / bb) ** 2 + (over / (cap * CM)) ** 2)
        f = (e - 1) * np.minimum(a, bb)
        # anterior (vesical) surface flatter, posterior-superior (intestinal) surface convex piriform dome
        f += .18 * CM * np.tanh(n / (.75 * CM)) * smoothstep(2.9 * CM, 4.4 * CM, s)
        # external os: a small transverse dimple at the tip of the portio
        if True:
            d = P - self.os
            C = self.cervix_axis
            along = d @ C
            perp_lat = lat
            perp_n = d @ normalize(np.cross([1., 0, 0], C))
            os_hole = np.sqrt((perp_lat / (.32 * CM)) ** 2 + (perp_n / (.14 * CM)) ** 2 + ((along + .05 * CM) / (.35 * CM)) ** 2) - 1
            f = smax(f, -os_hole * .14 * CM, .05 * CM)
        # cornua: shoulders where the tubes enter
        for sign in (-1, 1):
            q = self.cornu(sign)
            r = np.linalg.norm(P - q, axis=1) - .3 * CM
            f = smin(f, r, .6 * CM)
        return f

    def cornu(self, sign):
        S = self.uterus.length
        p = self.uterus.at(S - 1.1 * CM)[0]
        return p + np.array([sign * 1.95 * CM, 0, 0]) + self.uterus.tangent(S - 1.1 * CM)[0] * .05 * CM

    def _portio(self, P):
        """Cervix field, arc length along it and the vaginal attachment level (all metres)."""
        f = self.uterus_field(P)
        s, _, b, _ = self.uterus.local(P)
        ap = -b
        # the vaginal wall is attached higher behind (deep posterior fornix) than in front
        attach = (.98 - .22 * np.clip(ap / (1.1 * CM), -1, 1)) * CM
        return f, s, attach, np.clip(-ap / (1.1 * CM), 0, 1)

    def vagina_outer(self, P, portio=None):
        s, _, b, over = self.vagina.local(P)
        n = -b          # antero-posterior offset, anterior positive
        S = self.vagina.length
        c = s / CM
        lat = P[:, 0] - self.x0 - (self.xu - self.x0) * np.clip(s / S, 0, 1)
        # near the introitus a sagittal slit (vulva ring), above it a flattened transverse tube
        w = smoothstep(.4, 2.0, c)
        a = (1 - w) * .62 + w * (1.05 + .25 * smoothstep(2.0, 5.5, c))
        bb = (1 - w) * 1.2 + w * (.66 + .3 * smoothstep(3.5, 7.0, c))
        a, bb = a * CM, bb * CM
        r = (np.abs(lat / a) ** 2.2 + np.abs(n / bb) ** 2.2) ** (1 / 2.2)
        e = np.sqrt(r ** 2 + (np.maximum(over, 0) / (.75 * CM)) ** 2)
        f = (e - 1) * np.minimum(a, bb)
        # the vault wraps the vaginal part of the cervix up to its attachment
        cf, cs, attach, _ = portio if portio is not None else self._portio(P)
        # the wall tapers flush into the cervical contour over a 9 mm collar so no outer step appears
        rise = np.clip((cs - attach + .55 * CM) / (.90 * CM), 0, 1)
        collar = (-.025 + .36 * (1 - rise) ** 1.8) * CM
        vault = smax(cf - collar, cs - attach - .38 * CM, .32 * CM)
        return smin(f, vault, .85 * CM)

    def vagina_lumen(self, P, portio=None):
        s, _, b, over = self.vagina.local(P)
        n = -b          # antero-posterior offset, anterior positive
        S = self.vagina.length
        c = s / CM
        lat = P[:, 0] - self.x0 - (self.xu - self.x0) * np.clip(s / S, 0, 1)
        w = smoothstep(.5, 2.1, c)
        # sagittal slit at the orifice
        slit = ellipse_field(lat, n, .42 * CM, 1.02 * CM)
        # H-shaped lumen: thin transverse cleft with taller lateral recesses
        half = (.8 + .22 * smoothstep(2., 5.5, c)) * CM
        bar = ellipse_field(lat, n, half, .1 * CM)
        limbs = np.minimum(ellipse_field(lat - (half - .25 * CM), n, .28 * CM, .32 * CM),
                           ellipse_field(lat + (half - .25 * CM), n, .28 * CM, .32 * CM))
        H = smin(bar, limbs, .12 * CM)
        f = (1 - w) * slit + w * H
        f = smax(f, over - .1 * CM, .1 * CM)
        # rugae: transverse folds on the anterior and posterior walls, a column in the midline
        walls = smoothstep(.2, .8, 1 - np.abs(lat) / half) * window(c, .7, 1.5, 4.8, 6.0)
        phase = 2 * np.pi * c / .42 + 1.6 * noise3(P, .006, 3) + .8 * np.sign(n)
        ridge = np.maximum(np.cos(phase), 0) ** 2
        column = np.exp(-(lat / (.32 * CM)) ** 2)
        f = f + walls * (.045 * CM * ridge + .05 * CM * column)
        # fornices: the space around the vaginal part of the cervix, deepest behind
        cf, cs, attach, post = portio if portio is not None else self._portio(P)
        fornix = smax(cf - (.16 + .06 * post) * CM, cs - attach + .3 * CM, .12 * CM)
        return smin(f, fornix, .3 * CM)

    def vagina_field(self, P):
        portio = self._portio(P)
        wall = smax(self.vagina_outer(P, portio), -self.vagina_lumen(P, portio), .05 * CM)
        wall = smax(wall, -(portio[0] + .01 * CM), .03 * CM)
        # open onto the vestibule: keep the wall below the sculpted floor
        skin = self.vulva.implicit(P, self.vulva._skin_distance)
        return smax(wall, skin + .05 * CM, .05 * CM)

    def build_uterus_vagina(self):
        self._design()
        s_cx, s_is, s_body = self.s_marks
        box_lo = np.minimum(self.uterus_points.min(0), self.vagina_points.min(0)) - 3.2 * CM
        box_hi = np.maximum(self.uterus_points.max(0), self.vagina_points.max(0)) + 3.2 * CM
        box_lo[0], box_hi[0] = self.xu - 3.4 * CM, self.xu + 3.4 * CM
        ulo = self.uterus_points.min(0) - 2.8 * CM
        uhi = self.uterus_points.max(0) + 2.8 * CM
        ulo[0], uhi[0] = self.xu - 3.2 * CM, self.xu + 3.2 * CM
        voxel = .0008

        V, F = extract(self.uterus_field, ulo, uhi, voxel, 24000)
        along = lambda P: self.uterus.local(P)[0]

        def attached(P):
            _, cs, attach, _ = self._portio(P)
            return cs - attach

        def label(P):
            s, a = along(P), attached(P)
            return np.where(a < 0, 0, np.where(s < s_cx, 1, np.where(s < s_is, 2, np.where(s < s_body, 3, 4))))
        names = ['Vaginal part of cervix', 'Supravaginal part of cervix', 'Isthmus of uterus', 'Body of uterus',
                 'Fundus of uterus']
        cuts = [(attached, 0.), (along, s_cx), (along, s_is), (along, s_body)]
        for name, part in zip(names, split_closed(V, F, cuts, label, 5)):
            if part is not None:
                self.add(name, 'organ', *part, organ='Uterus')
        vlo = np.minimum(self.vagina_points.min(0), self.os) - 2.6 * CM
        vhi = np.maximum(self.vagina_points.max(0), self.os) + 2.6 * CM
        vlo[0], vhi[0] = self.x0 - 3.2 * CM, self.x0 + 3.2 * CM
        self.add('Vagina', 'organ', *extract(self.vagina_field, vlo, vhi, .0006, 16000), organ='Vagina')

    # ------------------------------------------------------------ ovaries, tubes, ligaments
    def ovary_frame(self, side, sign):
        V = self.hra_ovary[side]
        c, U, _ = pca(V)
        L = U[0] if U[0][1] > 0 else -U[0]             # long axis, tubal pole up
        T = np.array([sign, 0., 0])                      # thickness: lateral (faces the pelvic wall)
        T = normalize(T - (T @ L) * L)
        W = np.cross(T, L) * sign                        # width: towards the anterior (mesovarian) border
        if W[2] < 0:
            W = -W
        return c + np.array([sign * .1, .1, 0]) * CM, L, W, T

    def build_adnexa(self):
        broad_wings = []
        for side, sign in SIDES:
            c, L, W, T = self.ovary_frame(side, sign)
            X = np.array([sign, 0., 0])
            Y, Z = np.array([0, 1., 0]), np.array([0, 0, 1.])
            seed = 11 if side == 'r' else 23
            rng = np.random.default_rng(seed)

            # Ovary: almond 3.2 x 1.6 x 1.1 cm, tapering to the uterine pole, nodular (follicles).
            follicles = []
            for k in range(7):
                u = rng.uniform(-.75, .8)
                ang = rng.uniform(0, 2 * np.pi)
                d = normalize(np.cos(ang) * W * .8 + np.sin(ang) * T * .55 + u * L * .05)
                if k < 5:
                    follicles.append((c + L * u * 1.4 * CM + d * rng.uniform(.38, .46) * CM, rng.uniform(.13, .2) * CM))

            def ovary(P, c=c, L=L, W=W, T=T, follicles=follicles):
                d = P - c
                l, w, t = d @ L, d @ W, d @ T
                taper = 1 - .2 * smoothstep(0, 1, -l / (1.6 * CM))
                e = np.sqrt((l / (1.6 * CM)) ** 2 + (w / (.8 * CM * taper)) ** 2 + (t / (.55 * CM * taper)) ** 2)
                f = (e - 1) * .55 * CM
                f += .015 * CM * noise3(P, .004, seed) + .006 * CM * noise3(P, .0015, seed + 1)
                for q, r in follicles:
                    f = smin(f, np.linalg.norm(P - q, axis=1) - r, .2 * CM)
                return f
            self.add('Ovary', 'organ', *extract(ovary, c - 2.3 * CM, c + 2.3 * CM, .0005, 5200), side=side,
                     organ='Ovary')
            if side == 'r':
                q = c + L * .45 * CM + normalize(-W * .3 + T * .95) * .52 * CM
                self.add('Corpus luteum', 'organ', *_ellipsoid(q, np.array([L, W, T]), np.array([.5, .48, .42]) * CM, 24),
                         side=side, organ='Ovary')

            # Uterine tube: intramural part + isthmus (straight, 2.5 cm), ampulla (tortuous, arching over
            # the ovary), infundibulum (funnel, opening towards the ovary) with fimbriae.
            cornu = self.cornu(sign)
            p0 = cornu - X * 1.0 * CM
            p1 = cornu + X * .35 * CM
            p2 = p1 + X * 2.1 * CM + Y * .15 * CM + Z * .05 * CM
            amp = [p2 + X * .35 * CM - Y * .02 * CM,
                   c + W * 1.25 * CM - L * .55 * CM - X * .3 * CM,
                   c + W * 1.2 * CM + L * .75 * CM - X * .05 * CM,
                   c + W * .55 * CM + L * 1.85 * CM + X * .25 * CM,
                   c - W * .45 * CM + L * 2.0 * CM + X * .6 * CM]
            isthmus = spline([p0, cornu, p1, p2, amp[0]], 48)
            r = (.15 + .03 * smoothstep(.6, 1, np.linspace(0, 1, 48))) * CM
            self.add('Isthmus of uterine tube', 'organ', *tapered(isthmus, r, r, Z, 18, ends=(.2, .1)),
                     side=side, organ='Uterine tube')
            ampulla = spline([p2] + amp, 96)
            ampulla = gaussian_filter1d(wiggle(ampulla, .04 * CM, 1.6 * CM, seed, fade=(.15, .25)), 3, axis=0, mode='nearest')
            s = np.linspace(0, 1, len(ampulla))
            r = (.18 + .17 * smoothstep(0, .75, s) + .04 * smoothstep(.75, 1, s)) * CM
            self.add('Ampulla of uterine tube', 'organ', *tapered(ampulla, r, r, Z, 22, ends=(.1, .3)),
                     side=side, organ='Uterine tube')
            # infundibulum: from the end of the ampulla, turning down towards the tubal pole of the ovary
            mouth = c - W * .75 * CM + L * 1.25 * CM + T * .55 * CM
            a_end, a_dir = ampulla[-1], normalize(ampulla[-1] - ampulla[-6])
            inf = spline([a_end - a_dir * .3 * CM, a_end + a_dir * .45 * CM,
                          (a_end + a_dir * .6 * CM + mouth) / 2, mouth], 30)
            s = np.linspace(0, 1, len(inf))
            radius = (.38 + .3 * smoothstep(.25, 1, s) ** 1.4) * CM
            thick = (.09 + .04 * (1 - s)) * CM
            lip = .06 * np.sin(np.linspace(0, 2 * np.pi, 36, endpoint=False) * 9 + seed)
            self.add('Infundibulum of uterine tube', 'organ',
                     *funnel(inf, radius, thick, Z, 36, inner_from=.45, lip=lip), side=side, organ='Uterine tube')
            # abdominal ostium: the narrow opening at the bottom of the funnel
            ost = inf[int(.47 * (len(inf) - 1))]
            od = normalize(inf[int(.5 * (len(inf) - 1))] - inf[int(.44 * (len(inf) - 1))])
            ring_ = [ost + .3 * CM * (np.cos(t) * normalize(np.cross(od, X)) + np.sin(t) * normalize(np.cross(od, np.cross(od, X))))
                     for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
            self.add('Abdominal ostium of uterine tube', 'organ',
                     *loft(np.array(ring_), [ellipse(.05 * CM, .05 * CM, 8)] * 24, od, closed=True),
                     side=side, organ='Uterine tube')
            # fimbriae: finger-like fringes around the rim, one long ovarian fimbria to the ovary
            axis = normalize(inf[-1] - inf[-4])
            e1 = normalize(np.cross(axis, X if abs(axis @ X) < .9 else Y))
            e2 = np.cross(axis, e1)
            fimbriae = []
            count = 24
            ovary_dir = normalize(c + L * 1.3 * CM - mouth)
            for k in range(count):
                t = 2 * np.pi * k / count + rng.uniform(-.08, .08)
                radial = np.cos(t) * e1 + np.sin(t) * e2
                tangent = np.cross(axis, radial)
                base = mouth + radial * radius[-1] * .92 - axis * .08 * CM
                length = rng.uniform(.34, .66) * CM
                curl = rng.uniform(.2, .8)
                twist = rng.uniform(-.25, .25)
                pts = [base, base + (axis * .8 + radial * .45 + tangent * twist * .3) * length * .35,
                       base + (axis * (.75 - curl * .4) + radial * (.8 + .3 * curl) + tangent * twist) * length * .7,
                       base + (axis * (.45 - curl) + radial * (1.05 + .2 * curl) + tangent * twist * 1.3) * length]
                path = spline(pts, 12)
                u = np.linspace(0, 1, 12)
                width = (.075 - .04 * u ** 1.5) * CM * rng.uniform(.85, 1.15)
                fimbriae.append(tapered(path, width, width * .45, tangent, 10, ends=(.03, .05)))
                if rng.uniform() < .45:   # small side fringe
                    j = int(rng.integers(4, 8))
                    bdir = normalize(tangent * rng.choice([-1, 1]) + (path[j + 1] - path[j]) / np.linalg.norm(path[j + 1] - path[j]) * .8)
                    bp = spline([path[j], path[j] + bdir * .18 * CM, path[j] + bdir * .32 * CM - radial * .05 * CM], 8)
                    rb = np.linspace(.04, .02, 8) * CM
                    fimbriae.append(tapered(bp, rb, rb * .45, radial, 8, ends=(.02, .03)))
            # ovarian fimbria: longest, reaching the tubal pole of the ovary
            k = np.argmax([((np.cos(2 * np.pi * k / count) * e1 + np.sin(2 * np.pi * k / count) * e2) @ ovary_dir) for k in range(count)])
            t = 2 * np.pi * k / count
            base = mouth + (np.cos(t) * e1 + np.sin(t) * e2) * radius[-1] * .9
            pole = c + L * 1.45 * CM + T * .35 * CM
            path = spline([base, (base + pole) / 2 + T * .15 * CM, pole], 20)
            rr = np.linspace(.08, .045, 20) * CM
            fimbriae.append(tapered(path, rr, rr * .6, axis, 10, ends=(.05, .1)))
            self.add('Fimbria of uterine tube', 'organ', *merge(*fimbriae), side=side, organ='Uterine tube')

            # Ligaments (cords; system "connective").
            lower_pole = c - L * 1.5 * CM + W * .1 * CM
            u0 = cornu - Y * .55 * CM - Z * .45 * CM - X * .3 * CM
            self.add('Ovarian ligament', 'ligament',
                     *cord([u0, (u0 + lower_pole) / 2 - Y * .15 * CM, lower_pole - L * .1 * CM], .21, Z, ends=(.15, .2)),
                     side=side, organ='Ligaments of uterus and ovaries')
            top_pole = c + L * 1.45 * CM + T * .15 * CM - W * .1 * CM
            brim = top_pole + Y * 3.2 * CM + X * .55 * CM - Z * 1.1 * CM
            self.add('Suspensory ligament of ovary', 'ligament',
                     *cord([top_pole, top_pole + Y * 1.2 * CM + X * .45 * CM - Z * .15 * CM, brim + X * .15 * CM - Y * .6 * CM, brim + Y * 1.4 * CM - Z * .5 * CM],
                           lambda s: .3 - .06 * s, Z, flat=.7, ends=(.2, .5)),
                     side=side, organ='Ligaments of uterus and ovaries')
            r0 = cornu - Y * .45 * CM + Z * .55 * CM - X * .2 * CM
            deep_ring = np.array([self.xu + sign * 6.3 * CM, 4.3 * CM, -.9 * CM])
            superficial = np.array([self.x0 + sign * 2.1 * CM, -.55 * CM, .15 * CM])
            labium = np.array([self.x0 + sign * 1.6 * CM, -2.6 * CM, -.6 * CM])
            path = [r0, r0 + X * 1.6 * CM + Z * .8 * CM + Y * .1 * CM, (r0 + deep_ring) / 2 + X * 1.4 * CM + Z * 1.2 * CM,
                    deep_ring - Z * .5 * CM, deep_ring + Z * .25 * CM - X * .4 * CM,
                    (deep_ring + superficial) / 2 + Z * .35 * CM, superficial, labium]
            self.add('Round ligament of uterus', 'ligament',
                     *cord(path, lambda s: .27 - .1 * smoothstep(.0, .5, s) - .07 * smoothstep(.85, 1, s), Z,
                           ends=(.2, .6)),
                     side=side, organ='Ligaments of uterus and ovaries')

            # Peritoneal folds fitted directly to the modelled uterus, tube and ovary (replacing coarse HRA sheets).
            tube_curve = spline([p1, p2, amp[0], amp[1], amp[2]], 18)
            meso_low = spline([u0 + Z * .15 * CM, (u0 + lower_pole) / 2 + Y * .2 * CM,
                               c + W * .75 * CM - L * .6 * CM, c + W * .75 * CM + L * .75 * CM,
                               c + W * .45 * CM + L * 1.45 * CM], 18)
            vs = np.linspace(0, 1, 10)
            ms_grid = smooth_grid(tube_curve[:, None] * (1 - vs[None, :, None]) + meso_low[:, None] * vs[None, :, None], .8)
            ms_th = (.11 - .04 * vs)[None, :] * CM * np.ones((len(tube_curve), 1))
            self.add('Mesosalpinx', 'organ', *sheet(ms_grid, ms_th, Z), side=side,
                     organ='Ligaments of uterus and ovaries')

            ov_ant = np.array([c + L * u * 1.25 * CM + W * .72 * CM for u in np.linspace(-.85, .85, 12)])
            ov_base = ov_ant + W * .45 * CM + Z * .18 * CM
            mv_v = np.linspace(0, 1, 7)
            mv_grid = smooth_grid(ov_ant[:, None] * (1 - mv_v[None, :, None]) + ov_base[:, None] * mv_v[None, :, None], .6)
            mv_th = .12 * CM * np.ones(mv_grid.shape[:2])
            self.add('Mesovarium', 'organ', *sheet(mv_grid, mv_th, T), side=side,
                     organ='Ligaments of uterus and ovaries')

            s_lat = np.linspace(1.6 * CM, self.uterus.length - 1.2 * CM, 14)
            u_med = self.uterus.at(s_lat) + X * (1.15 + .85 * smoothstep(2.0 * CM, 5.5 * CM, s_lat))[:, None] * CM
            u_wall = np.array([np.array([self.xu + sign * (5.2 + 1.1 * u) * CM,
                                         (1.6 + 3.8 * u) * CM,
                                         (-8.4 + 2.8 * u) * CM]) for u in np.linspace(0, 1, 14)])
            bw_v = np.linspace(0, 1, 10)
            bw_grid = smooth_grid(u_med[:, None] * (1 - bw_v[None, :, None]) + u_wall[:, None] * bw_v[None, :, None]
                                  + np.array([0, -.25 * CM, -.2 * CM])[None, None] * np.sin(np.pi * bw_v)[None, :, None], 1.0)
            bw_th = (.16 - .05 * np.abs(2 * bw_v - 1))[None, :] * CM * np.ones((len(s_lat), 1))
            broad_wings.append(sheet(bw_grid, bw_th, Z))
        self.add('Broad ligament of uterus', 'ligament', *merge(*broad_wings),
                 organ='Ligaments of uterus and ovaries')

    # ------------------------------------------------------------ bladder, ureters, urachus
    def bladder_field(self, P):
        neck = self.vulva.marks.neck
        c = self.bladder_centre
        d = P - c
        # Smooth tilted ovoid in sagittal view (antero-superior axis ~28 deg above horizontal),
        # fuller retropubic body and rounded dome/apex instead of flat plane cuts.
        u_ap = normalize(np.array([0., .47, .88]))
        u_si = normalize(np.array([0., .88, -.47]))
        along = d @ u_ap
        up = d @ u_si
        lat = d[:, 0]
        taper = 1. - .15 * smoothstep(-.5 * CM, 3.2 * CM, along)
        a_lat = 3.15 * CM * taper
        a_ap = 3.18 * CM
        a_si = (2.42 - .22 * smoothstep(.4 * CM, 3.2 * CM, along)) * CM
        f = (np.sqrt((lat / a_lat) ** 2 + (along / a_ap) ** 2 + (up / a_si) ** 2) - 1.) * np.minimum(a_si, a_lat)
        # neck: smooth funnel down to the internal urethral orifice
        f = smin(f, _capsule(P, self.P(-.25, -5.15), neck, .66 * CM), .85 * CM)
        # apex: gently rounded urachal pole (no sharp triangular spike)
        f = smin(f, _capsule(P, self.P(1.9, -2.75), self.apex, .56 * CM), .95 * CM)
        # smooth anatomical impressions of adjacent uterus, pubic symphysis and anterior vaginal wall
        f = smax(f, -(self.uterus_field(P) - .14 * CM), .5 * CM)
        f = smax(f, -(self.bone_distance(P) - .05 * CM), .35 * CM)
        f = smax(f, -(self.vagina_outer(P) - .14 * CM), .35 * CM)
        return f

    def build_urinary(self):
        self.apex = self.P(2.55, -1.9)
        self.bladder_centre = c = self.P(1.12, -4.62)
        neck = self.vulva.marks.neck
        wall = .38 * CM

        def shell(P):
            f = self.bladder_field(P)
            return smax(f, -(f + wall), .02 * CM)
        lo, hi = c - np.array([4.0, 3.3, 3.8]) * CM, c + np.array([4.0, 3.5, 4.1]) * CM
        V, F = extract(shell, lo, hi, .0007, 30000, keep_all=True)
        dA, dF = normalize(np.array([0, .62, .78])), normalize(np.array([0, -.45, -.89]))
        near_neck = lambda P: np.linalg.norm(P - neck, axis=1) - 1.25 * CM
        fundus = lambda P: (P - c) @ dF - 1.05 * CM
        apex = lambda P: (P - c) @ dA - 1.55 * CM

        def label(P):
            return np.where(near_neck(P) < 0, 3, np.where(fundus(P) > 0, 2, np.where(apex(P) > 0, 0, 1)))
        names = ['Apex of urinary bladder', 'Body of urinary bladder', 'Fundus of urinary bladder',
                 'Neck of urinary bladder']
        for name, part in zip(names, split_shell(V, F, [(near_neck, 0.), (fundus, 0.), (apex, 0.)], label, 4)):
            if part is not None:
                self.add(name, 'organ', *part, side=None, depth=3, organ='Urinary bladder')

        # inner surface helpers: project onto the lumen surface (field == -wall)
        def project(points, inward=True):
            Q = points.copy()
            for _ in range(8):
                h = 2e-4
                g = np.stack([(self.bladder_field(Q + e) - self.bladder_field(Q - e)) / (2 * h)
                              for e in np.eye(3) * h], -1)
                g = normalize(g)
                Q = Q - g * (self.bladder_field(Q) + wall)[:, None]
            return Q, -g
        # ureters: from the renal pelvis (HRA course above the pelvic brim), then re-routed
        orifices = {}
        for side, sign in SIDES:
            hra_v = self.hra['VH_F_right_ureter' if side == 'r' else 'VH_F_left_ureter'][0]
            upper = centreline(hra_v, np.array([0, 1., 0]), 24, trim=0)[::-1]
            upper = upper[upper[:, 1] > 8.6 * CM]
            X = np.array([sign, 0, 0.])
            lateral = self.xu + sign * 2.65 * CM
            entry = self.P(.45, -7.0, x=self.xu + sign * 2.05 * CM)
            inner = self.P(-.05, -6.55, x=self.xu + sign * 1.3 * CM)
            inner, _ = project(inner[None])
            inner = inner[0]
            orifices[side] = inner
            lower = [self.P(7.4, -8.85, x=self.xu + sign * 5.65 * CM),
                     self.P(5.6, -9.05, x=self.xu + sign * 5.9 * CM),
                     self.P(3.6, -8.75, x=self.xu + sign * 5.2 * CM),
                     self.P(2.0, -8.7, x=self.xu + sign * 3.7 * CM),
                     self.P(1.1, -7.95, x=lateral),
                     self.P(.65, -7.4, x=self.xu + sign * 2.25 * CM), entry, inner]
            path = spline(np.concatenate([upper[::2], lower]), 220)
            path = gaussian_filter1d(path, 2, axis=0, mode='nearest')
            path[-1] = inner
            s = np.linspace(0, 1, len(path))
            # narrowings at the pelviureteric junction, the pelvic brim and the intramural part
            r = (.21 - .045 * np.exp(-(s / .03) ** 2) - .035 * np.exp(-((s - .62) / .05) ** 2)
                 - .05 * smoothstep(.95, 1, s))
            self.add('Ureter', 'organ', *tapered(path, r * CM, r * CM, [0, 0, 1], 16, ends=(.1, .1)),
                     side=side, depth=3, organ='Ureter')
            ring = [inner + .16 * CM * (np.cos(t) * X + np.sin(t) * normalize(np.cross(X, inner - c)))
                    for t in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
            q, nrm = project(np.array(ring))
            q = q + nrm * .04 * CM
            self.add('Ureteral orifice', 'organ', *loft(q, [ellipse(.045 * CM, .045 * CM, 8)] * len(q), nrm[0], closed=True),
                     side=side, organ='Urinary bladder')
        # trigone: smooth triangular area between the ureteral and internal urethral orifices
        internal = project(neck[None] + np.array([[0, .35, -.05]]) * CM)[0][0]
        self.add('Trigone of urinary bladder', 'organ',
                 *plate([internal, orifices['r'], orifices['l']], project, .07 * CM), organ='Urinary bladder')
        # median umbilical ligament (obliterated urachus): slender fibrous cord from apex -> umbilicus (system: connective)
        path = [self.apex - np.array([0, .2, .2]) * CM, self.P(4.2, -.6), self.P(8.0, 2.75), self.P(12.0, 4.75),
                self.P(16.4, 6.0)]
        self.add('Median umbilical ligament', 'ligament',
                 *cord(path, lambda s: .16 - .06 * smoothstep(0, .3, s), [1, 0, 0], ends=(.2, .5)),
                 organ='Ligaments of uterus and ovaries')

    # ------------------------------------------------------------ anal canal, sphincter, levator ani
    def build_perineum(self):
        x0 = self.x0
        coccyx = self.hra['VH_F_coccyx'][0]
        tip = coccyx[coccyx[:, 1].argmin()]
        rectum = self.rectum_edit(*self.rectum)[0]
        low = rectum[rectum[:, 1] < rectum[:, 1].min() + .006]
        top = low.mean(0) + np.array([0, .25, 0]) * CM
        top[0] = x0
        anus = np.array([x0, -5.05 * CM, -12.0 * CM])
        mid = (top + anus) / 2 + np.array([0, 0, -.25]) * CM
        canal = spline([top, mid, anus], 50)
        s = np.linspace(0, 1, len(canal))
        r = (.95 - .2 * smoothstep(.6, 1, s)) * CM
        self.add('Anal canal', 'organ', *tapered(canal, r, r * .92, [0, 0, 1], 22, ends=(.2, .35)),
                 depth=3, organ='Rectum')
        self.anal = Sweep(np.array([top, mid, anus]), [1, 0, 0])

        # External anal sphincter: deep, superficial and subcutaneous rings around the lower canal,
        # drawn forward to the perineal body and back towards the coccyx (anococcygeal ligament).
        def sphincter(P):
            s, n, b, over = self.anal.local(P)
            L = self.anal.length
            r = np.sqrt(n ** 2 + b ** 2)
            back = np.clip(-b / (1.0 * CM), 0, 1.6)       # the canal runs downwards: b > 0 is anterior
            front = np.clip(b / (1.0 * CM), 0, 1.6)
            inner = 1.0 * CM
            outer = (1.55 + .3 * back ** 2 + .15 * front ** 2) * CM
            ring = np.maximum(inner - r, r - outer)
            band = np.abs(s + over - (L - 1.35 * CM)) - 1.3 * CM
            f = smax(ring, band, .35 * CM)
            f += .035 * CM * noise3(P, .004, 5)
            skin = self.vulva._skin_distance(P)
            return smax(f, skin + .15 * CM, .2 * CM)
        c = self.anal.at(self.anal.length - 1.4 * CM)[0]
        self.add('External anal sphincter', 'muscle',
                 *extract(sphincter, c - 3.4 * CM, c + 3.4 * CM, .0007, 7000), depth=2, organ='Perineum')

        # Levator ani: pubococcygeus, puborectalis (sling behind the anorectal junction), iliococcygeus.
        ajr = top + np.array([0, -.3, -1.1]) * CM          # behind the anorectal junction
        for side, sign in SIDES:
            X = np.array([sign, 0, 0.])
            pub = np.array([x0 + sign * 1.9 * CM, -.9 * CM, -5.15 * CM])
            spine = self.ischial_spine(side)
            arch = spline([pub + np.array([sign * .4, .6, -.3]) * CM,
                           np.array([x0 + sign * 4.2 * CM, 1.1 * CM, -7.2 * CM]),
                           spine + np.array([-sign * .3, -.1, .3]) * CM], 24)
            # iliococcygeus: arch -> raphe/coccyx, a sagging funnel
            raphe = spline([ajr + np.array([0, .15, -.6]) * CM, (ajr + tip) / 2 + np.array([0, -.25, 0]) * CM,
                            tip + np.array([0, -.15, .2]) * CM], 24)
            u = np.linspace(.42, 1, 18)
            v = np.linspace(0, 1, 14)
            O = np.array([arch[int(t * (len(arch) - 1))] for t in u])
            I = np.array([raphe[int(np.clip((t - .42) / .58, 0, 1) * (len(raphe) - 1))] for t in u]) + X * .25 * CM
            grid = O[:, None] * (1 - v[None, :, None]) + I[:, None] * v[None, :, None]
            grid += np.array([0, -1, 0])[None, None] * (np.sin(np.pi * v) * .9 * CM)[None, :, None]
            grid = smooth_grid(grid, 1.)
            th = .32 * CM * np.sin(np.pi * np.clip(v, .04, .96))[None, :] ** .4 * np.ones((len(u), 1))
            self.add('Iliococcygeus muscle', 'muscle', *sheet(grid, th, [0, 1, 0]), side=side, depth=2,
                     organ='Pelvic floor')
            # pubococcygeus: pubis -> alongside vagina and rectum -> anococcygeal body / coccyx
            path_o = spline([pub, pub + np.array([sign * .6, .7, -1.1]) * CM, arch[int(.42 * 23)]], 16)
            path_i = spline([pub + np.array([-sign * .3, -.9, -1.6]) * CM,
                             np.array([x0 + sign * 1.7 * CM, -1.6 * CM, -9.6 * CM]),
                             ajr + X * .5 * CM + np.array([0, -.2, -.3]) * CM,
                             tip + X * .2 * CM + np.array([0, -.3, .5]) * CM], 16)
            v = np.linspace(0, 1, 7)
            grid = path_o[None] * (1 - v[:, None, None]) + path_i[None] * v[:, None, None]
            grid = np.swapaxes(grid, 0, 1)
            grid = grid + np.array([0, -1, 0])[None, None] * (np.sin(np.pi * v) * .35 * CM)[None, :, None]
            grid = smooth_grid(grid, .8)
            th = .38 * CM * np.ones(grid.shape[:2])
            self.add('Pubococcygeus muscle', 'muscle', *sheet(grid, th, [0, 1, 0]), side=side, depth=2,
                     organ='Pelvic floor')
        # puborectalis: U-shaped sling from both pubic bodies around the anorectal junction
        sling = []
        for sign in (-1, 1):
            sling.append([np.array([x0 + sign * 1.6 * CM, -1.5 * CM, -5.4 * CM]),
                          np.array([x0 + sign * 1.85 * CM, -1.95 * CM, -8.6 * CM]),
                          np.array([x0 + sign * 1.75 * CM, -1.75 * CM, -11.6 * CM])])
        path = spline(sling[0] + [ajr + np.array([0, -.6, -.35]) * CM] + sling[1][::-1], 60)
        path = self.keep_clear(path, .55)
        s = np.linspace(0, 1, len(path))
        self.add('Puborectalis muscle', 'muscle',
                 *tapered(path, (.42 + .18 * np.sin(np.pi * s)) * CM, (.3 + .05 * np.sin(np.pi * s)) * CM,
                          [0, 1, 0], 14, ends=(.3, .3)), depth=2, organ='Pelvic floor')

    def ischial_spine(self, side):
        V = self.hra[f'VH_F_ischium_compact_bone_{side.upper()}'][0]
        m = (V[:, 2] < -.08) & (V[:, 1] > -.01) & (V[:, 1] < .06)
        W = V[m]
        return W[np.argmin(np.abs(W[:, 0] - self.x0))]

    def keep_clear(self, path, radius):
        """Push a centre line out of the vagina, rectum and anal canal (radius in cm)."""
        path = path.copy()
        for _ in range(4):
            f = np.minimum(self.vagina_outer(path), self.anal_field(path)) - radius * CM
            g = np.stack([(np.minimum(self.vagina_outer(path + e), self.anal_field(path + e)) -
                           np.minimum(self.vagina_outer(path - e), self.anal_field(path - e))) / 4e-4
                          for e in np.eye(3) * 2e-4], -1)
            path = path - normalize(g) * np.minimum(f, 0)[:, None]
            path = gaussian_filter1d(path, 1.5, axis=0, mode='nearest')
        return path

    def anal_field(self, P):
        s, n, b, _ = self.anal.local(P)
        return np.sqrt(n ** 2 + b ** 2) - 1.0 * CM

    # ------------------------------------------------------------ small adjustments of HRA neighbours
    def rectum_edit(self, V, F):
        """Ease the lower rectum ~9 mm back (room for the vaginal vault and the rectovaginal septum)."""
        y = V[:, 1] / CM
        w = np.exp(-((y - 1.6) / 2.8) ** 2) * (1 - smoothstep(5., 8., y))
        return V + np.array([0, 0, -.95 * CM]) * w[:, None], F

    def uterine_vessel_edit(self, V, F):
        """Bring the medial ends of the HRA uterine vessels to the modelled isthmus/cervix."""
        target = self.uterus.at(self.s_marks[0])[0]
        old = self.P(2.6, -5.2)
        lateral = np.abs(V[:, 0] - self.xu) / CM
        w = 1 - smoothstep(2.2, 5.8, lateral)
        return V + (target - old) * np.array([0, .6, 1.])[None] * w[:, None], F

    def sigmoid_edit(self, V, F):
        """Lift the lower loop of the HRA sigmoid colon cleanly above the modelled uterine fundus and bladder."""
        if not hasattr(self, 'bladder_centre'):
            self.apex = self.P(2.55, -1.9)
            self.bladder_centre = self.P(1.12, -4.62)
        P = V.copy()
        tree = cKDTree(P)
        clearance = .32 * CM
        for _ in range(8):
            fu = self.uterus_field(P)
            fb = self.bladder_field(P)
            d = np.minimum(fu, fb)
            bad = d < clearance
            if not bad.any():
                break
            Qb = P[bad]
            h = 3e-4
            grad = np.stack([(np.minimum(self.uterus_field(Qb + e), self.bladder_field(Qb + e)) -
                              np.minimum(self.uterus_field(Qb - e), self.bladder_field(Qb - e))) / (2 * h)
                             for e in np.eye(3) * h], -1)
            # Bias displacement superiorly so the sigmoid loop drapes naturally above the fundus
            dir_ = normalize(normalize(grad) + np.array([[0., .65, -.15]]))
            shift = dir_ * (clearance - d[bad] + .06 * CM)[:, None]
            total = np.zeros_like(P)
            weights = np.zeros(len(P))
            strongest = np.zeros(len(P))
            for seed, vec in zip(np.flatnonzero(bad), shift):
                near = tree.query_ball_point(P[seed], 2.4 * CM)
                w = np.exp(-.5 * (np.linalg.norm(P[near] - P[seed], axis=1) / (.95 * CM)) ** 2)
                total[near] += w[:, None] * vec
                weights[near] += w
                strongest[near] = np.maximum(strongest[near], w)
            moving = weights > 0
            P[moving] += total[moving] / weights[moving, None] * strongest[moving, None]
        return P, F

    def build(self):
        self.build_uterus_vagina()
        self.build_adnexa()
        self.build_urinary()
        self.build_perineum()
        return self.parts
