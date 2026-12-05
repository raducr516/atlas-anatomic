#!/usr/bin/env python3
"""Shared tools for patching a packed body (positions.bin / normals.bin / ao.bin / catalog.json)
without a full repack, plus small mesh utilities used by the fix_female_skeleton_*.py modules.

A fix module exposes   build(ctx: Ctx) -> Patch   and never writes files itself.

    ~/.venvs/atlas/bin/python scripts/asset_patch.py apply --src assets/female --out <dir> mod1 [mod2 ...]
    ~/.venvs/atlas/bin/python scripts/asset_patch.py worksite <name> <port>   # private copy of the site to test in
    ~/.venvs/atlas/bin/python scripts/asset_patch.py check <assets_dir> [id ...]  # open edges / counts of bones

Units are metres, y is up, +x is the body's LEFT, +z is anterior. Geometry is a triangle soup:
every triangle is 3 consecutive vertices; normals are per vertex (int8, ×127).
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT.parent / 'atlas-anatomic-surse'
WORK = ROOT.parent / 'atlas-work'


# ---------- packed body ----------

@dataclass
class Ctx:
    """One packed body, read-only for the fix modules."""
    dir: Path
    cat: dict
    pos: np.ndarray   # (V, 3) float32
    nrm: np.ndarray   # (V, 3) int8
    ao: np.ndarray    # (V, 2) uint8
    by_id: dict = field(default_factory=dict)

    def soup(self, sid: str) -> np.ndarray:
        """Vertices of a structure, float64 (N, 3); N is a multiple of 3."""
        r = self.by_id[sid]
        return self.pos[r['start']:r['start'] + r['count']].astype('f8')

    def normals(self, sid: str) -> np.ndarray:
        r = self.by_id[sid]
        return self.nrm[r['start']:r['start'] + r['count']].astype('f8') / 127.0

    def ids(self, **where) -> list[str]:
        """Physical rows whose fields equal the given values, e.g. ids(system='skeletal')."""
        return [r['id'] for r in self.cat['structures']
                if r.get('count', 0) > 0 and all(r.get(k) == v for k, v in where.items())]


def load(d: Path | str) -> Ctx:
    d = Path(d)
    cat = json.loads((d / 'catalog.json').read_text(encoding='utf8'))
    pos = np.fromfile(d / 'positions.bin', dtype='<f4').reshape(-1, 3)
    nrm = np.fromfile(d / 'normals.bin', dtype='i1').reshape(-1, 3)
    ao_path = d / 'ao.bin'
    ao = np.fromfile(ao_path, dtype='u1').reshape(-1, 2) if ao_path.exists() else np.full((len(pos), 2), 255, 'u1')
    assert len(pos) == len(nrm) == len(ao), 'buffers disagree'
    return Ctx(d, cat, pos, nrm, ao, {r['id']: r for r in cat['structures']})


@dataclass
class Patch:
    """What a fix module wants changed.

    replace: id -> (positions (N,3), normals (N,3) float unit or int8). Works for any physical row
             (bones, but also soft tissue that has to follow a moved bone).
    remove:  ids of rows to delete (physical or group). They are also dropped from every `members` list.
    add:     (row, positions, normals, after_id). `row` needs at least id, name, english, latin, category,
             depth, side, system, level, source; start/count are filled in. Inserted right after `after_id`
             (None = at the end). A removed id may be re-added (e.g. a group row turned into one mesh).
    update:  id -> dict of catalog fields to overwrite (name, members, descriptionId, ...).
    """
    replace: dict = field(default_factory=dict)
    remove: list = field(default_factory=list)
    add: list = field(default_factory=list)
    update: dict = field(default_factory=dict)

    def merge(self, other: 'Patch', name: str = '') -> None:
        clash = (set(self.replace) & set(other.replace)) | (set(self.remove) & set(other.remove)) \
            | ({a[0]['id'] for a in self.add} & {a[0]['id'] for a in other.add})
        assert not clash, f'{name}: two modules touch the same ids: {sorted(clash)[:10]}'
        self.replace.update(other.replace)
        self.remove += other.remove
        self.add += other.add
        for k, v in other.update.items():
            self.update.setdefault(k, {}).update(v)


def to_i8(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n)
    if n.dtype.kind == 'i':
        return n.astype('i1')
    n = n.astype('f8')
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return np.clip(np.rint(n * 127.0), -127, 127).astype('i1')


def apply_patch(ctx: Ctx, patch: Patch) -> Ctx:
    """Return a new body with the patch applied. Group rows (count 0) are kept on a physical boundary."""
    removed = set(patch.remove)
    unknown = (set(patch.replace) | removed | set(patch.update)) - set(ctx.by_id) - {a[0]['id'] for a in patch.add}
    assert not unknown, f'unknown ids: {sorted(unknown)[:10]}'
    for sid, (v, n) in patch.replace.items():
        assert ctx.by_id[sid].get('count', 0) > 0, f'{sid} is a group row, cannot replace geometry'
        assert len(v) % 3 == 0 and len(v) == len(n) and len(v) > 0, f'{sid}: bad soup'
        assert np.isfinite(np.asarray(v, 'f8')).all(), f'{sid}: non-finite positions'
    structures = [dict(r) for r in ctx.cat['structures'] if r['id'] not in removed]
    phys = sorted([r for r in structures if r.get('count', 0) > 0], key=lambda r: r['start'])
    groups = [r for r in structures if r.get('count', 0) == 0]
    old_starts = [r['start'] for r in phys]
    adds_after: dict = {}
    for row, v, n, after in patch.add:
        assert row['id'] not in {r['id'] for r in structures}, f"add: {row['id']} already exists"
        assert len(v) % 3 == 0 and len(v) == len(n) and len(v) > 0
        if after in removed or after not in ctx.by_id:
            after = None
        adds_after.setdefault(after, []).append((dict(row), v, n))
    P, N, A, out_phys = [], [], [], []
    cur = 0

    def emit(row, v, n, a):
        nonlocal cur
        P.append(np.asarray(v, '<f4')); N.append(to_i8(n)); A.append(a)
        row['start'], row['count'] = cur, int(len(v))
        cur += row['count']
        out_phys.append(row)

    new_start_of = {}
    for r in phys:
        s, c = r['start'], r['count']
        new_start_of[s] = cur
        if r['id'] in patch.replace:
            v, n = patch.replace[r['id']]
            _, j = cKDTree(ctx.pos[s:s + c].astype('f8')).query(np.asarray(v, 'f8'))
            emit(r, v, n, ctx.ao[s:s + c][j])
        else:
            emit(r, ctx.pos[s:s + c], ctx.nrm[s:s + c], ctx.ao[s:s + c])
        for row, v, n in adds_after.pop(r['id'], []):
            emit(row, v, n, np.full((len(v), 2), 235, 'u1'))
    for row, v, n in adds_after.pop(None, []):
        emit(row, v, n, np.full((len(v), 2), 235, 'u1'))
    assert not adds_after
    for g in groups:
        k = int(np.searchsorted(old_starts, g['start'], side='left'))
        g['start'] = new_start_of[old_starts[k]] if k < len(old_starts) else cur
    rows = out_phys + groups
    by_id = {r['id']: r for r in rows}
    for sid, fields in patch.update.items():
        by_id[sid].update(fields)
    physical = {r['id'] for r in out_phys}
    kept = []
    for r in rows:
        if r.get('members') is not None:
            r['members'] = [m for m in r['members'] if m in physical]
            if r['count'] == 0 and not r['members']:
                print(f"  grup rămas gol, scos: {r['id']}")
                continue
        kept.append(r)
    order = {r['id']: i for i, r in enumerate(ctx.cat['structures'])}
    kept.sort(key=lambda r: (order.get(r['id'], len(order)), r['start']))
    cat = dict(ctx.cat)
    cat['structures'] = kept
    pos, nrm, ao = np.concatenate(P), np.concatenate(N), np.concatenate(A)
    phys_now = [r for r in kept if r['count'] > 0]
    lo = np.min([pos[r['start']:r['start'] + r['count']].min(0) for r in phys_now], axis=0)
    hi = np.max([pos[r['start']:r['start'] + r['count']].max(0) for r in phys_now], axis=0)
    cat['bounds'] = {'min': [float(x) for x in lo], 'max': [float(x) for x in hi]}
    return Ctx(ctx.dir, cat, pos, nrm, ao, {r['id']: r for r in kept})


def validate(ctx: Ctx) -> None:
    """Python twin of validateCatalog (atlas-data.mjs)."""
    prev, seen = 0, set()
    for r in sorted(ctx.cat['structures'], key=lambda r: r['start']):
        assert r['id'] not in seen, f"duplicate {r['id']}"
        assert r.get('name') and r['start'] % 3 == 0 and r['count'] % 3 == 0 and r['start'] >= prev, f"bad row {r['id']}"
        assert r['count'] > 0 or r.get('members'), f"empty group {r['id']}"
        assert r['start'] + r['count'] <= len(ctx.pos), f"{r['id']} past the buffer"
        seen.add(r['id']); prev = r['start'] + r['count']
    physical = {r['id'] for r in ctx.cat['structures'] if r['count'] > 0}
    for r in ctx.cat['structures']:
        for m in r.get('members') or []:
            assert m in physical and m != r['id'], f"group {r['id']} has a bad member {m}"
    assert len(ctx.pos) % 3 == 0 and len(ctx.pos) == len(ctx.nrm) == len(ctx.ao)


def write(ctx: Ctx, out: Path | str) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    validate(ctx)
    ctx.pos.astype('<f4').tofile(out / 'positions.bin')
    ctx.nrm.astype('i1').tofile(out / 'normals.bin')
    ctx.ao.astype('u1').tofile(out / 'ao.bin')
    (out / 'catalog.json').write_text(json.dumps(ctx.cat, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')
    mib = ctx.pos.nbytes / 1e6
    print(f'{out}: {len(ctx.pos) // 3} triunghiuri, positions.bin {mib:.1f} MB' + ('  !!! peste 95 MB' if mib > 95 else ''))


# ---------- meshes ----------

def weld(soup: np.ndarray, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Triangle soup (N,3) -> indexed mesh (V, F), merging vertices closer than tol; drops degenerate faces."""
    q = np.round(np.asarray(soup, 'f8') / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return np.asarray(soup, 'f8')[first], F


def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def to_soup(V: np.ndarray, F: np.ndarray, crease_deg: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Indexed mesh -> (positions (3F,3) float32, normals (3F,3) float). Normals are area-and-angle weighted
    and smooth across edges flatter than crease_deg, so low-poly bones do not look faceted."""
    V = np.asarray(V, 'f8'); F = np.asarray(F)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area2 = np.linalg.norm(c, axis=1)
    fn = c / np.maximum(area2[:, None], 1e-20)
    corner = np.zeros((len(F), 3))
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]; b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        cosang = np.einsum('ij,ij->i', a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-20)
        corner[:, k] = np.arccos(np.clip(cosang, -1, 1))
    smooth = np.zeros((len(V), 3))
    for k in range(3):
        np.add.at(smooth, F[:, k], fn * (corner[:, k] * area2)[:, None])
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-20)
    out_n = smooth[F]                                    # (F, 3, 3)
    if crease_deg < 180:
        # a corner keeps the face normal where the smooth one would bend it past the crease angle
        cos = np.einsum('fkj,fj->fk', out_n, fn)
        sharp = cos < np.cos(np.radians(crease_deg))
        out_n[sharp] = np.broadcast_to(fn[:, None, :], out_n.shape)[sharp]
    return V[F].reshape(-1, 3).astype('<f4'), out_n.reshape(-1, 3)


def open_edges(V: np.ndarray, F: np.ndarray) -> tuple[int, int]:
    """(boundary edges, non-manifold edges). A closed bone has (0, 0)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return int((cnt == 1).sum()), int((cnt > 2).sum())


def orient_outward(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Flip all faces if the signed volume is negative (closed meshes)."""
    vol = np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    return F[:, ::-1].copy() if vol < 0 else F


def decimate(V: np.ndarray, F: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Quadric decimation (fast_simplification). Keeps the mesh closed if it was closed."""
    if len(F) <= target_faces:
        return V, F
    import fast_simplification
    v, f = fast_simplification.simplify(V.astype('f4'), F.astype('i4'), target_count=int(target_faces))
    return v.astype('f8'), f.astype(np.int64)


def taubin(V: np.ndarray, F: np.ndarray, iters: int = 5, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving smoothing (removes stair-steps of segmented CT surfaces)."""
    import scipy.sparse as sp
    n = len(V)
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    W = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    W.data[:] = 1.0
    deg = np.maximum(np.asarray(W.sum(1)).ravel(), 1)
    V = V.copy()
    for _ in range(iters):
        for f in (lam, mu):
            V += f * (W @ V / deg[:, None] - V)
    return V


def load_stl(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Binary STL -> welded (V, F) in the file's own units (BoneHub: millimetres)."""
    data = Path(path).read_bytes()
    n = struct.unpack('<I', data[80:84])[0]
    rec = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    return weld(rec['v'].reshape(-1, 3).astype('f8'), tol=1e-4)


def rigid_fit(src: np.ndarray, dst: np.ndarray, scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares s, R, t with dst ≈ s * src @ R.T + t for paired points (Kabsch / Umeyama)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    s = float((S * np.diag(D)).sum() / (a ** 2).sum()) if scale else 1.0
    return s, R, mu_d - s * mu_s @ R.T


def icp(src: np.ndarray, dst: np.ndarray, iters: int = 60, scale: bool = False, trim: float = 0.9,
        init: tuple | None = None) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Trimmed point-to-point ICP of cloud src onto cloud dst. Returns s, R, t and the RMS (same units) of
    the kept pairs. Give a sensible `init` (s, R, t) when the clouds do not already roughly overlap."""
    s, R, t = init if init is not None else (1.0, np.eye(3), dst.mean(0) - src.mean(0))
    tree = cKDTree(dst)
    rms = np.inf
    for _ in range(iters):
        cur = s * src @ R.T + t
        d, j = tree.query(cur)
        keep = d <= np.quantile(d, trim)
        s, R, t = rigid_fit(src[keep], dst[j[keep]], scale)
        new = float(np.sqrt((d[keep] ** 2).mean()))
        if abs(rms - new) < 1e-9:
            break
        rms = new
    return s, R, t, rms


def surface_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For every point of a, the distance to the nearest point of cloud b."""
    return cKDTree(b).query(a)[0]


def bone_report(ctx: Ctx, ids: list[str] | None = None) -> list[tuple]:
    out = []
    for sid in ids or ctx.ids(system='skeletal'):
        V, F = weld(ctx.soup(sid), 1e-5)
        b, nm = open_edges(V, F)
        out.append((sid, len(F), b, nm, ctx.by_id[sid].get('source', '')))
    return out


# ---------- command line ----------

SITE_FILES = ['index.html', 'styles.css', 'atlas.mjs', 'atlas-data.mjs', 'viewer.mjs', 'materials.mjs', 'slice.mjs',
              'icon.svg', 'manifest.webmanifest', 'vendor', 'detailed']


def worksite(name: str, port: str) -> None:
    """A private copy of the site: code and male assets are symlinks, assets/female is a real copy."""
    site = WORK / name / 'site'
    (site / 'assets').mkdir(parents=True, exist_ok=True)
    for f in SITE_FILES:
        link = site / f
        if not link.exists():
            link.symlink_to(ROOT / f)
    for f in (ROOT / 'assets').iterdir():
        link = site / 'assets' / f.name
        if f.name != 'female' and not link.exists():
            link.symlink_to(f)
    fem = site / 'assets' / 'female'
    if not fem.exists():
        shutil.copytree(ROOT / 'assets' / 'female', fem)
    print(f'site de lucru: {site}\n  server:  cd {site} && python3 -m http.server {port}\n'
          f'  capturi: ATLAS_URL=http://localhost:{port} ATLAS_ASSETS={site}/assets '
          f'~/.claude/tools/py/bin/python {SOURCES}/unelte-test/schelet.py <dir> f <regiuni> <direcții>')


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'worksite':
        return worksite(sys.argv[2], sys.argv[3])
    if cmd == 'check':
        ctx = load(sys.argv[2])
        for row in bone_report(ctx, sys.argv[3:] or None):
            if row[2] or row[3] or sys.argv[3:]:
                print(*row, sep=' | ')
        return
    if cmd == 'apply':
        args = sys.argv[2:]
        src = Path(args[args.index('--src') + 1]); out = Path(args[args.index('--out') + 1])
        mods = [a for i, a in enumerate(args) if not a.startswith('--') and (i == 0 or args[i - 1] not in ('--src', '--out'))]
        sys.path.insert(0, str(ROOT / 'scripts'))
        ctx = load(src)
        total = Patch()
        for m in mods:
            p = importlib.import_module(m).build(ctx)
            print(f'{m}: înlocuite {len(p.replace)}, scoase {len(p.remove)}, adăugate {len(p.add)}, actualizate {len(p.update)}')
            # A long muscle can be moved by two zones at its two ends (latissimus dorsi: arm and pelvis).
            # When both keep the original topology, their displacements are added; normals come from the
            # module that moved the vertex more.
            for sid in sorted(set(total.replace) & set(p.replace)):
                orig = ctx.soup(sid)
                (av, an), (bv, bn) = total.replace[sid], p.replace.pop(sid)
                assert len(av) == len(bv) == len(orig), f'{m}: {sid} is rebuilt by two modules with different meshes'
                da, db = np.asarray(av, 'f8') - orig, np.asarray(bv, 'f8') - orig
                pick = (np.linalg.norm(db, axis=1) > np.linalg.norm(da, axis=1))[:, None]
                normals = np.where(pick, to_i8(bn), to_i8(an))
                total.replace[sid] = ((orig + da + db).astype('<f4'), normals)
                both = int(((np.linalg.norm(da, axis=1) > 5e-4) & (np.linalg.norm(db, axis=1) > 5e-4)).sum())
                print(f'  {sid}: deplasări compuse din două module ({both} vârfuri mutate de ambele)')
            total.merge(p, m)
        write(apply_patch(ctx, total), out)
        return
    print(__doc__)


if __name__ == '__main__':
    main()
