#!/usr/bin/env python3
"""Rebuild two modelled structures in place, on both bodies, without a full repack.

1. Aponevroza epicraniană (galea): add_papilian_locomotor.py mixed metres and unit
   vectors in the ray direction (x = ±0.048 next to unit y/z), so every ray stayed
   near the sagittal plane and the "galea" came out as a narrow midline strip.
   Here it is rebuilt as a real cap over the calvaria, between the superior temporal
   lines, from the outer table of the frontal/parietal/occipital bones.
2. Mușchiul corugator: add_missing_muscles.py pushed each vertex under the skin on
   its own (nearest sampled skin point), which crumpled the two smooth fascicles.
   Here the fascicles keep their shape and are moved as a whole.

The female copies are mapped from the male ones through the vertex-to-vertex
correspondence of the frontal bone (the female skull is the male Z-Anatomy skull,
deformed). AO for the new vertices is taken from the nearest vertex of the old mesh.

Run:  ~/.venvs/atlas/bin/python scripts/fix_galea_corrugator.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from add_missing_muscles import build_tube, merge_soups, mirror_x  # noqa: E402
from add_papilian_locomotor import grid_sheet  # noqa: E402


def load(d: Path):
    cat = json.loads((d / 'catalog.json').read_text(encoding='utf8'))
    pos = np.fromfile(d / 'positions.bin', dtype='<f4').reshape(-1, 3)
    nrm = np.fromfile(d / 'normals.bin', dtype='i1').reshape(-1, 3)
    ao = np.fromfile(d / 'ao.bin', dtype='u1').reshape(-1, 2)
    assert len(pos) == len(nrm) == len(ao)
    return cat, pos, nrm, ao


def rows(cat):
    return {r['id']: r for r in cat['structures']}


def verts(by_id, pos, sid):
    r = by_id[sid]
    return pos[r['start']:r['start'] + r['count']]


def to_i8(n):
    n = np.asarray(n)
    if n.dtype.kind == 'i':
        return n.astype('i1')
    n = n.astype('f8')
    n = n /np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return np.clip(np.rint(n * 127.0), -127, 127).astype('i1')


def skin_sampler(by_id, pos, nrm):
    s = next(r for r in by_id.values() if r['category'] == 'skin' and r['count'] > 0)
    v = pos[s['start']:s['start'] + s['count']].astype('f8')
    n = nrm[s['start']:s['start'] + s['count']].astype('f8') / 127.0
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return v, n, cKDTree(v)


def signed_to_skin(p, skin):
    v, n, tree = skin
    _, idx = tree.query(p, k=8)
    # average over a few neighbours so a single coarse triangle does not decide
    d = np.einsum('ikj,ikj->ik', p[:, None, :] - v[idx], n[idx]).mean(1)
    return d, n[idx].mean(1)


# --------------------------------------------------------------------------- galea
def build_galea(by_id, pos, skin):
    calv = np.concatenate([verts(by_id, pos, s) for s in
                           ('frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone')]).astype('f8')
    cc = calv.mean(0)
    rel = calv - cc
    dist = np.linalg.norm(rel, axis=1)
    unit = rel / dist[:, None]
    tree = cKDTree(unit)

    nu, nv = 17, 22                        # same grid size as the original sheet
    th = np.linspace(0.55, 2.38, nv)       # upper forehead -> over the vertex -> superior occipital
    grid = np.zeros((nu, nv, 3))
    for iv, t in enumerate(th):
        f = (iv / (nv - 1) - 0.5) * 2.0
        phi_max = 1.02 * (1.0 - 0.22 * f * f)  # widest over the parietal eminences (~58°)
        for iu, a in enumerate(np.linspace(-phi_max, phi_max, nu)):
            ray = np.array([np.sin(a), np.cos(a) * np.sin(t), np.cos(a) * np.cos(t)])
            near = tree.query_ball_point(ray, 0.05)  # ~3° cone around the ray
            if not near:
                near = [int(tree.query(ray)[1])]
            r_out = float(np.max(dist[near]))     # outer table of the bone along this ray
            grid[iu, iv] = cc + ray * r_out
    # light smoothing of the radial profile so the sheet follows the vault, not the triangles
    for _ in range(3):
        g = grid.copy()
        g[1:-1, 1:-1] = 0.5 * grid[1:-1, 1:-1] + 0.125 * (
            grid[:-2, 1:-1] + grid[2:, 1:-1] + grid[1:-1, :-2] + grid[1:-1, 2:])
        grid = g
    rad = grid - cc
    rad /= np.linalg.norm(rad, axis=2, keepdims=True)
    grid = grid + rad * 0.0028            # pericranium + loose areolar layer
    # keep it under the skin
    flat = grid.reshape(-1, 3)
    d, sn = signed_to_skin(flat, skin)
    over = d > -0.0012
    flat[over] -= sn[over] * (d[over] + 0.0012)[:, None]
    grid = flat.reshape(nu, nv, 3)
    v, n = grid_sheet(grid, thickness=0.0011, normal_out=[0.0, 1.0, 0.0])
    return v.astype('<f4'), to_i8(n)


# ----------------------------------------------------------------------- corrugator
def build_corrugator_male(skin):
    f1 = build_tube([[0.0095, 1.6038, 0.0790], [0.0175, 1.6095, 0.0825], [0.0298, 1.6168, 0.0822]],
                    0.0030, 0.0016, up_hint=[0.0, 1.0, 0.0], n_along=18, n_ring=12)
    f2 = build_tube([[0.0102, 1.6068, 0.0795], [0.0190, 1.6132, 0.0832], [0.0306, 1.6196, 0.0820]],
                    0.0028, 0.0015, up_hint=[0.0, 1.0, 0.0], n_along=18, n_ring=12)
    v, n = merge_soups(f1, f2)
    v = v.astype('f8')
    # rigid shift under the skin (along the mean skin normal) instead of per-vertex projection
    d, sn = signed_to_skin(v, skin)
    worst = float(d.max())
    if worst > -0.0010:
        dirn = sn.mean(0)
        dirn /= np.linalg.norm(dirn)
        v -= dirn * (worst + 0.0010)
    left = (v.astype('<f4'), n)
    right = mirror_x(left)
    return left, right


def map_male_to_female(p, m_ref, f_ref, k=24):
    """Local translation field from corresponding vertices (inverse-distance weighted)."""
    tree = cKDTree(m_ref)
    d, idx = tree.query(p, k=k)
    w = 1.0 / np.maximum(d, 1e-5) ** 2
    w /= w.sum(1, keepdims=True)
    disp = np.einsum('ik,ikj->ij', w, (f_ref - m_ref)[idx])
    return p + disp


# ------------------------------------------------------------------------- splice
def splice(cat, pos, nrm, ao, replace: dict[str, tuple[np.ndarray, np.ndarray]]):
    phys = sorted([r for r in cat['structures'] if r.get('count', 0) > 0], key=lambda r: r['start'])
    groups = [r for r in cat['structures'] if r.get('count', 0) == 0]
    old_starts = [r['start'] for r in phys]
    P, N, A = [], [], []
    cur = 0
    for r in phys:
        s, c = r['start'], r['count']
        if r['id'] in replace:
            v, n = replace[r['id']]
            old_v = pos[s:s + c].astype('f8')
            _, j = cKDTree(old_v).query(v.astype('f8'))
            a = ao[s:s + c][j]
            P.append(v.astype('<f4')); N.append(n.astype('i1')); A.append(a)
            r['count'] = int(len(v))
        else:
            P.append(pos[s:s + c]); N.append(nrm[s:s + c]); A.append(ao[s:s + c])
        r['start'] = cur
        cur += r['count']
    # empty group rows sit on a physical boundary; move them with the row that starts there
    # (validateCatalog rejects a row whose start falls inside the previous row)
    new_starts = [r['start'] for r in phys]
    for g in groups:
        k = int(np.searchsorted(old_starts, g['start'], side='left'))
        g['start'] = new_starts[k] if k < len(phys) else cur
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


def fix_winding(cat, P, N, A):
    """Flip triangle order of modelled meshes whose winding disagrees with their normals.

    Normal shading is double-sided and uses the stored normals, but the ghost pass
    ("Estompează") is FrontSide, so an inverted mesh shows its far faces there.
    """
    T = P.reshape(-1, 3, 3)
    flipped = []
    for r in cat['structures']:
        if r.get('source') != 'Modelat' or r.get('count', 0) == 0:
            continue
        a, b = r['start'] // 3, (r['start'] + r['count']) // 3
        t = T[a:b].astype('f8')
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        vn = N.reshape(-1, 3, 3)[a:b].astype('f8').mean(1)
        if (np.einsum('ij,ij->i', fn, vn) < 0).mean() > 0.5:
            for arr in (P, N, A):
                v = arr.reshape(-1, 3, arr.shape[1])[a:b]
                v[:, [1, 2]] = v[:, [2, 1]]
            flipped.append(r['id'])
    return flipped


def write(d: Path, cat, P, N, A):
    flipped = fix_winding(cat, P, N, A)
    if flipped:
        print(f'{d.relative_to(ROOT)}: ordine inversată la {len(flipped)} structuri modelate')
    assert len(P) % 3 == 0 and len(P) == len(N) == len(A)
    P.astype('<f4').tofile(d / 'positions.bin')
    N.astype('i1').tofile(d / 'normals.bin')
    A.astype('u1').tofile(d / 'ao.bin')
    (d / 'catalog.json').write_text(json.dumps(cat, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')
    print(f'{d.relative_to(ROOT)}: {len(P)} vârfuri, positions.bin {P.nbytes / 2**20:.2f} MiB')


def main():
    m_dir, f_dir = ROOT / 'assets', ROOT / 'assets' / 'female'
    m_cat, m_pos, m_nrm, m_ao = load(m_dir)
    f_cat, f_pos, f_nrm, f_ao = load(f_dir)
    M, F = rows(m_cat), rows(f_cat)
    m_skin, f_skin = skin_sampler(M, m_pos, m_nrm), skin_sampler(F, f_pos, f_nrm)

    # male
    m_galea = build_galea(M, m_pos, m_skin)
    corr_l, corr_r = build_corrugator_male(m_skin)

    # female: galea from the female skull, corrugator mapped through the frontal bone
    f_galea = build_galea(F, f_pos, f_skin)
    m_ref = verts(M, m_pos, 'frontal-bone').astype('f8')
    f_ref = verts(F, f_pos, 'frontal-bone').astype('f8')
    assert len(m_ref) == len(f_ref), 'frontal bone correspondence lost'
    f_corr = {}
    for sid, (v, n) in (('corrugator-supercilii-l', corr_l), ('corrugator-supercilii-r', corr_r)):
        fv = map_male_to_female(v.astype('f8'), m_ref, f_ref)
        d, sn = signed_to_skin(fv, f_skin)
        worst = float(d.max())
        if worst > -0.0010:
            dirn = sn.mean(0) / np.linalg.norm(sn.mean(0))
            fv -= dirn * (worst + 0.0010)
        f_corr[sid] = (fv.astype('<f4'), n)

    write(m_dir, m_cat, *splice(m_cat, m_pos, m_nrm, m_ao, {
        'epicranial-aponeurosis': m_galea,
        'corrugator-supercilii-l': corr_l,
        'corrugator-supercilii-r': corr_r,
    }))
    write(f_dir, f_cat, *splice(f_cat, f_pos, f_nrm, f_ao, {
        'epicranial-aponeurosis': f_galea,
        **f_corr,
    }))


if __name__ == '__main__':
    main()
