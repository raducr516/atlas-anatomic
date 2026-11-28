#!/usr/bin/env python3
"""Bake per-vertex ambient occlusion for the atlas triangle soup.

Writes <body dir>/ao.bin: Uint8 pairs per vertex, interleaved
  [0] self AO    - the structure occluding itself only (used when a structure is isolated)
  [1] context AO - the structure plus every structure that is always visible together with it
                   (same or deeper layer, see `occluders`), skin excluded for inner layers.
255 = fully open, 0 = fully occluded.  Short-range AO (RANGE metres) with cosine-weighted rays
and a distance falloff, so it reads as contact shadow / crevice darkening, not global shadowing.

Usage (needs numpy + embreex, e.g. in a throwaway venv):
  python -m venv /tmp/aovenv && /tmp/aovenv/bin/pip install numpy embreex
  /tmp/aovenv/bin/python scripts/bake_ao.py assets
  /tmp/aovenv/bin/python scripts/bake_ao.py assets/female
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from embreex import rtcore_scene as rtc
from embreex.mesh_construction import TriangleMesh

RAYS = 40            # rays per vertex and channel
RANGE = 0.045        # metres
SELF_RANGE = 0.035
EPS = 2.5e-4         # ray origin offset along the normal (self AO)
CONTEXT_EPS = 1.2e-3 # larger for context AO: skips coincident / interpenetrating neighbour surfaces
QUANT = 2e-5         # position weld tolerance (metres) for de-duplicating soup corners
SMOOTH_ITERATIONS = 2
# categories that sit inside a bony/cartilaginous case: they are not darkened by the case itself
INNER = {'organ', 'brain', 'vessel', 'nerve', 'lymph'}
CASE = {'bone', 'tooth', 'cartilage'}


def hemisphere(count, rng):
    """Cosine-weighted, stratified directions around +z (Fibonacci spiral)."""
    i = np.arange(count) + 0.5
    r = np.sqrt(i / count)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], 1).astype(np.float32)


def frames(normals, rng):
    """Random rotation about each normal -> tangent frames (n, 3, 3)."""
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]]).astype(np.float32)
    t = np.cross(normals, helper)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    b = np.cross(normals, t)
    angle = rng.random(len(normals), dtype=np.float32) * np.float32(2 * np.pi)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    t, b = c * t + s * b, -s * t + c * b
    return np.stack([t, b, normals], 1)


def occlusion(scene, points, normals, distance, rng, eps=EPS, chunk=60000):
    base = hemisphere(RAYS, rng)
    result = np.empty(len(points), np.float32)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        n = normals[start:start + chunk]
        f = frames(n, rng)
        dirs = np.einsum('kj,nji->nki', base, f).reshape(-1, 3).astype(np.float32)
        origins = np.repeat(p + n * eps, RAYS, axis=0).astype(np.float32)
        hit = scene.run(origins, dirs, query='DISTANCE', dists=np.full(len(dirs), distance, np.float32))
        hit = np.minimum(np.asarray(hit, np.float32), distance)
        blocked = (1 - hit / distance) ** 0.7  # 1 when touching, 0 at range or miss
        result[start:start + chunk] = 1 - blocked.reshape(-1, RAYS).mean(1)
    return result


def make_scene(triangles):
    scene = rtc.EmbreeScene()
    TriangleMesh(scene, np.ascontiguousarray(triangles, np.float32))
    return scene


def main(folder):
    folder = Path(folder)
    catalog = json.loads((folder / 'catalog.json').read_text())
    positions = np.fromfile(folder / 'positions.bin', np.float32).reshape(-1, 3)
    normals_raw = np.fromfile(folder / 'normals.bin', np.int8).reshape(-1, 3).astype(np.float32) / 127
    vertex_count = len(positions)
    structures = catalog['structures']
    owner = np.full(vertex_count, -1, np.int32)
    for index, s in enumerate(structures):
        owner[s['start']:s['start'] + s['count']] = index
    triangles = positions.reshape(-1, 3, 3)
    tri_owner = owner[::3]

    # weld soup corners per structure
    q = np.round(positions / QUANT).astype(np.int64)
    q -= q.min(0)
    key = (((q[:, 0] << 17) | q[:, 1]) << 17 | q[:, 2]) << 12 | (owner.astype(np.int64) & 4095)
    unique_keys, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    u_count = len(unique_keys)
    u_pos = positions[first]
    u_owner = owner[first]
    u_norm = np.zeros((u_count, 3), np.float32)
    face = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    face_n = face / (np.linalg.norm(face, axis=1, keepdims=True) + 1e-20)
    use = normals_raw if np.abs(normals_raw).sum() > 0 else np.repeat(face_n, 3, 0)
    np.add.at(u_norm, inverse, use)
    length = np.linalg.norm(u_norm, axis=1, keepdims=True)
    bad = length[:, 0] < 1e-6
    u_norm /= np.maximum(length, 1e-12)
    u_norm[bad] = [0, 1, 0]
    print(f'{folder}: {vertex_count} vertices, {u_count} welded, {len(structures)} structures', flush=True)

    rng = np.random.default_rng(7)
    self_ao = np.ones(u_count, np.float32)
    ctx_ao = np.ones(u_count, np.float32)
    order = np.argsort(u_owner, kind='stable')
    bounds = np.searchsorted(u_owner[order], np.arange(len(structures) + 1))

    t = time.time()
    for index, s in enumerate(structures):
        if s['count'] == 0:
            continue
        ids = order[bounds[index]:bounds[index + 1]]
        if not len(ids):
            continue
        scene = make_scene(triangles[s['start'] // 3:(s['start'] + s['count']) // 3])
        self_ao[ids] = occlusion(scene, u_pos[ids], u_norm[ids], SELF_RANGE, rng)
    print(f'  self AO {time.time() - t:.1f}s', flush=True)

    # context: one scene per (depth, inner?) occluder set
    depth = np.array([s.get('depth', 0) for s in structures])
    category = [s['category'] for s in structures]
    inner = np.array([c in INNER for c in category])
    case = np.array([c in CASE for c in category])
    skin = np.array([c == 'skin' for c in category])
    tri_valid = tri_owner >= 0
    t = time.time()
    for d in sorted(set(depth.tolist())):
        for is_inner in (False, True):
            targets = np.where((depth == d) & (inner == is_inner) & np.array([s['count'] > 0 for s in structures]))[0]
            if not len(targets):
                continue
            allowed = (depth >= d) & ~(skin & (d > 0))
            if is_inner:
                allowed &= ~case
            allowed_tris = tri_valid & allowed[np.maximum(tri_owner, 0)]
            scene = make_scene(triangles[allowed_tris])
            ids = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in targets])
            ctx_ao[ids] = occlusion(scene, u_pos[ids], u_norm[ids], RANGE, rng, CONTEXT_EPS)
            print(f'  depth {d} inner={is_inner}: {len(ids)} vertices, {allowed_tris.sum()} occluder tris', flush=True)
    print(f'  context AO {time.time() - t:.1f}s', flush=True)
    ctx_ao = np.minimum(ctx_ao, self_ao)

    # smooth over welded triangle adjacency (removes per-vertex ray noise)
    tri_u = inverse.reshape(-1, 3)
    edges = np.concatenate([tri_u[:, [0, 1]], tri_u[:, [1, 2]], tri_u[:, [2, 0]]])
    degree = np.bincount(edges[:, 0], minlength=u_count) + np.bincount(edges[:, 1], minlength=u_count)
    for values in (self_ao, ctx_ao):
        for _ in range(SMOOTH_ITERATIONS):
            acc = values.copy() * 2
            np.add.at(acc, edges[:, 0], values[edges[:, 1]])
            np.add.at(acc, edges[:, 1], values[edges[:, 0]])
            values[:] = acc / (degree + 2)

    out = np.empty((vertex_count, 2), np.uint8)
    out[:, 0] = np.clip(self_ao[inverse] * 255 + 0.5, 0, 255)
    out[:, 1] = np.clip(ctx_ao[inverse] * 255 + 0.5, 0, 255)
    out.tofile(folder / 'ao.bin')
    print(f'  wrote {folder / "ao.bin"} ({out.nbytes / 1e6:.1f} MB), mean self {out[:, 0].mean():.0f} ctx {out[:, 1].mean():.0f}')


if __name__ == '__main__':
    for path in sys.argv[1:] or ['assets', 'assets/female']:
        main(path)
