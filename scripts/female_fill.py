"""Complete the female body with BoneHub bones and non-rigidly adapted Z-Anatomy structures.

The female assets combine HRA Female (organs, axial skeleton, pelvis, leg bones), the
Andreassen Visible Human Female leg muscles and the BoneHub Visible Human Female bones.
Everything those sources lack (upper-body/arm/head-neck/back muscles, limb vessels and
nerves, ligaments and joint capsules, the hyoid, the ear ossicles, the stomach, the thyroid,
...) is taken from the Z-Anatomy male atlas (``assets/catalog.json``) and warped into the
female body:

1. **Correspondences.** Every male bone is paired with the female bone(s) of the same name.
   Each pair is aligned with a trimmed, symmetric similarity ICP (hierarchically
   initialised: trunk -> girdle -> long bones -> hand/foot; long bones also segment-wise),
   and surface samples of the male bone are mapped by that fit.  Same-name viscera,
   great vessels, the spinal cord, the brain, the eyes and the leg muscles add a second set
   of (softer) correspondences, and the male skin is matched to the female skin by
   closest point (only where both points lie over the same body segment, never over the
   breasts, never on hands/feet).
2. **Warp.** A regularised 3-D thin-plate (biharmonic, phi(r) = r) spline with an affine
   part maps male space to female space.  It is fitted twice: bones first, then bones +
   viscera + skin after re-matching the warped male skin/organs.  Its Jacobian is checked
   on every warped vertex (no folding: det J > 0).
3. **Selection.** Male structures the female body already has (by English name, or for
   vessels/nerves/muscles by geometric overlap after warping) are skipped, and so are
   male-specific genital structures and the whole urogenital system.
4. **Emission.** Warped meshes are simplified, kept inside the skin by the pack's
   ``Writer.emit`` (``female_limb_fit.tuck``) and catalogued with the male Romanian name,
   Latin name and ``descriptionId`` (descriptions are keyed by male ids), source
   ``Z-Anatomy (adaptat)``.

Entry point for ``pack_female.py``: ``fill(writer, terminology, sources, source_dir)``.
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import re

import fast_simplification
import igl
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

ROOT = Path(__file__).absolute().parents[1]
SURSE = Path.home() / 'outputs/atlas-anatomic-surse'
ZA = 'Z-Anatomy (adaptat)'
ZA_SOURCE = {
    'label': 'Z-Anatomy (Gauthier Kervyn), structuri din modelul masculin adaptate non-rigid '
             '(deformare thin-plate pe repere osoase, viscerale și cutanate) în corpul feminin',
    'url': 'https://www.z-anatomy.com/',
    'license': 'CC BY-SA 4.0',
}
BONEHUB = 'bonehub-visible-human-female'
SIDE = {'stânga': 'l', 'dreapta': 'r'}
ORDINALS = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth',
            'tenth', 'eleventh', 'twelfth']
SKULL = ('frontal bone', 'parietal bone', 'occipital bone', 'temporal bone', 'sphenoid bone',
         'ethmoid bone', 'maxilla', 'zygomatic bone', 'nasal bone', 'lacrimal bone', 'palatine bone',
         'vomer', 'inferior nasal concha bone')
CARPALS = ('scaphoid', 'lunate', 'triquetrum', 'pisiform', 'trapezium', 'trapezoid', 'capitate', 'hamate')
TARSALS = ('talus', 'calcaneus', 'navicular', 'cuboid', 'medial cuneiform', 'intermediate cuneiform',
           'lateral cuneiform')
BONE_CAP = {'cranium-and-maxilla': 22000, 'mandible': 4500}

# --------------------------------------------------------------------------- names


def norm(text):
    text = text.lower().replace('_', ' ')
    text = re.sub(r'\b(left|right)\b', ' ', text)
    text = re.sub(r'\((?:[ivx]+|c\d|bv?[ivx+b]*)\)', ' ', text)
    text = re.sub(r'\b(muscles?|musculus)\b$', '', text.strip())
    text = re.sub(r'\bbone\b', '', text)
    text = re.sub(r'[^a-z0-9]+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def bone_key(english, side=None):
    """Canonical key of a bone (same for the male and the female name)."""
    n = english.lower()
    s = SIDE.get(side, '')
    if n in SKULL or n == 'cranium and maxilla':
        return 'skull'
    if n == 'mandible':
        return 'mandible'
    if n in ('atlas (c1)', 'vertebral bone 1'):
        return 'C1'
    if n in ('axis (c2)', 'vertebral bone 2'):
        return 'C2'
    if m := re.fullmatch(r'vertebra ([ctl])(\d+)', n):
        return m[1].upper() + m[2]
    if m := re.fullmatch(r'(?:mammalian )?(cervical|thoracic|lumbar) vertebra (\d+)', n):
        return m[1][0].upper() + m[2]
    if n in ('sacrum', 'coccyx'):
        return n
    if n in ('manubrium', 'manubrium of sternum'):
        return 'manubrium'
    if n in ('sternum', 'body of sternum', 'xiphoid process'):
        return 'sternum'
    if re.search(r'hip bone|ilium|ischium|pubis', n):
        return 'hip-' + s
    if m := re.fullmatch(r'(\w+) rib', n):
        return f'rib{ORDINALS.index(m[1]) + 1}-{s}'
    if m := re.fullmatch(r'(?:proximal|middle|distal) phalanx of (\w+) finger of (hand|foot)', n):
        return f'{m[2]}-digit{ORDINALS.index(m[1]) + 1}-{s}'
    if m := re.fullmatch(r'phalanges of (\w+) (finger|toe)', n):
        return f'{"hand" if m[2] == "finger" else "foot"}-digit{ORDINALS.index(m[1]) + 1}-{s}'
    if m := re.fullmatch(r'(\w+) (metacarpal|metatarsal) bone', n):
        return f'{m[2]}{ORDINALS.index(m[1]) + 1}-{s}'
    for name in CARPALS + TARSALS:
        if n.startswith(name):
            return name.replace(' ', '-') + '-' + s
    for name in ('clavicle', 'scapula', 'humerus', 'radius', 'ulna', 'femur', 'patella', 'tibia', 'fibula'):
        if n == name:
            return name + '-' + s
    return None


def segment_of(key):
    """Body segment of a bone key (skin correspondences must stay within one segment)."""
    if key is None:
        return None
    side = key[-1] if key[-2:] in ('-l', '-r') else ''
    base = key[:-2] if side else key
    if base in ('clavicle', 'scapula') or base.startswith('rib'):
        return 'trunk'
    if base == 'humerus':
        return 'arm-' + side
    if base in ('radius', 'ulna'):
        return 'forearm-' + side
    if base in CARPALS or base.replace('-', ' ') in CARPALS or base.startswith(('metacarpal', 'hand-digit')):
        return 'hand-' + side
    if base in ('femur', 'patella'):
        return 'thigh-' + side
    if base in ('tibia', 'fibula'):
        return 'leg-' + side
    if base.replace('-', ' ') in TARSALS or base.startswith(('metatarsal', 'foot-digit')):
        return 'foot-' + side
    if base == 'hip':
        return 'pelvis'
    if base in ('skull', 'mandible', 'C1', 'C2'):
        return 'head'
    return 'trunk'


# --------------------------------------------------------------------------- geometry helpers


def weld(points, faces):
    _, picked, inverse = np.unique(np.rint(points * 1e6).astype('i8'), axis=0,
                                   return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[faces].astype('i4')
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])
    return points[picked].astype('f8'), faces[valid]


def soup_mesh(soup):
    """Triangle soup (n*3, 3) -> welded (points, faces)."""
    return weld(np.asarray(soup, 'f8'), np.arange(len(soup)).reshape(-1, 3))


def fps(points, count, seed=0):
    """Farthest point sampling (deterministic)."""
    if len(points) <= count:
        return np.arange(len(points))
    rng = np.random.default_rng(seed)
    if len(points) > 20000:
        pool = rng.choice(len(points), 20000, replace=False)
    else:
        pool = np.arange(len(points))
    p = points[pool]
    chosen = [int(np.argmin(np.linalg.norm(p - p.mean(0), axis=1)))]
    distance = np.linalg.norm(p - p[chosen[0]], axis=1)
    for _ in range(count - 1):
        index = int(np.argmax(distance))
        chosen.append(index)
        distance = np.minimum(distance, np.linalg.norm(p - p[index], axis=1))
    return pool[np.array(chosen)]


def umeyama(p, q, scale=True, weights=None):
    """Similarity (s, R, t) minimising |s R p + t - q|^2 (row vectors: q ~ s p @ R.T + t)."""
    w = np.ones(len(p)) if weights is None else weights
    w = w / w.sum()
    mp, mq = w @ p, w @ q
    a, b = p - mp, q - mq
    cov = (b * w[:, None]).T @ a
    u, d, vt = np.linalg.svd(cov)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1
    r = u @ np.diag(sign) @ vt
    var = (w * (a ** 2).sum(1)).sum()
    s = (d * sign).sum() / var if scale else 1.0
    return s, r, mq - s * mp @ r.T


def apply(transform, points):
    s, r, t = transform
    return s * points @ r.T + t


def compose(outer, inner):
    """outer(inner(x))."""
    s1, r1, t1 = outer
    s0, r0, t0 = inner
    return s1 * s0, r1 @ r0, s1 * t0 @ r1.T + t1


def rotation_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def principal_axis(points):
    centred = points - points.mean(0)
    return np.linalg.svd(centred, full_matrices=False)[2][0]


def icp(p, q, init, steps=40, trim=.85, scale=True, scale_range=(.7, 1.4), q_tree=None):
    """Trimmed symmetric ICP for a similarity transform from p to q."""
    q_tree = q_tree or cKDTree(q)
    transform = init
    for _ in range(steps):
        moved = apply(transform, p)
        d1, i1 = q_tree.query(moved)
        d2, i2 = cKDTree(moved).query(q)
        k1 = d1 <= np.quantile(d1, trim)
        k2 = d2 <= np.quantile(d2, trim)
        src = np.concatenate([p[k1], p[i2[k2]]])
        dst = np.concatenate([q[i1[k1]], q[k2]])
        s, r, t = umeyama(src, dst, scale)
        if scale:
            s = float(np.clip(s, *scale_range))
            # Re-solve the translation for the clipped scale.
            t = dst.mean(0) - s * src.mean(0) @ r.T
        transform = (s, r, t)
    moved = apply(transform, p)
    d1 = q_tree.query(moved)[0]
    d2 = cKDTree(moved).query(q)[0]
    return transform, float(np.median(np.concatenate([d1, d2]))), float(np.quantile(np.concatenate([d1, d2]), .95))


def axis_init(p, q, outer):
    """Initial transform: `outer` then rotate p's principal axis onto q's around q's centre."""
    moved = apply(outer, p)
    a, b = principal_axis(moved), principal_axis(q)
    if a @ b < 0:
        b = -b
    r = rotation_between(a, b)
    centre = moved.mean(0)
    s = 1.0
    t = q.mean(0) - centre @ r.T
    return compose((s, r, t), outer)


# --------------------------------------------------------------------------- thin-plate spline


class ThinPlate:
    """3-D biharmonic spline x -> x + f(x), f = sum w_i |x - c_i| + affine, regularised per centre."""

    def __init__(self, centres, targets, smoothing):
        self.c = np.asarray(centres, 'f8')
        n = len(self.c)
        k = np.linalg.norm(self.c[:, None] - self.c[None], axis=2)
        # |x| is conditionally *negative* definite: smoothing enters with a minus sign.
        k[np.diag_indices(n)] = -np.asarray(smoothing, 'f8')
        p = np.hstack([np.ones((n, 1)), self.c])
        a = np.zeros((n + 4, n + 4))
        a[:n, :n] = k
        a[:n, n:] = p
        a[n:, :n] = p.T
        b = np.zeros((n + 4, 3))
        b[:n] = targets - self.c
        solution = np.linalg.solve(a, b)
        self.w, self.a = solution[:n], solution[n:]
        self.residual = np.linalg.norm(self(self.c) - targets, axis=1)

    def __call__(self, x, chunk=2000):
        x = np.asarray(x, 'f8')
        out = np.empty_like(x)
        for start in range(0, len(x), chunk):
            part = x[start:start + chunk]
            d = np.sqrt(((part[:, None, :] - self.c[None]) ** 2).sum(2))
            out[start:start + chunk] = part + d @ self.w + self.a[0] + part @ self.a[1:]
        return out



# --------------------------------------------------------------------------- BoneHub bones


def bonehub_meshes(directory):
    """BoneHub registered meshes {id: (manifest row, points, faces)}, right forearm repaired."""
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf8'))
    meshes = {}
    for row in manifest:
        with np.load(directory / row['file']) as data:
            meshes[row['id']] = (row, data['points'].astype('f8'), data['faces'].astype('i4'))
    repair_right_forearm(meshes)
    return meshes


def _end(points, axis, low, high):
    t = (points - points.mean(0)) @ axis
    lo, hi = np.quantile(t, low), np.quantile(t, high)
    return points[(t >= lo) & (t <= hi)].mean(0)


def repair_right_forearm(meshes, log=print):
    """The BoneHub scan of the right radius and ulna stops 5-6 cm below the elbow.

    Replace them with the mirrored left radius and ulna (same donor), placed on the right
    humerus (the mirrored left humerus is fitted onto it) and turned about the elbow so the
    wrist meets the right carpus.
    """
    need = ('humerus-l', 'humerus-r', 'radius-l', 'ulna-l', 'radius-r', 'ulna-r')
    if not all(key in meshes for key in need):
        return
    spine_x = -0.007

    def mirror(points):
        out = points.copy()
        out[:, 0] = 2 * spine_x - out[:, 0]
        return out

    hl = mirror(meshes['humerus-l'][1])
    hr = meshes['humerus-r'][1]
    init = (1.0, np.eye(3), hr.mean(0) - hl.mean(0))
    t_h, med, _ = icp(hl, hr, init, steps=60, scale=False)
    forearm_l = np.concatenate([meshes['radius-l'][1], meshes['ulna-l'][1]])
    axis = principal_axis(forearm_l)
    if axis[1] < 0:
        axis = -axis   # points to the elbow
    # Elbow pivot: the humero-ulnar/radial contact zone of the left arm (kept congruent by the turn).
    humerus_l = meshes['humerus-l'][1]
    contact = humerus_l[cKDTree(forearm_l).query(humerus_l)[0] < .008]
    elbow_l = contact.mean(0) if len(contact) else _end(forearm_l, axis, .97, 1)
    wrist_l = _end(forearm_l, axis, 0, .03)
    carpus = ('scaphoid-bone', 'lunate-bone', 'triquetral-bone')
    prox_l = np.concatenate([meshes[c + '-l'][1] for c in carpus]).mean(0)
    prox_r = np.concatenate([meshes[c + '-r'][1] for c in carpus]).mean(0)
    # Everything mirrored and moved with the humerus fit.
    elbow = apply(t_h, mirror(elbow_l[None]))[0]
    wrist = apply(t_h, mirror(wrist_l[None]))[0]
    offset = apply(t_h, mirror(prox_l[None]))[0] - wrist   # wrist -> carpus vector of the left side
    goal = prox_r - offset
    r = rotation_between(wrist - elbow, goal - elbow)
    ratio = 1.0
    turn = compose((ratio, r, elbow - ratio * elbow @ r.T), t_h)
    # The right humerus is not an exact mirror: slide the forearm onto it (ulna in the trochlea,
    # 1 mm gap), then turn it about that contact so the wrist again meets the carpus.
    ulna = mirror(meshes['ulna-l'][1])
    humerus = cKDTree(hr)
    for _ in range(3):
        moved = apply(turn, ulna)
        d, i = humerus.query(moved)
        near = d < np.quantile(d, .01)
        step = (hr[i[near]] - moved[near]).mean(0)
        length = np.linalg.norm(step)
        if length > .0015:
            step *= (length - .001) / length
            turn = compose((1.0, np.eye(3), step), turn)
        moved = apply(turn, ulna)
        d, i = humerus.query(moved)
        pivot = (moved[d < np.quantile(d, .02)].mean(0) + hr[i[d < np.quantile(d, .02)]].mean(0)) / 2
        wrist = apply(turn, mirror(wrist_l[None]))[0]
        r = rotation_between(wrist - pivot, goal - pivot)
        turn = compose((1.0, r, pivot - pivot @ r.T), turn)
    gap = np.linalg.norm(apply(turn, mirror(wrist_l[None]))[0] - goal) * 1000
    log(f'Right forearm rebuilt from the mirrored left one: humerus fit {med * 1000:.1f} mm, '
        ''
        f'length x{ratio:.3f}, wrist gap {gap:.1f} mm')
    for bone in ('radius', 'ulna'):
        row, points, faces = meshes[bone + '-l']
        new_row = dict(meshes[bone + '-r'][0])
        new_row['sourceObject'] = row['sourceObject'] + ' (oglindit, membrul drept)'
        meshes[bone + '-r'] = (new_row, apply(turn, mirror(points)), faces[:, ::-1].copy())


# --------------------------------------------------------------------------- bone registration

AXIAL_PREFIX = ('C', 'T', 'L')


def _is_axial(key):
    return (key in ('skull', 'mandible', 'sacrum', 'coccyx', 'manubrium', 'sternum') or key.startswith('hip')
            or key.startswith('rib') or re.fullmatch(r'[CTL]\d+', key) is not None)


def _sample(points, count, seed=1):
    return points[fps(points, count, seed)] if len(points) > count else points


def register_bones(male, female, log=print):
    """male/female: {key: points}.  Returns {key: (transform, segments)} and metrics.

    `segments` is a list of (male centre, transform) for segment-wise refinement.
    """
    keys = sorted(set(male) & set(female))
    p = {k: _sample(male[k], 2500) for k in keys}
    q = {k: _sample(female[k], 5000) for k in keys}
    trees = {k: cKDTree(q[k]) for k in keys}
    fits, metrics = {}, {}
    axial = [k for k in keys if _is_axial(k) and not k.startswith('rib')]
    base = umeyama(np.array([p[k].mean(0) for k in axial]), np.array([q[k].mean(0) for k in axial]))

    def fit(key, init, steps=40, scale_range=(.75, 1.33)):
        transform, med, p95 = icp(p[key], q[key], init, steps=steps, q_tree=trees[key], scale_range=scale_range)
        fits[key] = transform
        metrics[key] = (med, p95)
        return transform

    def group_fit(members, init, axis=True):
        members = [m for m in members if m in keys]
        if not members:
            return init
        gp = np.concatenate([p[m] for m in members])
        gq = np.concatenate([q[m] for m in members])
        if axis:
            init = axis_init(gp, gq, init)
        else:
            init = compose((1.0, np.eye(3), gq.mean(0) - apply(init, gp).mean(0)), init)
        return icp(gp, gq, init, steps=40)[0]

    for key in axial:
        init = compose((1.0, np.eye(3), q[key].mean(0) - apply(base, p[key]).mean(0)), base)
        fit(key, init)
    for key in keys:
        if key.startswith('rib'):
            fit(key, compose((1.0, np.eye(3), q[key].mean(0) - apply(base, p[key]).mean(0)), base))
    for side in 'lr':
        def k(name):
            return f'{name}-{side}'
        trunk = group_fit([k('clavicle'), k('scapula')], base, axis=False)
        for name in ('clavicle', 'scapula'):
            if k(name) in keys:
                fit(k(name), trunk)
        if k('humerus') in keys:
            arm = fit(k('humerus'), axis_init(p[k('humerus')], q[k('humerus')], fits.get(k('scapula'), base)))
        else:
            arm = base
        forearm = group_fit([k('radius'), k('ulna')], arm)
        for name in ('radius', 'ulna'):
            if k(name) in keys:
                fit(k(name), forearm)
        carpus = group_fit([k(c.replace(' ', '-')) for c in CARPALS], forearm, axis=False)
        hand = group_fit([k(c.replace(' ', '-')) for c in CARPALS] + [k(f'metacarpal{i}') for i in range(1, 6)],
                         carpus, axis=False)
        for c in CARPALS:
            if k(c) in keys:
                fit(k(c), hand)
        for i in range(1, 6):
            parent = hand
            if k(f'metacarpal{i}') in keys:
                parent = fit(k(f'metacarpal{i}'), axis_init(p[k(f'metacarpal{i}')], q[k(f'metacarpal{i}')], hand))
            if k(f'hand-digit{i}') in keys:
                fit(k(f'hand-digit{i}'), axis_init(p[k(f'hand-digit{i}')], q[k(f'hand-digit{i}')], parent))
        thigh = fits.get(k('hip'), base)
        if k('femur') in keys:
            thigh = fit(k('femur'), axis_init(p[k('femur')], q[k('femur')], thigh))
        if k('patella') in keys:
            fit(k('patella'), compose((1.0, np.eye(3), q[k('patella')].mean(0) - apply(thigh, p[k('patella')]).mean(0)), thigh))
        leg = group_fit([k('tibia'), k('fibula')], thigh)
        for name in ('tibia', 'fibula'):
            if k(name) in keys:
                fit(k(name), leg)
        tarsus = group_fit([k(t.replace(' ', '-')) for t in TARSALS], leg, axis=False)
        foot = group_fit([k(t.replace(' ', '-')) for t in TARSALS] + [k(f'metatarsal{i}') for i in range(1, 6)],
                         tarsus, axis=False)
        for t in TARSALS:
            if k(t.replace(' ', '-')) in keys:
                fit(k(t.replace(' ', '-')), foot)
        for i in range(1, 6):
            parent = foot
            if k(f'metatarsal{i}') in keys:
                parent = fit(k(f'metatarsal{i}'), axis_init(p[k(f'metatarsal{i}')], q[k(f'metatarsal{i}')], foot))
            if k(f'foot-digit{i}') in keys:
                fit(k(f'foot-digit{i}'), axis_init(p[k(f'foot-digit{i}')], q[k(f'foot-digit{i}')], parent))
    # Segment-wise refinement of large or curved bones (ribs, girdles, skull, long bones).
    result = {}
    for key in keys:
        transform = fits[key]
        extent = np.ptp(p[key], axis=0).max()
        segments = []
        if extent > .07:
            count = int(min(8, max(2, np.ceil(extent / .045))))
            centres, labels = kmeans2(p[key], count, minit='++', seed=7)
            for index in range(count):
                part = p[key][labels == index]
                if len(part) < 30:
                    continue
                moved = apply(transform, part)
                near = q[key][cKDTree(moved).query(q[key])[0] < .015]
                if len(near) < 30:
                    continue
                before = np.median(cKDTree(near).query(moved)[0])
                seg, med, _ = icp(part, near, transform, steps=25, scale_range=(.85, 1.18))
                shift = np.linalg.norm(apply(seg, part) - moved, axis=1).max()
                turn = np.degrees(np.arccos(np.clip((np.trace(seg[1] @ transform[1].T) - 1) / 2, -1, 1)))
                # Long thin pieces may slide along their axis: keep only modest, real improvements.
                if shift > .008 or turn > 12 or med > before:
                    seg = transform
                segments.append((part.mean(0), seg))
        result[key] = (transform, segments)
    return result, metrics


def bone_landmarks(male, registration, spacing=.011):
    """Sample male bone surfaces and map them with the per-bone (segment-blended) fits."""
    sources, targets, owners = [], [], []
    for key, (transform, segments) in registration.items():
        points = male[key]
        extent = np.ptp(points, axis=0).max()
        count = int(np.clip(extent / spacing * 2.2, 5, 70))
        sample = points[fps(points, count, seed=3)]
        mapped = blend(sample, transform, segments)
        sources.append(sample)
        targets.append(mapped)
        owners += [key] * len(sample)
    return np.concatenate(sources), np.concatenate(targets), np.array(owners)


def blend(points, transform, segments, sigma=.025):
    if not segments:
        return apply(transform, points)
    centres = np.array([c for c, _ in segments])
    d = np.linalg.norm(points[:, None] - centres[None], axis=2)
    w = np.exp(-.5 * (d / sigma) ** 2) + 1e-12
    w /= w.sum(1, keepdims=True)
    mapped = np.stack([apply(t, points) for _, t in segments], 1)
    return (w[:, :, None] * mapped).sum(1)


# --------------------------------------------------------------------------- soft correspondences

# (male English regex, female English regex, female sourceOrgan regex or None, mode, per side)
ORGAN_PAIRS = [
    (r'^liver$', r'^capsule of the liver$', None, 'affine', False),
    (r'^gallbladder$', r'^gallbladder$', None, 'affine', False),
    (r'^pancreas$', r'.', r'VH_F_Pancreas', 'affine', False),
    (r'^duodenum$', r'duoden', r'Small_Intestine', 'nearest', False),
    (r'^ascending colon$', r'^ascending colon$', None, 'nearest', False),
    (r'^transverse colon$', r'^transverse colon$', None, 'nearest', False),
    (r'^descending colon$', r'^descending colon$', None, 'nearest', False),
    (r'^sigmoid colon$', r'^sigmoid colon$', None, 'nearest', False),
    (r'^kidney$', r'^kidney capsule$', None, 'affine', True),
    (r'^ureter$', r'^ureter$', None, 'nearest', True),
    (r'^urinary bladder$', r'.', r'Urinary_Bladder', 'affine', False),
    (r'^trachea$', r'^trachea$', None, 'nearest', False),
    (r'^(left|right) (atrium|ventricle)$', r'^(cardiac atrium|heart ventricle)$', None, 'affine', False),
    (r'lobe of (left|right) lung$', r'bronchopulmonary segment$', None, 'affine', True),
    (r'^(ascending aorta|aortic arch|thoracic aorta|abdominal aorta)$',
     r'^(ascending aorta|arch of aorta|descending aorta)$', None, 'nearest', False),
    (r'^inferior vena cava', r'^inferior vena cava$', None, 'nearest', False),
    (r'^superior vena cava$', r'^superior vena cava$', None, 'nearest', False),
    (r'^(left|right) common carotid artery$', r'^common carotid artery plus branches$', None, 'nearest', True),
    (r'^(left|right) subclavian artery$', r'^subclavian artery$', None, 'nearest', True),
    (r'^pulmonary trunk$', r'^pulmonary trunk$', None, 'nearest', False),
    (r'^brachiocephalic trunk$', r'^brachiocephalic trunk$', None, 'nearest', False),
    (r'^common iliac vein$', r'^common iliac vein$', None, 'nearest', True),
    (r'^white matter of spinal cord$', r'spinal cord segment', None, 'nearest', False),
    (r'gyr|lobule|pole|cuneus|vermis|culmen|declive|flocculus|precuneus|temporal plane',
     r'gyr|lobule|pole|cortex|operculum|cerebellum|vermis', r'Allen', 'affine', False),
]


def row_side(row):
    """Body side of a row: its `side`, else a left/right word in its English name."""
    if row.get('side') in SIDE:
        return SIDE[row['side']]
    match = re.search(r'\b(left|right)\b', row.get('english', '').lower())
    return match[1][0] if match else None


def organ_pairs(male_rows, female_rows, male_points, female_points):
    """Same-name organ/vessel/muscle pairs: list of (male points, female points, mode)."""
    pairs = []

    def select(rows, pattern, organ=None):
        return [r for r in rows if re.search(pattern, r['english'].lower())
                and (organ is None or re.search(organ, r.get('sourceOrgan', '')))]

    for male_re, female_re, organ, mode, sided in ORGAN_PAIRS:
        m_rows = select(male_rows, male_re)
        f_rows = select(female_rows, female_re, organ)
        for side in ('l', 'r') if sided else (None,):
            ms = [r for r in m_rows if not sided or row_side(r) == side]
            fs = [r for r in f_rows if not sided or row_side(r) == side]
            if ms and fs:
                pairs.append((male_points(ms), female_points(fs), mode))
    for name in LIMB_MUSCLES:
        for side in 'lr':
            ms = [r for r in male_rows if r['category'] == 'muscle' and norm(r['english']) == name
                  and row_side(r) == side]
            fs = [r for r in female_rows if r['category'] == 'muscle' and norm(r['english']) == name
                  and row_side(r) == side]
            if ms and fs:
                pairs.append((male_points(ms), female_points(fs), 'nearest'))
    return pairs


LIMB_MUSCLES = ('adductor brevis', 'adductor longus', 'adductor magnus', 'extensor digitorum longus',
                'extensor hallucis longus', 'fibularis longus', 'flexor digitorum longus', 'flexor hallucis longus',
                'gluteus maximus', 'gluteus medius', 'gluteus minimus', 'gracilis', 'iliacus',
                'lateral head of gastrocnemius', 'medial head of gastrocnemius', 'long head of biceps femoris',
                'short head of biceps femoris', 'obturator externus', 'obturator internus', 'pectineus',
                'piriformis', 'plantaris', 'popliteus', 'psoas major', 'quadratus femoris', 'rectus femoris',
                'sartorius', 'semimembranosus', 'semitendinosus', 'soleus', 'superior gemellus',
                'inferior gemellus', 'tensor fasciae latae', 'tibialis anterior', 'tibialis posterior',
                'vastus intermedius', 'vastus lateralis', 'vastus medialis')


def affine_icp(p, q, steps=30, trim=.85):
    """Affine A (4x3) from p to q, initialised with identity (p already near q)."""
    tree = cKDTree(q)
    a = np.vstack([np.eye(3), np.zeros(3)])
    ph = np.hstack([p, np.ones((len(p), 1))])
    for _ in range(steps):
        moved = ph @ a
        d1, i1 = tree.query(moved)
        d2, i2 = cKDTree(moved).query(q)
        k1 = d1 <= np.quantile(d1, trim)
        k2 = d2 <= np.quantile(d2, trim)
        src = np.concatenate([ph[k1], ph[i2[k2]]])
        dst = np.concatenate([q[i1[k1]], q[k2]])
        # Ridge towards the identity keeps thin organs from collapsing.
        reg = 1e-3 * len(src) * .01
        lhs = src.T @ src + reg * np.eye(4)
        rhs = src.T @ dst + reg * np.vstack([np.eye(3), np.zeros(3)])
        a = np.linalg.solve(lhs, rhs)
    return lambda x: np.hstack([x, np.ones((len(x), 1))]) @ a


def soft_landmarks(pairs, warp, spacing=.012, limit=.03):
    """pairs: list of (male points, female points, mode) -> male sources and female targets."""
    sources, targets = [], []
    for male_points, female_points, mode in pairs:
        extent = np.ptp(male_points, axis=0).max()
        count = int(np.clip(extent / spacing * 2, 6, 120))
        sample = male_points[fps(male_points, count, seed=5)]
        moved = warp(sample)
        if mode == 'affine':
            mapped = affine_icp(warp(_sample(male_points, 3000)), _sample(female_points, 6000))
            goal = mapped(moved)
            keep = np.linalg.norm(goal - moved, axis=1) < 2.5 * limit
        else:
            tree = cKDTree(female_points)
            distance, index = tree.query(moved)
            goal = female_points[index]
            keep = distance < limit
        sources.append(sample[keep])
        targets.append(goal[keep])
    if not sources:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.concatenate(sources), np.concatenate(targets)


def skin_landmarks(male_skin, female_skin, warp, male_label, female_label, avoid, count=2600, limit=.035):
    """Closest-point skin pairs, kept only over the same body segment and away from `avoid` points."""
    vertices, faces = female_skin
    sample = male_skin[fps(male_skin, count, seed=11)]
    moved = warp(sample)
    _, _, closest = igl.signed_distance(moved, vertices, faces)[:3]
    labels_m = male_label(sample)
    labels_f = female_label(closest)
    keep = (np.linalg.norm(closest - moved, axis=1) < limit) & (labels_m == labels_f)
    keep &= ~np.isin(labels_m, [s for s in np.unique(labels_m) if s.startswith(('hand', 'foot'))])
    if len(avoid):
        keep &= cKDTree(avoid).query(closest)[0] > .03
    return sample[keep], closest[keep]


def drop_conflicts(sources, targets, priority, radius=.03, floor=.25, log=print):
    """Remove landmarks whose neighbours would be squeezed or flipped by the warp.

    For two landmarks i, j closer than `radius`, the warp's directional stretch along
    s_i - s_j is about (t_i - t_j).(s_i - s_j) / |s_i - s_j|^2; below `floor` the space
    between them collapses (or inverts).  Greedily drop the lower-priority landmark with
    the most conflicts until none remain.
    """
    tree = cKDTree(sources)
    pairs = tree.query_pairs(radius, output_type='ndarray')
    if not len(pairs):
        return np.ones(len(sources), bool)
    ds = sources[pairs[:, 0]] - sources[pairs[:, 1]]
    dt = targets[pairs[:, 0]] - targets[pairs[:, 1]]
    stretch = (ds * dt).sum(1) / np.maximum((ds * ds).sum(1), 1e-12)
    bad = pairs[stretch < floor]
    keep = np.ones(len(sources), bool)
    while len(bad):
        counts = np.bincount(bad.ravel(), minlength=len(sources)).astype(float)
        # Lower priority first, then the most conflicted.
        score = counts - 1e6 * priority
        worst = int(np.argmax(np.where(counts > 0, score, -np.inf)))
        keep[worst] = False
        bad = bad[(bad != worst).all(1)]
    log(f'  dropped {int((~keep).sum())} conflicting landmarks of {len(sources)}')
    return keep


class Skinning:
    """Blend of the per-bone similarity fits, weighted by distance to each male bone.

    Takes the large, articulated part of the male -> female motion (arm abduction, finger
    and foot pose, pelvis width) so the thin-plate spline only has a small residual left.
    Weights exp(-(d_b - d_min) / tau), tapered smoothly to 0 at d_b - d_min = cut, so the
    map is continuous and smooth everywhere (exact per-bone distances, no k-NN cut-offs).
    """

    def __init__(self, bones, registration, tau=.015, cut=.06, per_bone=220):
        self.keys = sorted(registration)
        self.fits = [registration[k] for k in self.keys]
        self.samples = [_sample(bones[k], per_bone, seed=13) for k in self.keys]
        self.trees = [cKDTree(p) for p in self.samples]
        self.boxes = np.array([[p.min(0), p.max(0)] for p in self.samples])
        self.all = cKDTree(np.concatenate(self.samples))
        self.tau, self.cut = tau, cut

    def weights(self, x):
        """(n, bones) weights for a spatially compact chunk of points."""
        dmin = self.all.query(x)[0]
        lo, hi = x.min(0), x.max(0)
        gap = np.maximum(0, np.maximum(self.boxes[:, 0] - hi, lo - self.boxes[:, 1]))
        reach = dmin.max() + self.cut
        w = np.zeros((len(x), len(self.keys)))
        for b in np.flatnonzero(np.linalg.norm(gap, axis=1) <= reach):
            d = self.trees[b].query(x, distance_upper_bound=reach)[0]
            excess = (d - dmin) / self.cut
            taper = np.where(excess < 1, (1 - np.minimum(excess, 1) ** 2) ** 2, 0)
            w[:, b] = np.exp(-(np.minimum(d, 10) - dmin) / self.tau) * taper
        return w / w.sum(1, keepdims=True)

    def __call__(self, x, chunk=3000):
        x = np.asarray(x, 'f8')
        # Spatially compact chunks: sort by a coarse grid cell.
        cell = np.floor((x - x.min(0)) / .04).astype(np.int64)
        order = np.lexsort((cell[:, 2], cell[:, 0], cell[:, 1]))
        out = np.zeros_like(x)
        for start in range(0, len(x), chunk):
            index = order[start:start + chunk]
            part = x[index]
            w = self.weights(part)
            acc = np.zeros_like(part)
            for b in np.flatnonzero(w.any(0)):
                rows = np.flatnonzero(w[:, b])
                transform, segments = self.fits[b]
                acc[rows] += w[rows, b, None] * blend(part[rows], transform, segments)
            out[index] = acc
        return out


class Warp:
    """Male -> female map: bone skinning, then a regularised thin-plate correction."""

    def __init__(self, skinning, sources, targets, smoothing, priority, log=print):
        self.skinning = skinning
        moved = skinning(sources)
        keep = drop_conflicts(moved, targets, priority, log=log)
        self.spline = ThinPlate(moved[keep], targets[keep], np.asarray(smoothing)[keep])
        self.kept = keep
        residual = self.spline.residual
        self.metrics = {name: (float(np.median(residual[priority[keep] == level])),
                               float(np.quantile(residual[priority[keep] == level], .95)))
                        for level, name in ((2, 'bone'), (1, 'viscera'), (0, 'skin'))
                        if (priority[keep] == level).any()}

    def __call__(self, x):
        return self.spline(self.skinning(x))

    def jacobian_det(self, x, h=2e-4):
        base = self(x)
        cols = [(self(x + np.eye(3)[axis] * h) - base) / h for axis in range(3)]
        return np.linalg.det(np.stack(cols, 2))


# --------------------------------------------------------------------------- local corrections

ORGANS = re.compile(r'^capsule of the liver$|surface of spleen$|^hilum of spleen$|^kidney capsule$|^heart ventricle$|'
                    r'^cardiac atrium$|colon$|^caecum$|^jejunum$|^ileum$|duoden|^gallbladder$|^trachea$|^rectum$|'
                    r'of pancreas$|^uncinate process of pancreas$')


def attach_cartilage(points, rib):
    """Stretch a warped costal cartilage so its lateral end meets the female rib's anterior tip."""
    tree = cKDTree(rib)
    d, i = tree.query(points)
    tip = rib[i[np.argmin(d)]]
    end = points[np.argmin(np.linalg.norm(points - tip, axis=1))]
    gap = tip - end
    if np.linalg.norm(gap) < .002:
        return points, 0.0
    gap = gap + gap / np.linalg.norm(gap) * .0015
    far = points[np.argmax(np.linalg.norm(points - end, axis=1))]
    a = np.linalg.norm(points - far, axis=1)
    b = np.linalg.norm(points - end, axis=1)
    t = a / np.maximum(a + b, 1e-9)
    t = t * t * (3 - 2 * t)
    return points + t[:, None] * gap, float(np.linalg.norm(tip - end))


def push_out(points, organs, margin=.0015, radius=.015, passes=8):
    """Move vertices that sit inside female organs just outside them, dragging a smooth neighbourhood."""
    vertices, faces = organs
    points = points.copy()
    tree = cKDTree(points)
    for _ in range(passes):
        signed, _, closest = igl.signed_distance(points, vertices, faces,
                                                 sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[:3]
        bad = signed < margin
        if not bad.any():
            break
        direction = np.where(signed[bad, None] < 0, closest[bad] - points[bad], points[bad] - closest[bad])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
        shift = closest[bad] + direction * margin - points[bad]
        total = np.zeros_like(points)
        weights = np.zeros(len(points))
        strongest = np.zeros(len(points))
        for seed, vector in zip(np.flatnonzero(bad), shift):
            near = tree.query_ball_point(points[seed], radius)
            w = np.exp(-.5 * (np.linalg.norm(points[near] - points[seed], axis=1) / (radius / 2.5)) ** 2)
            total[near] += w[:, None] * vector
            weights[near] += w
            strongest[near] = np.maximum(strongest[near], w)
        moving = weights > 0
        points[moving] += total[moving] / weights[moving, None] * strongest[moving, None]
    return points


# --------------------------------------------------------------------------- selection

MALE_ONLY = re.compile(r'testic|scrot|penis|penile|prostat|deferen|cremaster|spermatic|pampiniform|seminal|'
                       r'epididym|ejaculat|bulbospongiosus|ischiocavernosus|urethr|bulb of')
HEART = re.compile(r'atrium|ventricle|coronary|cardiac|interventricular|circumflex artery of heart|heart|'
                   r'septal branch|valve|papillary|chordae|auricle|pericard|conus|sinu-?atrial|atrioventricular|'
                   r'right marginal|left marginal|coronary sinus')
CNS = re.compile(r'gyr|lobule|vermis|pons|midbrain|medulla oblongata|corpus callosum|peduncle|flocculus|culmen|'
                 r'declive|lingula of cerebellum|tonsil of cerebellum|cuneus|occipital pole|temporal (pole|plane)|'
                 r'interpeduncular|lat_fis|white matter of spinal cord|spinal dura|hippocamp|cerebell|cerebr|'
                 r'^brain|optic nerve')
RESPIRATORY_SKIP = re.compile(r'bronch|lobe of|lung|trachea|epiglottis')
DIGESTIVE_KEEP = {'oesophagus', 'stomach', 'oropharynx', 'laryngopharynx', 'uvula of palate',
                  'accessory parotid gland', 'parotid duct', 'submandibular duct'}
ENDOCRINE_KEEP = {'thyroid gland', 'inferior parathyroid gland', 'superior parathyroid gland', 'suprarenal gland',
                  'adenohypophysis', 'neurohypophysis'}
CONNECTIVE_SKIP = re.compile(r'intervertebral disc|nucleus pulposus|knee joint|meniscus|cruciate|'
                             r'(tibial|fibular) collateral|patellar ligament|quadriceps|anterolateral ligament|'
                             r'triradiate')
# Female names that cover several male structures.
EQUIVALENT = {
    'aortic arch': 'arch of aorta', 'thoracic aorta': 'descending aorta', 'abdominal aorta': 'descending aorta',
    'coeliac trunk': 'celiac trunk', 'inferior vena cava abdominal part': 'inferior vena cava',
    'inferior vena cava thoracic part': 'inferior vena cava', 'hepatic veins': 'hepatic vein',
    'common carotid artery': 'common carotid artery plus branches', 'bifurcation of pulmonary trunk': 'pulmonary trunk',
    'pineal gland': 'pineal body', 'gingiva': 'gingiva of upper jaw',
}


def name_rule(row, female_names):
    """'keep', or the reason a male structure is not adapted."""
    english = row['english'].lower()
    key = norm(row['english'])
    system, category = row.get('system'), row['category']
    if MALE_ONLY.search(english):
        return 'male-specific'
    if system in ('urogenital', 'integumentary', 'lymphatic'):
        return 'system covered by female sources'
    if category in ('bone', 'tooth'):
        return 'keep' if bone_key(row['english'], row.get('side')) is None and category == 'bone' else 'female bone'
    if HEART.search(english):
        return 'female heart (HRA)'
    if system == 'nervous' and CNS.search(english) and 'cauda equina' not in english:
        return 'female CNS (HRA/Allen)'
    if system == 'respiratory' and RESPIRATORY_SKIP.search(english):
        return 'female airways/lungs (HRA)'
    if system == 'digestive' and key not in DIGESTIVE_KEEP:
        return 'female digestive organ (HRA)'
    if system == 'endocrine' and key not in ENDOCRINE_KEEP:
        return 'female endocrine organ'
    if system == 'connective' and CONNECTIVE_SKIP.search(english):
        return 'female joint (HRA)'
    if EQUIVALENT.get(key, key) in female_names:
        return 'same name in female'
    return 'keep'


# --------------------------------------------------------------------------- main entry


def _simplify(points, faces, target):
    if len(faces) > target:
        points, faces = fast_simplification.simplify(points, faces, target_count=target, agg=5.0)
    return points, faces


def add_bonehub(writer, terminology, directory, log=print):
    if any(r['source'] == BONEHUB for r in writer.rows) or not (directory / 'manifest.json').exists():
        return
    for key, (row, points, faces) in bonehub_meshes(directory).items():
        side = {'stânga': 'l', 'dreapta': 'r'}.get(row.get('side'))
        record = terminology.record(row['english'], 'bone', side, source=BONEHUB, raw=row['sourceObject'])
        for field in ('latin', 'name'):
            if row.get(field):
                record[field] = row[field]
        points, faces = weld(points, faces)
        target = BONE_CAP.get(key, min(5500, max(90, int(len(faces) * .42))))
        writer.emit(record, *_simplify(points, faces, target))


def _female_geometry(writer):
    writer.positions.flush()
    positions = np.fromfile(writer.positions.name, dtype='<f4').reshape(-1, 3).astype('f8')
    rows = [r for r in writer.rows if r.get('count')]
    return rows, positions


def fill(writer, terminology, sources, source_dir, log=print, metrics_file=None):
    """Add BoneHub bones and the adapted Z-Anatomy structures to a pack_female Writer."""
    add_bonehub(writer, terminology, SURSE / 'bonehub-female/registered', log)
    female_rows, fpos = _female_geometry(writer)

    def fpoints(rows):
        return np.unique(np.concatenate([fpos[r['start']:r['start'] + r['count']] for r in rows]), axis=0)

    male_catalog = json.loads((ROOT / 'assets/catalog.json').read_text(encoding='utf8'))
    descriptions = json.loads((ROOT / 'assets/descriptions.json').read_text(encoding='utf8'))['items']
    mpos = np.fromfile(ROOT / 'assets/positions.bin', dtype='<f4').reshape(-1, 3).astype('f8')
    male_rows = [r for r in male_catalog['structures'] if r.get('count')]

    def mpoints(rows):
        return np.unique(np.concatenate([mpos[r['start']:r['start'] + r['count']] for r in rows]), axis=0)

    # 1. Bones.
    male_bones, female_bones = defaultdict(list), defaultdict(list)
    for rows, store in ((male_rows, male_bones), (female_rows, female_bones)):
        for r in rows:
            if r['category'] == 'bone' and (key := bone_key(r['english'], r.get('side'))):
                store[key].append(r)
    male_bones = {k: mpoints(v) for k, v in male_bones.items()}
    female_bones = {k: fpoints(v) for k, v in female_bones.items()}
    registration, fit_metrics = register_bones(male_bones, female_bones, log)
    bone_src, bone_dst, _ = bone_landmarks(male_bones, registration)
    skinning = Skinning(male_bones, registration)
    log(f'Bones: {len(registration)} pairs, median fit {np.median([m for m, _ in fit_metrics.values()]) * 1000:.1f} mm')

    # 2. Soft correspondences (viscera, vessels, leg muscles, skin), two rounds.
    pairs = organ_pairs(male_rows, female_rows, mpoints, fpoints)
    male_skin = mpoints([r for r in male_rows if r['category'] == 'skin'])

    def labeller(bones):
        keys = list(bones)
        samples = [_sample(bones[k], 800) for k in keys]
        labels = np.concatenate([[segment_of(k)] * len(s) for k, s in zip(keys, samples)])
        tree = cKDTree(np.concatenate(samples))
        return lambda x: labels[tree.query(x)[1]]

    breast = [r for r in female_rows if re.search(r'mammary|areola|nipple|lactiferous|breast', r['english'].lower())]
    avoid = fpoints(breast) if breast else np.zeros((0, 3))
    warp = skinning
    for _ in range(2):
        soft_src, soft_dst = soft_landmarks(pairs, warp)
        skin_src, skin_dst = skin_landmarks(male_skin, writer.skin_surface, warp, labeller(male_bones),
                                            labeller(female_bones), avoid)
        sources_ = np.concatenate([bone_src, soft_src, skin_src])
        targets = np.concatenate([bone_dst, soft_dst, skin_dst])
        priority = np.r_[np.full(len(bone_src), 2), np.full(len(soft_src), 1), np.full(len(skin_src), 0)]
        smoothing = np.select([priority == 2, priority == 1], [1e-3, 1e-2], 2e-2)
        warp = Warp(skinning, sources_, targets, smoothing, priority, log)
    log('Warp residuals (median/p95 mm): ' + ', '.join(
        f'{k} {a * 1000:.1f}/{b * 1000:.1f}' for k, (a, b) in warp.metrics.items()))

    # 3. Selection by name.
    female_names = {norm(r['english']) for r in writer.rows}
    reasons = defaultdict(list)
    candidates = []
    for r in male_rows:
        reason = name_rule(r, female_names)
        reasons[reason].append(r['id'])
        if reason == 'keep':
            candidates.append(r)

    # 4. Warp every candidate vertex once (unique positions), check folding.
    soups = [mpos[r['start']:r['start'] + r['count']] for r in candidates]
    unique, inverse = np.unique(np.concatenate(soups), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    moved = warp(unique)
    det = warp.jacobian_det(unique)
    folded = det <= 0
    if folded.any():
        # Replace the displacement of folded vertices by a smooth average of their neighbourhood.
        tree = cKDTree(unique)
        disp = moved - unique
        bad = np.flatnonzero(det < .15)
        for index in bad:
            near = tree.query_ball_point(unique[index], .012)
            d = np.linalg.norm(unique[near] - unique[index], axis=1)
            w = np.exp(-.5 * (d / .006) ** 2) * np.clip(det[near], .05, None)
            moved[index] = unique[index] + (w[:, None] * disp[near]).sum(0) / w.sum()
    fold_metrics = {'vertices': int(len(unique)), 'det<=0': int(folded.sum()),
                    'det quantiles 0/0.1%/1%/50%/99%': np.quantile(det, [0, .001, .01, .5, .99]).round(3).tolist()}
    log(f'Jacobian over {len(unique):,} warped vertices: {fold_metrics}')

    # 5. Geometric de-duplication against female structures of the same kind, then emission.
    same_kind = {}
    for kind, test in (('muscle', lambda r: r['category'] == 'muscle'),
                       ('arterial', lambda r: r.get('system') == 'arterial' or (r['category'] == 'vessel' and r.get('subtype') != 'vein')),
                       ('venous', lambda r: r['category'] == 'vessel' and r.get('subtype') == 'vein'),
                       ('nerve', lambda r: r['category'] == 'nerve')):
        rows = [r for r in female_rows if test(r)]
        if rows:
            soup = np.concatenate([fpos[r['start']:r['start'] + r['count']] for r in rows])
            same_kind[kind] = (cKDTree(np.unique(soup, axis=0)), soup_mesh(soup))
    used = {r['id'] for r in writer.rows}
    corrections = defaultdict(list)
    organ_rows = [r for r in female_rows if ORGANS.search(r['english'].lower()) and r['source'] != ZA]
    organ_mesh = soup_mesh(np.concatenate([fpos[r['start']:r['start'] + r['count']] for r in organ_rows])) \
        if organ_rows else None
    organ_box = (organ_mesh[0].min(0), organ_mesh[0].max(0)) if organ_rows else None
    offset = 0
    added = defaultdict(int)
    for r, soup in zip(candidates, soups):
        index = inverse[offset:offset + len(soup)]
        offset += len(soup)
        points = moved[index]
        kind = ('muscle' if r['category'] == 'muscle' else 'nerve' if r['category'] == 'nerve' else
                ('venous' if r.get('subtype') == 'vein' else 'arterial') if r['category'] == 'vessel' else None)
        if kind in same_kind:
            tree, (fv, ff_) = same_kind[kind]
            sample = points[::max(1, len(points) // 400)]
            near = tree.query(sample)[0] < .003
            if kind == 'muscle':
                near |= igl.fast_winding_number(fv, ff_, sample) > .5
            if near.mean() > (.45 if kind == 'muscle' else .6):
                reasons['overlaps a female structure'].append(r['id'])
                continue
        if (m := re.fullmatch(r'costal cartilage of (\w+) rib', r['english'].lower())) and row_side(r):
            rib = female_bones.get(f'rib{ORDINALS.index(m[1]) + 1}-{row_side(r)}')
            if rib is not None:
                points, gap = attach_cartilage(points, rib)
                corrections['costal cartilage gap closed (mm)'].append(round(gap * 1000, 1))
        if organ_mesh is not None and r['category'] not in ('vessel', 'nerve'):
            lo, hi = points.min(0), points.max(0)
            if (lo < organ_box[1]).all() and (hi > organ_box[0]).all():
                inside = igl.fast_winding_number(*organ_mesh, points) > .5
                if inside.mean() > .01:
                    points = push_out(points, organ_mesh)
                    after = (igl.fast_winding_number(*organ_mesh, points) > .5).mean()
                    corrections['pushed out of HRA organs (% inside before -> after)'].append(
                        f"{r['id']}: {inside.mean() * 100:.1f} -> {after * 100:.1f}")
        p, f = soup_mesh(points)
        if not len(f):
            continue
        p, f = _simplify(p, f, len(f) if len(f) < 500 else max(500, int(len(f) * .72)))
        row = {'id': r['id'] if r['id'] not in used else r['id'] + '-za', 'name': r['name'],
               'english': r['english'], 'category': r['category'], 'source': ZA,
               'sourceObject': 'Z-Anatomy ' + r['id']}
        for field in ('latin', 'side', 'subtype'):
            if r.get(field):
                row[field] = r[field]
        description = r.get('descriptionId') or r['id']
        if description in descriptions:
            row['descriptionId'] = description
        if writer.emit(row, p, f):
            used.add(row['id'])
            added[r.get('system')] += 1
    sources[ZA] = ZA_SOURCE
    log(f'Adapted Z-Anatomy structures: {dict(added)}; total {sum(added.values())}')
    for name, values in corrections.items():
        log(f'  {name}: {values}')
    for reason, ids in sorted(reasons.items()):
        log(f'  {reason}: {len(ids)}')
    report = {'boneFit': {k: [round(a * 1000, 2), round(b * 1000, 2)] for k, (a, b) in fit_metrics.items()},
              'warp': {k: [round(a * 1000, 2), round(b * 1000, 2)] for k, (a, b) in warp.metrics.items()},
              'jacobian': fold_metrics, 'added': dict(added), 'corrections': corrections,
              'skipped': {k: v for k, v in reasons.items() if k != 'keep'}}
    metrics_file = metrics_file or os.environ.get('FEMALE_FILL_METRICS')
    if metrics_file:
        Path(metrics_file).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report
