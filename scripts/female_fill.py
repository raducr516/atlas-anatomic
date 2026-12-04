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
    if m := re.fullmatch(r'(proximal|middle|distal) phalanx of (\w+) finger of (hand|foot)', n):
        # Hand phalanges are separate bones on both sides (BoneHub's merged ones are replaced).
        part = m[1][0] if m[3] == 'hand' else ''
        return f'{m[3]}-digit{ORDINALS.index(m[2]) + 1}{part}-{s}'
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


def bonehub_meshes(directory, log=print):
    """BoneHub registered meshes {id: (manifest row, points, faces)}, right forearm repaired."""
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf8'))
    meshes = {}
    for row in manifest:
        with np.load(directory / row['file']) as data:
            meshes[row['id']] = (row, data['points'].astype('f8'), data['faces'].astype('i4'))
    repair_right_forearm(meshes, log)
    for side in 'lr':
        need = [f'{bone}-{side}' for bone in ('humerus', 'radius', 'ulna')]
        if all(key in meshes for key in need):
            humerus, radius, ulna = (meshes[key] for key in need)
            t = seat_forearm(humerus[1], humerus[2], radius[1], ulna[1], log, side)
            for key, (row, points, faces) in ((need[1], radius), (need[2], ulna)):
                meshes[key] = (row, apply(t, points), faces)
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


def _end_part(points, toward, fraction):
    """The `fraction` of a long bone nearest `toward` along its axis, and the axis (pointing there)."""
    axis = principal_axis(points)
    axis = axis if (toward - points.mean(0)) @ axis > 0 else -axis
    t = (points - points.mean(0)) @ axis
    return points[t >= np.quantile(t, 1 - fraction)], axis


def seat_forearm(humerus, faces, radius, ulna, log=print, tag='', radial=.002, ulnar=.001,
                 turns=np.radians(np.arange(-8, 8.1, 1)), stretches=np.arange(0, .061, .005)):
    """Re-articulate the elbow without moving the wrist: turn the forearm (radius + ulna together)
    about the wrist by <= 8 deg and lengthen it along its axis by <= 6 % so the radial head comes to
    `radial` from the humerus while the ulna stays `ulnar` clear of it (BoneHub's registered forearm
    hung ~15 mm low: radial head far below the capitulum, ulna inside the trochlea)."""
    from scipy.spatial.transform import Rotation
    forearm = np.r_[radius, ulna]
    head, axis = _end_part(radius, humerus.mean(0), .2)
    olecranon, _ = _end_part(ulna, humerus.mean(0), .25)
    wrist = _end_part(forearm, 2 * forearm.mean(0) - humerus.mean(0), .04)[0].mean(0)
    e1 = np.cross(axis, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)

    def transform(a, b, k):
        linear = Rotation.from_rotvec(a * e1 + b * e2).as_matrix() @ (np.eye(3) + k * np.outer(axis, axis))
        return 1.0, linear, wrist - wrist @ linear.T

    def measure(t):
        return (igl.signed_distance(apply(t, head), humerus, faces)[0].min(),
                igl.signed_distance(apply(t, olecranon), humerus, faces)[0].min())

    def cost(a, b, k):
        r, u = measure(transform(a, b, k))
        return (((r - radial) / .001) ** 2 + 6 * (max(0, .0003 - u) / .001) ** 2 + .3 * ((u - ulnar) / .001) ** 2
                + (np.hypot(a, b) / np.radians(6)) ** 2 + (k / .04) ** 2)

    _, a0, b0, k0 = min(((cost(a, b, k), a, b, k) for k in stretches for a in turns[::2] for b in turns[::2]),
                        key=lambda x: x[0])
    _, a, b, k = min(((cost(a, b, k), a, b, k) for k in (k0 - .0025, k0, k0 + .0025)
                      for a in a0 + np.radians([-1, 0, 1]) for b in b0 + np.radians([-1, 0, 1])
                      if 0 <= k <= stretches[-1]), key=lambda x: x[0])
    t = transform(a, b, k)
    before, after = measure((1.0, np.eye(3), np.zeros(3))), measure(t)
    log(f'Elbow {tag}: forearm turned {np.degrees(np.hypot(a, b)):.1f} deg about the wrist, lengthened x{1 + k:.3f}; '
        f'radial head-humerus {before[0] * 1000:.1f} -> {after[0] * 1000:.1f} mm, ulna-humerus '
        f'{before[1] * 1000:.1f} -> {after[1] * 1000:.1f} mm (negative = overlap)')
    return t


# --------------------------------------------------------------------------- hands
#
# BoneHub's hand is poor: each finger is one merged "Phalanges of ... finger" mesh (no separate
# proximal/middle/distal phalanges), a few hundred triangles each, bent to the skin with kinks, the
# ring and little fingers crossing.  The female hands are therefore built from the Z-Anatomy male
# hand bones (8 carpals, 5 metacarpals, 14 phalanges per hand, each its own structure):
#
# * the carpus is fitted (similarity, bone-to-bone) to the BoneHub carpus and seated on the radius;
# * each metacarpal is fitted to its BoneHub metacarpal (similarity + stretch to its length);
# * each finger is posed in the female skin: the skin's digits are found on the palm-plane
#   silhouette (geodesic extremities + ridge-following centre lines), and the phalanges are turned
#   about their joints' centres of curvature (and lengthened together) to lie along the finger,
#   with 1-2 mm articular spaces and the distal phalanx ~6 mm short of the fingertip;
# * bones that poke through the skin are nudged back under it.
#
# The per-bone maps also drive the warp of the hand's muscles, tendons, vessels and nerves.

CARPAL_BONEHUB = {'Scaphoid bone': 'scaphoid-bone', 'Lunate bone': 'lunate-bone', 'Triquetrum bone': 'triquetral-bone',
                  'Pisiform bone': 'pisiform-bone', 'Trapezium bone': 'trapezium-bone',
                  'Trapezoid bone': 'trapezoid-bone', 'Capitate bone': 'capitate-bone', 'Hamate bone': 'hamate-bone'}
HAND_BONEHUB = re.compile(r'^(scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate)-bone-[lr]$|'
                          r'-metacarpal-bone-[lr]$|^hand-phalanges-')
JOINT_GAP = (.0015, .0012, .001)     # least articular space: MCP, PIP, DIP (thumb: MCP, IP)


def digit_names(digit):
    """Male names of a ray: metacarpal, then the phalanges (the thumb has no middle phalanx)."""
    o = ORDINALS[digit - 1]
    names = [f'{o.capitalize()} metacarpal bone', f'Proximal phalanx of {o} finger of hand']
    if digit > 1:
        names.append(f'Middle phalanx of {o} finger of hand')
    return names + [f'Distal phalanx of {o} finger of hand']


def joint_centre(a, b, band=.0012):
    """Centre of the articular space between point sets a and b, and its least width."""
    da = cKDTree(b).query(a)[0]
    db = cKDTree(a).query(b)[0]
    gap = min(da.min(), db.min())
    return (a[da < gap + band].mean(0) + b[db < gap + band].mean(0)) / 2, gap


def paired_icp(pairs, init, steps=40, trim=.85, scale=True):
    """Similarity ICP over several (source, target) sets, each source matching only its own target."""
    trees = [cKDTree(q) for _, q in pairs]
    transform = init
    for _ in range(steps):
        src, dst = [], []
        for (p, q), tree in zip(pairs, trees):
            moved = apply(transform, p)
            d1, i1 = tree.query(moved)
            k1 = d1 <= np.quantile(d1, trim)
            d2, i2 = cKDTree(moved).query(q)
            k2 = d2 <= np.quantile(d2, trim)
            src += [p[k1], p[i2[k2]]]
            dst += [q[i1[k1]], q[k2]]
        transform = umeyama(np.concatenate(src), np.concatenate(dst), scale)
    return transform, [float(np.median(tree.query(apply(transform, p))[0])) for (p, _), tree in zip(pairs, trees)]


def sphere_fit(points):
    """Least-squares sphere -> (centre, radius)."""
    a = np.hstack([2 * points, np.ones((len(points), 1))])
    x = np.linalg.lstsq(a, (points ** 2).sum(1), rcond=None)[0]
    return x[:3], float(np.sqrt(max(x[3] + x[:3] @ x[:3], 0)))


def axis_rotation(axis, angle, centre):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    r = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return 1.0, r, centre - centre @ r.T


def surface_samples(points, faces, spacing=.0005, seed=0):
    tri = points[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    index = np.repeat(np.arange(len(faces)), np.maximum(1, np.round(area / spacing ** 2)).astype(int))
    rng = np.random.default_rng(seed)
    r1, r2 = rng.random(len(index)), rng.random(len(index))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    t = tri[index]
    return t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0])


class HandSkin:
    """The skin of one hand seen along the palm normal: silhouette, digit tips, digit axes."""

    def __init__(self, skin, wrist, axis_u, axis_a, px=.0005, radius=.15):
        from scipy import ndimage
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.ndimage = ndimage
        v, f = skin
        centre = wrist + axis_u * .08
        f = f[(np.linalg.norm(v[f] - centre, axis=2) < radius).all(1)]
        n = len(v)
        graph = coo_matrix((np.ones(len(f) * 3), (f.ravel(), f[:, [1, 2, 0]].ravel())), shape=(n, n))
        label = connected_components(graph, directed=False)[1]
        used = np.unique(f)
        seed = used[np.argmin(np.linalg.norm(v[used] - centre, axis=1))]
        f = f[label[f[:, 0]] == label[seed]]          # the hand piece only (not the thigh)
        self.u, self.a = axis_u, axis_a
        self.n = np.cross(axis_a, axis_u)
        self.n /= np.linalg.norm(self.n)
        self.wrist, self.px = wrist, px
        rel = surface_samples(v, f) - wrist
        self.uv = np.stack([rel @ axis_a, rel @ axis_u], 1)
        self.depth = rel @ self.n
        self.lo = self.uv.min(0) - 4 * px
        ij = np.floor((self.uv - self.lo) / px).astype(int)
        mask = np.zeros(ij.max(0) + 5, bool)
        mask[ij[:, 0], ij[:, 1]] = True
        mask = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=2)))
        label, _ = ndimage.label(mask)
        self.mask = label == np.bincount(label[ij[:, 0], ij[:, 1]]).argmax()
        self.edt = ndimage.distance_transform_edt(self.mask) * px
        self.tree = cKDTree(self.uv)

    def _graph(self, weight):
        from scipy.sparse import coo_matrix
        pix = np.argwhere(self.mask)
        index = -np.ones(self.mask.shape, int)
        index[tuple(pix.T)] = np.arange(len(pix))
        rows, cols, values = [], [], []
        for step in ((1, 0), (0, 1), (1, 1), (1, -1)):
            b = pix + step
            ok = (b[:, 0] < self.mask.shape[0]) & (b[:, 1] >= 0) & (b[:, 1] < self.mask.shape[1])
            a, b = pix[ok], b[ok]
            ok = self.mask[b[:, 0], b[:, 1]]
            a, b = a[ok], b[ok]
            rows.append(index[a[:, 0], a[:, 1]])
            cols.append(index[b[:, 0], b[:, 1]])
            values.append(np.hypot(*step) * self.px * (weight[a[:, 0], a[:, 1]] + weight[b[:, 0], b[:, 1]]) / 2)
        graph = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(len(pix), len(pix))).tocsr()
        return graph, pix * self.px + self.lo

    def digits(self, count=5, suppress=.008, base=-.01):
        """2-D tips (geodesic extremities from the wrist) and ridge-following lines tip -> wrist."""
        from scipy.sparse.csgraph import dijkstra
        graph, coord = self._graph(np.ones(self.mask.shape))
        sources = np.flatnonzero(coord[:, 1] < base)
        geo = dijkstra(graph, directed=False, indices=sources, min_only=True)
        geo = np.where(np.isfinite(geo), geo, -1)
        tree = cKDTree(coord)
        tips = []
        for i in np.argsort(-geo):
            if geo[i] < 0 or len(tips) == count:
                break
            if geo[i] >= geo[tree.query_ball_point(coord[i], suppress)].max() and \
                    all(np.linalg.norm(coord[i] - coord[j]) > suppress for j in tips):
                tips.append(i)
        ridge, _ = self._graph(1e-6 / np.maximum(self.edt, self.px) ** 2)
        _, previous, _ = dijkstra(ridge, directed=False, indices=sources, min_only=True, return_predecessors=True)
        lines = []
        for tip in tips:
            path = [tip]
            while previous[path[-1]] >= 0:
                path.append(previous[path[-1]])
            lines.append(coord[np.array(path)])
        return coord[np.array(tips)], lines

    def lift(self, uv, radius=.0009):
        """3-D points half-way between the palmar and dorsal skin under 2-D points."""
        out = []
        for p in uv:
            near = self.tree.query_ball_point(p, radius)
            if len(near) < 3:
                near = self.tree.query(p, 8)[1]
            depth = self.depth[near]
            out.append(self.wrist + p[0] * self.a + p[1] * self.u + (depth.min() + depth.max()) / 2 * self.n)
        return np.array(out)

    def finger_axis(self, line, start):
        """Quadratic Bezier (tip first) from `start` to the skin tip, ending along the straight axis
        of the free part of the finger (where the silhouette is still finger-wide)."""
        ij = np.clip(np.round((line - self.lo) / self.px).astype(int), 0, np.array(self.mask.shape) - 1)
        half = self.edt[ij[:, 0], ij[:, 1]]
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        free = int(np.argmax(half > 1.4 * np.median(half[(along > .01) & (along < .03)]))) or len(line)
        points = self.lift(line[:free][along[:free] > .004])
        centre = points.mean(0)
        direction = principal_axis(points)
        tip = self.lift(line[:1])[0]
        if (tip - centre) @ direction < 0:
            direction = -direction
        end = centre + direction * ((tip - centre) @ direction)
        foot = centre + direction * ((start - centre) @ direction)
        control = foot + .4 * (end - foot)
        t = np.linspace(1, 0, 400)[:, None]
        return (1 - t) ** 2 * start + 2 * t * (1 - t) * control + t ** 2 * end


def head_pivot(proximal, joint, near=.006, limits=(.0025, .008)):
    """Centre of curvature of the articular head of `proximal` at `joint`."""
    axis = joint - proximal.mean(0)
    axis /= np.linalg.norm(axis)
    points = proximal[np.linalg.norm(proximal - joint, axis=1) < near]
    radius = sphere_fit(points)[1] if len(points) >= 12 else 0
    if not limits[0] <= radius <= limits[1]:
        radius = float(np.clip(np.ptp(proximal @ axis) * .12, *limits))
    return joint - axis * radius


def tip_point(bone, joint):
    """Free end of a distal phalanx (opposite its joint)."""
    axis = bone.mean(0) - joint
    t = (bone - joint) @ (axis / np.linalg.norm(axis))
    return bone[t >= np.quantile(t, .985)].mean(0)


def curve_hit(curve, centre, radius, stop):
    """First point of `curve` (walking from its tip end, up to index `stop`) within `radius` of centre."""
    d = np.linalg.norm(curve[:stop + 1] - centre, axis=1) - radius
    inside = np.flatnonzero(d <= 0)
    if not len(inside):
        i = int(np.argmin(np.abs(d)))
        return curve[i], i
    i = int(inside[0])
    if i == 0:
        return curve[0], 0
    w = d[i - 1] / (d[i - 1] - d[i])
    return curve[i - 1] + w * (curve[i] - curve[i - 1]), i


def pose_chain(pivots, tip, curve, pad, scale_range=(.8, 1.38)):
    """New positions of the pivots (the first stays) and the tip along `curve`, all segments scaled by
    one factor chosen so the tip ends `pad` short of the curve's end."""
    lengths = np.linalg.norm(np.diff(np.vstack([pivots, tip[None]]), axis=0), axis=1)

    def place(s):
        out, stop = [pivots[0]], len(curve) - 1
        for length in lengths:
            point, stop = curve_hit(curve, out[-1], s * length, stop)
            out.append(point)
        return np.array(out)

    def short(s):
        return np.linalg.norm(curve[0] - place(s)[-1]) - pad

    lo, hi = scale_range
    if short(lo) < 0:
        s = lo
    elif short(hi) > 0:
        s = hi
    else:
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if short(mid) > 0 else (lo, mid)
        s = (lo + hi) / 2
    return s, place(s)


def chain_transforms(pivots, tip, new, s, thickness=(.9, 1.05)):
    """Per segment: old pivot -> new pivot, old direction -> new direction (cumulative roll), lengthened
    by `s` along the segment and by `s` clipped to `thickness` across it."""
    old = np.vstack([pivots, tip[None]])
    across = float(np.clip(s, *thickness))
    r, out = np.eye(3), []
    for k in range(len(pivots)):
        d = old[k + 1] - old[k]
        r = rotation_between(r @ d, new[k + 1] - new[k]) @ r
        d = d / np.linalg.norm(d)
        linear = r @ (across * np.eye(3) + (s - across) * np.outer(d, d))
        out.append((1.0, linear, new[k] - old[k] @ linear.T))
    return out


def stretch_to(transform, points, target, limits=(.9, 1.12)):
    """`transform` followed by a stretch along the bone's long axis to the length of `target`."""
    moved = apply(transform, points)
    axis = principal_axis(moved)
    k = float(np.clip(np.ptp(target @ principal_axis(target)) / np.ptp(moved @ axis), *limits))
    c = moved.mean(0)
    stretch = np.eye(3) + (k - 1) * np.outer(axis, axis)
    s, r, t = transform
    return 1.0, stretch @ (s * r), (t - c) @ stretch.T + c


def spread_metacarpals(fits, similar, points, carpus, hand, axes, skin, share=.5, limit=6., min_gap=.0015):
    """Turn metacarpals II-V about their carpometacarpal joints, in the palm plane, part of the way
    towards their finger (the donor's metacarpals lie almost touching while the skin's fingers are
    spread); never closer to a neighbour, never out of the skin."""
    v, f = skin
    turned, angles = {}, {}
    for digit in (3, 2, 4, 5):
        name = digit_names(digit)[0]
        p = points[name]
        base = joint_centre(carpus, p)[0]
        axis = principal_axis(p)
        axis = axis if axis @ hand.u > 0 else -axis
        finger = axes[digit]
        want = np.arctan2(finger @ hand.a, finger @ hand.u) - np.arctan2(axis @ hand.a, axis @ hand.u)
        angle = float(np.clip(share * want, -np.radians(limit), np.radians(limit)))
        neighbours = [turned.get(d, points[digit_names(d)[0]]) for d in (digit - 1, digit + 1) if 2 <= d <= 5]

        def fine(angle):
            q = apply(axis_rotation(-hand.n, angle, base), p)
            if igl.signed_distance(q, v, f)[0].max() > -.0005:
                return False
            return all(cKDTree(o).query(q)[0].min() >= min(min_gap, cKDTree(o).query(p)[0].min()) for o in neighbours)

        for _ in range(8):
            if fine(angle):
                break
            angle /= 2
        else:
            angle = 0.0
        turn = axis_rotation(-hand.n, angle, base)
        fits[name] = compose(turn, fits[name])
        similar[name] = compose(turn, similar[name])
        turned[digit] = apply(turn, p)
        angles[digit] = round(float(np.degrees(angle)), 1)
    return angles


def keep_inside(fits, male, skin, margin=.0007, limit=.0025):
    """Nudge bones that poke through the skin back under it (then, if needed, shrink them a little)."""
    v, f = skin
    moved = {}
    for name, transform in fits.items():
        p = apply(transform, male[name])
        if igl.signed_distance(p, v, f)[0].max() <= -margin:
            continue
        total = np.zeros(3)
        for _ in range(6):
            signed, _, closest = igl.signed_distance(p + total, v, f)[:3]
            bad = signed > -margin
            if not bad.any():
                break
            q = (p + total)[bad]
            inward = np.where(signed[bad, None] > 0, closest[bad] - q, q - closest[bad])
            inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-12)
            total += (closest[bad] + inward * margin - q).mean(0)
            if np.linalg.norm(total) > limit:
                total *= limit / np.linalg.norm(total)
                break
        transform = compose((1.0, np.eye(3), total), transform)
        p = apply(transform, male[name])
        if igl.signed_distance(p, v, f)[0].max() > -margin:
            c = p.mean(0)
            for k in np.linspace(.98, .8, 10):
                if igl.signed_distance(c + k * (p - c), v, f)[0].max() <= -margin:
                    break
            transform = compose((k, np.eye(3), c - k * c), transform)
        fits[name] = transform
        moved[name] = round(float(np.linalg.norm(total)) * 1000, 1)
    return moved


def fit_hand(male, bonehub, skin, side, pad=.0052, wrist_gap=.0018, log=print):
    """Maps {male English name: transform} placing the male hand bones (`male`: {name: points}) of
    one side ('l'/'r') in the female hand.  Transforms are (1, linear, t) or similarities."""
    carpals = list(CARPAL_BONEHUB)
    source = [male[n] for n in carpals]
    target = [bonehub[f'{CARPAL_BONEHUB[n]}-{side}'][1] for n in carpals]
    init = umeyama(np.array([p.mean(0) for p in source]), np.array([q.mean(0) for q in target]))
    carpus0, residual = paired_icp(list(zip(source, target)), init)
    # Seat the proximal carpal row on the radius (radiocarpal space `wrist_gap`), along the forearm.
    radius, ulna = bonehub[f'radius-{side}'][1], bonehub[f'ulna-{side}'][1]
    proximal = np.concatenate([male['Scaphoid bone'], male['Lunate bone']])
    axis = principal_axis(radius)
    if (radius.mean(0) - apply(carpus0, proximal).mean(0)) @ axis < 0:
        axis = -axis
    slide = np.zeros(3)
    for _ in range(4):
        moved = apply(carpus0, proximal) + slide
        gap = min(cKDTree(radius).query(moved)[0].min(), cKDTree(ulna).query(moved)[0].min() + wrist_gap - .0015)
        slide = slide + axis * (gap - wrist_gap)
    seat = (1.0, np.eye(3), slide)
    fits = {n: compose(seat, carpus0) for n in carpals}
    report = {'carpus': f'x{carpus0[0]:.3f} fit {np.median(residual) * 1000:.1f} mm, slid '
                        f'{np.linalg.norm(slide) * 1000:.1f} mm onto the radius'}
    # Metacarpals: each on its BoneHub metacarpal (similarity, then stretched to its length).
    similar = {}
    for digit in range(1, 6):
        name = digit_names(digit)[0]
        bone = bonehub[f'{ORDINALS[digit - 1]}-metacarpal-bone-{side}'][1]
        fit = paired_icp([(male[name], bone)], carpus0)[0]
        similar[name] = compose(seat, fit)
        fits[name] = compose(seat, stretch_to(fit, male[name], bone))
    points = {n: apply(t, male[n]) for n, t in fits.items()}
    carpus = np.concatenate([points[n] for n in carpals])
    wrist = carpus.mean(0)
    heads = {d: points[digit_names(d)[0]][np.argmax(np.linalg.norm(points[digit_names(d)[0]] - wrist, axis=1))]
             for d in range(1, 6)}
    u = heads[3] - wrist
    u /= np.linalg.norm(u)
    a = heads[2] - heads[5]
    a -= (a @ u) * u
    a /= np.linalg.norm(a)
    hand = HandSkin(skin, wrist, u, a)
    tips, lines = hand.digits()
    # The thumb's tip is the one nearest the first metacarpal; the fingers follow from radial to ulnar.
    first = (points[digit_names(1)[0]].mean(0) - wrist) @ np.array([a, u]).T
    thumb = int(np.argmin(np.linalg.norm(tips - first, axis=1)))
    order = [thumb] + sorted((i for i in range(len(tips)) if i != thumb), key=lambda i: -tips[i, 0])
    axes = {}
    for digit, which in zip(range(1, 6), order):
        line = hand.lift(lines[which][::2])
        axes[digit] = line[0] - line[len(line) // 6]
    report['metacarpals turned (deg)'] = spread_metacarpals(fits, similar, points, carpus, hand, axes, skin)
    points = {n: apply(t, male[n]) for n, t in fits.items()}
    for digit, which in zip(range(1, 6), order):
        names = digit_names(digit)
        metacarpal = names[0]
        # The phalanges start with the metacarpal's similarity, carried with its stretched head.
        far = male[metacarpal][np.argmax((male[metacarpal] - male[metacarpal].mean(0)) @
                                         (male[names[1]].mean(0) - male[metacarpal].mean(0)))][None]
        base = compose((1.0, np.eye(3), apply(fits[metacarpal], far)[0] - apply(similar[metacarpal], far)[0]),
                       similar[metacarpal])
        start = [apply(base, male[n]) for n in names]
        slides = np.zeros(len(names) - 1)          # opening of each joint along the proximal bone
        for _ in range(5):
            chain = [points[metacarpal]]
            for k in range(1, len(names)):
                p = start[k]
                for j in range(k):
                    step = start[j + 1].mean(0) - start[j].mean(0)
                    p = p + step / np.linalg.norm(step) * slides[j]
                chain.append(p)
            joints = [joint_centre(chain[k - 1], chain[k])[0] for k in range(1, len(chain))]
            pivots = np.array([head_pivot(chain[k], joint) for k, joint in enumerate(joints)])
            far_end = tip_point(chain[-1], joints[-1])
            curve = hand.finger_axis(lines[which], pivots[0])
            scale, new = pose_chain(pivots, far_end, curve, pad)
            transforms = chain_transforms(pivots, far_end, new, scale)
            posed = [points[metacarpal]] + [apply(t, p) for t, p in zip(transforms, chain[1:])]
            gaps = [joint_centre(posed[k - 1], posed[k])[1] for k in range(1, len(posed))]
            settled = True
            for k, gap in enumerate(gaps):
                if not JOINT_GAP[k] <= gap <= JOINT_GAP[k] + .0008:
                    slides[k] += (JOINT_GAP[k] + .0003 - gap) / scale
                    settled = False
            if settled:
                break
        for k, (name, transform) in enumerate(zip(names[1:], transforms), 1):
            fits[name] = compose(transform, compose((1.0, np.eye(3), chain[k].mean(0) - start[k].mean(0)), base))
        report[f'digit {digit}'] = f'x{scale:.3f}, spaces ' + '/'.join(f'{g * 1000:.1f}' for g in gaps) + ' mm'
    report['nudged under the skin (mm)'] = keep_inside(fits, male, skin)
    log(f'Hand {side}: ' + '; '.join(f'{k} {v}' for k, v in report.items()))
    return fits


def add_hands(writer, terminology, bonehub, male_rows, mpos, descriptions, log=print):
    """Emit the Z-Anatomy hand bones fitted into the female hands.  Returns {bone key: transform}."""
    out = {}
    for side, title in (('l', 'stânga'), ('r', 'dreapta')):
        rows = {r['english']: r for r in male_rows if r['category'] == 'bone' and r.get('side') == title and
                (r['english'] in CARPAL_BONEHUB or re.search(r'metacarpal bone$|finger of hand$', r['english'].lower()))}
        male = {n: weld(mpos[r['start']:r['start'] + r['count']], np.arange(r['count']).reshape(-1, 3)) for n, r in rows.items()}
        fits = fit_hand({n: p for n, (p, _) in male.items()}, bonehub, writer.skin_surface, side, log=log)
        for name, transform in fits.items():
            r = rows[name]
            record = terminology.record(name, 'bone', side, source=ZA, raw='Z-Anatomy ' + r['id'])
            record['name'] = r['name']
            if r.get('latin'):
                record['latin'] = r['latin']
            if r['id'] in descriptions and record['id'] != r['id']:
                record['descriptionId'] = r['id']
            points, faces = male[name]
            writer.emit(record, apply(transform, points), faces)
            out[bone_key(name, title)] = transform
    return out


def crease_normals(points, faces, deg=60.0):
    """Per-corner normals (len(faces), 3, 3), smooth across edges < `deg` and crisp across sharp creases."""
    tri = points[faces]
    area_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    unit_n = area_n / np.maximum(np.linalg.norm(area_n, axis=1, keepdims=True), 1e-20)
    cos_thr = float(np.cos(np.radians(deg)))
    flat_v = faces.ravel()
    order = np.argsort(flat_v, kind='stable')
    sorted_v = flat_v[order]
    splits = np.flatnonzero(np.diff(sorted_v)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(sorted_v)]
    corner_n = np.empty((len(faces) * 3, 3), dtype='f8')
    face_of_corner = np.repeat(np.arange(len(faces)), 3)
    for s, e in zip(starts, ends):
        c_idx = order[s:e]
        f_idx = face_of_corner[c_idx]
        u = unit_n[f_idx]
        acc = ((u @ u.T) >= cos_thr) @ area_n[f_idx]
        corner_n[c_idx] = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-20)
    return corner_n.reshape(len(faces), 3, 3)


def add_skull(writer, terminology, bonehub, male_rows, mpos, descriptions, log=print):
    """Build the female skull from Z-Anatomy's 21 cranial/facial bones + Mandible + 28 individual teeth,
    all deformed through the exact same smooth ThinPlate map onto BoneHub's female cranium (preserving
    centric dental occlusion, closed mandible, intact sutures without simplification, and 60° smooth normals)."""
    if not bonehub or 'cranium-and-maxilla' not in bonehub:
        return
    bh_pts = bonehub['cranium-and-maxilla'][1]
    skull_rows = [r for r in male_rows if r['category'] == 'bone' and (r['english'].lower() in SKULL or r['id'] == 'mandible')]
    tooth_rows = [r for r in male_rows if r['category'] == 'tooth' and r.get('count')]
    suture_rows = [r for r in male_rows if r['category'] == 'joint' and 'suture' in r['english'].lower() and r.get('count')]
    if not skull_rows:
        return
    all_rows = skull_rows + tooth_rows + suture_rows
    meshes = {r['id']: weld(mpos[r['start']:r['start'] + r['count']], np.arange(r['count']).reshape(-1, 3))
              for r in all_rows}
    m_cranium = np.unique(np.concatenate([meshes[r['id']][0] for r in skull_rows if r['id'] != 'mandible']), axis=0)
    init = (1.0, np.eye(3), bh_pts.mean(0) - m_cranium.mean(0))
    sim, med0, _ = icp(_sample(m_cranium, 5000), _sample(bh_pts, 8000), init, steps=60)
    moved0 = apply(sim, m_cranium)
    _, labels = kmeans2(moved0, 28, minit='++', seed=7)
    bh_tree = cKDTree(bh_pts)
    src_l, dst_l = [], []
    for idx in range(28):
        part = moved0[labels == idx]
        if len(part) < 40 or (bh_tree.query(part)[0] < .016).sum() < 40:
            continue
        near_bh = bh_pts[cKDTree(part).query(bh_pts)[0] < .016]
        if len(near_bh) < 40:
            continue
        seg, _, _ = icp(part, near_bh, (1.0, np.eye(3), np.zeros(3)), steps=30, scale_range=(.9, 1.12))
        pts_s = part[fps(part, min(12, len(part)), seed=idx)]
        pts_d = apply(seg, pts_s)
        if np.linalg.norm(pts_d - pts_s, axis=1).max() < .012:
            src_l.append(pts_s)
            dst_l.append(pts_d)
    tps = ThinPlate(np.concatenate(src_l), np.concatenate(dst_l),
                    np.full(sum(len(x) for x in src_l), 2.5e-3)) if src_l else (lambda x: x)
    emitted_bones = []
    emitted_upper_teeth, emitted_lower_teeth = [], []
    emitted_sutures = []
    suture_by_base = defaultdict(list)
    residuals = []
    for r in all_rows:
        side = SIDE.get(r.get('side'))
        cat = r['category']
        src_tag = 'Modelat' if r.get('source') == 'Modelat' else ZA
        raw_tag = r.get('sourceObject', 'modelat:' + r['id']) if src_tag == 'Modelat' else 'Z-Anatomy ' + r['id']
        record = terminology.record(r['english'], cat, side, source=src_tag, raw=raw_tag)
        record['name'] = r['name']
        if r.get('latin'):
            record['latin'] = r['latin']
        if r.get('aliases'):
            existing = {a.lower() for a in record.get('aliases', [])}
            for alias in r['aliases']:
                if alias.lower() not in existing and alias.lower() != record['name'].lower():
                    record.setdefault('aliases', []).append(alias)
                    existing.add(alias.lower())
        desc_id = r.get('descriptionId') or r['id']
        if desc_id in descriptions and record['id'] != desc_id:
            record['descriptionId'] = desc_id
        points, faces = meshes[r['id']]
        warped = tps(apply(sim, points))
        if cat == 'bone' and r['id'] != 'mandible':
            residuals.append(float(np.median(bh_tree.query(warped)[0])))
        nrm = crease_normals(warped, faces, 60.0)
        if writer.emit(record, warped, faces, nrm):
            if cat == 'bone':
                emitted_bones.append(record)
            elif cat == 'joint':
                emitted_sutures.append(record)
                if side in ('l', 'r'):
                    base_id = r['id'].removesuffix('-l').removesuffix('-r')
                    suture_by_base[base_id].append((r, record))
            elif 'upper' in r['english'].lower():
                emitted_upper_teeth.append(record)
            else:
                emitted_lower_teeth.append(record)
    if emitted_bones:
        grp = terminology.record('Cranium and maxilla', 'bone', None, source=ZA, raw='Z-Anatomy skull')
        grp['name'] = 'Craniu'
        grp['latin'] = 'Cranium'
        for alias in ('Cranium', 'Skull', 'Craniu și maxilă'):
            if alias.lower() not in {a.lower() for a in grp['aliases']}:
                grp['aliases'].append(alias)
        writer.group(grp, emitted_bones)
    if emitted_sutures:
        for base_id, pairs_list in suture_by_base.items():
            if len(pairs_list) >= 2:
                sample_r = pairs_list[0][0]
                sgrp = terminology.record(sample_r['english'], 'joint', None, source='Modelat', raw='modelat:' + base_id)
                sgrp['name'] = sample_r['name']
                if sample_r.get('latin'):
                    sgrp['latin'] = sample_r['latin']
                if sample_r.get('aliases'):
                    for alias in sample_r['aliases']:
                        if alias.lower() not in {a.lower() for a in sgrp.get('aliases', [])}:
                            sgrp.setdefault('aliases', []).append(alias)
                if base_id in descriptions and sgrp['id'] != base_id:
                    sgrp['descriptionId'] = base_id
                writer.group(sgrp, [rec for _, rec in pairs_list])
        cs_grp = terminology.record('Cranial sutures', 'joint', None, source='Modelat', raw='modelat:cranial-sutures')
        cs_grp['name'] = 'Suturile craniului'
        cs_grp['latin'] = 'Suturae cranii'
        for alias in ('suturile craniului', 'suturi craniene', 'suturae cranii', 'suturile capului', 'fontanele'):
            if alias.lower() not in {a.lower() for a in cs_grp.get('aliases', [])}:
                cs_grp.setdefault('aliases', []).append(alias)
        if 'cranial-sutures' in descriptions and cs_grp['id'] != 'cranial-sutures':
            cs_grp['descriptionId'] = 'cranial-sutures'
        writer.group(cs_grp, emitted_sutures)
    if emitted_upper_teeth:
        ug = terminology.record('Upper teeth', 'tooth', None, source=ZA, raw='Z-Anatomy upper-teeth')
        writer.group(ug, emitted_upper_teeth)
    if emitted_lower_teeth:
        lg = terminology.record('Lower teeth', 'tooth', None, source=ZA, raw='Z-Anatomy lower-teeth')
        writer.group(lg, emitted_lower_teeth)
    if emitted_upper_teeth and emitted_lower_teeth:
        tg = terminology.record('Tooth row', 'tooth', None, source=ZA, raw='Z-Anatomy tooth-row')
        writer.group(tg, emitted_upper_teeth + emitted_lower_teeth)
    log(f'Skull: {len(emitted_bones)} bones + {len(emitted_sutures)} sutures + {len(emitted_upper_teeth) + len(emitted_lower_teeth)} teeth '
        f'fitted to BoneHub cranium (similarity {med0 * 1000:.1f} mm -> TPS median {np.median(residuals) * 1000:.1f} mm)')


def add_feet(writer, terminology, bonehub, male_rows, mpos, descriptions, log=print):
    """Emit Z-Anatomy's 28 individual foot phalanges (14 per foot) fitted onto BoneHub's metatarsals and toes."""
    out = {}
    for side, title in (('l', 'stânga'), ('r', 'dreapta')):
        rows = {r['english']: r for r in male_rows if r['category'] == 'bone' and r.get('side') == title
                and re.search(r'metatarsal bone$|finger of foot$', r['english'].lower())}
        male = {n: weld(mpos[r['start']:r['start'] + r['count']], np.arange(r['count']).reshape(-1, 3))
                for n, r in rows.items()}
        pts_map = {n: p for n, (p, _) in male.items()}
        fits = {}
        for d in range(1, 6):
            o = ORDINALS[d - 1]
            mt_m = pts_map[f'{o.capitalize()} metatarsal bone']
            mt_f = bonehub[f'{o}-metatarsal-bone-{side}'][1]
            ph_names = ([f'Proximal phalanx of {o} finger of foot']
                        + ([f'Middle phalanx of {o} finger of foot'] if d > 1 else [])
                        + [f'Distal phalanx of {o} finger of foot'])
            ph_m_all = np.concatenate([pts_map[n] for n in ph_names])
            ph_f = bonehub[f'foot-phalanges-{d}-{side}'][1]
            t_mt, _, _ = icp(mt_m, mt_f, (1.0, np.eye(3), mt_f.mean(0) - mt_m.mean(0)), steps=40)
            t_ph, _, _ = icp(ph_m_all, ph_f, axis_init(ph_m_all, ph_f, t_mt), steps=50, scale_range=(.75, 1.3))
            axis = principal_axis(ph_f)
            if (ph_f.mean(0) - mt_f.mean(0)) @ axis < 0:
                axis = -axis
            gap = cKDTree(mt_f).query(apply(t_ph, pts_map[ph_names[0]]))[0].min()
            t_ph = compose((1.0, np.eye(3), axis * (.0015 - gap)), t_ph)
            for n in ph_names:
                fits[n] = t_ph
        keep_inside(fits, pts_map, writer.skin_surface, margin=.0006, limit=.004)
        for name, transform in fits.items():
            r = rows[name]
            record = terminology.record(name, 'bone', side, source=ZA, raw='Z-Anatomy ' + r['id'])
            record['name'] = r['name']
            if r.get('latin'):
                record['latin'] = r['latin']
            if r['id'] in descriptions and record['id'] != r['id']:
                record['descriptionId'] = r['id']
            points, faces = male[name]
            writer.emit(record, apply(transform, points), faces)
            out[bone_key(name, title)] = transform
    log('Feet: 28 individual Z-Anatomy foot phalanges fitted onto BoneHub toes')
    return out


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
     r'^(ascending aorta|arch of aorta|descending aorta|thoracic aorta|abdominal aorta)$', None, 'nearest', False),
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
DIGESTIVE_KEEP = {'oesophagus', 'stomach', 'oropharynx', 'laryngopharynx', 'uvula of palate', 'gingiva',
                  'accessory parotid gland', 'parotid duct', 'submandibular duct'}
ENDOCRINE_KEEP = {'thyroid gland', 'inferior parathyroid gland', 'superior parathyroid gland', 'suprarenal gland',
                  'adenohypophysis', 'neurohypophysis'}
CONNECTIVE_SKIP = re.compile(r'intervertebral disc|nucleus pulposus|knee joint|meniscus|cruciate|'
                             r'(tibial|fibular) collateral|patellar ligament|quadriceps|anterolateral ligament|'
                             r'triradiate')
# Female names that cover several male structures.
EQUIVALENT = {
    'aortic arch': 'arch of aorta',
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
    if system in ('urogenital', 'integumentary'):
        return 'system covered by female sources'
    if system == 'lymphatic' and re.search(r'\b(spleen|thymus|palatine tonsil)\b', english):
        return 'female lymphoid organ (HRA)'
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
    if category == 'joint' and 'suture' in english:
        return 'female skull suture'
    if EQUIVALENT.get(key, key) in female_names:
        return 'same name in female'
    return 'keep'


# --------------------------------------------------------------------------- main entry


def _simplify(points, faces, target):
    if len(faces) > target:
        points, faces = fast_simplification.simplify(points, faces, target_count=target, agg=5.0)
    return points, faces


def add_bonehub(writer, terminology, directory, log=print):
    """Emit the BoneHub bones except those of the hands (see `fit_hand`); returns all BoneHub meshes."""
    if any(r['source'] == BONEHUB for r in writer.rows) or not (directory / 'manifest.json').exists():
        return None
    meshes = bonehub_meshes(directory, log)
    for key, (row, points, faces) in meshes.items():
        if HAND_BONEHUB.search(key) or key in ('cranium-and-maxilla', 'mandible') or key.startswith('foot-phalanges-'):
            continue
        side = {'stânga': 'l', 'dreapta': 'r'}.get(row.get('side'))
        record = terminology.record(row['english'], 'bone', side, source=BONEHUB, raw=row['sourceObject'])
        for field in ('latin', 'name'):
            if row.get(field):
                record[field] = row[field]
        points, faces = weld(points, faces)
        target = BONE_CAP.get(key, min(5500, max(90, int(len(faces) * .42))))
        writer.emit(record, *_simplify(points, faces, target))
    return meshes


def _female_geometry(writer):
    writer.positions.flush()
    positions = np.fromfile(writer.positions.name, dtype='<f4').reshape(-1, 3).astype('f8')
    rows = [r for r in writer.rows if r.get('count')]
    return rows, positions


def fill(writer, terminology, sources, source_dir, log=print, metrics_file=None):
    """Add BoneHub bones and the adapted Z-Anatomy structures to a pack_female Writer."""
    male_catalog = json.loads((ROOT / 'assets/catalog.json').read_text(encoding='utf8'))
    descriptions = json.loads((ROOT / 'assets/descriptions.json').read_text(encoding='utf8'))['items']
    mpos = np.fromfile(ROOT / 'assets/positions.bin', dtype='<f4').reshape(-1, 3).astype('f8')
    male_rows = [r for r in male_catalog['structures'] if r.get('count')]
    bonehub = add_bonehub(writer, terminology, SURSE / 'bonehub-female/registered', log)
    # Skull, teeth, hands & foot phalanges: Z-Anatomy separated structures fitted onto BoneHub & HRA landmarks.
    if bonehub:
        add_skull(writer, terminology, bonehub, male_rows, mpos, descriptions, log)
        add_feet(writer, terminology, bonehub, male_rows, mpos, descriptions, log)
    hand_fits = add_hands(writer, terminology, bonehub, male_rows, mpos, descriptions, log) if bonehub else {}
    sources[ZA] = ZA_SOURCE
    female_rows, fpos = _female_geometry(writer)

    def fpoints(rows):
        return np.unique(np.concatenate([fpos[r['start']:r['start'] + r['count']] for r in rows]), axis=0)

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
    hand_keys = {k for k in male_bones if (segment_of(k) or '').startswith('hand')}
    registration, fit_metrics = register_bones({k: v for k, v in male_bones.items() if k not in hand_keys},
                                               {k: v for k, v in female_bones.items() if k not in hand_keys}, log)
    for key in sorted(hand_keys & set(hand_fits) & set(female_bones)):
        # The hand bones *are* the male ones, mapped bone by bone: reuse those maps.
        registration[key] = (hand_fits[key], [])
        d = cKDTree(female_bones[key]).query(apply(hand_fits[key], male_bones[key]))[0]
        fit_metrics[key] = (float(np.median(d)), float(np.quantile(d, .95)))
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
            if near.mean() > (.45 if kind == 'muscle' else .6) and r.get('source') != 'Modelat' and not r['id'].startswith((
                    'adductor-minimus-', 'iliotibial-tract-')):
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
        src_tag = 'Modelat' if r.get('source') == 'Modelat' else ZA
        src_obj = r.get('sourceObject', 'modelat:' + r['id']) if src_tag == 'Modelat' else 'Z-Anatomy ' + r['id']
        row = {'id': r['id'] if r['id'] not in used else r['id'] + '-za', 'name': r['name'],
               'english': r['english'], 'category': r['category'], 'source': src_tag,
               'sourceObject': src_obj}
        for field in ('latin', 'side', 'subtype', 'aliases'):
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
