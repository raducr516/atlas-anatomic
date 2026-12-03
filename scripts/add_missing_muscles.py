#!/usr/bin/env python3
"""Translate all remaining Latin muscle names, refine Corrugator supercilii 3D geometry,
and procedurally model the missing textbook human muscles onto exact skeletal/visceral landmarks.

Idempotent: re-running strips previous 'Modelat' entries and rebuilds cleanly.
"""

from __future__ import annotations
import json
import math
import re
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'


# ---------------------------------------------------------------------------
# 1. Complete Romanian translations + aliases for all remaining Latin muscles
# ---------------------------------------------------------------------------
MUSCLE_TRANSLATIONS: dict[str, tuple[str, str, list[str]]] = {
    'corrugator-supercilii': (
        'Mușchiul corugator al sprâncenei (sprâncenos)',
        'Musculus corrugator supercilii',
        ['corugator', 'corrugator supercilii', 'mușchiul corugator', 'sprâncenos', 'mușchiul sprâncenos', 'corugator al sprâncenei'],
    ),
    'bucinator': (
        'Mușchiul buccinator',
        'Musculus buccinator',
        ['bucinator', 'buccinator', 'mușchiul bucinator'],
    ),
    'superficial-part-of-masseter': (
        'Mușchiul maseter · porțiunea superficială',
        'Pars superficialis musculi masseteris',
        ['maseter', 'masseter', 'maseter superficial'],
    ),
    'deep-part-of-masseter': (
        'Mușchiul maseter · porțiunea profundă',
        'Pars profunda musculi masseteris',
        ['maseter', 'masseter', 'maseter profund'],
    ),
    'depressor-anguli-oris': (
        'Mușchiul coborâtor al unghiului gurii (triunghiular al buzelor)',
        'Musculus depressor anguli oris',
        ['depressor anguli oris', 'coborâtorul unghiului gurii', 'triunghiular al buzelor'],
    ),
    'depressor-labii-inferioris': (
        'Mușchiul coborâtor al buzei inferioare (pătrat al bărbiei)',
        'Musculus depressor labii inferioris',
        ['depressor labii inferioris', 'coborâtorul buzei inferioare', 'pătrat al bărbiei'],
    ),
    'depressor-septi-nasi': (
        'Mușchiul coborâtor al septului nazal (mirtiform)',
        'Musculus depressor septi nasi',
        ['depressor septi nasi', 'coborâtorul septului nazal', 'mirtiform'],
    ),
    'levator-anguli-oris': (
        'Mușchiul ridicător al unghiului gurii (canin)',
        'Musculus levator anguli oris',
        ['levator anguli oris', 'ridicătorul unghiului gurii', 'mușchiul canin'],
    ),
    'levator-labii-superioris': (
        'Mușchiul ridicător al buzei superioare',
        'Musculus levator labii superioris',
        ['levator labii superioris', 'ridicătorul buzei superioare'],
    ),
    'levator-nasolabialis': (
        'Mușchiul ridicător al buzei superioare și al aripii nasului',
        'Musculus levator labii superioris alaeque nasi',
        ['levator labii superioris alaeque nasi', 'levator nasolabialis', 'ridicător nazolabial'],
    ),
    'levator-palpebrae-superioris': (
        'Mușchiul ridicător al pleoapei superioare',
        'Musculus levator palpebrae superioris',
        ['levator palpebrae superioris', 'ridicătorul pleoapei superioare'],
    ),
    'superior-pharyngeal-constrictor': (
        'Mușchiul constrictor superior al faringelui',
        'Musculus constrictor pharyngis superior',
        ['constrictor superior pharyngis', 'constrictor faringian superior'],
    ),
    'middle-pharyngeal-constrictor': (
        'Mușchiul constrictor mijlociu al faringelui',
        'Musculus constrictor pharyngis medius',
        ['constrictor medius pharyngis', 'constrictor faringian mijlociu'],
    ),
    'inferior-pharyngeal-constrictor': (
        'Mușchiul constrictor inferior al faringelui',
        'Musculus constrictor pharyngis inferior',
        ['constrictor inferior pharyngis', 'constrictor faringian inferior'],
    ),
    'levator-scapulae': (
        'Mușchiul ridicător al scapulei (angular)',
        'Musculus levator scapulae',
        ['levator scapulae', 'ridicătorul omoplatului', 'angular al omoplatului'],
    ),
    'levatores-breves-costarum': (
        'Mușchii ridicători scurți ai coastelor',
        'Musculi levatores costarum breves',
        ['levatores costarum breves', 'supracostali scurți'],
    ),
    'levatores-longi-costarum': (
        'Mușchii ridicători lungi ai coastelor',
        'Musculi levatores costarum longi',
        ['levatores costarum longi', 'supracostali lungi'],
    ),
    'rotatores': (
        'Mușchii rotatori vertebrali',
        'Musculi rotatores',
        ['rotatores', 'mușchii rotatori'],
    ),
    'external-anal-sphincter': (
        'Mușchiul sfincter extern al anusului',
        'Musculus sphincter ani externus',
        ['sphincter externus ani', 'sfincter anal extern'],
    ),
    'obturator-externus': (
        'Mușchiul obturator extern',
        'Musculus obturatorius externus',
        ['obturator externus', 'obturator extern'],
    ),
    'obturator-internus': (
        'Mușchiul obturator intern',
        'Musculus obturatorius internus',
        ['obturator internus', 'obturator intern'],
    ),
    'tensor-fasciae-latae': (
        'Mușchiul tensor al fasciei lata',
        'Musculus tensor fasciae latae',
        ['tensor fasciae latae', 'tensor fascia lata', 'TFL'],
    ),
    'iliotibial-tract': (
        'Tractul iliotibial (bandeleta Maissiat)',
        'Tractus iliotibialis',
        ['tractus iliotibialis', 'bandeleta iliotibială', 'bandeleta Maissiat'],
    ),
    'supinator': (
        'Mușchiul supinator',
        'Musculus supinator',
        ['supinator', 'scurt supinator'],
    ),
    'flexor-carpi-radialis': (
        'Mușchiul flexor radial al carpului (marele palmar)',
        'Musculus flexor carpi radialis',
        ['flexor carpi radialis', 'flexor radialis carpi', 'marele palmar'],
    ),
    'extensor-carpi-radialis-longus': (
        'Mușchiul extensor radial lung al carpului (primul radial extern)',
        'Musculus extensor carpi radialis longus',
        ['extensor carpi radialis longus', 'primul radial'],
    ),
    'extensor-carpi-radialis-brevis': (
        'Mușchiul extensor radial scurt al carpului (al doilea radial extern)',
        'Musculus extensor carpi radialis brevis',
        ['extensor carpi radialis brevis', 'al doilea radial'],
    ),
    'extensor-digitorum': (
        'Mușchiul extensor al degetelor (mână)',
        'Musculus extensor digitorum',
        ['extensor digitorum', 'extensor comun al degetelor'],
    ),
    'extensor-digiti-minimi': (
        'Mușchiul extensor al degetului mic (mână)',
        'Musculus extensor digiti minimi',
        ['extensor digiti minimi', 'extensor propriu al auricularului'],
    ),
    'extensor-indicis': (
        'Mușchiul extensor al indexului',
        'Musculus extensor indicis',
        ['extensor indicis', 'extensor propriu al indexului'],
    ),
    'flexor-digitorum-profundus': (
        'Mușchiul flexor profund al degetelor',
        'Musculus flexor digitorum profundus',
        ['flexor digitorum profundus', 'flexor profundus digitorum'],
    ),
    'flexor-pollicis-longus': (
        'Mușchiul flexor lung al policelui',
        'Musculus flexor pollicis longus',
        ['flexor pollicis longus', 'flexor longus pollicis'],
    ),
    'abductor-pollicis-longus': (
        'Mușchiul abductor lung al policelui',
        'Musculus abductor pollicis longus',
        ['abductor pollicis longus', 'abductor longus pollicis'],
    ),
    'abductor-pollicis-brevis': (
        'Mușchiul abductor scurt al policelui',
        'Musculus abductor pollicis brevis',
        ['abductor pollicis brevis', 'abductor brevis pollicis'],
    ),
    'extensor-pollicis-longus': (
        'Mușchiul extensor lung al policelui',
        'Musculus extensor pollicis longus',
        ['extensor pollicis longus', 'extensor longus pollicis'],
    ),
    'extensor-pollicis-brevis': (
        'Mușchiul extensor scurt al policelui',
        'Musculus extensor pollicis brevis',
        ['extensor pollicis brevis', 'extensor brevis pollicis'],
    ),
    'abductor-digiti-minimi-of-hand': (
        'Mușchiul abductor al degetului mic (mână)',
        'Musculus abductor digiti minimi manus',
        ['abductor digiti minimi manus', 'abductor al auricularului'],
    ),
    'flexor-digiti-minimi-of-hand': (
        'Mușchiul flexor scurt al degetului mic (mână)',
        'Musculus flexor digiti minimi brevis manus',
        ['flexor digiti minimi manus', 'flexor scurt al auricularului'],
    ),
    'superficial-head-of-pronator-teres': (
        'Mușchiul pronator rotund · capul humeral (superficial)',
        'Caput humerale musculi pronatoris teretis',
        ['pronator teres', 'pronator rotund'],
    ),
    'deep-head-of-pronator-teres': (
        'Mușchiul pronator rotund · capul ulnar (profund)',
        'Caput ulnare musculi pronatoris teretis',
        ['pronator teres', 'pronator rotund'],
    ),
    'humeral-head-of-flexor-carpi-ulnaris': (
        'Mușchiul flexor ulnar al carpului · capul humeral',
        'Caput humerale musculi flexoris carpi ulnaris',
        ['flexor carpi ulnaris', 'cubital anterior', 'flexor ulnar al carpului'],
    ),
    'ulnar-head-of-flexor-carpi-ulnaris': (
        'Mușchiul flexor ulnar al carpului · capul ulnar',
        'Caput ulnare musculi flexoris carpi ulnaris',
        ['flexor carpi ulnaris', 'cubital anterior', 'flexor ulnar al carpului'],
    ),
    'humeral-head-of-extensor-carpi-ulnaris': (
        'Mușchiul extensor ulnar al carpului · capul humeral',
        'Caput humerale musculi extensoris carpi ulnaris',
        ['extensor carpi ulnaris', 'cubital posterior', 'extensor ulnar al carpului'],
    ),
    'ulnar-head-of-extensor-carpi-ulnaris': (
        'Mușchiul extensor ulnar al carpului · capul ulnar',
        'Caput ulnare musculi extensoris carpi ulnaris',
        ['extensor carpi ulnaris', 'cubital posterior', 'extensor ulnar al carpului'],
    ),
    'humero-ulnar-head-of-flexor-digitorum-superficialis': (
        'Mușchiul flexor superficial al degetelor · capul humeroulnar',
        'Caput humeroulnare musculi flexoris digitorum superficialis',
        ['flexor digitorum superficialis', 'flexor superficial al degetelor'],
    ),
    'radial-head-of-flexor-digitorum-superficialis': (
        'Mușchiul flexor superficial al degetelor · capul radial',
        'Caput radiale musculi flexoris digitorum superficialis',
        ['flexor digitorum superficialis', 'flexor superficial al degetelor'],
    ),
    'superficial-head-of-flexor-pollicis-brevis': (
        'Mușchiul flexor scurt al policelui · capul superficial',
        'Caput superficiale musculi flexoris pollicis brevis',
        ['flexor pollicis brevis', 'flexor scurt al policelui'],
    ),
    'deep-head-of-flexor-pollicis-brevis': (
        'Mușchiul flexor scurt al policelui · capul profund',
        'Caput profundum musculi flexoris pollicis brevis',
        ['flexor pollicis brevis', 'flexor scurt al policelui'],
    ),
    'oblique-head-of-adductor-pollicis': (
        'Mușchiul adductor al policelui · capul oblic',
        'Caput obliquum musculi adductoris pollicis',
        ['adductor pollicis', 'aductor al policelui'],
    ),
    'extensor-digitorum-longus': (
        'Mușchiul extensor lung al degetelor (picior)',
        'Musculus extensor digitorum longus',
        ['extensor digitorum longus', 'extensor longus digitorum'],
    ),
    'extensor-digitorum-brevis': (
        'Mușchiul extensor scurt al degetelor (pedios)',
        'Musculus extensor digitorum brevis',
        ['extensor digitorum brevis', 'pedios', 'mușchiul pedios'],
    ),
    'extensor-hallucis-longus': (
        'Mușchiul extensor lung al halucelui',
        'Musculus extensor hallucis longus',
        ['extensor hallucis longus', 'extensor longus hallucis'],
    ),
    'extensor-hallucis-brevis': (
        'Mușchiul extensor scurt al halucelui',
        'Musculus extensor hallucis brevis',
        ['extensor hallucis brevis', 'extensor brevis hallucis'],
    ),
    'flexor-digitorum-brevis': (
        'Mușchiul flexor scurt al degetelor (picior)',
        'Musculus flexor digitorum brevis',
        ['flexor digitorum brevis', 'flexor brevis digitorum', 'scurt flexor plantar'],
    ),
    'flexor-hallucis-longus': (
        'Mușchiul flexor lung al halucelui',
        'Musculus flexor hallucis longus',
        ['flexor hallucis longus', 'flexor longus hallucis'],
    ),
    'abductor-hallucis': (
        'Mușchiul abductor al halucelui',
        'Musculus abductor hallucis',
        ['abductor hallucis', 'abductor al halucelui'],
    ),
    'abductor-digiti-minimi-of-foot': (
        'Mușchiul abductor al degetului mic (picior)',
        'Musculus abductor digiti minimi pedis',
        ['abductor digiti minimi pedis'],
    ),
    'flexor-digiti-minimi-of-foot': (
        'Mușchiul flexor scurt al degetului mic (picior)',
        'Musculus flexor digiti minimi brevis pedis',
        ['flexor digiti minimi pedis'],
    ),
    'medial-head-of-flexor-hallucis-brevis': (
        'Mușchiul flexor scurt al halucelui · capul medial',
        'Caput mediale musculi flexoris hallucis brevis',
        ['flexor hallucis brevis', 'flexor scurt al halucelui'],
    ),
    'lateral-head-of-flexor-hallucis-brevis': (
        'Mușchiul flexor scurt al halucelui · capul lateral',
        'Caput laterale musculi flexoris hallucis brevis',
        ['flexor hallucis brevis', 'flexor scurt al halucelui'],
    ),
    'oblique-head-of-adductor-hallucis': (
        'Mușchiul adductor al halucelui · capul oblic',
        'Caput obliquum musculi adductoris hallucis',
        ['adductor hallucis', 'aductor al halucelui'],
    ),
}


# ---------------------------------------------------------------------------
# 2. Procedural 3D geometry primitives (clean closed manifold meshes + normals)
# ---------------------------------------------------------------------------
def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def catmull_rom(pts: list[list[float]] | np.ndarray, n: int = 24) -> np.ndarray:
    P = np.asarray(pts, dtype=np.float64)
    if len(P) == 2:
        t = np.linspace(0.0, 1.0, n)[:, None]
        return P[0] * (1.0 - t) + P[1] * t
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    segs = len(P) - 1
    u = np.linspace(0.0, segs - 1e-9, n)
    idx = np.floor(u).astype(int)
    f = (u - idx)[:, None]
    p0, p1, p2, p3 = ext[idx], ext[idx + 1], ext[idx + 2], ext[idx + 3]
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * f
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3
    )


def build_tube(
    pts: list[list[float]] | np.ndarray,
    r_a: float | np.ndarray,
    r_b: float | np.ndarray,
    up_hint: list[float] | np.ndarray = (0.0, 0.0, 1.0),
    n_along: int = 22,
    n_ring: int = 14,
    taper_ends: tuple[float, float] = (0.28, 0.28),
    closed_loop: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth closed fusiform/ribbon tube with elliptical cross-section (r_a along up_hint, r_b perpendicular).
    Returns triangle soup (V_soup float32, N_soup int8) of shape (3*T, 3).
    """
    curve = catmull_rom(pts, n_along)
    m = len(curve)
    s = np.linspace(0.0, 1.0, m)
    ra = np.broadcast_to(np.asarray(r_a, dtype=np.float64), (m,)).copy()
    rb = np.broadcast_to(np.asarray(r_b, dtype=np.float64), (m,)).copy()
    if not closed_loop:
        e0, e1 = taper_ends
        env = np.ones(m)
        if e0 > 0:
            mask0 = s < e0
            env[mask0] *= np.sin(0.5 * np.pi * np.clip(s[mask0] / e0, 0.06, 1.0)) ** 0.75
        if e1 > 0:
            mask1 = s > 1.0 - e1
            env[mask1] *= np.sin(0.5 * np.pi * np.clip((1.0 - s[mask1]) / e1, 0.06, 1.0)) ** 0.75
        ra *= env
        rb *= env

    if closed_loop:
        tan = _norm(np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0))
    else:
        tan = np.zeros_like(curve)
        tan[1:-1] = curve[2:] - curve[:-2]
        tan[0] = curve[1] - curve[0]
        tan[-1] = curve[-1] - curve[-2]
        tan = _norm(tan)

    up = _norm(np.asarray(up_hint, dtype=np.float64))
    if abs(float(np.dot(tan[0], up))) > 0.92:
        up = np.array([1.0, 0.0, 0.0]) if abs(tan[0, 0]) < 0.8 else np.array([0.0, 1.0, 0.0])

    # Parallel transport frame so rings never twist
    e_u = np.zeros_like(curve)
    e_v = np.zeros_like(curve)
    u0 = _norm(up - np.dot(up, tan[0]) * tan[0])
    e_u[0] = u0
    e_v[0] = np.cross(tan[0], u0)
    for i in range(1, m):
        ui = e_u[i - 1] - np.dot(e_u[i - 1], tan[i]) * tan[i]
        if np.linalg.norm(ui) < 1e-7:
            ui = e_v[i - 1]
        e_u[i] = _norm(ui)
        e_v[i] = np.cross(tan[i], e_u[i])

    theta = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    ct, st = np.cos(theta)[None, :, None], np.sin(theta)[None, :, None]
    rings = (
        curve[:, None, :]
        + (ra[:, None, None] * ct) * e_u[:, None, :]
        + (rb[:, None, None] * st) * e_v[:, None, :]
    )  # (m, n_ring, 3)

    if closed_loop:
        V = rings.reshape(-1, 3)
        faces = []
        for i in range(m):
            inext = (i + 1) % m
            for k in range(n_ring):
                knext = (k + 1) % n_ring
                a, b = i * n_ring + k, inext * n_ring + k
                c, d = inext * n_ring + knext, i * n_ring + knext
                faces.append((a, b, c))
                faces.append((a, c, d))
        F = np.asarray(faces, dtype=np.int32)
    else:
        tip0 = (curve[0] - tan[0] * 0.35 * min(ra[0], rb[0]))[None, :]
        tip1 = (curve[-1] + tan[-1] * 0.35 * min(ra[-1], rb[-1]))[None, :]
        V = np.vstack([rings.reshape(-1, 3), tip0, tip1])
        c0, c1 = m * n_ring, m * n_ring + 1
        faces = []
        for i in range(m - 1):
            for k in range(n_ring):
                knext = (k + 1) % n_ring
                a, b = i * n_ring + k, (i + 1) * n_ring + k
                c, d = (i + 1) * n_ring + knext, i * n_ring + knext
                faces.append((a, b, c))
                faces.append((a, c, d))
        for k in range(n_ring):
            knext = (k + 1) % n_ring
            faces.append((c0, knext, k))
            faces.append(((m - 1) * n_ring + k, (m - 1) * n_ring + knext, c1))
        F = np.asarray(faces, dtype=np.int32)

    return _soup_with_normals(V, F)


def build_sheet(
    origin_curve: np.ndarray,
    insert_curve: np.ndarray,
    thickness: float = 0.0025,
    bulge: np.ndarray | list[float] = (0.0, 0.0, 0.0),
    n_v: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed anatomical muscular sheet spanning between origin_curve (nu, 3) and insert_curve (nu, 3)."""
    O = np.asarray(origin_curve, dtype=np.float64)
    I = np.asarray(insert_curve, dtype=np.float64)
    nu = len(O)
    v = np.linspace(0.0, 1.0, n_v)
    bulge_v = np.asarray(bulge, dtype=np.float64)[None, None, :] * np.sin(np.pi * v)[None, :, None]
    mid = O[:, None, :] * (1.0 - v[None, :, None]) + I[:, None, :] * v[None, :, None] + bulge_v

    du = np.gradient(mid, axis=0)
    dv = np.gradient(mid, axis=1)
    nrm = _norm(np.cross(du, dv))
    prof_u = 0.65 + 0.35 * np.sin(np.pi * np.linspace(0.05, 0.95, nu))[:, None]
    prof_v = np.sin(np.pi * np.clip(v, 0.06, 0.94))[None, :] ** 0.55
    half_t = 0.5 * thickness * prof_u * prof_v

    top = (mid + nrm * half_t[:, :, None]).reshape(-1, 3)
    bot = (mid - nrm * half_t[:, :, None]).reshape(-1, 3)
    cnt = nu * n_v
    V = np.vstack([top, bot])
    faces = []
    for i in range(nu - 1):
        for j in range(n_v - 1):
            a, b = i * n_v + j, (i + 1) * n_v + j
            c, d = (i + 1) * n_v + (j + 1), i * n_v + (j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
            faces.append((cnt + a, cnt + c, cnt + b))
            faces.append((cnt + a, cnt + d, cnt + c))
    # Stitch perimeter border
    perim = (
        [0 * n_v + j for j in range(n_v - 1)]
        + [i * n_v + (n_v - 1) for i in range(nu - 1)]
        + [(nu - 1) * n_v + j for j in range(n_v - 1, 0, -1)]
        + [i * n_v + 0 for i in range(nu - 1, 0, -1)]
    )
    for k in range(len(perim)):
        p, q = perim[k], perim[(k + 1) % len(perim)]
        faces.append((p, cnt + p, cnt + q))
        faces.append((p, cnt + q, q))
    F = np.asarray(faces, dtype=np.int32)
    return _soup_with_normals(V, F)


def merge_soups(*parts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.vstack([p[0] for p in parts]).astype(np.float32),
        np.vstack([p[1] for p in parts]).astype(np.int8),
    )


def mirror_x(soup: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a left-side (+X) triangle soup across X=0 to the right side (-X), flipping triangle winding."""
    V = soup[0].copy().reshape(-1, 3, 3)
    N = soup[1].copy().astype(np.float32).reshape(-1, 3, 3)
    V[:, :, 0] *= -1.0
    N[:, :, 0] *= -1.0
    V = V[:, [0, 2, 1], :].reshape(-1, 3).astype(np.float32)
    N = np.clip(np.rint(N[:, [0, 2, 1], :].reshape(-1, 3)), -127, 127).astype(np.int8)
    return V, N


def _soup_with_normals(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t0, t1, t2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(t1 - t0, t2 - t0)
    # Orient outward relative to centroid
    cent = V.mean(axis=0)
    tri_c = (t0 + t1 + t2) / 3.0
    if float(np.sum(fn * (tri_c - cent))) < 0.0:
        F = F[:, [0, 2, 1]]
        t0, t1, t2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        fn = np.cross(t1 - t0, t2 - t0)
    vn = np.zeros_like(V)
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    vn = _norm(vn)
    vsoup = V[F].reshape(-1, 3).astype(np.float32)
    nsoup = np.clip(np.rint(vn[F].reshape(-1, 3) * 127.0), -127, 127).astype(np.int8)
    return vsoup, nsoup


def tuck_inside_skin(soup: tuple[np.ndarray, np.ndarray], skin_pts: np.ndarray, skin_nrm: np.ndarray, skin_tree: cKDTree, margin: float = 0.0014) -> tuple[np.ndarray, np.ndarray]:
    V = soup[0].astype(np.float64).copy()
    d, idx = skin_tree.query(V)
    sn = skin_nrm[idx]
    signed = np.sum((V - skin_pts[idx]) * sn, axis=1)  # >0 means outside skin!
    outside = signed > -margin
    if np.any(outside):
        V[outside] -= sn[outside] * (signed[outside] + margin)[:, None]
    return V.astype(np.float32), soup[1]


# ---------------------------------------------------------------------------
# 3. Descriptions (original Romanian text + Netter ed. 3 plates)
# ---------------------------------------------------------------------------
NEW_DESCRIPTIONS: dict[str, dict] = {
    'corrugator-supercilii': {
        'text': 'Mușchiul corugator al sprâncenei (mușchiul sprâncenos, corrugator supercilii) este un mușchi piramidal mic dar puternic al mimicii, situat profund față de pântecele frontal al occipitofrontalului și de orbicularul ochiului, la extremitatea medială a arcului supraciliar. Trage sprânceana inferomedial și creează cutele verticale glabelare caracteristice încruntării.',
        'details': {
            'origine': 'extremitatea medială a arcului supraciliar al osului frontal',
            'insertie': 'fața profundă a pielii din treimea mijlocie a sprâncenei',
            'inervatie': 'nervul facial (VII), ramurile temporale',
            'actiune': 'trage sprânceana medial și inferior, formând ridurile verticale dintre sprâncene (încruntare)',
            'clinic': 'reprezintă principala țintă anatomică (alături de procerus) în tratamentul cu toxină botulinică al ridurilor glabelare',
        },
        'plates': [22, 117],
    },
    'depressor-supercilii': {
        'text': 'Mușchiul coborâtor al sprâncenei (depressor supercilii) este un fascicul muscular subțire situat la unghiul superomedial al orbitei, între mușchiul procerus și porțiunea orbitală a orbicularului ochiului. Coboară capul sprâncenei și accentuează pliul transversal de la rădăcina nasului.',
        'details': {
            'origine': 'procesul frontal al maxilei, imediat superior de ligamentul palpebral medial',
            'insertie': 'dermul capului (extremității mediale) sprâncenei',
            'inervatie': 'nervul facial (VII), ramurile temporale și zigomatice',
            'actiune': 'coboară extremitatea medială a sprâncenei, contribuind la expresia de concentrare sau încruntare',
        },
        'plates': [22, 117],
    },
    'auricularis-anterior': {
        'text': 'Mușchiul auricular anterior este cel mai mic dintre cei trei mușchi extrinseci ai pavilionului urechii, dispus în evantai pe fascia temporală, imediat anterior de helix. La majoritatea oamenilor are acțiune vestigială.',
        'details': {
            'origine': 'lama superficială a fasciei temporale și aponevroza epicraniană (galea aponeurotica)',
            'insertie': 'spina helixului pe fața anteromedială a cartilajului auricular',
            'inervatie': 'nervul facial (VII), ramurile temporale',
            'actiune': 'trage pavilionul urechii înainte și ușor în sus',
        },
        'plates': [22, 117],
    },
    'auricularis-superior': {
        'text': 'Mușchiul auricular superior este cel mai întins dintre mușchii auriculari extrinseci, subțire și triunghiular, radiind din aponevroza epicraniană spre fața cranială a pavilionului urechii.',
        'details': {
            'origine': 'aponevroza epicraniană (galea aponeurotica) și fascia temporală',
            'insertie': 'eminența fosei triunghiulare pe fața medială superioară a cartilajului auricular',
            'inervatie': 'nervul facial (VII), ramurile temporale',
            'actiune': 'ridică ușor pavilionul urechii și tensionează aponevroza epicraniană',
        },
        'plates': [22, 117],
    },
    'auricularis-posterior': {
        'text': 'Mușchiul auricular posterior este alcătuit din două-trei fascicule cărnoase orizontale situate retroauricular, între procesul mastoid și convexitatea concii auriculare.',
        'details': {
            'origine': 'baza procesului mastoid al osului temporal',
            'insertie': 'eminența concii pe fața cranială (medială) a pavilionului urechii',
            'inervatie': 'nervul facial (VII), nervul auricular posterior',
            'actiune': 'trage pavilionul urechii înapoi',
        },
        'plates': [22, 117],
    },
    'transversus-menti': {
        'text': 'Mușchiul transvers al bărbiei (transversus menti, chinga submentală) este o bandeletă musculară impară care încrucișează linia mediană imediat sub menton, unind fasciculele mediale ale celor doi mușchi coborâtori ai unghiului gurii.',
        'details': {
            'origine': 'marginea inferioară anterioară a mandibulei și fibrele mediale ale mușchiului coborâtor al unghiului gurii',
            'insertie': 'tegumentul submental și fibrele omoloage de partea opusă',
            'inervatie': 'nervul facial (VII), ramura marginală a mandibulei',
            'actiune': 'tensionează pielea regiunii submentale și stabilizează inserțiile coborâtorului unghiului gurii',
        },
        'plates': [22, 117],
    },
    'lacrimal-part-of-orbicularis-oculi': {
        'text': 'Porțiunea lacrimală a mușchiului orbicular al ochiului (mușchiul lui Horner) este o lamă musculară profundă situată înapoia sacului lacrimal. Prin contracție la fiecare clipit dilată sacul lacrimal și menține punctele lacrimale aplicate pe globul ocular, aspirând lacrimile.',
        'details': {
            'origine': 'creasta lacrimală posterioară și fața laterală a osului lacrimal',
            'insertie': 'tarsurile palpebrale superior și inferior și canaliculele lacrimale, lângă comisura medială',
            'inervatie': 'nervul facial (VII), ramurile zigomatice',
            'actiune': 'trage pleoapele medial și posterior pe globul ocular și acționează pompa lacrimală în timpul clipitului',
        },
        'plates': [77, 78],
    },
    'ciliary-muscle': {
        'text': 'Mușchiul ciliar este un inel de musculatură netedă din grosimea corpului ciliar al globului ocular, alcătuit din fibre meridionale (Brücke), radiale și circulare (Müller). Reglează acomodația cristalinului pentru vederea de aproape și facilitează drenajul umorii apoase.',
        'details': {
            'origine': 'pintenele scleral și rețeaua trabeculară de la joncțiunea corneosclerală',
            'insertie': 'procesele ciliare și orbiculus ciliaris (coroida anterioară)',
            'inervatie': 'fibre parasimpatice postganglionare din ganglionul ciliar (nervul oculomotor, III, nucleul Edinger-Westphal)',
            'actiune': 'relaxează fibrele zonulare ale cristalinului, permițând bombarea acestuia (acomodația pentru aproape)',
            'clinic': 'spasmul sau paralizia acomodației (cicloplegia prin atropinice); pierderea elasticității cristalinului cu vârsta determină prezbiopia',
        },
        'plates': [83, 84, 85, 126],
    },
    'sphincter-pupillae': {
        'text': 'Mușchiul sfincter al pupilei este o bandă inelară de fibre musculare netede dispusă concentric în stroma irisului, în jurul marginii pupilare. Produce mioza la lumină puternică și în reflexul de acomodație-convergență.',
        'details': {
            'origine': 'stroma zonei pupilare a irisului (origine neuroectodermică)',
            'insertie': 'inel muscular circular în jurul marginii pupilare',
            'inervatie': 'parasimpatică: nervii ciliari scurți din ganglionul ciliar (nervul oculomotor, III)',
            'actiune': 'micșorează diametrul pupilei (mioză)',
            'clinic': 'evaluat clinic prin reflexul fotomotor direct și consensual',
        },
        'plates': [83, 84, 126],
    },
    'dilator-pupillae': {
        'text': 'Mușchiul dilatator al pupilei este format din celule mioepiteliale dispuse radial pe fața posterioară a stromei irisului, între rădăcina ciliară a irisului și sfincterul pupilar. Produce midriaza în condiții de lumină scăzută sau stimulare simpatică.',
        'details': {
            'origine': 'marginea ciliară (periferică) a epiteliului anterior al irisului',
            'insertie': 'marginea periferică a mușchiului sfincter al pupilei',
            'inervatie': 'simpatică: nervii ciliari lungi din ganglionul cervical superior (prin plexul carotidian intern)',
            'actiune': 'lărgește pupila (midriază)',
            'clinic': 'lezarea căii simpatice cervicale determină mioză unilaterală în sindromul Claude Bernard-Horner',
        },
        'plates': [83, 84, 126],
    },
    'tensor-tympani': {
        'text': 'Mușchiul tensor al timpanului (mușchiul ciocanului) este un mușchi striat al urechii medii adăpostit în semicanalul său osos deasupra tubei auditive. Tendonul său se reflectă pe procesul cohleariform și trage mânerul ciocanului medial, punând în tensiune membrana timpanică.',
        'details': {
            'origine': 'porțiunea cartilaginoasă a tubei auditive, aripa mare a sfenoidului și semicanalul mușchiului tensor al timpanului (stânca temporalului)',
            'insertie': 'partea superioară a mânerului ciocanului (malleus)',
            'inervatie': 'nervul mandibular (V3), prin ramura pentru tensorul timpanului',
            'actiune': 'trage mânerul ciocanului medial, tensionează timpanul și amortizează sunetele puternice (inclusiv propria masticație și vorbire)',
        },
        'plates': [88, 89, 93],
    },
    'stapedius': {
        'text': 'Mușchiul scăriței (stapedius) este cel mai mic mușchi striat al corpului uman, adăpostit în eminența piramidală a peretelui posterior al cavității timpanice. Prin reflexul stapedian protejează urechea internă față de zgomotele intense.',
        'details': {
            'origine': 'cavitatea internă a eminenței piramidale a osului temporal',
            'insertie': 'colul scăriței (stapes)',
            'inervatie': 'nervul facial (VII), ramura pentru mușchiul scăriței',
            'actiune': 'basculează baza scăriței în fereastra ovală, reducând amplitudinea vibrațiilor transmise perilimfei',
            'clinic': 'paralizia nervului facial proximal de emergența ramurii stapediene provoacă hiperacuzie dureroasă',
        },
        'plates': [88, 89, 117],
    },
    'styloglossus-muscle': {
        'text': 'Mușchiul stiloglos este cel mai scurt și mai posterior dintre mușchii extrinseci ai limbii, coborând de pe procesul stiloid spre marginea laterală a limbii, unde fibrele sale se împletesc cu cele ale hioglosului.',
        'details': {
            'origine': 'fața anterolaterală a vârfului procesului stiloid al temporalului și ligamentul stilomandibular',
            'insertie': 'marginea laterală și fața inferioară a limbii, până spre vârf',
            'inervatie': 'nervul hipoglos (XII)',
            'actiune': 'trage limba în sus și înapoi, propulsând bolul alimentar spre orofaringe în timpul deglutiției',
        },
        'plates': [54, 55, 64, 122],
    },
    'palatoglossus-muscle': {
        'text': 'Mușchiul palatoglos este un fascicul muscular subțire care formează scheletul arcului palatoglos (pilierul anterior al vălului palatin), delimitând istmul bucofaringian anterior de loja amigdaliană.',
        'details': {
            'origine': 'fața orală (inferioară) a aponevrozei palatine a vălului palatin',
            'insertie': 'marginea posterolaterală a limbii, continuându-se cu mușchiul transvers al limbii',
            'inervatie': 'plexul faringian (fibre din nervul vag, X)',
            'actiune': 'ridică rădăcina limbii, apropie arcurile palatoglose și îngustează istmul gâtlejului în deglutiție',
        },
        'plates': [48, 54, 60, 61],
    },
    'superior-longitudinal-muscle-of-tongue': {
        'text': 'Mușchiul longitudinal superior al limbii este un strat muscular intrinsec impar situat imediat sub mucoasa feței dorsale a limbii, de la rădăcină până la vârf.',
        'details': {
            'origine': 'stratul fibros submucous de lângă epiglotă și septul lingual median',
            'insertie': 'marginile și vârful limbii',
            'inervatie': 'nervul hipoglos (XII)',
            'actiune': 'scurtează limba și îi ridică vârful și marginile, făcând concavă fața dorsală',
        },
        'plates': [54, 55, 56],
    },
    'inferior-longitudinal-muscle-of-tongue': {
        'text': 'Mușchiul longitudinal inferior al limbii este un fascicul intrinsec îngust și pereche, situat pe fața inferioară a limbii între mușchii genioglos (medial) și hioglos (lateral).',
        'details': {
            'origine': 'mucoasa rădăcinii limbii și câteva fibre de pe cornul mic al osului hioid',
            'insertie': 'fața inferioară a vârfului limbii',
            'inervatie': 'nervul hipoglos (XII)',
            'actiune': 'scurtează limba și îi coboară vârful, făcând convexă fața dorsală',
        },
        'plates': [54, 55, 56],
    },
    'transverse-muscle-of-tongue': {
        'text': 'Mușchiul transvers al limbii este alcătuit din lamele musculare intrinseci transversale care pleacă de pe septul lingual fibros median spre marginile laterale ale limbii.',
        'details': {
            'origine': 'septul fibros median al limbii',
            'insertie': 'țesutul fibros submucous al marginilor laterale ale limbii',
            'inervatie': 'nervul hipoglos (XII)',
            'actiune': 'îngustează și alungește limba (esențial în proiecția vârfului limbii și articularea sunetelor)',
        },
        'plates': [55, 56],
    },
    'vertical-muscle-of-tongue': {
        'text': 'Mușchiul vertical al limbii cuprinde fibre intrinseci orientate dorsoventral în părțile anterioare și laterale ale corpului limbii, intersectând fibrele mușchiului transvers.',
        'details': {
            'origine': 'țesutul conjunctiv submucous al feței dorsale a limbii',
            'insertie': 'țesutul submucous al feței inferioare (ventrale) a limbii',
            'inervatie': 'nervul hipoglos (XII)',
            'actiune': 'aplatizează și lățește corpul limbii',
        },
        'plates': [55, 56],
    },
    'tensor-veli-palatini': {
        'text': 'Mușchiul tensor al vălului palatin (peristafilin extern) este o lamă triunghiulară situată lateral de ridicătorul vălului palatin; tendonul său se reflectă în unghi drept pe cârligul pterigoidian pentru a forma aponevroza palatină.',
        'details': {
            'origine': 'fosa scafoidă a procesului pterigoidian, spina sfenoidului și lama laterală a cartilajului tubei auditive',
            'insertie': 'aponevroza palatină și creasta transversală a lamei orizontale a osului palatin (după reflexia pe hamulusul pterigoidian)',
            'inervatie': 'nervul mandibular (V3), prin nervul pterigoidian medial',
            'actiune': 'întinde orizontal vălul palatin și deschide tuba auditivă în timpul deglutiției și căscatului (egalizarea presiunii în urechea medie)',
        },
        'plates': [48, 61, 63, 93],
    },
    'levator-veli-palatini': {
        'text': 'Mușchiul ridicător al vălului palatin (peristafilin intern) este un mușchi cilindric care coboară oblic de pe stânca temporalului în grosimea vălului palatin, separând nazofaringele de orofaringe în deglutiție și fonație.',
        'details': {
            'origine': 'fața inferioară a stâncii temporalului (anterior de orificiul carotidian) și lama medială a cartilajului tubei auditive',
            'insertie': 'fața superioară a aponevrozei palatine, împletindu-se pe linia mediană cu mușchiul opus',
            'inervatie': 'plexul faringian (nervul vag, X)',
            'actiune': 'ridică și trage posterior vălul palatin, închizând istmul nazofaringian în deglutiție și vorbire',
            'clinic': 'în paralizia unilaterală de nerv vag, vălul palatin și lueta deviază spre partea sănătoasă',
        },
        'plates': [48, 61, 63, 93],
    },
    'musculus-uvulae': {
        'text': 'Mușchiul uvulei (mușchiul azigos al luetei) este alcătuit din două fascicule longitudinale paramediane înguste care parcurg fața dorsală a aponevrozei palatine până în vârful uvulei palatine.',
        'details': {
            'origine': 'spina nazală posterioară a oaselor palatine și aponevroza palatină',
            'insertie': 'mucoasa și stroma uvulei palatine (luetei)',
            'inervatie': 'plexul faringian (nervul vag, X)',
            'actiune': 'scurtează, îngroașă și ridică uvula, etanșând închiderea velofaringiană',
        },
        'plates': [48, 61, 63],
    },
    'salpingopharyngeus-muscle': {
        'text': 'Mușchiul salpingofaringian este un fascicul muscular longitudinal subțire care coboară de pe cartilajul tubei auditive în peretele lateral al faringelui, ridicând plica mucoasă salpingofaringiană.',
        'details': {
            'origine': 'marginea inferioară a porțiunii cartilaginoase a tubei auditive (torus tubarius)',
            'insertie': 'peretele lateral al faringelui, fuzionând cu mușchiul palatofaringian',
            'inervatie': 'plexul faringian (nervul vag, X)',
            'actiune': 'ridică faringele și laringele în timpul deglutiției și contribuie la deschiderea ostiului faringian al tubei auditive',
        },
        'plates': [59, 61, 63, 93],
    },
    'vocalis-muscle': {
        'text': 'Mușchiul vocal reprezintă porțiunea internă, fin diferențiată, a mușchiului tiroaritenoidian, situată imediat lateral și paralel cu ligamentul vocal, în grosimea plicii (coardei) vocale adevărate.',
        'details': {
            'origine': 'fața internă a unghiului cartilajului tiroid (jumătatea inferioară)',
            'insertie': 'procesul vocal și fovea oblongă a cartilajului aritenoid',
            'inervatie': 'nervul laringeu recurent (ramură a nervului vag, X)',
            'actiune': 'modulează fin tensiunea și masa segmentară a plicii vocale, reglând timbrul și înălțimea vocii',
        },
        'plates': [74, 75, 76],
    },
    'semispinalis-capitis-muscle': {
        'text': 'Mușchiul semispinal al capului (marele complex) este cel mai voluminos mușchi al planului profund al cefei, situat sub splenius și trapez și străbătut caracteristic de nervul occipital mare (Arnold).',
        'details': {
            'origine': 'procesele transverse ale vertebrelor T1–T6 (și C7) și procesele articulare ale vertebrelor C4–C6',
            'insertie': 'solzul osului occipital, între liniile nucale superioară și inferioară (aria medială)',
            'inervatie': 'ramurile dorsale ale nervilor spinali cervicali C1–C6',
            'actiune': 'extensia capului și a coloanei cervicale (bilateral); ușoară rotație a feței spre partea opusă și înclinare homolaterală (unilateral)',
            'clinic': 'compresia nervului occipital mare la trecerea prin acest mușchi poate declanșa nevralgia Arnold',
        },
        'plates': [168, 169, 171],
    },
    'intertransversarii-cervicis-muscles': {
        'text': 'Mușchii intertransversari cervicali sunt mici fascicule musculare perechi (anterioare și posterioare) întinse între tuberculii proceselor transverse ale vertebrelor cervicale învecinate, încadrând ramurile ventrale ale nervilor spinali cervicali.',
        'details': {
            'origine': 'procesele transverse ale vertebrelor C2–C7',
            'insertie': 'procesele transverse ale vertebrelor cervicale imediat inferioare (C3–T1)',
            'inervatie': 'ramurile ventrale și dorsale ale nervilor spinali cervicali',
            'actiune': 'înclină lateral coloana cervicală și stabilizează segmentele vertebrale ca senzori proprioceptivi profunzi',
        },
        'plates': [26, 169],
    },
    'subcostales-muscles': {
        'text': 'Mușchii subcostali sunt fascicule musculare subțiri situate pe fața internă a peretelui toracic posterior inferior, bine dezvoltate în dreptul ultimelor coaste; spre deosebire de intercostalii intimi, sar peste una sau două coaste.',
        'details': {
            'origine': 'fața internă a coastelor inferioare, în apropierea unghiului costal',
            'insertie': 'marginea superioară a celei de-a doua sau a treia coaste subiacente',
            'inervatie': 'nervii intercostali vecini',
            'actiune': 'coboară coastele inferioare în expirația forțată',
        },
        'plates': [185, 186, 191],
    },
    'psoas-minor-muscle': {
        'text': 'Mușchiul psoas mic este un mușchi fusiform subțire (prezent la aproximativ 60% dintre indivizi), așezat pe fața anterioară a mușchiului psoas mare și continuat cu un tendon lung, sidefiu, spre arcul iliopectineu.',
        'details': {
            'origine': 'fețele laterale ale corpurilor vertebrelor T12 și L1 și discul intervertebral dintre ele',
            'insertie': 'linia pectineală (pecten pubis), eminența iliopectinee și fascia iliacă',
            'inervatie': 'ramură directă din ramura ventrală a nervului spinal L1',
            'actiune': 'flexor slab al coloanei lombare și al bazinului; întinde fascia iliacă',
        },
        'plates': [255, 478, 480],
    },
    'cremaster-muscle': {
        'text': 'Mușchiul cremaster este alcătuit din anse musculare striate desprinse din mușchiul oblic intern și transvers abdominal, care însoțesc funiculul spermatic prin canalul inghinal și formează o tunică în jurul testiculului.',
        'details': {
            'origine': 'marginea inferioară a mușchiului oblic intern al abdomenului și jumătatea mijlocie a ligamentului inghinal',
            'insertie': 'tuberculul pubian și creasta pubiană (după ce ansele înconjoară funiculul spermatic și tunica vaginală)',
            'inervatie': 'ramura genitală a nervului genitofemural (L1–L2)',
            'actiune': 'ridică testiculul spre inelul inghinal superficial pentru termoreglare și protecție mecanică',
            'clinic': 'reflexul cremasterian (stimularea feței superomediale a coapsei, L1–L2); abolit în torsiunea de testicul',
        },
        'plates': [253, 370],
    },
    'deep-transverse-perineal-muscle': {
        'text': 'Mușchiul transvers profund al perineului formează stratul muscular al spațiului perineal profund (diafragma urogenitală), întins transversal între ramurile ischiopubiene și solidarizat pe linia mediană cu centrul tendinos al perineului.',
        'details': {
            'origine': 'fața internă a ramurii inferioare a ischionului și a ramurii ischiopubiene',
            'insertie': 'rafeul median și centrul tendinos al perineului (corpul perineal)',
            'inervatie': 'nervul rușinos (S2–S4), prin ramurile perineale',
            'actiune': 'fixează centrul tendinos al perineului și susține viscerele pelvine (prostata la bărbat, vaginul și uretra la femeie)',
        },
        'plates': [361, 364, 366],
    },
    'external-urethral-sphincter': {
        'text': 'Mușchiul sfincter extern al uretrei (rabdosfincterul uretral) este alcătuit din fibre musculare striate circulare care înconjoară uretra membranoasă la bărbat și treimea mijlocie a uretrei la femeie, asigurând continența urinară voluntară.',
        'details': {
            'origine': 'ramurile ischiopubiene și fascia spațiului perineal profund (fibre circulare intrinseci în jurul uretrei)',
            'insertie': 'înconjoară circular uretra și trimite fibre uretrovaginale (la femeie) spre corpul perineal',
            'inervatie': 'nervul rușinos (S2–S4, nucleul lui Onuf)',
            'actiune': 'închide voluntar lumenul uretrei, asigurând continența urinară la efort și oprirea micțiunii',
            'clinic': 'insuficiența sfincteriană după traumatisme obstetricale sau prostatectomie radicală determină incontinență urinară de efort',
        },
        'plates': [361, 362, 364, 368],
    },
    'palmaris-brevis-muscle': {
        'text': 'Mușchiul palmar scurt este un mic mușchi cutanat patrulater situat în țesutul subcutanat al eminenței hipotenare, superficial față de canalul ulnar (Guyon) și de artera și nervul ulnar.',
        'details': {
            'origine': 'marginea ulnară (medială) a aponevrozei palmare și retinaculul flexorilor',
            'insertie': 'dermul marginii mediale (ulnare) a palmei',
            'inervatie': 'ramura superficială a nervului ulnar (C8–T1) — singurul mușchi inervat de această ramură',
            'actiune': 'încrețește pielea eminenței hipotenare, adâncește căușul palmei și protejează mănunchiul neurovascular ulnar în timpul prizei puternice',
        },
        'plates': [442, 448],
    },
    'articularis-cubiti-muscle': {
        'text': 'Mușchiul articular al cotului (mușchiul subanconeu) este format din fascicule musculare profunde desprinse de pe fața profundă a capului medial al tricepsului brahial, inserate pe capsula posterioară a articulației cotului.',
        'details': {
            'origine': 'fața posterioară distală a diafizei humerale, deasupra fosei olecraniene',
            'insertie': 'fața posterioară a capsulei articulației cotului (fundul de sac sinovial subricipital)',
            'inervatie': 'nervul radial (C7–C8)',
            'actiune': 'trage superior capsula articulară în timpul extensiei antebrațului, prevenind încarcerarea ei între olecran și fosa olecraniană',
        },
        'plates': [415, 421],
    },
    'articularis-genus-muscle': {
        'text': 'Mușchiul articular al genunchiului (mușchiul subcrural) este alcătuit din două-trei benzi musculare plate situate pe fața anterioară a treimii inferioare a femurului, profund față de mușchiul vast intermediar.',
        'details': {
            'origine': 'fața anterioară a pătrimii distale a diafizei femurale',
            'insertie': 'peretele superior al bursei sinoviale suprapatelare și capsula articulației genunchiului',
            'inervatie': 'nervul femural (L3–L4)',
            'actiune': 'tracționează superior bursa suprapatelară în timpul extensiei genunchiului, împiedicând prinderea sinovialei între patelă și femur',
        },
        'plates': [475, 490],
    },
    'masseter-muscle': {
        'text': 'Mușchiul maseter este un mușchi patrulater gros și foarte puternic al masticației, așezat pe fața laterală a ramurii mandibulei și alcătuit dintr-o porțiune superficială oblică și o porțiune profundă verticală.',
        'details': {
            'origine': 'arcul zigomatic și procesul maxilar al osului zigomatic',
            'insertie': 'unghiul mandibulei (tuberozitatea maseterină) și fața laterală a ramurii mandibulei',
            'inervatie': 'nervul maseterin din nervul mandibular (V3)',
            'actiune': 'ridică puternic mandibula (ocluzia dentară în masticație); porțiunea superficială contribuie ușor la propulsie',
        },
        'plates': [50, 22, 42],
    },
    'bulbospongiosus-muscle': {
        'text': 'Mușchiul bulbospongios este un mușchi striat superficial al perineului urogenital: la bărbat învelește ca un manșon median bulbul penisului și corpul spongios proximal, iar la femeie este pereche și acoperă lateral bulbii vestibulari de o parte și de alta a orificiului vaginal.',
        'details': {
            'origine': 'centrul tendinos al perineului (și rafeul median ventral al bulbului penisului la bărbat)',
            'insertie': 'membrana perineală, fața dorsală a corpului spongios și a corpilor cavernoși (la bărbat), respectiv corpul clitorisului și fascia diafragmei urogenitale (la femeie)',
            'inervatie': 'nervul rușinos (S2–S4), ramurile perineale',
            'actiune': 'comprimă bulbul și uretra spongioasă eliminând ultimele picături de urină sau lichid seminal și susține erecția; la femeie comprimă bulbul vestibular și îngustează orificiul vaginal',
        },
        'plates': [360, 363, 365],
    },
    'ischiocavernosus-muscle': {
        'text': 'Mușchiul ischiocavernos este un mușchi pereche al spațiului perineal superficial care îmbracă rădăcina (crusul) corpului cavernos al penisului sau al clitorisului de-a lungul ramurii ischiopubiene.',
        'details': {
            'origine': 'fața internă a tuberozității ischiadice și ramura ischiopubiană',
            'insertie': 'tunica albuginee a rădăcinii și corpului cavernos al penisului (sau clitorisului)',
            'inervatie': 'nervul rușinos (S2–S4), ramurile perineale',
            'actiune': 'comprimă rădăcina corpului cavernos, împiedicând întoarcerea venoasă și menținând tumescența în timpul erecției',
        },
        'plates': [360, 363, 365],
    },
    'superficial-transverse-perineal-muscle': {
        'text': 'Mușchiul transvers superficial al perineului este o bandeletă musculară îngustă care străbate transversal limita posterioară a triunghiului urogenital, de la tuberozitatea ischiadică la centrul tendinos al perineului.',
        'details': {
            'origine': 'fața internă și anterioară a tuberozității ischiadice',
            'insertie': 'centrul tendinos al perineului (corpul perineal)',
            'inervatie': 'nervul rușinos (S2–S4), ramurile perineale',
            'actiune': 'stabilizează prin contracție simultană bilaterală centrul tendinos al perineului',
        },
        'plates': [360, 363],
    },
    'perineal-body': {
        'text': 'Centrul tendinos al perineului (corpul perineal) este un nodul fibromuscular piramidal situat pe linia mediană la granița dintre triunghiul urogenital și cel anal (între canalul anal și bulbul penisului sau vagin), punct de convergență esențial pentru susținerea planșeului pelvin.',
        'details': {
            'atasamente': 'mușchii bulbospongios, transverși superficiali și profunzi ai perineului, sfincterul anal extern și fibre din ridicătorul anal (pubovaginal / puboprostatic)',
            'rol': 'ancorează planșeul perineal și previne prolapsul organelor pelvine',
            'clinic': 'poate fi lezat sau secționat controlat (epiziotomie) la naștere; refacerea sa anatomică este crucială pentru continență',
        },
        'plates': [343, 345, 360, 363],
    },
    'puborectalis-muscle': {
        'text': 'Mușchiul puborectal constituie fasciculul medial și inferior al mușchiului ridicător al anusului, formând o chingă musculară în „U” în jurul feței posterioare a joncțiunii anorectale.',
        'details': {
            'origine': 'fața posterioară a corpurilor oaselor pubiene, lateral de simfiza pubiană',
            'insertie': 'formează o ansă continuă retrorectală cu fasciculul de partea opusă, la nivelul flexurii perineale',
            'inervatie': 'ramuri directe din plexul sacrat (S3–S4) și nervul rușinos',
            'actiune': 'menține unghiul anorectal (~80–90°), fiind principalul factor muscular al continenței fecale; se relaxează în timpul defecației',
        },
        'plates': [343, 345, 375],
    },
    'levator-ani': {
        'text': 'Mușchiul ridicător al anusului (levator ani) este principala componentă musculară a diafragmei pelvine, întins ca o pâlnie musculo-fascială între pereții bazinului mic; reunește mușchii puborectal, pubococcigian și iliococcigian.',
        'details': {
            'origine': 'fața posterioară a corpului pubisului, arcul tendinos al mușchiului ridicător anal (pe fascia obturatorului intern) și spina ischiadică',
            'insertie': 'centrul tendinos al perineului, pereții prostatei/vaginului și canalului anal, ligamentul anococcigian și coccisul',
            'inervatie': 'nervul pentru mușchiul ridicător al anusului (S3–S4) și ramuri din nervul rușinos',
            'actiune': 'susține viscerele abdominopelviane împotriva presiunii intraabdominale și asigură continența urinară și fecală',
        },
        'plates': [343, 344, 345, 346],
    },
}


# ---------------------------------------------------------------------------
# 4. Build all new/upgraded muscle meshes onto male Z-Anatomy landmarks
# ---------------------------------------------------------------------------
def build_all_muscles(mc: dict, pos: np.ndarray, nrm: np.ndarray):
    by_id = {s['id']: s for s in mc['structures']}
    skin_s = next(s for s in mc['structures'] if s['category'] == 'skin')
    skin_v = pos[skin_s['start']:skin_s['start'] + skin_s['count']].astype(np.float64)
    skin_n = nrm[skin_s['start']:skin_s['start'] + skin_s['count']].astype(np.float64) / 127.0
    skin_n = _norm(skin_n)
    # Sample skin evenly for fast nearest-surface queries
    step = max(1, len(skin_v) // 35000)
    skin_pts = skin_v[::step]
    skin_sn = skin_n[::step]
    skin_tree = cKDTree(skin_pts)

    # Upgrade Corrugator supercilii-l/r in-place with a clean 3-fascicle anatomical brow muscle
    corr_f1 = build_tube(
        [[0.0095, 1.6038, 0.0790], [0.0175, 1.6095, 0.0825], [0.0298, 1.6168, 0.0822]],
        0.0030, 0.0016, up_hint=[0.0, 1.0, 0.0], n_along=18, n_ring=12,
    )
    corr_f2 = build_tube(
        [[0.0102, 1.6068, 0.0795], [0.0190, 1.6132, 0.0832], [0.0306, 1.6196, 0.0820]],
        0.0028, 0.0015, up_hint=[0.0, 1.0, 0.0], n_along=18, n_ring=12,
    )
    corr_l = tuck_inside_skin(merge_soups(corr_f1, corr_f2), skin_pts, skin_sn, skin_tree, 0.0010)
    corr_r = mirror_x(corr_l)

    new_entries: list[tuple[dict, tuple[np.ndarray, np.ndarray]]] = []

    def add_pair(base_id: str, ro_name: str, eng_name: str, latin: str, aliases: list[str], soup_l: tuple[np.ndarray, np.ndarray], depth: int = 2, tuck_skin: bool = False):
        if tuck_skin:
            soup_l = tuck_inside_skin(soup_l, skin_pts, skin_sn, skin_tree, 0.0012)
        soup_r = mirror_x(soup_l)
        for side, side_ro, side_en, sp in (('l', 'stânga', 'Left ', soup_l), ('r', 'dreapta', 'Right ', soup_r)):
            sid = f'{base_id}-{side}'
            row = {
                'id': sid,
                'name': ro_name,
                'english': eng_name,
                'latin': latin,
                'category': 'muscle',
                'side': side_ro,
                'depth': depth,
                'source': 'Modelat',
                'sourceObject': f'modelat:{sid}',
                'descriptionId': base_id,
                'aliases': list(dict.fromkeys(aliases + [eng_name, side_en + eng_name.lower(), latin])),
            }
            new_entries.append((row, sp))

    def add_midline(sid: str, ro_name: str, eng_name: str, latin: str, aliases: list[str], soup: tuple[np.ndarray, np.ndarray], depth: int = 2, tuck_skin: bool = False):
        if tuck_skin:
            soup = tuck_inside_skin(soup, skin_pts, skin_sn, skin_tree, 0.0012)
        row = {
            'id': sid,
            'name': ro_name,
            'english': eng_name,
            'latin': latin,
            'category': 'muscle',
            'depth': depth,
            'source': 'Modelat',
            'sourceObject': f'modelat:{sid}',
            'descriptionId': sid,
            'aliases': list(dict.fromkeys(aliases + [eng_name, latin])),
        }
        new_entries.append((row, soup))

    # --- A. Facial, Auricular, Orbital & Middle Ear ---
    dep_sup = build_sheet(
        catmull_rom([[0.0078, 1.5925, 0.0815], [0.0102, 1.5955, 0.0808]], 7),
        catmull_rom([[0.0110, 1.6095, 0.0852], [0.0172, 1.6112, 0.0846]], 7),
        thickness=0.0016, bulge=[0.0004, 0.0, 0.0012], n_v=8,
    )
    add_pair('depressor-supercilii', 'Mușchiul coborâtor al sprâncenei', 'Depressor supercilii muscle',
             'Musculus depressor supercilii', ['depressor supercilii', 'coborâtorul sprâncenei'], dep_sup, depth=1, tuck_skin=True)

    aur_ant = build_sheet(
        catmull_rom([[0.0755, 1.5880, 0.0220], [0.0762, 1.6010, 0.0190]], 8),
        catmull_rom([[0.0792, 1.5865, -0.0035], [0.0795, 1.5925, -0.0040]], 8),
        thickness=0.0016, bulge=[0.0015, 0.0, 0.0], n_v=8,
    )
    add_pair('auricularis-anterior', 'Mușchiul auricular anterior', 'Auricularis anterior muscle',
             'Musculus auricularis anterior', ['auricularis anterior', 'auricular anterior'], aur_ant, depth=1, tuck_skin=True)

    aur_sup = build_sheet(
        catmull_rom([[0.0720, 1.6220, 0.0060], [0.0740, 1.6250, -0.0080], [0.0725, 1.6210, -0.0220]], 10),
        catmull_rom([[0.0795, 1.5975, -0.0045], [0.0802, 1.5985, -0.0105], [0.0795, 1.5965, -0.0165]], 10),
        thickness=0.0016, bulge=[0.0018, 0.0, 0.0], n_v=8,
    )
    add_pair('auricularis-superior', 'Mușchiul auricular superior', 'Auricularis superior muscle',
             'Musculus auricularis superior', ['auricularis superior', 'auricular superior'], aur_sup, depth=1, tuck_skin=True)

    aur_post = merge_soups(
        build_tube([[0.0705, 1.5760, -0.0365], [0.0760, 1.5785, -0.0265], [0.0795, 1.5805, -0.0165]], 0.0024, 0.0012, [1, 0, 0], 14, 10),
        build_tube([[0.0710, 1.5815, -0.0360], [0.0765, 1.5835, -0.0260], [0.0798, 1.5850, -0.0160]], 0.0022, 0.0012, [1, 0, 0], 14, 10),
    )
    add_pair('auricularis-posterior', 'Mușchiul auricular posterior', 'Auricularis posterior muscle',
             'Musculus auricularis posterior', ['auricularis posterior', 'auricular posterior'], aur_post, depth=1, tuck_skin=True)

    tr_menti = build_tube(
        [[-0.0165, 1.4988, 0.0685], [-0.0085, 1.4968, 0.0745], [0.0, 1.4962, 0.0765], [0.0085, 1.4968, 0.0745], [0.0165, 1.4988, 0.0685]],
        0.0022, 0.0011, [0, 1, 0], 20, 10,
    )
    add_midline('transversus-menti', 'Mușchiul transvers al bărbiei', 'Transversus menti muscle',
                'Musculus transversus menti', ['transversus menti', 'chinga submentală'], tr_menti, depth=1, tuck_skin=True)

    horner = build_sheet(
        catmull_rom([[0.0112, 1.5835, 0.0682], [0.0114, 1.5905, 0.0685]], 6),
        catmull_rom([[0.0178, 1.5852, 0.0742], [0.0178, 1.5912, 0.0745]], 6),
        thickness=0.0013, bulge=[0.0, 0.0, 0.0008], n_v=7,
    )
    add_pair('lacrimal-part-of-orbicularis-oculi', 'Mușchiul orbicular al ochiului · porțiunea lacrimală (Horner)',
             'Lacrimal part of orbicularis oculi muscle', 'Pars lacrimalis musculi orbicularis oculi',
             ['mușchiul lui Horner', 'porțiunea lacrimală a orbicularului ochiului', 'Horner muscle'], horner, depth=2)

    # Intrinsic ocular muscles centered on left eyeball (x=0.0290, y=1.5908, z=0.0600, corneal pole z=0.0715)
    th_eye = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    cil_ring = np.column_stack([0.0290 + 0.0062 * np.cos(th_eye), 1.5908 + 0.0062 * np.sin(th_eye), np.full_like(th_eye, 0.0682)])
    ciliary = build_tube(cil_ring, 0.0014, 0.0009, [0, 0, 1], 24, 10, closed_loop=True)
    add_pair('ciliary-muscle', 'Mușchiul ciliar', 'Ciliary muscle', 'Musculus ciliaris',
             ['ciliary muscle', 'mușchi ciliar', 'acomodație'], ciliary, depth=3)

    sph_ring = np.column_stack([0.0290 + 0.0022 * np.cos(th_eye), 1.5908 + 0.0022 * np.sin(th_eye), np.full_like(th_eye, 0.0702)])
    sph_pup = build_tube(sph_ring, 0.00065, 0.00035, [0, 0, 1], 24, 8, closed_loop=True)
    add_pair('sphincter-pupillae', 'Mușchiul sfincter al pupilei', 'Sphincter pupillae muscle',
             'Musculus sphincter pupillae', ['sphincter pupillae', 'sfincter pupilar', 'mioză'], sph_pup, depth=3)

    dil_ring = np.column_stack([0.0290 + 0.0041 * np.cos(th_eye), 1.5908 + 0.0041 * np.sin(th_eye), np.full_like(th_eye, 0.0699)])
    dil_pup = build_tube(dil_ring, 0.00115, 0.00030, [0, 0, 1], 24, 8, closed_loop=True)
    add_pair('dilator-pupillae', 'Mușchiul dilatator al pupilei', 'Dilator pupillae muscle',
             'Musculus dilator pupillae', ['dilator pupillae', 'dilatator pupilar', 'midriază'], dil_pup, depth=3)

    # Middle ear muscles anchored directly to malleus & stapes
    tens_tymp = build_tube(
        [[0.0325, 1.5735, 0.0095], [0.0410, 1.5785, 0.0018], [0.0452, 1.5812, -0.0025], [0.0478, 1.5818, -0.0038]],
        np.linspace(0.0015, 0.00055, 18), np.linspace(0.0011, 0.00045, 18), [0, 1, 0], 18, 10,
    )
    add_pair('tensor-tympani', 'Mușchiul tensor al timpanului (mușchiul ciocanului)', 'Tensor tympani muscle',
             'Musculus tensor tympani', ['tensor tympani', 'tensorul timpanului', 'mușchiul ciocanului'], tens_tymp, depth=4)

    staped = build_tube(
        [[0.0452, 1.5788, -0.0096], [0.0442, 1.5800, -0.0072], [0.0432, 1.5810, -0.0048]],
        0.00085, 0.00075, [0, 1, 0], 14, 10,
    )
    add_pair('stapedius', 'Mușchiul scăriței (stapedius)', 'Stapedius muscle',
             'Musculus stapedius', ['stapedius', 'mușchiul scăriței'], staped, depth=4)

    # --- B. Tongue, Soft Palate, Pharynx & Larynx ---
    stylogl = build_tube(
        [[0.0385, 1.5540, 0.0015], [0.0285, 1.5340, 0.0225], [0.0175, 1.5195, 0.0450], [0.0135, 1.5165, 0.0640]],
        0.0026, 0.0014, [1, 0, 0], 22, 12,
    )
    add_pair('styloglossus-muscle', 'Mușchiul stiloglos', 'Styloglossus muscle',
             'Musculus styloglossus', ['styloglossus', 'stiloglos'], stylogl, depth=3)

    palatogl = build_tube(
        [[0.0045, 1.5485, 0.0225], [0.0128, 1.5390, 0.0265], [0.0152, 1.5270, 0.0315], [0.0145, 1.5185, 0.0380]],
        0.0020, 0.0013, [1, 0, 0], 18, 10,
    )
    add_pair('palatoglossus-muscle', 'Mușchiul palatoglos', 'Palatoglossus muscle',
             'Musculus palatoglossus', ['palatoglossus', 'palatoglos', 'glosostafilin'], palatogl, depth=3)

    # Intrinsic tongue muscles inside tongue envelope x=[-0.016..0.016], y=[1.500..1.538], z=[0.023..0.077]
    sup_long_o = np.array([[-0.011, 1.525, 0.026], [0.0, 1.527, 0.026], [0.011, 1.525, 0.026]])
    sup_long_i = np.array([[-0.008, 1.518, 0.074], [0.0, 1.519, 0.076], [0.008, 1.518, 0.074]])
    sup_long = build_sheet(catmull_rom(sup_long_o, 9), catmull_rom(sup_long_i, 9), thickness=0.0022, bulge=[0.0, 0.0075, 0.0], n_v=12)
    add_midline('superior-longitudinal-muscle-of-tongue', 'Mușchiul longitudinal superior al limbii',
                'Superior longitudinal muscle of tongue', 'Musculus longitudinalis superior linguae',
                ['longitudinal superior al limbii', 'mușchii intrinseci ai limbii'], sup_long, depth=3)

    inf_long = build_tube(
        [[0.0078, 1.5095, 0.0300], [0.0088, 1.5125, 0.0500], [0.0062, 1.5145, 0.0725]],
        0.0026, 0.0018, [0, 1, 0], 18, 10,
    )
    add_pair('inferior-longitudinal-muscle-of-tongue', 'Mușchiul longitudinal inferior al limbii',
             'Inferior longitudinal muscle of tongue', 'Musculus longitudinalis inferior linguae',
             ['longitudinal inferior al limbii', 'mușchii intrinseci ai limbii'], inf_long, depth=3)

    trans_tong = merge_soups(*[
        build_tube([[-0.0125, 1.5205 - 0.0012 * k, zc], [0.0, 1.5220 - 0.0012 * k, zc], [0.0125, 1.5205 - 0.0012 * k, zc]],
                   0.0022, 0.0016, [0, 1, 0], 12, 10)
        for k, zc in enumerate((0.036, 0.046, 0.056, 0.065))
    ])
    add_midline('transverse-muscle-of-tongue', 'Mușchiul transvers al limbii',
                'Transverse muscle of tongue', 'Musculus transversus linguae',
                ['transvers al limbii', 'mușchii intrinseci ai limbii'], trans_tong, depth=3)

    vert_tong = merge_soups(*[
        build_tube([[sgn * 0.0075, 1.5135, zc], [sgn * 0.0075, 1.5255, zc]], 0.0022, 0.0015, [0, 0, 1], 10, 8)
        for sgn in (-1.0, 1.0) for zc in (0.042, 0.053, 0.064)
    ])
    add_midline('vertical-muscle-of-tongue', 'Mușchiul vertical al limbii',
                'Vertical muscle of tongue', 'Musculus verticalis linguae',
                ['vertical al limbii', 'mușchii intrinseci ai limbii'], vert_tong, depth=3)

    lev_pal = build_tube(
        [[0.0255, 1.5675, 0.0075], [0.0165, 1.5575, 0.0145], [0.0040, 1.5492, 0.0195]],
        0.0024, 0.0018, [0, 1, 0], 18, 12,
    )
    add_pair('levator-veli-palatini', 'Mușchiul ridicător al vălului palatin (peristafilin intern)',
             'Levator veli palatini muscle', 'Musculus levator veli palatini',
             ['levator veli palatini', 'ridicătorul vălului palatin', 'peristafilin intern'], lev_pal, depth=3)

    tens_pal = build_tube(
        [[0.0235, 1.5690, 0.0175], [0.0185, 1.5565, 0.0245], [0.0168, 1.5478, 0.0255], [0.0045, 1.5490, 0.0245]],
        0.0022, 0.0013, [1, 0, 0], 20, 12,
    )
    add_pair('tensor-veli-palatini', 'Mușchiul tensor al vălului palatin (peristafilin extern)',
             'Tensor veli palatini muscle', 'Musculus tensor veli palatini',
             ['tensor veli palatini', 'tensorul vălului palatin', 'peristafilin extern'], tens_pal, depth=3)

    m_uvul = merge_soups(
        build_tube([[-0.0014, 1.5505, 0.0255], [-0.0012, 1.5475, 0.0195], [-0.0010, 1.5420, 0.0156]], 0.0012, 0.0010, [1, 0, 0], 14, 10),
        build_tube([[0.0014, 1.5505, 0.0255], [0.0012, 1.5475, 0.0195], [0.0010, 1.5420, 0.0156]], 0.0012, 0.0010, [1, 0, 0], 14, 10),
    )
    add_midline('musculus-uvulae', 'Mușchiul uvulei (azigos al luetei)', 'Musculus uvulae',
                'Musculus uvulae', ['musculus uvulae', 'mușchiul luetei', 'azigos al luetei'], m_uvul, depth=3)

    salpingo = build_tube(
        [[0.0168, 1.5585, 0.0125], [0.0172, 1.5340, 0.0085], [0.0158, 1.5040, 0.0065]],
        0.0017, 0.0012, [1, 0, 0], 18, 10,
    )
    add_pair('salpingopharyngeus-muscle', 'Mușchiul salpingofaringian', 'Salpingopharyngeus muscle',
             'Musculus salpingopharyngeus', ['salpingopharyngeus', 'salpingofaringian'], salpingo, depth=3)

    vocalis = build_tube(
        [[0.0022, 1.4755, 0.0245], [0.0034, 1.4752, 0.0155], [0.0046, 1.4758, 0.0068]],
        0.0022, 0.0015, [0, 1, 0], 14, 10,
    )
    add_pair('vocalis-muscle', 'Mușchiul vocal', 'Vocalis muscle',
             'Musculus vocalis', ['vocalis', 'mușchiul coardei vocale'], vocalis, depth=3)

    # --- C. Posterior Neck & Thorax ---
    semi_cap = build_sheet(
        catmull_rom([[0.0185, 1.3250, -0.0560], [0.0245, 1.3950, -0.0490], [0.0275, 1.4750, -0.0365]], 12),
        catmull_rom([[0.0065, 1.5640, -0.0815], [0.0215, 1.5665, -0.0765], [0.0365, 1.5655, -0.0665]], 12),
        thickness=0.0075, bulge=[0.0025, 0.0, -0.0085], n_v=12,
    )
    add_pair('semispinalis-capitis-muscle', 'Mușchiul semispinal al capului (marele complex)',
             'Semispinalis capitis muscle', 'Musculus semispinalis capitis',
             ['semispinalis capitis', 'marele complex', 'semispinal al capului'], semi_cap, depth=2, tuck_skin=True)

    intertr_cerv = merge_soups(*[
        build_tube([[0.0235, y0, -0.0230 - 0.0018 * k], [0.0245, y0 + 0.0165, -0.0220 - 0.0018 * k]],
                   0.0021, 0.0015, [0, 0, 1], 10, 8)
        for k, y0 in enumerate((1.442, 1.460, 1.478, 1.496, 1.514))
    ])
    add_pair('intertransversarii-cervicis-muscles', 'Mușchii intertransversari cervicali',
             'Intertransversarii cervicis muscles', 'Musculi intertransversarii cervicis',
             ['intertransversarii cervicis', 'intertransversari cervicali'], intertr_cerv, depth=3)

    subcost = merge_soups(*[
        build_tube(
            [[0.046 + 0.004 * k, 1.245 - 0.036 * k, -0.076 + 0.003 * k],
             [0.068 + 0.004 * k, 1.195 - 0.036 * k, -0.072 + 0.004 * k]],
            0.0038, 0.0014, [0, 0, 1], 12, 10,
        )
        for k in range(4)
    ])
    add_pair('subcostales-muscles', 'Mușchii subcostali', 'Subcostales muscles',
             'Musculi subcostales', ['subcostales', 'subcostali'], subcost, depth=3)

    # --- D. Posterior Abdomen, Male Spermatic Cord & Perineum ---
    psoas_min = merge_soups(
        build_tube([[0.0240, 1.1420, -0.0040], [0.0315, 1.0750, 0.0085], [0.0385, 1.0050, 0.0185]],
                   0.0062, 0.0038, [0, 0, 1], 16, 12, taper_ends=(0.25, 0.35)),
        build_tube([[0.0375, 1.0150, 0.0178], [0.0455, 0.9350, 0.0245], [0.0535, 0.8580, 0.0265]],
                   0.0030, 0.0012, [0, 0, 1], 16, 10, taper_ends=(0.15, 0.15)),
    )
    add_pair('psoas-minor-muscle', 'Mușchiul psoas mic', 'Psoas minor muscle',
             'Musculus psoas minor', ['psoas minor', 'psoas mic'], psoas_min, depth=3)

    crem = merge_soups(
        build_tube([[0.0395, 0.8520, 0.0540], [0.0285, 0.8050, 0.0620], [0.0225, 0.7600, 0.0600], [0.0215, 0.7300, 0.0565]],
                   0.0042, 0.0018, [1, 0, 0], 18, 12),
        build_tube([[0.0215, 0.7300, 0.0565], [0.0135, 0.7520, 0.0555], [0.0165, 0.8020, 0.0575], [0.0185, 0.8420, 0.0485]],
                   0.0034, 0.0016, [1, 0, 0], 18, 12),
    )
    add_pair('cremaster-muscle', 'Mușchiul cremaster', 'Cremaster muscle',
             'Musculus cremaster', ['cremaster', 'mușchi cremaster', 'reflex cremasterian'], crem, depth=2, tuck_skin=True)

    # Male perineal muscles (female already models these directly on the female vulva/pelvis)
    bulbo_l = build_tube(
        [[0.0045, 0.7960, -0.0240], [0.0088, 0.7840, 0.0020], [0.0072, 0.7880, 0.0310]],
        0.0058, 0.0028, [1, 0, 0], 18, 12,
    )
    bulbo = merge_soups(bulbo_l, mirror_x(bulbo_l))
    add_midline('bulbospongiosus-muscle', 'Mușchiul bulbospongios', 'Bulbospongiosus muscle',
                'Musculus bulbospongiosus', ['bulbospongiosus', 'bulbocavernos', 'bulbospongios'], bulbo, depth=2, tuck_skin=True)

    ischio_cav = build_tube(
        [[0.0285, 0.7860, -0.0220], [0.0210, 0.7960, 0.0020], [0.0115, 0.8065, 0.0255]],
        0.0048, 0.0026, [1, 0, 0], 18, 12,
    )
    add_pair('ischiocavernosus-muscle', 'Mușchiul ischiocavernos', 'Ischiocavernosus muscle',
             'Musculus ischiocavernosus', ['ischiocavernosus', 'ischiocavernos'], ischio_cav, depth=2, tuck_skin=True)

    sup_tr_per = build_tube(
        [[0.0325, 0.7935, -0.0315], [0.0170, 0.7965, -0.0310], [0.0035, 0.7995, -0.0305]],
        0.0036, 0.0018, [0, 0, 1], 14, 10,
    )
    add_pair('superficial-transverse-perineal-muscle', 'Mușchiul transvers superficial al perineului',
             'Superficial transverse perineal muscle', 'Musculus transversus perinei superficialis',
             ['transvers superficial al perineului', 'superficial transverse perineal'], sup_tr_per, depth=2, tuck_skin=True)

    per_body = build_tube(
        [[0.0, 0.7965, -0.0345], [0.0, 0.8005, -0.0305], [0.0, 0.8045, -0.0265]],
        0.0052, 0.0048, [1, 0, 0], 10, 12, taper_ends=(0.45, 0.45),
    )
    add_midline('perineal-body', 'Centrul tendinos al perineului (corpul perineal)', 'Perineal body',
                'Corpus perineale', ['perineal body', 'corp perineal', 'centru tendinos al perineului'], per_body, depth=2)

    deep_tr_per = build_sheet(
        catmull_rom([[0.0165, 0.8065, -0.0040], [0.0295, 0.8035, -0.0285]], 7),
        catmull_rom([[0.0025, 0.8075, -0.0060], [0.0030, 0.8055, -0.0305]], 7),
        thickness=0.0032, bulge=[0.0, 0.0, 0.0], n_v=7,
    )
    add_pair('deep-transverse-perineal-muscle', 'Mușchiul transvers profund al perineului',
             'Deep transverse perineal muscle', 'Musculus transversus perinei profundus',
             ['transvers profund al perineului', 'diafragma urogenitală'], deep_tr_per, depth=3)

    th_u = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    u_ring = np.column_stack([0.0055 * np.cos(th_u), np.full_like(th_u, 0.8055), -0.0155 + 0.0055 * np.sin(th_u)])
    ext_u_sph = build_tube(u_ring, 0.0032, 0.0022, [0, 1, 0], 22, 10, closed_loop=True)
    add_midline('external-urethral-sphincter', 'Mușchiul sfincter extern al uretrei', 'External urethral sphincter',
                'Musculus sphincter urethrae externus', ['sfincter uretral extern', 'rabdosfincter uretral'], ext_u_sph, depth=3)

    puborect = build_tube(
        [[0.0125, 0.8280, 0.0125], [0.0165, 0.8215, -0.0250], [0.0135, 0.8185, -0.0550], [0.0005, 0.8180, -0.0675]],
        0.0048, 0.0028, [0, 1, 0], 20, 12, taper_ends=(0.25, 0.05),
    )
    add_pair('puborectalis-muscle', 'Mușchiul puborectal', 'Puborectalis muscle',
             'Musculus puborectalis', ['puborectalis', 'puborectal', 'chinga puborectală'], puborect, depth=2)

    # --- E. Upper & Lower Limbs ---
    palm_brev = merge_soups(*[
        build_tube([[0.2330, y0, 0.0435], [0.2385, y0, 0.0395], [0.2435, y0 - 0.001, 0.0335]],
                   0.0024, 0.0011, [0, 1, 0], 12, 8)
        for y0 in (0.812, 0.818, 0.824)
    ])
    add_pair('palmaris-brevis-muscle', 'Mușchiul palmar scurt', 'Palmaris brevis muscle',
             'Musculus palmaris brevis', ['palmaris brevis', 'palmar scurt', 'cutanat palmar'], palm_brev, depth=1, tuck_skin=True)

    art_cub = build_sheet(
        catmull_rom([[0.2115, 1.1380, -0.0410], [0.2245, 1.1380, -0.0395]], 6),
        catmull_rom([[0.2135, 1.1060, -0.0465], [0.2265, 1.1060, -0.0450]], 6),
        thickness=0.0024, bulge=[0.0, 0.0, -0.0015], n_v=8,
    )
    add_pair('articularis-cubiti-muscle', 'Mușchiul articular al cotului (subanconeu)',
             'Articularis cubiti muscle', 'Musculus articularis cubiti',
             ['articularis cubiti', 'subanconeu', 'articular al cotului'], art_cub, depth=3)

    art_gen = merge_soups(
        build_tube([[0.0825, 0.5280, 0.0075], [0.0820, 0.4960, 0.0105], [0.0815, 0.4660, 0.0125]],
                   0.0048, 0.0018, [1, 0, 0], 14, 10),
        build_tube([[0.0925, 0.5280, 0.0070], [0.0910, 0.4960, 0.0102], [0.0895, 0.4660, 0.0122]],
                   0.0048, 0.0018, [1, 0, 0], 14, 10),
    )
    add_pair('articularis-genus-muscle', 'Mușchiul articular al genunchiului (subcrural)',
             'Articularis genus muscle', 'Musculus articularis genus',
             ['articularis genus', 'subcrural', 'articular al genunchiului'], art_gen, depth=3)

    return {'corrugator-supercilii-l': corr_l, 'corrugator-supercilii-r': corr_r}, new_entries


def main():
    mc = json.loads((ASSETS / 'catalog.json').read_text(encoding='utf8'))
    pos = np.frombuffer((ASSETS / 'positions.bin').read_bytes(), dtype=np.float32).reshape(-1, 3)
    nrm = np.frombuffer((ASSETS / 'normals.bin').read_bytes(), dtype=np.int8).reshape(-1, 3)
    desc = json.loads((ASSETS / 'descriptions.json').read_text(encoding='utf8'))

    # 1. Strip any previous 'Modelat' structures/groups so re-runs are 100% idempotent
    kept_structures = [
        s for s in mc['structures']
        if s.get('source') != 'Modelat' and s['id'] not in ('corrugator-supercilii', 'masseter-muscle', 'levator-ani')
    ]
    mc['structures'] = kept_structures

    # 2. Apply Romanian translations & aliases to all existing muscles
    translated_count = 0
    for s in mc['structures']:
        if s['category'] != 'muscle':
            continue
        bid = re.sub(r'-(l|r)$', '', s['id'])
        if bid in MUSCLE_TRANSLATIONS:
            ro_name, lat, extra_aliases = MUSCLE_TRANSLATIONS[bid]
            old_name = s['name']
            s['name'] = ro_name
            if not s.get('latin'):
                s['latin'] = lat
            cur_aliases = list(s.get('aliases') or [])
            for al in [old_name, s.get('english'), lat] + extra_aliases:
                if al and al.lower() != ro_name.lower() and al.lower() not in {x.lower() for x in cur_aliases}:
                    cur_aliases.append(al)
            s['aliases'] = cur_aliases
            translated_count += 1

    # 3. Build upgraded corrugator & all missing muscles
    replacements, new_entries = build_all_muscles(mc, pos, nrm)

    # 4. Repack positions.bin & normals.bin contiguously in exact start order
    physical = [s for s in mc['structures'] if s.get('count', 0) > 0]
    groups = [s for s in mc['structures'] if s.get('count', 0) == 0]
    physical.sort(key=lambda r: r['start'])

    pos_chunks: list[np.ndarray] = []
    nrm_chunks: list[np.ndarray] = []
    cursor = 0
    for s in physical:
        if s['id'] in replacements:
            vp, vn = replacements[s['id']]
        else:
            vp = pos[s['start']:s['start'] + s['count']]
            vn = nrm[s['start']:s['start'] + s['count']]
        s['start'] = cursor
        s['count'] = int(len(vp))
        cursor += int(len(vp))
        pos_chunks.append(vp)
        nrm_chunks.append(vn)

    for row, (vp, vn) in new_entries:
        row['start'] = cursor
        row['count'] = int(len(vp))
        cursor += int(len(vp))
        pos_chunks.append(vp)
        nrm_chunks.append(vn)
        physical.append(row)

    # 5. Add convenient bilateral/composite muscle groups
    phys_ids = {s['id'] for s in physical}
    extra_groups = [
        {
            'id': 'corrugator-supercilii',
            'name': 'Mușchiul corugator al sprâncenei (sprâncenos)',
            'english': 'Corrugator supercilii muscle',
            'latin': 'Musculus corrugator supercilii',
            'category': 'muscle',
            'depth': 1,
            'start': 0,
            'count': 0,
            'source': 'Modelat',
            'descriptionId': 'corrugator-supercilii',
            'aliases': ['corugator', 'corrugator supercilii', 'sprâncenos', 'mușchiul corugator', 'mușchiul sprâncenos'],
            'members': [x for x in ('corrugator-supercilii-l', 'corrugator-supercilii-r') if x in phys_ids],
        },
        {
            'id': 'masseter-muscle',
            'name': 'Mușchiul maseter',
            'english': 'Masseter muscle',
            'latin': 'Musculus masseter',
            'category': 'muscle',
            'depth': 1,
            'start': 0,
            'count': 0,
            'source': 'Modelat',
            'descriptionId': 'masseter-muscle',
            'aliases': ['maseter', 'masseter', 'mușchiul maseter'],
            'members': [x for x in ('superficial-part-of-masseter-l', 'deep-part-of-masseter-l', 'superficial-part-of-masseter-r', 'deep-part-of-masseter-r') if x in phys_ids],
        },
        {
            'id': 'levator-ani',
            'name': 'Mușchiul ridicător al anusului (levator ani)',
            'english': 'Levator ani',
            'latin': 'Musculus levator ani',
            'category': 'muscle',
            'depth': 2,
            'start': 0,
            'count': 0,
            'source': 'Modelat',
            'aliases': ['levator ani', 'ridicător anal', 'diafragma pelvină'],
            'members': [x for x in ('pubococcygeus-muscle-l', 'pubococcygeus-muscle-r', 'iliococcygeus-muscle-l', 'iliococcygeus-muscle-r', 'puborectalis-muscle-l', 'puborectalis-muscle-r') if x in phys_ids],
        },
    ]
    for g in extra_groups:
        if len(g['members']) >= 2:
            g['start'] = cursor
            groups.append(g)

    all_pos = np.vstack(pos_chunks).astype('<f4')
    all_nrm = np.vstack(nrm_chunks).astype('i1')
    mc['bounds'] = {
        'min': [round(float(x), 6) for x in all_pos.min(axis=0)],
        'max': [round(float(x), 6) for x in all_pos.max(axis=0)],
    }
    mc['structures'] = physical + groups

    # 6. Update descriptions.json (both base IDs, -l/-r IDs, and byEnglish)
    items = desc['items']
    by_eng = desc.setdefault('byEnglish', {})
    # Also update existing corrugator-supercilii-l/r text to feature "corugator al sprâncenei" prominently
    items['corrugator-supercilii-l'] = NEW_DESCRIPTIONS['corrugator-supercilii']
    items['corrugator-supercilii-r'] = NEW_DESCRIPTIONS['corrugator-supercilii']
    for key, val in NEW_DESCRIPTIONS.items():
        items[key] = val
        items[f'{key}-l'] = val
        items[f'{key}-r'] = val
    for row, _ in new_entries:
        by_eng[row['english'].lower()] = NEW_DESCRIPTIONS[row['descriptionId']]

    (ASSETS / 'positions.bin').write_bytes(all_pos.tobytes())
    (ASSETS / 'normals.bin').write_bytes(all_nrm.tobytes())
    (ASSETS / 'catalog.json').write_text(json.dumps(mc, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    (ASSETS / 'descriptions.json').write_text(json.dumps(desc, ensure_ascii=False, indent=2), encoding='utf8')

    print(f'Translated {translated_count} existing muscle entries.')
    print(f'Added {len(new_entries)} procedural muscle meshes ({sum(len(v)//3 for _, (v, _) in new_entries)} tris) + {len(extra_groups)} groups.')
    print(f'Male positions.bin: {all_pos.nbytes / 1e6:.2f} MB ({len(all_pos):,} verts).')


if __name__ == '__main__':
    main()
