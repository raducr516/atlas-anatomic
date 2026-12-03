#!/usr/bin/env python3
"""Precompute exact 3D osteological landmark zones (`assets/bone-landmarks.json`)
for both male (`m`) and female (`f`) bodies across all skull and postcranial bones.

Each landmark entry maps `norm_key` -> list of 1..2 spheres `[cx, cy, cz, r, nx, ny, nz]`
rounded to 4 decimals, snapped directly onto the actual 3D cortical surface triangles of
that bone with surface-normal filtering so ectocranial, endocranial, orbital, costal, and
dorsal faces never bleed through thin bones.
"""

from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


def normalize_ro(text: str) -> str:
    s = unicodedata.normalize('NFD', text or '')
    s = ''.join(ch for ch in s if unicodedata.category(ch) != 'Mn')
    return re.sub(r'\s+', ' ', s.lower()).strip()


def split_top_level(text: str) -> list[str]:
    """Split by ',' or ';' only at parenthesis depth 0."""
    out, buf, depth = [], [], 0
    for ch in (text or ''):
        if ch == '(':
            depth += 1
            buf.append(ch)
        elif ch == ')':
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ',;' and depth == 0:
            item = ''.join(buf).strip()
            if item:
                out.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = ''.join(buf).strip()
    if tail:
        out.append(tail)
    return out


def landmark_key(raw_item: str) -> str:
    """Canonical normalized key (strips parenthetical glosses and em-dash synonyms)."""
    s = re.sub(r'\([^)]*\)', ' ', raw_item)
    s = s.split('—')[0].split('–')[0]
    return normalize_ro(s)


# Curated rules keyed by canonical bone family -> list of (regex_on_norm_key, spec_dict)
# Coordinates (u_lat, u_sup, u_ant) in [0..1]:
#   u_lat: 0 = midline/medial, 1 = lateral
#   u_sup: 0 = inferior/distal, 1 = superior/proximal
#   u_ant: 0 = posterior/dorsal, 1 = anterior/ventral
# Normal [nl, ns, na]: nl>0 lateral, ns>0 superior, na>0 anterior ([0,0,0] = any face)
CURATED_RULES: dict[str, list[tuple[str, dict]]] = {
    'frontal-bone': [
        (r'supraorbitar', {'u': (0.38, 0.15, 0.90), 'r': 0.008, 'n': (0.15, -0.25, 0.95), 'paired': True}),
        (r'incizura.*frontala|gaura frontala', {'anchor': 'supratrochlear-artery', 'u': (0.23, 0.16, 0.94), 'r': 0.007, 'n': (0.10, -0.20, 0.97), 'paired': True}),
        (r'gaura oarba|foramen caecum', {'u': (0.0, 0.12, 0.74), 'r': 0.007, 'n': (0.0, 0.45, -0.89)}),
        (r'etmoidala anterioara', {'anchor': 'anterior-ethmoidal-artery', 'u': (0.18, 0.08, 0.66), 'r': 0.007, 'n': (0.75, -0.55, 0.15), 'paired': True}),
        (r'etmoidala posterioara', {'anchor': 'posterior-ethmoidal-artery', 'u': (0.20, 0.08, 0.46), 'r': 0.007, 'n': (0.75, -0.55, -0.10), 'paired': True}),
        (r'apertura sinusului|frontonazal', {'u': (0.12, 0.09, 0.78), 'r': 0.008, 'n': (0.2, -0.85, 0.4), 'paired': True}),
        (r'glabela', {'u': (0.0, 0.22, 0.99), 'r': 0.011, 'n': (0.0, 0.05, 1.0)}),
        (r'metopic|suturii frontale', {'anchor': 'frontal-suture', 'u': (0.0, 0.28, 0.98), 'r': 0.010, 'n': (0.0, 0.15, 0.98)}),
        (r'supraciliar|sprancenoas', {'anchor': 'corrugator-supercilii', 'u': (0.34, 0.22, 0.95), 'r': 0.012, 'n': (0.25, 0.08, 0.96), 'paired': True}),
        (r'eminentele|tuberozitatile frontale', {'u': (0.45, 0.50, 0.88), 'r': 0.015, 'n': (0.35, 0.28, 0.89), 'paired': True}),
        (r'solzul frontal', {'u': (0.0, 0.62, 0.82), 'r': 0.022, 'n': (0.0, 0.45, 0.89)}),
        (r'marginea supraorbitara', {'u': (0.50, 0.16, 0.88), 'r': 0.012, 'n': (0.25, -0.35, 0.90), 'paired': True}),
        (r'procesul zigomatic', {'anchor': 'frontozygomatic-suture', 'u': (0.94, 0.12, 0.72), 'r': 0.010, 'n': (0.80, -0.15, 0.58), 'paired': True}),
        (r'linia temporala', {'u': (0.92, 0.36, 0.62), 'r': 0.013, 'n': (0.92, 0.20, 0.32), 'paired': True}),
        (r'fata temporala', {'u': (0.96, 0.28, 0.52), 'r': 0.014, 'n': (0.96, 0.05, 0.20), 'paired': True}),
        (r'partea nazala|marginea nazala|spina nazala', {'anchor': 'frontonasal-suture', 'u': (0.0, 0.10, 0.96), 'r': 0.009, 'n': (0.0, -0.35, 0.93)}),
        (r'partile orbitale', {'u': (0.45, 0.08, 0.58), 'r': 0.015, 'n': (0.0, -0.95, 0.15), 'paired': True}),
        (r'fosa glandei lacrimale', {'u': (0.72, 0.13, 0.72), 'r': 0.010, 'n': (-0.25, -0.92, 0.20), 'paired': True}),
        (r'foseta trohleara|spina trohleara', {'u': (0.25, 0.14, 0.80), 'r': 0.008, 'n': (0.35, -0.90, 0.22), 'paired': True}),
        (r'incizura etmoidala|semicelulele', {'anchor': 'ethmoid-bone', 'u': (0.14, 0.06, 0.58), 'r': 0.012, 'n': (0.0, -0.95, 0.0)}),
        (r'santul etmoidal anterior', {'u': (0.18, 0.08, 0.66), 'r': 0.007, 'n': (0.5, -0.85, 0.0), 'paired': True}),
        (r'santul etmoidal posterior', {'u': (0.20, 0.08, 0.46), 'r': 0.007, 'n': (0.5, -0.85, 0.0), 'paired': True}),
        (r'creasta frontala', {'u': (0.0, 0.30, 0.80), 'r': 0.011, 'n': (0.0, 0.05, -1.0)}),
        (r'sagital superior|pacchioni', {'u': (0.0, 0.78, 0.46), 'r': 0.014, 'n': (0.0, -0.65, -0.75)}),
        (r'arteriale meningee', {'u': (0.75, 0.48, 0.36), 'r': 0.014, 'n': (-0.85, -0.25, -0.45), 'paired': True}),
        (r'impresiunile digitiforme|eminentele mamilare', {'u': (0.45, 0.11, 0.56), 'r': 0.014, 'n': (0.0, 0.95, -0.20), 'paired': True}),
        (r'sinusurile frontale|septul intersinusal', {'u': (0.16, 0.20, 0.90), 'r': 0.013, 'n': (0.0, 0.0, 1.0), 'paired': True}),
    ],
    'parietal-bone': [
        (r'eminenta|tuberozitatea parietala', {'u': (0.86, 0.56, 0.46), 'r': 0.018, 'n': (0.90, 0.42, 0.0)}),
        (r'temporala superioara', {'u': (0.86, 0.36, 0.55), 'r': 0.015, 'n': (0.92, 0.35, 0.10)}),
        (r'temporala inferioara', {'u': (0.90, 0.28, 0.55), 'r': 0.015, 'n': (0.95, 0.25, 0.10)}),
        (r'fosa parietala', {'u': (0.75, 0.55, 0.48), 'r': 0.018, 'n': (-0.85, -0.45, 0.0)}),
        (r'sagital superior|pacchioni', {'u': (0.12, 0.92, 0.52), 'r': 0.014, 'n': (-0.20, -0.95, 0.0)}),
        (r'frunza de smochin|arteriale', {'u': (0.78, 0.42, 0.65), 'r': 0.016, 'n': (-0.90, -0.25, -0.25)}),
        (r'sinusului sigmoidian', {'u': (0.82, 0.08, 0.20), 'r': 0.011, 'n': (-0.80, 0.30, 0.40)}),
        (r'unghiul frontal|bregma', {'u': (0.10, 0.95, 0.92), 'r': 0.012, 'n': (0.15, 0.95, 0.20)}),
        (r'unghiul sfenoidal|pterion', {'anchor': 'sphenoparietal-suture', 'u': (0.92, 0.18, 0.92), 'r': 0.011, 'n': (0.95, 0.10, 0.25)}),
        (r'unghiul occipital|lambda', {'u': (0.10, 0.62, 0.06), 'r': 0.012, 'n': (0.15, 0.60, -0.78)}),
        (r'unghiul mastoidian|asterion', {'anchor': 'parietomastoid-suture', 'u': (0.85, 0.06, 0.18), 'r': 0.011, 'n': (0.85, -0.10, -0.50)}),
        (r'gaura parietala|obelion', {'u': (0.16, 0.80, 0.24), 'r': 0.010, 'n': (0.25, 0.82, -0.50)}),
    ],
    'occipital-bone': [
        (r'gaura occipitala mare|foramen magnum', {'u': (0.28, 0.10, 0.66), 'r': 0.015, 'n': (0.0, -0.95, 0.10)}),
        (r'canalul hipoglosului', {'anchor': 'hypoglossal-nerve-xii', 'u': (0.32, 0.12, 0.76), 'r': 0.008, 'n': (0.55, -0.65, 0.45), 'paired': True}),
        (r'canalul condilian|fosa condiliana', {'u': (0.34, 0.10, 0.58), 'r': 0.008, 'n': (0.30, -0.80, -0.50), 'paired': True}),
        (r'gaura jugulara|incizura jugulara|procesul jugular|tuberculul jugular', {'u': (0.52, 0.16, 0.74), 'r': 0.010, 'n': (0.65, -0.45, 0.45), 'paired': True}),
        (r'partea bazilara|tuberculul faringian|foseta naviculara', {'u': (0.0, 0.24, 0.94), 'r': 0.011, 'n': (0.0, -0.80, 0.55)}),
        (r'clivusul|pietros inferior', {'u': (0.0, 0.30, 0.90), 'r': 0.012, 'n': (0.0, 0.75, 0.65)}),
        (r'condilii occipitali|partile laterale', {'u': (0.30, 0.06, 0.72), 'r': 0.011, 'n': (0.25, -0.95, 0.15), 'paired': True}),
        (r'protuberanta occipitala externa|inion', {'u': (0.0, 0.42, 0.05), 'r': 0.012, 'n': (0.0, -0.15, -0.98)}),
        (r'creasta occipitala externa', {'u': (0.0, 0.24, 0.18), 'r': 0.012, 'n': (0.0, -0.55, -0.82)}),
        (r'nucala suprema', {'u': (0.35, 0.54, 0.08), 'r': 0.012, 'n': (0.25, 0.10, -0.96), 'paired': True}),
        (r'nucala superioara', {'u': (0.42, 0.42, 0.10), 'r': 0.013, 'n': (0.30, -0.20, -0.93), 'paired': True}),
        (r'nucala inferioara|planul nucal', {'u': (0.42, 0.24, 0.22), 'r': 0.014, 'n': (0.30, -0.55, -0.78), 'paired': True}),
        (r'solzul occipitalului|planul occipital', {'u': (0.0, 0.68, 0.08), 'r': 0.018, 'n': (0.0, 0.35, -0.93)}),
        (r'eminenta cruciforma|protuberanta occipitala interna', {'u': (0.0, 0.44, 0.12), 'r': 0.013, 'n': (0.0, 0.25, 0.96)}),
        (r'creasta occipitala interna', {'u': (0.0, 0.26, 0.24), 'r': 0.011, 'n': (0.0, 0.45, 0.89)}),
        (r'sinusului transvers', {'u': (0.52, 0.44, 0.16), 'r': 0.013, 'n': (-0.30, 0.20, 0.92), 'paired': True}),
        (r'sinusului sagital', {'u': (0.0, 0.72, 0.12), 'r': 0.013, 'n': (0.0, -0.15, 0.98)}),
        (r'sinusului sigmoidian', {'u': (0.62, 0.22, 0.62), 'r': 0.010, 'n': (-0.50, 0.60, 0.55), 'paired': True}),
        (r'fosele cerebrale', {'u': (0.38, 0.66, 0.14), 'r': 0.015, 'n': (-0.25, -0.10, 0.96), 'paired': True}),
        (r'fosele cerebeloase', {'u': (0.42, 0.26, 0.26), 'r': 0.015, 'n': (-0.25, 0.55, 0.80), 'paired': True}),
    ],
    'sphenoid-bone': [
        (r'canalul optic', {'anchor': 'optic-nerve-ii', 'u': (0.20, 0.72, 0.68), 'r': 0.007, 'n': (0.20, 0.65, -0.70), 'paired': True}),
        (r'fisura orbitala superioara', {'u': (0.38, 0.66, 0.68), 'r': 0.009, 'n': (0.25, 0.15, 0.95), 'paired': True}),
        (r'gaura rotunda|foramen rotundum', {'anchor': 'maxillary-nerve', 'u': (0.34, 0.48, 0.68), 'r': 0.007, 'n': (0.20, 0.55, 0.78), 'paired': True}),
        (r'gaura ovala|foramen ovale', {'anchor': 'anterior-division-of-mandibular-nerve', 'u': (0.46, 0.36, 0.40), 'r': 0.008, 'n': (0.20, -0.85, 0.40), 'paired': True}),
        (r'gaura spinoasa|foramen spinosum|spina sfenoidului', {'anchor': 'middle-meningeal-artery', 'u': (0.58, 0.32, 0.30), 'r': 0.007, 'n': (0.30, -0.85, 0.35), 'paired': True}),
        (r'canalul pterigoidian|vidian|palatovaginal|vomerovaginal', {'u': (0.22, 0.34, 0.58), 'r': 0.007, 'n': (0.15, -0.50, 0.85), 'paired': True}),
        (r'vesalius|arnold', {'u': (0.40, 0.36, 0.46), 'r': 0.006, 'n': (0.10, 0.85, 0.45), 'paired': True}),
        (r'saua turceasca|fosa hipofizara|tuberculul seii', {'anchor': 'adenohypophysis', 'u': (0.0, 0.66, 0.48), 'r': 0.010, 'n': (0.0, 0.98, 0.15)}),
        (r'jugul sfenoidal|limbul sfenoidal|prechiasmatic', {'u': (0.0, 0.74, 0.72), 'r': 0.010, 'n': (0.0, 0.98, 0.15)}),
        (r'dorsum sellae|lama patrulatera|clinoide posterioare|clinoide mijlocii', {'u': (0.12, 0.68, 0.34), 'r': 0.009, 'n': (0.0, 0.85, -0.50), 'paired': True}),
        (r'santul carotic|lingula sfenoidala', {'anchor': 'internal-carotid-artery', 'u': (0.22, 0.56, 0.44), 'r': 0.009, 'n': (0.65, 0.70, 0.10), 'paired': True}),
        (r'corpul sfenoidului|sinusul sfenoidal|apertura sinusului|creasta sfenoidala|ciocul|rostrum|cornetele sfenoidale', {'u': (0.0, 0.54, 0.74), 'r': 0.012, 'n': (0.0, -0.25, 0.96)}),
        (r'aripile mici|ingrassia|clinoide anterioare', {'u': (0.36, 0.76, 0.68), 'r': 0.012, 'n': (0.15, 0.95, -0.25), 'paired': True}),
        (r'aripile mari', {'u': (0.76, 0.58, 0.62), 'r': 0.015, 'n': (0.85, 0.25, 0.45), 'paired': True}),
        (r'creasta infratemporala|tuberculul sfenoidal', {'u': (0.72, 0.42, 0.64), 'r': 0.011, 'n': (0.65, -0.72, 0.20), 'paired': True}),
        (r'procesele pterigoide|lama mediala|lama laterala|fosa pterigoida|fosa scafoida|hamulus|incizura pterigoida|procesul vaginal', {'u': (0.28, 0.14, 0.56), 'r': 0.012, 'n': (0.35, -0.65, -0.65), 'paired': True}),
    ],
    'temporal-bone': [
        (r'acustic extern|partea timpanica|santul timpanic|suprameatic', {'u': (0.74, 0.34, 0.48), 'r': 0.009, 'n': (0.95, -0.20, 0.15)}),
        (r'acustic intern|subarcuata|apeductului vestibulului', {'anchor': 'facial-nerve-vii', 'u': (0.28, 0.42, 0.42), 'r': 0.008, 'n': (-0.65, 0.35, -0.65)}),
        (r'stilomastoidiana', {'u': (0.58, 0.18, 0.44), 'r': 0.007, 'n': (0.25, -0.92, -0.25)}),
        (r'canalul carotic', {'anchor': 'internal-carotid-artery', 'u': (0.32, 0.26, 0.62), 'r': 0.009, 'n': (-0.30, -0.88, 0.30)}),
        (r'canalul facialului|pietros mare|pietros mic|tegmen tympani|eminenta arcuata', {'u': (0.42, 0.48, 0.56), 'r': 0.010, 'n': (-0.25, 0.90, 0.35)}),
        (r'musculotubar|glaser|pietrotimpanica', {'u': (0.46, 0.32, 0.68), 'r': 0.008, 'n': (0.20, -0.85, 0.48)}),
        (r'timpanomastoidiana|jacobson|cohleei|fosa jugulara|foseta pietroasa|gaura jugulara', {'u': (0.42, 0.22, 0.46), 'r': 0.009, 'n': (-0.20, -0.92, -0.25)}),
        (r'gaura rupta|foramen lacerum|impresiunea trigeminala|gasser', {'u': (0.14, 0.36, 0.72), 'r': 0.009, 'n': (-0.55, 0.75, 0.35)}),
        (r'gaura mastoidiana', {'anchor': 'occipitomastoid-suture', 'u': (0.68, 0.32, 0.14), 'r': 0.008, 'n': (0.70, -0.30, -0.65)}),
        (r'solzul temporalului|arterei temporale medii', {'u': (0.88, 0.76, 0.68), 'r': 0.016, 'n': (0.96, 0.20, 0.15)}),
        (r'procesul zigomatic', {'anchor': 'temporozygomatic-suture', 'u': (0.96, 0.44, 0.94), 'r': 0.010, 'n': (0.95, 0.10, 0.28)}),
        (r'creasta supramastoidiana|incizura parietala', {'u': (0.88, 0.50, 0.36), 'r': 0.011, 'n': (0.95, 0.20, -0.15)}),
        (r'tuberculul articular|fosa mandibulara|glenoida', {'u': (0.78, 0.38, 0.66), 'r': 0.010, 'n': (0.35, -0.90, 0.20)}),
        (r'procesul mastoidian|antrul|celulele mastoidiene', {'u': (0.76, 0.14, 0.28), 'r': 0.012, 'n': (0.80, -0.50, -0.30)}),
        (r'incizura mastoidiana|digastrica|arterei occipitale', {'u': (0.66, 0.12, 0.26), 'r': 0.010, 'n': (-0.20, -0.92, -0.30)}),
        (r'sinusului sigmoidian', {'u': (0.62, 0.36, 0.22), 'r': 0.011, 'n': (-0.80, 0.35, 0.45)}),
        (r'stanca temporalului|pietros superior', {'u': (0.36, 0.44, 0.56), 'r': 0.014, 'n': (-0.45, 0.85, 0.25)}),
        (r'procesul stiloid|vagina', {'u': (0.54, 0.06, 0.52), 'r': 0.009, 'n': (0.50, -0.70, 0.50)}),
    ],
    'ethmoid-bone': [
        (r'lama ciuruita|orificiile lamei ciuruite|fanta etmoidala', {'u': (0.22, 0.84, 0.55), 'r': 0.009, 'n': (0.0, 0.98, 0.10), 'paired': True}),
        (r'crista galli', {'u': (0.0, 0.96, 0.68), 'r': 0.008, 'n': (0.0, 0.90, 0.35)}),
        (r'lama perpendiculara', {'u': (0.0, 0.35, 0.65), 'r': 0.012, 'n': (0.0, 0.0, 0.0)}),
        (r'lama orbitala|papyracea|labirinturile|celulele etmoidale', {'u': (0.90, 0.58, 0.55), 'r': 0.012, 'n': (0.95, 0.10, 0.20), 'paired': True}),
        (r'etmoidala anterioara', {'anchor': 'anterior-ethmoidal-artery', 'u': (0.78, 0.82, 0.68), 'r': 0.007, 'n': (0.80, 0.55, 0.15), 'paired': True}),
        (r'etmoidala posterioara', {'anchor': 'posterior-ethmoidal-artery', 'u': (0.82, 0.80, 0.32), 'r': 0.007, 'n': (0.80, 0.55, -0.15), 'paired': True}),
        (r'cornetul.*superior|suprem|meatul nazal superior', {'u': (0.48, 0.55, 0.38), 'r': 0.009, 'n': (-0.85, -0.35, 0.0), 'paired': True}),
        (r'cornetul.*mijlociu|bula etmoidala|uncinat|semilunar|infundibul|orificiile celulelor', {'u': (0.55, 0.28, 0.52), 'r': 0.011, 'n': (-0.80, -0.50, 0.15), 'paired': True}),
    ],
    'maxilla': [
        (r'gaura infraorbitala|santul.*infraorbital|marginea infraorbitala', {'u': (0.46, 0.64, 0.76), 'r': 0.008, 'n': (0.25, 0.05, 0.96)}),
        (r'fosa canina|eminenta canina|foseta incisiva|jugale', {'u': (0.36, 0.42, 0.86), 'r': 0.011, 'n': (0.35, -0.05, 0.93)}),
        (r'incizura nazala|spina nazala anterioara', {'u': (0.06, 0.36, 0.96), 'r': 0.008, 'n': (0.05, 0.10, 0.99)}),
        (r'fata orbitala|fisura orbitala inferioara', {'u': (0.52, 0.72, 0.54), 'r': 0.012, 'n': (0.15, 0.95, 0.20)}),
        (r'tuberozitatea maxilei|infratemporala|alveolare supero-posterioare', {'u': (0.62, 0.36, 0.16), 'r': 0.011, 'n': (0.55, -0.15, -0.82)}),
        (r'procesul frontal|creasta lacrimala', {'anchor': 'frontomaxillary-suture', 'u': (0.18, 0.94, 0.76), 'r': 0.009, 'n': (0.45, 0.20, 0.87)}),
        (r'procesul zigomatic|zigomatico-alveolara', {'anchor': 'zygomaticomaxillary-suture', 'u': (0.92, 0.56, 0.56), 'r': 0.011, 'n': (0.85, -0.20, 0.48)}),
        (r'procesul alveolar|alveolele', {'u': (0.42, 0.10, 0.70), 'r': 0.013, 'n': (0.55, -0.65, 0.52)}),
        (r'procesul palatin|creasta nazala|spinele palatine', {'anchor': 'median-palatine-suture', 'u': (0.18, 0.20, 0.52), 'r': 0.011, 'n': (0.0, -0.98, 0.0)}),
        (r'canalul incisiv|fosa incisiva', {'u': (0.06, 0.18, 0.82), 'r': 0.007, 'n': (0.0, -0.90, -0.35)}),
        (r'hiatul maxilar|fata nazala|sinusul maxilar|nazolacrimal|santul palatin', {'u': (0.26, 0.52, 0.46), 'r': 0.012, 'n': (-0.92, 0.0, 0.15)}),
    ],
    'mandible': [
        (r'gaura mentoniera', {'u': (0.42, 0.24, 0.76), 'r': 0.008, 'n': (0.65, -0.10, 0.75), 'paired': True}),
        (r'gaura mandibulara|lingula|spix|canalul mandibular', {'anchor': 'inferior-alveolar-nerve', 'u': (0.82, 0.56, 0.28), 'r': 0.009, 'n': (-0.92, 0.15, 0.30), 'paired': True}),
        (r'protuberanta mentoniera|simfiza mentoniera|tuberculii mentonieri|foseta incisiva', {'u': (0.0, 0.12, 0.98), 'r': 0.011, 'n': (0.0, -0.15, 0.98)}),
        (r'spinele mentoniere|geni|fosa digastrica', {'u': (0.06, 0.10, 0.86), 'r': 0.009, 'n': (0.0, -0.25, -0.96), 'paired': True}),
        (r'linia oblica|corpul mandibulei', {'u': (0.58, 0.26, 0.62), 'r': 0.014, 'n': (0.82, 0.15, 0.55), 'paired': True}),
        (r'partea alveolara|trigonul retromolar', {'u': (0.52, 0.42, 0.64), 'r': 0.013, 'n': (0.35, 0.85, 0.35), 'paired': True}),
        (r'linia milohioidiana|santul milohioidian', {'u': (0.56, 0.26, 0.56), 'r': 0.012, 'n': (-0.85, 0.20, -0.45), 'paired': True}),
        (r'foseta sublinguala', {'u': (0.32, 0.26, 0.78), 'r': 0.010, 'n': (-0.65, 0.35, -0.65), 'paired': True}),
        (r'foseta submandibulara', {'u': (0.56, 0.16, 0.50), 'r': 0.011, 'n': (-0.80, -0.35, -0.45), 'paired': True}),
        (r'unghiul mandibulei|gonion|tuberozitatea maseterina', {'u': (0.84, 0.24, 0.16), 'r': 0.013, 'n': (0.92, -0.25, -0.25), 'paired': True}),
        (r'tuberozitatea pterigoidiana', {'u': (0.80, 0.24, 0.16), 'r': 0.012, 'n': (-0.92, -0.20, -0.20), 'paired': True}),
        (r'ramura mandibulei', {'u': (0.86, 0.56, 0.24), 'r': 0.015, 'n': (0.96, 0.0, 0.15), 'paired': True}),
        (r'procesul coronoid|creasta temporala', {'u': (0.86, 0.94, 0.44), 'r': 0.010, 'n': (0.85, 0.45, 0.25), 'paired': True}),
        (r'incizura mandibulei|sigmoida', {'u': (0.90, 0.84, 0.26), 'r': 0.010, 'n': (0.50, 0.85, 0.0), 'paired': True}),
        (r'procesul condilian|capul mandibulei|colul mandibulei|foseta pterigoidiana', {'u': (0.96, 0.96, 0.08), 'r': 0.011, 'n': (0.55, 0.75, -0.30), 'paired': True}),
    ],
    'zygomatic-bone': [
        (r'zigomaticofaciala|fata laterala', {'u': (0.55, 0.46, 0.76), 'r': 0.010, 'n': (0.75, -0.05, 0.65)}),
        (r'zigomaticotemporala|fata temporala', {'u': (0.62, 0.56, 0.44), 'r': 0.010, 'n': (-0.55, 0.15, -0.80)}),
        (r'zigomatico-orbitala|fata orbitala|marginea infraorbitala', {'u': (0.36, 0.62, 0.68), 'r': 0.009, 'n': (-0.55, 0.72, 0.35)}),
        (r'procesul frontal|whitnall|tuberculul marginal', {'anchor': 'frontozygomatic-suture', 'u': (0.48, 0.94, 0.62), 'r': 0.009, 'n': (0.80, 0.35, 0.45)}),
        (r'procesul temporal', {'anchor': 'temporozygomatic-suture', 'u': (0.92, 0.38, 0.10), 'r': 0.009, 'n': (0.95, 0.05, -0.20)}),
        (r'maxilara', {'anchor': 'zygomaticomaxillary-suture', 'u': (0.14, 0.32, 0.82), 'r': 0.009, 'n': (-0.45, -0.45, 0.75)}),
    ],
    'palatine-bone': [
        (r'palatina mare|palatine mici|procesul piramidal', {'u': (0.72, 0.12, 0.34), 'r': 0.008, 'n': (0.15, -0.92, -0.30)}),
        (r'sfenopalatina|procesul orbital|procesul sfenoidal', {'u': (0.48, 0.92, 0.28), 'r': 0.008, 'n': (-0.65, 0.65, 0.25)}),
        (r'lama orizontala|creasta palatina|creasta nazala|spina nazala posterioara', {'u': (0.28, 0.12, 0.50), 'r': 0.009, 'n': (0.0, -0.96, -0.20)}),
        (r'lama perpendiculara|creasta concala|creasta etmoidala|santul palatin', {'u': (0.62, 0.55, 0.50), 'r': 0.010, 'n': (-0.90, 0.0, 0.10)}),
    ],
    'nasal-bone': [
        (r'gaura nazala|orificiile|fata externa', {'u': (0.50, 0.52, 0.68), 'r': 0.006, 'n': (0.45, 0.25, 0.85)}),
        (r'fata interna|santul etmoidal|creasta internazala', {'u': (0.35, 0.52, 0.48), 'r': 0.006, 'n': (-0.35, -0.25, -0.88)}),
        (r'marginea superioara|nasion', {'anchor': 'frontonasal-suture', 'u': (0.35, 0.94, 0.32), 'r': 0.006, 'n': (0.20, 0.50, 0.84)}),
        (r'marginea inferioara|piriforma', {'u': (0.55, 0.10, 0.92), 'r': 0.006, 'n': (0.35, -0.40, 0.85)}),
    ],
    'lacrimal-bone': [
        (r'creasta lacrimala|santul lacrimal|fosa sacului|fata laterala', {'u': (0.65, 0.50, 0.62), 'r': 0.006, 'n': (0.85, 0.15, 0.45)}),
        (r'carligul|hamulus|nazolacrimal', {'u': (0.65, 0.12, 0.68), 'r': 0.006, 'n': (0.75, -0.55, 0.35)}),
        (r'fata mediala', {'u': (0.30, 0.55, 0.48), 'r': 0.006, 'n': (-0.88, -0.15, -0.25)}),
    ],
    'inferior-nasal-concha-bone': [
        (r'procesul lacrimal', {'u': (0.45, 0.88, 0.82), 'r': 0.007, 'n': (-0.75, 0.55, 0.30)}),
        (r'procesul maxilar', {'u': (0.85, 0.52, 0.52), 'r': 0.008, 'n': (0.90, -0.35, 0.0)}),
        (r'procesul etmoidal', {'u': (0.48, 0.85, 0.42), 'r': 0.007, 'n': (-0.65, 0.72, 0.0)}),
        (r'marginea inferioara|meatul', {'u': (0.45, 0.14, 0.50), 'r': 0.009, 'n': (-0.50, -0.85, 0.0)}),
        (r'fata mediala|fata laterala', {'u': (0.35, 0.50, 0.52), 'r': 0.010, 'n': (-0.95, 0.10, 0.0)}),
    ],
    'vomer': [
        (r'aripile vomerului|vomerorostral|vomerovaginal', {'u': (0.50, 0.92, 0.26), 'r': 0.009, 'n': (0.0, 0.90, -0.35)}),
        (r'marginea posterioara|coane', {'u': (0.0, 0.48, 0.12), 'r': 0.009, 'n': (0.0, -0.25, -0.95)}),
        (r'marginea inferioara', {'u': (0.0, 0.08, 0.52), 'r': 0.010, 'n': (0.0, -0.98, 0.0)}),
        (r'marginea anterioara|santul vomerian|fetele laterale', {'u': (0.0, 0.52, 0.62), 'r': 0.011, 'n': (0.0, 0.0, 0.0)}),
    ],
    'hyoid-bone': [
        (r'corpul hioidului|creasta', {'u': (0.0, 0.25, 0.94), 'r': 0.008, 'n': (0.0, 0.10, 0.98)}),
        (r'fata posterioara', {'u': (0.0, 0.28, 0.82), 'r': 0.008, 'n': (0.0, 0.0, -1.0)}),
        (r'coarnele mari', {'u': (0.88, 0.76, 0.18), 'r': 0.008, 'n': (0.85, 0.35, -0.35), 'paired': True}),
        (r'coarnele mici', {'u': (0.42, 0.58, 0.72), 'r': 0.006, 'n': (0.45, 0.80, 0.35), 'paired': True}),
    ],
    'clavicle': [
        (r'sternala|costoclavicular', {'u': (0.08, 0.38, 0.68), 'r': 0.015, 'n': (-0.65, -0.25, 0.70)}),
        (r'acromiala', {'u': (0.94, 0.65, 0.28), 'r': 0.015, 'n': (0.80, 0.45, -0.35)}),
        (r'subclavicular|gaura nutritiva', {'u': (0.52, 0.32, 0.52), 'r': 0.015, 'n': (0.0, -0.95, 0.15)}),
        (r'coracoclaviculara|conoid|trapezoida', {'u': (0.78, 0.42, 0.28), 'r': 0.014, 'n': (0.15, -0.90, -0.35)}),
        (r'fata superioara', {'u': (0.50, 0.72, 0.58), 'r': 0.018, 'n': (0.0, 0.95, 0.25)}),
    ],
    'scapula': [
        (r'fosa subscapulara|costala', {'u': (0.42, 0.52, 0.65), 'r': 0.024, 'n': (-0.25, 0.10, 0.95)}),
        (r'spina scapulei|tuberculul deltoidian', {'u': (0.48, 0.74, 0.20), 'r': 0.020, 'n': (0.15, 0.25, -0.95)}),
        (r'acromion', {'u': (0.94, 0.90, 0.36), 'r': 0.018, 'n': (0.75, 0.55, -0.35)}),
        (r'fosa supraspinoasa', {'u': (0.46, 0.84, 0.36), 'r': 0.020, 'n': (0.10, 0.65, -0.75)}),
        (r'fosa infraspinoasa|fata posterioara', {'u': (0.42, 0.44, 0.28), 'r': 0.024, 'n': (0.15, -0.15, -0.97)}),
        (r'cavitatea glenoida|colul scapulei|unghiul lateral', {'u': (0.86, 0.68, 0.62), 'r': 0.016, 'n': (0.92, 0.05, 0.35)}),
        (r'supraglenoidian', {'u': (0.84, 0.76, 0.64), 'r': 0.011, 'n': (0.80, 0.45, 0.35)}),
        (r'infraglenoidian', {'u': (0.80, 0.56, 0.58), 'r': 0.011, 'n': (0.75, -0.60, 0.20)}),
        (r'procesul coracoid', {'u': (0.76, 0.84, 0.92), 'r': 0.014, 'n': (0.35, 0.35, 0.86)}),
        (r'incizura scapulei|marginea superioara|spinoglenoid', {'anchor': 'suprascapular-nerve', 'u': (0.58, 0.88, 0.56), 'r': 0.012, 'n': (0.10, 0.92, 0.30)}),
        (r'unghiul superior', {'u': (0.14, 0.96, 0.48), 'r': 0.015, 'n': (-0.45, 0.85, -0.25)}),
        (r'unghiul inferior', {'u': (0.26, 0.05, 0.30), 'r': 0.016, 'n': (-0.15, -0.88, -0.45)}),
        (r'marginea mediala', {'u': (0.12, 0.52, 0.36), 'r': 0.018, 'n': (-0.90, 0.0, -0.40)}),
        (r'marginea laterala', {'u': (0.62, 0.38, 0.48), 'r': 0.018, 'n': (0.80, -0.45, -0.30)}),
    ],
    'humerus': [
        (r'capul humerusului|colul anatomic', {'u': (0.18, 0.95, 0.46), 'r': 0.020, 'n': (-0.85, 0.48, -0.15)}),
        (r'tuberculul mare|trohiter', {'u': (0.82, 0.93, 0.48), 'r': 0.016, 'n': (0.92, 0.25, 0.20)}),
        (r'tuberculul mic|trohin', {'u': (0.48, 0.90, 0.82), 'r': 0.014, 'n': (0.15, 0.15, 0.97)}),
        (r'intertubercular|culisa bicipitala|creasta tuberculului', {'u': (0.62, 0.86, 0.78), 'r': 0.015, 'n': (0.35, 0.05, 0.93)}),
        (r'colul chirurgical', {'u': (0.55, 0.80, 0.52), 'r': 0.018, 'n': (0.65, 0.0, 0.75)}),
        (r'tuberozitatea deltoidiana', {'u': (0.72, 0.54, 0.54), 'r': 0.020, 'n': (0.92, 0.0, 0.35)}),
        (r'nervului radial|torsiune', {'u': (0.58, 0.48, 0.26), 'r': 0.018, 'n': (0.45, -0.10, -0.88)}),
        (r'gaura nutritiva', {'u': (0.38, 0.44, 0.62), 'r': 0.012, 'n': (-0.75, 0.0, 0.65)}),
        (r'supracondiliana laterala', {'u': (0.84, 0.16, 0.50), 'r': 0.015, 'n': (0.95, 0.0, 0.20)}),
        (r'supracondiliana mediala|supracondilian', {'u': (0.18, 0.16, 0.50), 'r': 0.015, 'n': (-0.95, 0.0, 0.20)}),
        (r'capitulul|fosa radiala', {'u': (0.72, 0.04, 0.66), 'r': 0.014, 'n': (0.35, -0.55, 0.75)}),
        (r'trohleea|condilul humeral|fosa coronoida', {'u': (0.38, 0.04, 0.62), 'r': 0.015, 'n': (-0.15, -0.60, 0.78)}),
        (r'fosa olecraniana', {'u': (0.48, 0.07, 0.28), 'r': 0.015, 'n': (0.0, -0.20, -0.98)}),
        (r'epicondilul medial|epitrohleea|nervului ulnar', {'u': (0.06, 0.06, 0.42), 'r': 0.014, 'n': (-0.92, -0.20, -0.30)}),
        (r'epicondilul lateral', {'u': (0.94, 0.06, 0.48), 'r': 0.014, 'n': (0.95, -0.20, 0.10)}),
    ],
    'radius': [
        (r'capul radiusului|colul radiusului', {'u': (0.38, 0.96, 0.48), 'r': 0.014, 'n': (0.20, 0.80, 0.55)}),
        (r'tuberozitatea radiusului|bicipitala', {'u': (0.24, 0.86, 0.62), 'r': 0.013, 'n': (-0.75, 0.0, 0.65)}),
        (r'rugozitatea pronatorie|diafiza|gaura nutritiva', {'u': (0.66, 0.52, 0.54), 'r': 0.016, 'n': (0.85, 0.0, 0.50)}),
        (r'marginea interosoasa', {'u': (0.26, 0.48, 0.48), 'r': 0.016, 'n': (-0.95, 0.0, 0.0)}),
        (r'stiloid|suprastiloidiana', {'u': (0.92, 0.04, 0.56), 'r': 0.013, 'n': (0.85, -0.45, 0.25)}),
        (r'lister|tuberculul dorsal', {'u': (0.68, 0.06, 0.24), 'r': 0.013, 'n': (0.25, -0.15, -0.95)}),
        (r'incizura ulnara|carpiana|epifiza distala', {'u': (0.48, 0.04, 0.50), 'r': 0.015, 'n': (-0.35, -0.90, 0.15)}),
    ],
    'ulna': [
        (r'olecranul', {'u': (0.42, 0.96, 0.22), 'r': 0.016, 'n': (0.0, 0.55, -0.82)}),
        (r'procesul coronoid|incizura trohleara', {'u': (0.44, 0.90, 0.72), 'r': 0.015, 'n': (0.0, 0.35, 0.93)}),
        (r'incizura radiala|creasta.*supinator', {'u': (0.72, 0.86, 0.56), 'r': 0.013, 'n': (0.90, 0.10, 0.40)}),
        (r'tuberozitatea ulnei', {'u': (0.42, 0.82, 0.68), 'r': 0.013, 'n': (-0.15, -0.10, 0.98)}),
        (r'marginea posterioara|gaura nutritiva', {'u': (0.38, 0.52, 0.32), 'r': 0.016, 'n': (-0.25, 0.0, -0.96)}),
        (r'marginea interosoasa', {'u': (0.68, 0.50, 0.50), 'r': 0.016, 'n': (0.95, 0.0, 0.0)}),
        (r'capul ulnei|procesul stiloid|extensor ulnar', {'u': (0.24, 0.04, 0.44), 'r': 0.013, 'n': (-0.65, -0.65, -0.35)}),
    ],
    'hip-bone': [
        (r'acetabulul|supraacetabular', {'u': (0.68, 0.36, 0.54), 'r': 0.022, 'n': (0.85, -0.35, 0.35)}),
        (r'gaura obturata|canalul obturator|santul obturator', {'anchor': 'obturator-artery', 'u': (0.32, 0.18, 0.68), 'r': 0.018, 'n': (0.35, -0.30, 0.88)}),
        (r'creasta iliaca|aripa ilionului', {'u': (0.78, 0.95, 0.52), 'r': 0.022, 'n': (0.55, 0.82, 0.15)}),
        (r'anterosuperioara', {'u': (0.92, 0.78, 0.92), 'r': 0.015, 'n': (0.60, 0.25, 0.75)}),
        (r'anteroinferioara', {'u': (0.76, 0.56, 0.84), 'r': 0.014, 'n': (0.50, -0.10, 0.85)}),
        (r'posterosuperioara', {'u': (0.38, 0.78, 0.06), 'r': 0.015, 'n': (0.20, 0.25, -0.95)}),
        (r'posteroinferioara', {'u': (0.38, 0.62, 0.08), 'r': 0.014, 'n': (0.20, -0.20, -0.96)}),
        (r'fosa iliaca|linia arcuata', {'u': (0.62, 0.74, 0.54), 'r': 0.024, 'n': (-0.65, 0.55, 0.50)}),
        (r'fata fesiera|liniile fesiere', {'u': (0.72, 0.72, 0.36), 'r': 0.024, 'n': (0.75, 0.15, -0.65)}),
        (r'fata auriculara|tuberozitatea iliaca', {'u': (0.32, 0.68, 0.22), 'r': 0.020, 'n': (-0.90, -0.15, -0.35)}),
        (r'iliopubiana|iliopectinee|creasta pectineala', {'u': (0.42, 0.38, 0.76), 'r': 0.015, 'n': (-0.25, 0.65, 0.70)}),
        (r'spina ischiadica|incizura ischiadica|gaura ischiadica', {'u': (0.46, 0.32, 0.24), 'r': 0.015, 'n': (-0.35, -0.25, -0.90)}),
        (r'tuberozitatea ischiadica|ischionului', {'u': (0.48, 0.06, 0.34), 'r': 0.018, 'n': (0.25, -0.75, -0.60)}),
        (r'tuberculul pubian|creasta pubiana|simfizara|pubisului', {'u': (0.08, 0.24, 0.94), 'r': 0.015, 'n': (-0.45, 0.25, 0.85)}),
    ],
    'femur': [
        (r'capul femurului|fovea', {'u': (0.08, 0.96, 0.52), 'r': 0.020, 'n': (-0.85, 0.50, 0.10)}),
        (r'colul femurului', {'u': (0.36, 0.90, 0.50), 'r': 0.018, 'n': (-0.45, 0.45, 0.75)}),
        (r'trohanterul mare|fosa trohanterica', {'u': (0.92, 0.93, 0.42), 'r': 0.020, 'n': (0.92, 0.30, -0.20)}),
        (r'trohanterul mic', {'u': (0.42, 0.81, 0.32), 'r': 0.015, 'n': (-0.65, -0.20, -0.72)}),
        (r'linia intertrohanterica', {'u': (0.58, 0.87, 0.68), 'r': 0.018, 'n': (0.15, 0.15, 0.97)}),
        (r'creasta intertrohanterica|patratului femural', {'u': (0.64, 0.87, 0.28), 'r': 0.018, 'n': (0.15, 0.05, -0.98)}),
        (r'tuberozitatea fesiera|linia pectineala|linia spirala', {'u': (0.66, 0.72, 0.34), 'r': 0.018, 'n': (0.30, 0.0, -0.95)}),
        (r'linia aspra|gauri nutritive', {'u': (0.56, 0.50, 0.34), 'r': 0.022, 'n': (0.0, 0.0, -1.0)}),
        (r'fata poplitee', {'u': (0.52, 0.18, 0.34), 'r': 0.020, 'n': (0.0, -0.05, -0.99)}),
        (r'fosa intercondiliana', {'u': (0.52, 0.05, 0.34), 'r': 0.018, 'n': (0.0, -0.55, -0.82)}),
        (r'fata patelara|trohleea femurala', {'u': (0.54, 0.06, 0.84), 'r': 0.018, 'n': (0.0, -0.20, 0.98)}),
        (r'condilul medial|epicondilul medial|tuberculul adductorului', {'u': (0.20, 0.06, 0.52), 'r': 0.018, 'n': (-0.90, -0.35, 0.10)}),
        (r'condilul lateral|epicondilul lateral|santul popliteu', {'u': (0.86, 0.06, 0.52), 'r': 0.018, 'n': (0.92, -0.35, 0.10)}),
    ],
    'patella': [
        (r'baza patelei', {'u': (0.50, 0.90, 0.55), 'r': 0.012, 'n': (0.0, 0.92, 0.35)}),
        (r'varful patelei|apex', {'u': (0.50, 0.10, 0.55), 'r': 0.011, 'n': (0.0, -0.92, 0.35)}),
        (r'fata anterioara|vasculare', {'u': (0.50, 0.52, 0.90), 'r': 0.014, 'n': (0.0, 0.0, 1.0)}),
        (r'fata articulara|creasta verticala', {'u': (0.50, 0.55, 0.15), 'r': 0.014, 'n': (0.0, 0.0, -1.0)}),
    ],
    'tibia': [
        (r'condilul medial|eminenta intercondiliana|intercondilian', {'u': (0.42, 0.96, 0.52), 'r': 0.020, 'n': (-0.25, 0.92, 0.10)}),
        (r'gerdy|fibulara', {'u': (0.88, 0.92, 0.62), 'r': 0.016, 'n': (0.85, 0.25, 0.45)}),
        (r'tuberozitatea tibiei', {'u': (0.56, 0.86, 0.88), 'r': 0.016, 'n': (0.10, 0.05, 0.99)}),
        (r'marginea anterioara|creasta tibiei', {'u': (0.52, 0.52, 0.78), 'r': 0.020, 'n': (0.05, 0.0, 0.99)}),
        (r'fata mediala|pes anserinus', {'u': (0.28, 0.62, 0.64), 'r': 0.020, 'n': (-0.82, 0.0, 0.55)}),
        (r'linia muschiului solear|gaura nutritiva', {'u': (0.52, 0.72, 0.30), 'r': 0.020, 'n': (0.0, -0.05, -0.99)}),
        (r'marginea interosoasa', {'u': (0.76, 0.48, 0.50), 'r': 0.018, 'n': (0.95, 0.0, 0.0)}),
        (r'maleola mediala|santul maleolar', {'u': (0.14, 0.03, 0.56), 'r': 0.015, 'n': (-0.90, -0.35, 0.15)}),
        (r'incizura fibulara|articulara inferioara', {'u': (0.72, 0.04, 0.50), 'r': 0.015, 'n': (0.65, -0.75, 0.0)}),
    ],
    'fibula': [
        (r'capul fibulei|apexul|colul fibulei', {'u': (0.62, 0.95, 0.45), 'r': 0.016, 'n': (0.80, 0.50, -0.25)}),
        (r'diafiza|marginea interosoasa|gaura nutritiva', {'u': (0.48, 0.50, 0.48), 'r': 0.018, 'n': (0.60, 0.0, -0.80)}),
        (r'maleola laterala|fosa maleolei|retromaleolar', {'u': (0.76, 0.04, 0.45), 'r': 0.015, 'n': (0.85, -0.45, -0.20)}),
    ],
    'talus': [
        (r'capul talusului|colul talusului|santul talusului|vasculare', {'u': (0.38, 0.48, 0.88), 'r': 0.012, 'n': (-0.25, 0.25, 0.92)}),
        (r'trohleea talusului|corpul talusului', {'u': (0.50, 0.90, 0.48), 'r': 0.014, 'n': (0.0, 0.98, 0.15)}),
        (r'maleolara|procesul lateral', {'u': (0.86, 0.58, 0.48), 'r': 0.012, 'n': (0.95, 0.20, 0.0)}),
        (r'procesul posterior|trigonum|halucelui|calcaneene', {'u': (0.48, 0.34, 0.10), 'r': 0.011, 'n': (0.0, -0.35, -0.92)}),
    ],
    'calcaneus': [
        (r'tuberozitatea calcaneului|procesul medial|procesul lateral', {'u': (0.50, 0.36, 0.08), 'r': 0.016, 'n': (0.0, -0.40, -0.90)}),
        (r'sustentaculum|halucelui', {'u': (0.12, 0.68, 0.62), 'r': 0.012, 'n': (-0.90, -0.25, 0.20)}),
        (r'sinusul tarsului|santul calcaneului|talare', {'u': (0.56, 0.84, 0.64), 'r': 0.013, 'n': (0.35, 0.88, 0.25)}),
        (r'trohleea fibulara|peronierilor|cuboidiana|tuberculul calcaneului', {'u': (0.86, 0.48, 0.72), 'r': 0.013, 'n': (0.85, -0.15, 0.48)}),
    ],
    'sacrum': [
        (r'baza sacrului|promontoriul|aripile|articulare superioare', {'u': (0.25, 0.94, 0.76), 'r': 0.020, 'n': (0.0, 0.65, 0.75), 'paired': True}),
        (r'fata pelviana|liniile transversale|sacrale anterioare', {'u': (0.26, 0.54, 0.68), 'r': 0.020, 'n': (0.0, -0.25, 0.96), 'paired': True}),
        (r'creasta sacrala mediana|fata dorsala', {'u': (0.0, 0.56, 0.24), 'r': 0.018, 'n': (0.0, 0.20, -0.98)}),
        (r'intermediare|laterale|sacrale posterioare', {'u': (0.34, 0.56, 0.28), 'r': 0.018, 'n': (0.25, 0.20, -0.94), 'paired': True}),
        (r'hiatul sacral|coarnele sacrale|varful|canalul sacral', {'u': (0.0, 0.10, 0.18), 'r': 0.015, 'n': (0.0, -0.45, -0.89)}),
        (r'fata auriculara|tuberozitatea sacrala', {'u': (0.88, 0.72, 0.52), 'r': 0.020, 'n': (0.92, 0.15, -0.25), 'paired': True}),
    ],
    'atlas-c1': [
        (r'arcul anterior|foseta dintelui', {'u': (0.0, 0.50, 0.95), 'r': 0.010, 'n': (0.0, 0.0, 1.0)}),
        (r'arcul posterior|arterei vertebrale', {'u': (0.28, 0.55, 0.08), 'r': 0.011, 'n': (0.0, 0.35, -0.93), 'paired': True}),
        (r'masele laterale|articulare', {'u': (0.52, 0.72, 0.56), 'r': 0.011, 'n': (0.20, 0.90, 0.25), 'paired': True}),
        (r'transverse|gaura transversara', {'u': (0.90, 0.50, 0.54), 'r': 0.010, 'n': (0.85, 0.45, 0.15), 'paired': True}),
        (r'gaura vertebrala', {'u': (0.34, 0.50, 0.48), 'r': 0.012, 'n': (0.0, 0.95, 0.0)}),
    ],
    'axis-c2': [
        (r'dintele axisului', {'u': (0.0, 0.94, 0.76), 'r': 0.010, 'n': (0.0, 0.65, 0.75)}),
        (r'corpul|articulare superioare', {'u': (0.38, 0.56, 0.72), 'r': 0.012, 'n': (0.25, 0.65, 0.70), 'paired': True}),
        (r'procesul spinos|lamele', {'u': (0.0, 0.32, 0.06), 'r': 0.012, 'n': (0.0, -0.20, -0.98)}),
        (r'transverse|transversare|gaura vertebrala', {'u': (0.86, 0.46, 0.56), 'r': 0.010, 'n': (0.85, 0.35, 0.20), 'paired': True}),
    ],
}
CURATED_RULES['ilium'] = CURATED_RULES['hip-bone']


def canonical_family(entry: dict) -> str:
    bid = entry['id'].removesuffix('-l').removesuffix('-r')
    eng = entry.get('english', '').lower()
    if bid in CURATED_RULES:
        return bid
    if 'vertebral bone 1' in eng:
        return 'atlas-c1'
    if 'vertebral bone 2' in eng:
        return 'axis-c2'
    if 'vertebra' in eng or bid.startswith('vertebra-'):
        return 'vertebra'
    if 'rib' in eng:
        return 'rib'
    return bid


def heuristic_spec(family: str, nkey: str) -> dict:
    """Semantic anatomical fallback so every bone landmark resolves to an accurate region."""
    u_lat, u_sup, u_ant = 0.50, 0.50, 0.50
    nl, ns, na = 0.0, 0.0, 0.0
    paired = False
    if family == 'vertebra':
        if re.search(r'corp|unciform', nkey):
            return {'u': (0.0, 0.50, 0.88), 'r': 0.014, 'n': (0.0, 0.15, 0.98)}
        if re.search(r'spinos', nkey):
            return {'u': (0.0, 0.34, 0.06), 'r': 0.013, 'n': (0.0, -0.25, -0.96)}
        if re.search(r'transvers|costiform|chassaignac|tubercul', nkey):
            return {'u': (0.88, 0.55, 0.54), 'r': 0.012, 'n': (0.85, 0.25, 0.40), 'paired': True}
        if re.search(r'articular|mamilar', nkey):
            return {'u': (0.48, 0.82, 0.38), 'r': 0.012, 'n': (0.35, 0.85, -0.35), 'paired': True}
        return {'u': (0.28, 0.58, 0.52), 'r': 0.013, 'n': (0.0, 0.90, 0.0), 'paired': True}

    if 'capul' in nkey or 'baza' in nkey or 'superioar' in nkey or 'proximal' in nkey or 'jugulara' in nkey:
        u_sup, ns = 0.88, 0.80
    elif 'varful' in nkey or 'inferioar' in nkey or 'distal' in nkey or 'xifoid' in nkey:
        u_sup, ns = 0.12, -0.80
    elif 'colul' in nkey:
        u_sup = 0.78

    if 'anterioar' in nkey or 'ventral' in nkey or 'palmar' in nkey:
        u_ant, na = 0.88, 0.85
    elif 'posterioar' in nkey or 'dorsal' in nkey or 'plantar' in nkey:
        u_ant, na = 0.12, -0.85

    if 'medial' in nkey or 'intern' in nkey:
        u_lat, nl = 0.15, -0.80
    elif 'lateral' in nkey or 'extern' in nkey or 'clavicular' in nkey or 'costal' in nkey:
        u_lat, nl = 0.85, 0.80
        paired = True

    return {'u': (u_lat, u_sup, u_ant), 'r': 0.013, 'n': (nl, ns, na), 'paired': paired}


def snap_sphere_to_bone(
    tris: np.ndarray,
    centers: np.ndarray,
    fnorms: np.ndarray,
    target_pt: np.ndarray,
    target_n: np.ndarray,
    radius: float,
) -> list[float]:
    """Snap `target_pt` onto the closest triangle of `tris` compatible with `target_n`."""
    n_mag = float(np.linalg.norm(target_n))
    if n_mag > 0.15:
        unit_tn = target_n / n_mag
        dots = fnorms @ unit_tn
        good = np.flatnonzero(dots > 0.15)
        if len(good) < 5:
            good = np.flatnonzero(dots > -0.15)
        if len(good) == 0:
            good = np.arange(len(centers))
    else:
        unit_tn = np.zeros(3)
        good = np.arange(len(centers))

    sub_c = centers[good]
    dists = np.linalg.norm(sub_c - target_pt[None, :], axis=1)
    best_local = int(np.argmin(dists))
    best_idx = int(good[best_local])
    snapped_c = centers[best_idx]
    snapped_n = fnorms[best_idx] if n_mag > 0.15 else np.zeros(3)

    # Ensure radius captures at least 6 nearby bone triangles even on coarse meshes
    d_all = np.linalg.norm(sub_c - snapped_c[None, :], axis=1)
    if len(d_all) >= 6:
        r_min6 = float(np.partition(d_all, 5)[5]) * 1.15
        eff_r = float(np.clip(max(radius, r_min6), 0.0055, 0.032))
    else:
        eff_r = max(radius, 0.008)

    return [round(float(v), 4) for v in (snapped_c[0], snapped_c[1], snapped_c[2], eff_r, snapped_n[0], snapped_n[1], snapped_n[2])]


def build_for_body(catalog_path: Path, pos_path: Path, desc: dict) -> dict[str, dict[str, list[list[float]]]]:
    catalog = json.loads(catalog_path.read_text(encoding='utf8'))
    pos = np.fromfile(pos_path, dtype='<f4').reshape(-1, 3)
    rows = catalog['structures']
    by_id = {r['id']: r for r in rows}

    def describe_row(r: dict) -> dict | None:
        return desc['items'].get(r.get('descriptionId') or r['id']) or desc['byEnglish'].get(r.get('english', ''))

    def get_tris(r: dict) -> np.ndarray:
        if r['count'] > 0:
            return pos[r['start']:r['start'] + r['count']].reshape(-1, 3, 3)
        mems = [by_id[m] for m in (r.get('members') or []) if m in by_id and by_id[m]['count'] > 0]
        if not mems:
            return np.zeros((0, 3, 3), dtype='<f4')
        return np.concatenate([pos[m['start']:m['start'] + m['count']].reshape(-1, 3, 3) for m in mems], axis=0)

    # Pre-index anchor structure point clouds by prefix
    anchor_cache: dict[str, dict[str, np.ndarray]] = {}

    def get_anchor_pts(prefix: str, side_char: str | None) -> np.ndarray | None:
        key = f'{prefix}:{side_char or ""}'
        if key in anchor_cache:
            return anchor_cache[key]  # type: ignore
        cands = []
        if side_char:
            exact = f'{prefix}-{side_char}'
            if exact in by_id and by_id[exact]['count'] > 0:
                cands.append(by_id[exact])
        if not cands:
            for r in rows:
                if r['count'] <= 0:
                    continue
                if r['id'] == prefix or r['id'].startswith(prefix + '-'):
                    if side_char and r['id'].endswith(('-l', '-r')) and not r['id'].endswith('-' + side_char):
                        continue
                    cands.append(r)
        if not cands:
            anchor_cache[key] = None  # type: ignore
            return None
        pts = np.concatenate([pos[c['start']:c['start'] + c['count']] for c in cands], axis=0)
        anchor_cache[key] = pts  # type: ignore
        return pts

    body_out: dict[str, dict[str, list[list[float]]]] = {}

    for r in rows:
        if r['category'] != 'bone':
            continue
        info = describe_row(r)
        if not info or not info.get('details'):
            continue
        det = info['details']
        raw_phrases = []
        for field in ('repere', 'orificii'):
            if det.get(field):
                raw_phrases.extend(split_top_level(str(det[field])))
        if not raw_phrases:
            continue

        tris = get_tris(r)
        if len(tris) == 0:
            continue
        centers = tris.mean(axis=1).astype('f8')
        raw_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]).astype('f8')
        n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
        fnorms = raw_n / np.maximum(n_len, 1e-14)

        bmin = tris.reshape(-1, 3).min(axis=0).astype('f8')
        bmax = tris.reshape(-1, 3).max(axis=0).astype('f8')
        span = np.maximum(bmax - bmin, 1e-4)

        side_ro = r.get('side', '')
        side_ch = 'l' if side_ro == 'stânga' or r['id'].endswith('-l') else ('r' if side_ro == 'dreapta' or r['id'].endswith('-r') else '')
        fam = canonical_family(r)
        rules = CURATED_RULES.get(fam, [])

        bone_map: dict[str, list[list[float]]] = {}
        for phrase in raw_phrases:
            nkey = landmark_key(phrase)
            if not nkey:
                continue
            spec = None
            for pat, cand_spec in rules:
                if re.search(pat, nkey):
                    spec = cand_spec
                    break
            if spec is None:
                spec = heuristic_spec(fam, nkey)

            u_lat, u_sup, u_ant = spec['u']
            rad = float(spec.get('r', 0.012))
            # Scale radius proportionally for tiny bones (ossicles, nasal, lacrimal, phalanges)
            max_dim = float(span.max())
            eff_rad = min(rad, max(0.0045, max_dim * 0.22))
            nl, ns, na = spec.get('n', (0.0, 0.0, 0.0))
            paired = bool(spec.get('paired', False)) and not side_ch

            sides_to_emit = [('l', 1.0), ('r', -1.0)] if paired else [(side_ch, 1.0 if side_ch != 'r' else -1.0)]
            spheres = []
            for sc, lat_sgn in sides_to_emit:
                anchor_pts = get_anchor_pts(spec['anchor'], sc or None) if 'anchor' in spec else None
                tn_world = np.array([nl * lat_sgn, ns, na], dtype='f8')
                if anchor_pts is not None and len(anchor_pts) > 0:
                    # Closest bone triangle center to the anchor structure!
                    d_anc, _ = cKDTree(anchor_pts).query(centers)
                    near_mask = d_anc <= max(0.008, float(d_anc.min()) + 0.005)
                    target_pt = centers[near_mask].mean(0) if near_mask.any() else centers[int(np.argmin(d_anc))]
                else:
                    if side_ch == 'l':
                        tx = bmin[0] + u_lat * span[0]
                    elif side_ch == 'r':
                        tx = bmax[0] - u_lat * span[0]
                    else:
                        x_mid = 0.5 * (bmin[0] + bmax[0])
                        tx = x_mid + lat_sgn * u_lat * (0.5 * span[0])
                    ty = bmin[1] + u_sup * span[1]
                    tz = bmin[2] + u_ant * span[2]
                    target_pt = np.array([tx, ty, tz], dtype='f8')

                spheres.append(snap_sphere_to_bone(tris, centers, fnorms, target_pt, tn_world, eff_rad))

            bone_map[nkey] = spheres

        if bone_map:
            body_out[r['id']] = bone_map

    return body_out


def main():
    desc = json.loads((ROOT / 'assets/descriptions.json').read_text(encoding='utf8'))
    out = {
        'm': build_for_body(ROOT / 'assets/catalog.json', ROOT / 'assets/positions.bin', desc),
    }
    if (ROOT / 'assets/female/catalog.json').exists():
        out['f'] = build_for_body(ROOT / 'assets/female/catalog.json', ROOT / 'assets/female/positions.bin', desc)

    out_path = ROOT / 'assets/bone-landmarks.json'
    out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')
    m_cnt = sum(len(v) for v in out['m'].values())
    f_cnt = sum(len(v) for v in out.get('f', {}).values())
    print(f'Wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB): '
          f'm={len(out["m"])} bones ({m_cnt} landmarks), f={len(out.get("f", {}))} bones ({f_cnt} landmarks)')


if __name__ == '__main__':
    main()
