#!/usr/bin/env python3
"""Build the female atlas triangle and catalog assets from the credited sources."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import fast_simplification
import numpy as np
from scipy.spatial import cKDTree

from annotate_layers import annotate
from female_fill import fill
from female_glb import Glb
from female_limb_fit import fit_limb, inside_skin, tuck
from female_names import ALIASES, ENGLISH_BY_NODE, GROUPS, LEGACY_IDS, MUSCLE_ENGLISH, TERMS
from female_pelvis import LANDMARK_NODES, Pelvis, REPLACED as PELVIS_REPLACED
from female_vulva import Landmarks, Vulva


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ['Tegument', 'Plan superficial', 'Plan intermediar', 'Plan profund', 'Plan articular', 'Schelet']
HRA_110 = 'hra-female-v1.10'
HRA_15 = 'hra-female-v1.5'
LIMB = 'andreassen-visible-human-female'
BONEHUB = 'bonehub-visible-human-female'
MODELLED = 'Modelat'
SOURCES = {
    HRA_110: {
        'label': 'Browne & Schlehlein, HuBMAP Human Reference Atlas, Female v1.10',
        'url': 'https://lod.humanatlas.io/ref-organ/united-female/v1.10/',
        'license': 'CC BY 4.0',
    },
    HRA_15: {
        'label': 'Browne & Schlehlein, HuBMAP Human Reference Atlas, Female v1.5',
        'url': 'https://doi.org/10.48539/HBM352.BTSQ.586',
        'license': 'CC BY 4.0',
    },
    LIMB: {
        'label': 'Andreassen et al., Visible Human Female Lower Extremity',
        'url': 'https://digitalcommons.du.edu/visiblehuman/1/',
        'license': 'CC BY 4.0',
    },
    MODELLED: {
        'label': 'Modelat pentru acest atlas (scripts/female_vulva.py, scripts/female_pelvis.py, '
                 'scripts/add_missing_muscles.py, scripts/add_cranial_sutures.py): organe genitale externe și interne, '
                 'vezica urinară, ureterele, uretra feminină, canalul anal, mușchii perineului, ai diafragmei pelvine, '
                 'suturile craniului și mușchi complementari cranio-cervicali, toracici și ai membrelor',
        'url': '',
        'license': 'CC BY 4.0',
    },
    BONEHUB: {
        'label': 'Alavi & Asseln, BoneHub Visible Human Female',
        'url': 'https://doi.org/10.57967/hf/10464',
        'license': 'CC BY 4.0',
    },
}
SPELLING = {
    'eigth': 'eighth', 'ginviva': 'gingiva', 'jejenum': 'jejunum', 'opthalmic': 'ophthalmic',
    'heptopancreatic': 'hepatopancreatic', 'hepataduodenal': 'hepatoduodenal', 'fibria': 'fimbria',
    'segm': 'segment', 'segmennt': 'segment', 'segmt': 'segment', 'ucinate': 'uncinate',
    'disk': 'disc',
}
ORDINAL = {name: i for i, name in enumerate((
    'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth',
    'ninth', 'tenth', 'eleventh', 'twelfth'), 1)}
REGION = {'cervical': ('C', 'cervical'), 'thoracic': ('T', 'toracic'),
          'lumbar': ('L', 'lombar'), 'sacral': ('S', 'sacrat')}
JOINT_NAMES = {'Knee joint'}
SIDE_TITLES = {'l': 'stânga', 'r': 'dreapta'}
HRA_COMPONENT = {
    'brachiocephalic artery': 'Brachiocephalic trunk',
    'age-related trabecular bone tissue': 'Trabecular bone tissue',
    'main lactiferous duct': 'Lactiferous duct',
    'uterine cervix': 'Cervix of uterus',
    'fused sacrum': 'Sacrum',
}
# A complete silhouette should remain smooth even before any layer is removed.
TRIANGLE_CAP = {
    'skin': 55_000, 'bone': 5_500, 'vessel': 5_000, 'nerve': 4_000, 'muscle': 4_500,
    'ligament': 2_000, 'joint': 2_800, 'organ': 5_500, 'cartilage': 3_500,
    'tooth': 7_000, 'brain': 4_000, 'adipose': 5_000, 'lymph': 4_000,
}
# Surface anatomy that the HRA skin does not model (it has no nipples): left proud on purpose.
SURFACE_STRUCTURES = {'Nipple', 'Areola', 'Areolar tubercle', 'Lactiferous duct', 'Lactiferous sinus',
                      # vulva: lies in the labial cleft; the vagina opens onto the vestibule
                      'Labium minus', 'Prepuce of clitoris', 'Glans of clitoris', 'Vestibule of vagina',
                      'Vaginal orifice', 'External urethral orifice', 'Vagina'}
# HRA v1.10 labels the two round ligaments of the uterus the wrong way round.
SIDE_SWAP = {'VH_F_right_round_ligament_of_uterus': 'l', 'VH_F_left_round_ligament_of_uterus': 'r'}
SIMPLIFY_TO = {
    'skin': .4, 'bone': .42, 'vessel': .48, 'nerve': .5, 'muscle': .52,
    'ligament': .45, 'joint': .38, 'organ': .26, 'cartilage': .41,
    'tooth': .34, 'brain': .21, 'adipose': .27, 'lymph': .29,
}


def read_json(file):
    return json.loads(Path(file).read_text(encoding='utf8'))


def slug(text):
    ascii_text = unicodedata.normalize('NFKD', text.lower()).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '-', ascii_text).strip('-')


def case_label(text):
    return text[:1].upper() + text[1:]


def split_side(text):
    side = None

    def take_side(match):
        nonlocal side
        side = match.group(1).lower()[0]
        return ' '

    text = re.sub(r'\b(left|right)\b', take_side, text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip(' ()'), side


def name_from_node(raw, annotation):
    key = re.sub('_[LR](?=_|$)', '', raw)
    token = re.search(r'_([LR])(?=_|$)', raw)
    _, word_side = split_side(raw.replace('_', ' '))
    _, metadata_side = split_side(annotation)
    side = token[1].lower() if token else word_side or metadata_side
    if key.startswith('VH_F_left_lungs'):
        side = 'l'
    if raw == 'VH_F_lungs_R':
        group = 'Lung'
    else:
        group = GROUPS.get(raw) or GROUPS.get(key)
    name = ENGLISH_BY_NODE.get(key) or group
    if not name:
        cleaned = re.sub(r'^(VH_F|Allen|Yao)_', '', key).replace('_', ' ')
        name = annotation if annotation and annotation != '-' else cleaned
        if key.startswith(('VH_F_ilium_', 'VH_F_ischium_', 'VH_F_pubis_')):
            region = cleaned.split()[0]
            tissue = 'compact' if 'compact' in key else 'trabecular'
            name = f'{tissue} bone tissue of {region}'
    name, name_side = split_side(name)
    return tidy_name(name), side or name_side


def tidy_name(name):
    name = ' '.join(SPELLING.get(word.lower(), word) for word in name.split())
    return case_label(HRA_COMPONENT.get(name.lower(), name))


def classify(name, path):
    raw_names = ' '.join(name for _, name in path)
    n = name.lower()
    if n == 'skin':
        return 'skin'
    if 'adipose' in n:
        return 'adipose'
    if 'Allen_brain' in raw_names:
        return 'brain'
    if 'lymph' in n or 'VH_F_lymphatic_system' in raw_names or 'tonsil' in n:
        return 'lymph'
    if re.search(r'\b(artery|arteries|aorta|vein|veins|vasculature|vena cava|coronary sinus)\b', n):
        return 'vessel'
    if 'nerve' in n or 'chiasm' in n or 'VH_F_spinal_cord' in raw_names:
        return 'nerve'
    if 'ligament' in n or 'tendon' in n:
        return 'ligament'
    if n in ('upper teeth', 'lower teeth', 'tooth row'):
        return 'tooth'
    if n in ('knee joint', 'meniscus of knee joint'):
        return 'joint'
    if re.search(r'cartilage|disc of|nucleus pulposus|perichond|condyle', n):
        return 'cartilage'
    if 'VH_F_skeletal_system' in raw_names or 'VH_F_lower_limb' in raw_names:
        return 'bone'
    if 'VH_F_muscular_system' in raw_names or 'muscle' in n:
        return 'muscle'
    return 'organ'


def depth_for(category, name, points, skin_tree):
    if category == 'skin':
        return 0
    if category == 'bone':
        return 5
    if category in ('cartilage', 'ligament', 'joint', 'tooth'):
        return 4
    if category == 'adipose':
        return 1
    if category == 'muscle':
        if re.search(r'extraocular|rectus of eye|oblique of eye', name, re.I):
            return 3
        sample = points[::max(1, len(points) // 500)]
        distance = np.median(skin_tree.query(sample)[0])
        return 1 if distance < .014 else 2 if distance < .03 else 3
    return 3


def anatomical_term(name):
    key = name.lower()
    if key in TERMS:
        return TERMS[key]
    for tissue, ro in [('compact', 'compact'), ('trabecular', 'trabecular')]:
        for bone, genitive in [('ilium', 'ilionului'), ('ischium', 'ischionului'), ('pubis', 'pubisului')]:
            if key == f'{tissue} bone tissue of {bone}':
                return (f'Țesut osos {ro} al {genitive}',)
    for region, (letter, ro) in REGION.items():
        if (match := re.fullmatch(rf'([a-z]+) {region} vertebra', key)) and match[1] in ORDINAL:
            gendered = {'cervical': 'cervicală', 'thoracic': 'toracică', 'lumbar': 'lombară'}[region]
            return (f'Vertebra {gendered} {letter}{ORDINAL[match[1]]}',)
        if (match := re.fullmatch(rf'([a-z]+) {region} spinal cord segment', key)) and match[1] in ORDINAL:
            return (f'Segment medular {ro} {letter}{ORDINAL[match[1]]}',)
        if match := re.fullmatch(rf'([a-z]+) intervertebral disc of ([a-z]+) {region} vertebra', key):
            if match[2] in ORDINAL and match[1] == 'of':
                return (f'Disc intervertebral {ro} {letter}{ORDINAL[match[2]]}',)
    if match := re.fullmatch(r'(c\d) segment of cervical spinal cord', key):
        return (f'Segment medular cervical {match[1].upper()}',)
    if match := re.fullmatch(r'(intervertebral disc|nucleus pulposus of intervertebral disc) of ([a-z]+) ([a-z]+) vertebra', key):
        if match[2] in ORDINAL and match[3] in REGION:
            letter, ro = REGION[match[3]]
            part = 'Disc intervertebral' if match[1] == 'intervertebral disc' else 'Nucleu pulpos al discului'
            return (f'{part} {ro} {letter}{ORDINAL[match[2]]}',)
    return ()


class Terminology:
    def __init__(self, catalog, descriptions):
        self.entries = {}
        self.by_id = {}
        for row in catalog['structures']:
            key = slug(tidy_name(row['english']))
            if key not in self.entries or row.get('side') == 'stânga':
                self.entries[key] = row
            self.by_id[row['id']] = row
        self.descriptions = descriptions
        self.used = set()

    def record(self, english, category, side=None, *, source, raw, ontology=None):
        key = english.lower()
        phrase = slug(english)
        legacy = LEGACY_IDS.get(key, phrase)
        suffix = '-' + side if side else ''
        id = legacy + suffix
        equivalent = self.by_id.get(id) or self.entries.get(phrase)
        if equivalent and equivalent['category'] != category and category not in ('lymph','brain','adipose'):
            equivalent = None
        fallback = (equivalent.get('latin') or '').strip('()') if equivalent else ''
        term = anatomical_term(english)
        name = term[0] if term else equivalent['name'].strip('()') if equivalent else english
        latin = term[1] if len(term) > 1 else fallback
        if id in self.used:
            id = f'{id}-{slug(raw)}'
        number, base = 2, id
        while id in self.used:
            id = f'{base}-{number}'
            number += 1
        self.used.add(id)
        row = {'id': id, 'name': name, 'english': english, 'category': category,
               'source': source, 'sourceObject': raw}
        if latin:
            row['latin'] = latin
        if side:
            row['side'] = SIDE_TITLES[side]
        if ontology and ontology != '-':
            row['ontology'] = ontology
        # English stays searchable as an alias next to the Romanian synonyms.
        aliases = [alias for alias in ALIASES.get(key, []) if alias.lower() != name.lower()]
        if english.lower() not in {alias.lower() for alias in aliases}:
            aliases.append(english)
        row['aliases'] = aliases
        if category == 'vessel':
            row['subtype'] = 'vein' if re.search(r'vein|vena cava|coronary sinus', key) else 'artery'
        ids = (legacy + suffix, legacy, equivalent['id'] if equivalent else '')
        for description_id in ids:
            if description_id in self.descriptions['items']:
                if description_id != id:
                    row['descriptionId'] = description_id
                break
        return row


class Writer:
    def __init__(self, output, positions, normals, skin, skin_surface):
        self.output = output
        self.positions = positions
        self.normals = normals
        self.offset = 0
        self.rows = []
        self.hashes = set()
        self.totals = Counter()
        self.skin_tree = cKDTree(skin)
        self.skin_surface = skin_surface
        self.bones = []
        self.tucked = {}
        self.bounds = [np.full(3, np.inf), np.full(3, -np.inf)]

    def prepare(self, row, points, faces):
        """Validate, weld, de-duplicate and simplify; returns None for empty or repeated geometry."""
        if not np.isfinite(points).all() or not len(faces) or faces.min() < 0 or faces.max() >= len(points):
            raise ValueError(f'Invalid source geometry: {row["sourceObject"]}')
        category = row['category']
        points, faces = weld(points, faces)
        if not len(faces):
            return None
        geometry_hash = hashlib.sha256(points.tobytes() + faces.tobytes()).digest()
        if geometry_hash in self.hashes:
            return None
        self.hashes.add(geometry_hash)
        return simplify(category, points, faces)

    def mesh(self, row, points, faces):
        prepared = self.prepare(row, points, faces)
        return prepared is not None and self.emit(row, *prepared)

    def emit(self, row, points, faces, normals=None):
        category = row['category']
        if category != 'skin' and row['english'] not in SURFACE_STRUCTURES:
            outside = ~inside_skin(self.skin_surface, points)
            if outside.any():
                points = tuck(self.skin_surface, points)
                self.tucked[row['sourceObject']] = (int(outside.sum()), int((~inside_skin(self.skin_surface, points)).sum()))
                normals = None
        if category == 'bone':
            self.bones.append((row.get('side'), points))
        triangles = points[faces]
        area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        valid = np.linalg.norm(area_normals, axis=1) > 1e-13
        if not valid.any():
            return False
        faces, area_normals = faces[valid], area_normals[valid]
        if normals is not None and len(normals) == len(points):
            vertex_normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
            corner_normals = vertex_normals[faces]
        elif normals is not None and normals.shape == (len(faces), 3, 3):
            corner_normals = normals / np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-20)
        else:
            vertex_normals = np.zeros_like(points)
            for corner in range(3):
                np.add.at(vertex_normals, faces[:, corner], area_normals)
            vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-20)
            corner_normals = vertex_normals[faces]
        coordinates = points[faces].astype('<f4').reshape(-1, 3)
        coordinates.tofile(self.positions)
        np.rint(corner_normals.reshape(-1, 3) * 127).astype('i1').tofile(self.normals)
        row.update(start=self.offset, count=len(coordinates))
        row.setdefault('depth', depth_for(category, row['english'], points, self.skin_tree))
        self.rows.append(row)
        self.offset += len(coordinates)
        self.totals[row['source']] += 1
        self.bounds[0] = np.minimum(self.bounds[0], coordinates.min(axis=0))
        self.bounds[1] = np.maximum(self.bounds[1], coordinates.max(axis=0))
        return True

    def group(self, row, members):
        row.update(start=self.offset, count=0, members=[member['id'] for member in members],
                   depth=min(member['depth'] for member in members))
        self.rows.append(row)

    def finish(self):
        self.output.write_text(json.dumps({
            'bounds': {'min': self.bounds[0].tolist(), 'max': self.bounds[1].tolist()},
            'layers': LAYERS,
            'initialDepth': 0,
            'sources': {key: meta for key, meta in SOURCES.items() if key in self.totals},
            'structures': self.rows,
        }, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')
        print(f'{len(self.rows)} structures; {self.offset // 3:,} triangles; {dict(self.totals)}')
        for name, (before, after) in sorted(self.tucked.items()):
            print(f'  tucked under the skin: {name}: {before} → {after} vertices outside')


def simplify(category, points, faces):
    target = min(TRIANGLE_CAP[category], max(90, int(len(faces) * SIMPLIFY_TO[category])))
    if len(faces) > target:
        points, faces = fast_simplification.simplify(points, faces, target_count=target, agg=5.0)
    return points, faces


def weld(points, faces):
    # HRA exports some vertices repeatedly at material borders. Preserve one source point per location.
    _, picked, inverse = np.unique(np.rint(points * 1e7).astype('i4'), axis=0,
                                   return_index=True, return_inverse=True)
    faces = inverse[faces].astype('i4')
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])
    return points[picked].astype('f8'), faces[valid]


def source_meshes(glb, source):
    for node, path, transform in glb.scene():
        names = [name for _, name in path]
        raw = names[-1]
        if source == HRA_15 and not {'VH_F_ischium', 'VH_F_pubis'}.intersection(names):
            continue
        if 'mesh' not in node or 'VH_F_placenta' in names or 'distal_most_point' in raw:
            continue
        yield node, path, transform


def add_hra(writer, glb, source, terminology, groups, replaced, edits=None):
    for node, path, transform in source_meshes(glb, source):
        raw = path[-1][1]
        extras = node.get('extras', {})
        english, side = name_from_node(raw, extras.get('label', ''))
        side = SIDE_SWAP.get(raw, side)
        category = classify(english, path)
        if raw in replaced:
            continue
        row = terminology.record(english, category, side, source=source, raw=raw,
                                 ontology=extras.get('ontologyid'))
        if extras.get('glb_file_of_single_organs'):
            row['sourceOrgan'] = extras['glb_file_of_single_organs'].removesuffix('&lf;').strip()
        if edits and raw in edits:
            # Remodelled after the usual welding/simplification (sculpted skin, opened vagina).
            prepared = writer.prepare(row, *glb.mesh(node, transform))
            if prepared is None or not writer.emit(row, *edits[raw](*prepared)):
                continue
        elif not writer.mesh(row, *glb.mesh(node, transform)):
            continue
        for _, ancestor in path[:-1]:
            key = (source, ancestor)
            groups[key].append(row)
        if raw in ('VH_F_vagina', 'VH_F_cervix'):
            # These HRA nodes own geometry and a true anatomical subdivision.
            groups[source, raw].append(row)


def hra_meshes(glbs, names):
    meshes = {}
    for glb in glbs:
        for node, path, transform in glb.scene():
            if 'mesh' in node and path[-1][1] in names and path[-1][1] not in meshes:
                meshes[path[-1][1]] = glb.mesh(node, transform)
    return meshes


def female_landmarks(hra, supplement):
    meshes = {}
    for glb in (hra, supplement):
        for node, path, transform in glb.scene():
            if 'mesh' in node and path[-1][1] in (
                    'VH_F_pubis_compact_bone_R', 'VH_F_pubis_compact_bone_L', 'VH_F_ischium_compact_bone_R',
                    'VH_F_ischium_compact_bone_L', 'VH_F_urinary_bladder_neck_smooth_muscle'):
                meshes[path[-1][1]] = glb.mesh(node, transform)
    return Landmarks({side: meshes[f'VH_F_pubis_compact_bone_{side.upper()}'] for side in 'lr'},
                     {side: meshes[f'VH_F_ischium_compact_bone_{side.upper()}'] for side in 'lr'},
                     meshes['VH_F_urinary_bladder_neck_smooth_muscle'])


# Modelled parts that belong to the vulva (the rest: urethra and the perineal muscles).
VULVA_PARTS = ('Mons pubis', 'Labium majus', 'Labium minus', 'Prepuce of clitoris', 'Glans of clitoris',
               'Body of clitoris', 'Crus of clitoris', 'Vestibule of vagina', 'Vaginal orifice',
               'External urethral orifice', 'Bulb of vestibule', 'Greater vestibular gland')
CLITORIS_PARTS = ('Glans of clitoris', 'Body of clitoris', 'Crus of clitoris')


def add_vulva(writer, terminology, vulva):
    rows = []
    for part in vulva.build():
        english, side = part['english'], part['side']
        row = terminology.record(english, part['category'], side, source=MODELLED, raw=f'modelat:{slug(english)}')
        row['sourceOrgan'] = 'Vulva' if english in VULVA_PARTS else 'Perineum' if part['category'] == 'muscle' \
            else 'Urinary bladder'
        row['depth'] = part['depth']
        if writer.emit(row, part['points'], part['faces']):
            rows.append(row)
    for english, names in (('Clitoris', CLITORIS_PARTS), ('Vulva', VULVA_PARTS)):
        members = [row for row in rows if row['english'] in names]
        row = terminology.record(english, 'organ', None, source=MODELLED, raw=f'modelat:{slug(english)}')
        row['sourceOrgan'] = 'Vulva'
        writer.group(row, members)


PELVIS_GROUPS = (
    ('Cervix of uterus', None, ('Vaginal part of cervix', 'Supravaginal part of cervix'), 'Uterus'),
    ('Uterus', None, ('Vaginal part of cervix', 'Supravaginal part of cervix', 'Isthmus of uterus', 'Body of uterus',
                      'Fundus of uterus'), 'Uterus'),
    ('Uterine tube', 'r', ('Isthmus of uterine tube', 'Ampulla of uterine tube', 'Infundibulum of uterine tube',
                           'Fimbria of uterine tube', 'Abdominal ostium of uterine tube'), 'Uterine tube'),
    ('Uterine tube', 'l', ('Isthmus of uterine tube', 'Ampulla of uterine tube', 'Infundibulum of uterine tube',
                           'Fimbria of uterine tube', 'Abdominal ostium of uterine tube'), 'Uterine tube'),
    ('Urinary bladder', None, ('Apex of urinary bladder', 'Body of urinary bladder', 'Fundus of urinary bladder',
                               'Neck of urinary bladder', 'Trigone of urinary bladder', 'Ureteral orifice'),
     'Urinary bladder'),
    ('Levator ani', None, ('Pubococcygeus muscle', 'Iliococcygeus muscle', 'Puborectalis muscle'), 'Pelvic floor'),
)


def add_pelvis(writer, terminology, pelvis):
    """Modelled internal genital organs, bladder, ureters, anal canal and pelvic floor (female_pelvis.py)."""
    rows = []
    for part in pelvis.build():
        english, side = part['english'], part['side']
        row = terminology.record(english, part['category'], side, source=MODELLED, raw=f'modelat:{slug(english)}')
        row['sourceOrgan'] = part['organ'] or 'Pelvis'
        row['depth'] = part['depth']
        if writer.emit(row, part['points'], part['faces'], part.get('normals')):
            rows.append(row)
    for english, side, names, organ in PELVIS_GROUPS:
        side_title = SIDE_TITLES.get(side)
        members = [row for row in rows if row['english'] in names and (side is None or row.get('side') == side_title)]
        if len(members) > 1:
            row = terminology.record(english, 'muscle' if organ == 'Pelvic floor' else 'organ', side,
                                     source=MODELLED, raw=f'modelat:{slug(english)}')
            row['sourceOrgan'] = organ
            writer.group(row, members)


def add_sternum_and_hip_groups(writer, hra, terminology):
    """Split HRA's fused body+xiphoid sternum into `Body of sternum` + `Xiphoid process`, group `Sternum`,
    and create selectable `Ilium`, `Ischium`, `Pubis` and `Hip bone` (`Os coxal`) assemblies on each side."""
    from female_pelvis import split_closed
    st_meshes = hra_meshes((hra,), {'VH_F_sternum'})
    if 'VH_F_sternum' in st_meshes:
        v, f = weld(*st_meshes['VH_F_sternum'])
        v, f = simplify('bone', v, f)
        y_cut = 0.426
        parts = split_closed(v, f, [(lambda p: p[:, 1], y_cut)], lambda p: np.where(p[:, 1] < y_cut, 0, 1), 2)
        st_rows = []
        for row in writer.rows:
            if row.get('id') == 'manubrium':
                row['descriptionId'] = 'manubrium-of-sternum'
                row['sourceOrgan'] = 'Sternum'
                st_rows.append(row)
        specs = (
            ('Xiphoid process', 'xiphoid-process', parts[0]),
            ('Body of sternum', 'body-of-sternum', parts[1]),
        )
        for english, desc_id, part in specs:
            if part is None:
                continue
            rec = terminology.record(english, 'bone', None, source=HRA_110, raw='VH_F_' + slug(english))
            rec['descriptionId'] = desc_id
            rec['sourceOrgan'] = 'Sternum'
            if writer.emit(rec, part[0], part[1], part[2]):
                st_rows.append(rec)
        if len(st_rows) >= 2:
            grp = terminology.record('Sternum', 'bone', None, source=HRA_110, raw='VH_F_Sternum_group')
            grp['sourceOrgan'] = 'Sternum'
            writer.group(grp, st_rows)

    # Hip bone (`Os coxal`) + Ilium, Ischium, Pubis assemblies per side
    for side, side_title in (('l', 'stânga'), ('r', 'dreapta')):
        hip_members = []
        for sub_en in ('Ilium', 'Ischium', 'Pubis'):
            sub_low = sub_en.lower()
            parts = [r for r in writer.rows if r.get('count', 0) > 0 and r.get('category') == 'bone'
                     and r.get('side') == side_title and sub_low in r.get('english', '').lower()]
            hip_members.extend(parts)
            if len(parts) >= 2:
                sub_grp = terminology.record(sub_en, 'bone', side, source=HRA_110, raw=f'VH_F_{sub_low}_{side}')
                writer.group(sub_grp, parts)
        if len(hip_members) >= 2:
            hip_grp = terminology.record('Hip bone', 'bone', side, source=HRA_110, raw=f'VH_F_hip_bone_{side}')
            hip_grp['id'] = f'hip-bone-{side}'
            hip_grp['descriptionId'] = f'hip-bone-{side}'
            for alias in ('coxal', 'os coxal', 'osul coxal', 'os iliac', 'hip bone', 'os coxae'):
                if alias.lower() not in {a.lower() for a in hip_grp['aliases']}:
                    hip_grp['aliases'].append(alias)
            writer.group(hip_grp, hip_members)


def add_groups(writer, terminology, groups):
    for (source, raw), members in groups.items():
        key = re.sub('_[LR](?=_|$)', '', raw)
        if len(members) < 2 or (key not in GROUPS and raw not in GROUPS):
            continue
        english, side = name_from_node(raw, '')
        category = classify(english, [(0, raw)])
        if english == 'Knee joint':
            side_text = SIDE_TITLES[side]
            knee_ligaments = set(row['id'] for row in members)
            members = members + [row for row in writer.rows
                                 if row['source'] == HRA_110 and row['category'] == 'ligament'
                                 and row.get('side') == side_text and row.get('sourceOrgan', '').startswith('VH_F_Ligaments_of_Knee')
                                 and row['id'] not in knee_ligaments]
        row = terminology.record(english, category, side, source=source, raw=raw)
        writer.group(row, members)


def add_muscles(writer, source_dir, terminology, skin):
    source = read_json(source_dir / 'slorksmo-female.json')
    source_skin = next(part for part in source['parts'] if part.get('conceptId') == 'HRA:skin')
    # The derivative applies a stage translation after baking native node transforms.
    shift = skin.min(axis=0) - np.array(source_skin['bounds'][0])
    if not np.allclose(skin.max(axis=0) - shift, source_skin['bounds'][1], atol=.00001):
        raise ValueError('The muscle derivative refers to a different female HRA edition')
    chunks = {}
    legs = defaultdict(list)
    for part in source['parts']:
        if part['system'] != 'donor-muscle' or part['name'].startswith('Rectus femoris'):
            continue
        chunk = part['chunk']
        if chunk not in chunks:
            chunks[chunk] = (source_dir / f'female-{chunk}.bin').read_bytes()
        data = chunks[chunk]
        points = np.frombuffer(data, dtype='<f4', count=part['vertexCount']*3,
                               offset=part['positions']).reshape(-1, 3) + shift
        faces = np.frombuffer(data, dtype='<u4', count=part['indexCount'],
                              offset=part['indices']).reshape(-1, 3)
        english, side = split_side(part['name'])
        row = terminology.record(MUSCLE_ENGLISH.get(english, english), 'muscle', side,
                                 source=LIMB, raw=part['conceptId'])
        prepared = writer.prepare(row, points, faces)
        if prepared is not None:
            legs[side].append((row, *prepared))
    # The donor body is not the HRA body: warp each leg's muscles inside the HRA skin.
    for side, parts in legs.items():
        bones = [points for bone_side, points in writer.bones if bone_side in (SIDE_TITLES[side], None)]
        bones = np.concatenate(bones) if bones else np.empty((0, 3))
        bones = bones[bones[:, 0] > 0] if side == 'l' else bones[bones[:, 0] < 0]
        for row, points, faces in fit_limb(writer.skin_surface, bones, parts, SIDE_TITLES[side]):
            writer.emit(row, points, faces)


def add_bones(writer, directory, terminology):
    data = read_json(directory / 'manifest.json')
    for row in data:
        raw = row['sourceObject']
        english = row['english']
        side = {'stânga': 'l', 'dreapta': 'r', 'left': 'l', 'right': 'r',
                'l': 'l', 'r': 'r'}.get(row.get('side'))
        record = terminology.record(english, 'bone', side, source=BONEHUB, raw=raw)
        for key in ('latin', 'name'):
            if row.get(key):
                record[key] = row[key]
        with np.load(directory / row['file']) as mesh:
            writer.mesh(record, mesh['points'], mesh['faces'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_dir', type=Path)
    parser.add_argument('--bones', type=Path, help='registered BoneHub female mesh directory')
    parser.add_argument('--output', default=ROOT / 'assets/female', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hra = Glb(args.source_dir / 'hra-v110.glb')
    supplement = Glb(args.source_dir / 'hra-v15.glb')
    skin_node, _, skin_transform = next((node, path, transform) for node, path, transform in hra.scene()
                                        if node.get('name') == 'VH_F_skin')
    skin, skin_faces = hra.mesh(skin_node, skin_transform)
    # The surface the viewer draws: penetration tests use exactly this mesh.
    skin_surface = simplify('skin', *weld(skin, skin_faces))
    # The HRA skin has a smooth crotch: sculpt the vulva into it (still one closed surface).
    vulva = Vulva(skin_surface, female_landmarks(hra, supplement))
    skin_surface = vulva.skin
    # Internal genital organs, bladder, ureters, pelvic floor: rebuilt on the same landmarks.
    pelvis = Pelvis(vulva, hra_meshes((hra, supplement), LANDMARK_NODES))

    def lumbar_edit(V, F):
        """Normalize HRA's 6-vertebra lumbar spine to the standard 5 lumbar vertebrae (L1-L5) as in Netter,
        smoothly spanning from T12-L1 (y=0.326 m) down to the L5-S1 disc above the sacrum (y=0.133 m)."""
        P = V.copy()
        y_top = 0.326
        below = P[:, 1] < y_top
        t = (y_top - P[below, 1]) / (y_top - 0.160)
        P[below, 1] = y_top - t * (y_top - 0.133)
        return P, F

    lumbar_nodes = (
        [f'VH_F_lumbar_vertebra_{n}' for n in range(1, 6)]
        + [f'VH_F_intervertebral_disk_of_{o}_lumbar_vertebra' for o in ('first', 'second', 'third', 'fourth')]
        + [f'VH_F_nucleus_pulposus_of_intervertebral_disk_of_{o}_lumbar_vertebra' for o in ('first', 'second', 'third', 'fourth')]
    )
    edits = {'VH_F_skin': lambda *_: vulva.skin, 'VH_F_rectum': pelvis.rectum_edit,
             'VH_F_sigmoid_colon': pelvis.sigmoid_edit,
             'VH_F_mouth_floor': lambda V, F: (np.column_stack([V[:, 0], np.maximum(V[:, 1], 0.688), V[:, 2]]), F),
             'VH_F_left_uterine_artery': pelvis.uterine_vessel_edit, 'VH_F_right_uterine_artery': pelvis.uterine_vessel_edit,
             'VH_F_left_uterine_vein': pelvis.uterine_vessel_edit, 'VH_F_right_uterine_vein': pelvis.uterine_vessel_edit,
             **{node: lumbar_edit for node in lumbar_nodes}}
    terminology = Terminology(read_json(ROOT / 'assets/catalog.json'),
                              read_json(ROOT / 'assets/descriptions.json'))
    groups = defaultdict(list)
    replaced = set(PELVIS_REPLACED) | {
        'VH_F_lumbar_vertebra_6',
        'VH_F_intervertebral_disk_of_fifth_lumbar_vertebra',
        'VH_F_nucleus_pulposus_of_intervertebral_disk_of_fifth_lumbar_vertebra',
        'VH_F_set_of_upper_jaw_teeth',
        'VH_F_set_of_lower_jaw_teeth',
        'VH_F_gingiva_of_upper_jaw',
        'VH_F_gingiva_of_lower_jaw',
        'VH_F_sternum',
    }
    with (args.output / 'positions.bin').open('wb') as positions, (args.output / 'normals.bin').open('wb') as normals:
        writer = Writer(args.output / 'catalog.json', positions, normals, skin, skin_surface)
        add_hra(writer, hra, HRA_110, terminology, groups, replaced, edits)
        add_sternum_and_hip_groups(writer, hra, terminology)
        add_vulva(writer, terminology, vulva)
        add_pelvis(writer, terminology, pelvis)
        add_hra(writer, supplement, HRA_15, terminology, groups, replaced)
        add_muscles(writer, args.source_dir, terminology, skin)
        # BoneHub bones (with repaired right forearm & seated elbows) + Z-Anatomy hands and soft structures.
        fill(writer, terminology, SOURCES, args.source_dir)
        add_groups(writer, terminology, groups)
        extra_group_specs = [
            ('corrugator-supercilii', 'Corrugator supercilii muscle', 'Mușchiul corugator al sprâncenei (sprâncenos)',
             'Musculus corrugator supercilii', 'muscle',
             lambda r: r['id'] in ('corrugator-supercilii-l', 'corrugator-supercilii-r'),
             ['corugator', 'corrugator supercilii', 'sprâncenos', 'mușchiul corugator']),
            ('masseter-muscle', 'Masseter muscle', 'Mușchiul maseter', 'Musculus masseter', 'muscle',
             lambda r: r['id'] in ('superficial-part-of-masseter-l', 'deep-part-of-masseter-l',
                                   'superficial-part-of-masseter-r', 'deep-part-of-masseter-r'),
             ['maseter', 'masseter', 'mușchiul maseter']),
            ('sesamoid-bones-of-hand', 'Sesamoid bones of hand', 'Oase sesamoide ale mâinii (police)',
             'Ossa sesamoidea manus', 'bone',
             lambda r: r['id'] in ('sesamoid-bones-of-hand-l', 'sesamoid-bones-of-hand-r'),
             ['sesamoide mana', 'sesamoide police', 'oasele sesamoide ale policelui']),
            ('sesamoid-bones-of-foot', 'Sesamoid bones of foot', 'Oase sesamoide ale piciorului',
             'Ossa sesamoidea pedis', 'bone',
             lambda r: r['id'] in ('sesamoid-bones-of-foot-l', 'sesamoid-bones-of-foot-r'),
             ['sesamoide picior', 'sesamoide haluce']),
            ('temporal-fascia', 'Temporal fascia', 'Fascia temporală', 'Fascia temporalis', 'ligament',
             lambda r: r['id'] in ('temporal-fascia-l', 'temporal-fascia-r'),
             ['fascia temporala', 'aponevroza temporala']),
            ('masseteric-fascia', 'Masseteric fascia', 'Fascia maseterină', 'Fascia masseterica', 'ligament',
             lambda r: r['id'] in ('masseteric-fascia-l', 'masseteric-fascia-r'),
             ['fascia maseterina', 'fascia parotidomaseterina']),
            ('thoracolumbar-fascia', 'Thoracolumbar fascia', 'Fascia toracolombară', 'Fascia thoracolumbalis', 'ligament',
             lambda r: r['id'] in ('thoracolumbar-fascia-l', 'thoracolumbar-fascia-r'),
             ['fascia toracolombara', 'aponevroza lombara', 'fascia lumbodorsala']),
            ('flexor-retinaculum-of-hand', 'Flexor retinaculum of hand', 'Retinaculul flexorilor mâinii (lig. carpian transvers)',
             'Retinaculum musculorum flexorum manus', 'ligament',
             lambda r: r['id'] in ('flexor-retinaculum-of-hand-l', 'flexor-retinaculum-of-hand-r'),
             ['retinaculul flexorilor', 'ligamentul carpian transvers', 'canalul carpian']),
            ('extensor-retinaculum-of-hand', 'Extensor retinaculum of hand', 'Retinaculul extensorilor mâinii',
             'Retinaculum musculorum extensorum manus', 'ligament',
             lambda r: r['id'] in ('extensor-retinaculum-of-hand-l', 'extensor-retinaculum-of-hand-r'),
             ['retinaculul extensorilor mainii', 'ligamentul inelar dorsal al carpului']),
            ('palmar-aponeurosis', 'Palmar aponeurosis', 'Aponevroza palmară', 'Aponeurosis palmaris', 'ligament',
             lambda r: r['id'] in ('palmar-aponeurosis-l', 'palmar-aponeurosis-r'),
             ['aponevroza palmara', 'dupuytren']),
            ('calcaneal-tendon', 'Calcaneal tendon', 'Tendonul calcanean (tendonul lui Achile)', 'Tendo calcaneus (Achillis)', 'ligament',
             lambda r: r['id'] in ('calcaneal-tendon-l', 'calcaneal-tendon-r'),
             ['tendonul lui achile', 'tendonul ahilian', 'tendonul calcanean', 'achilles tendon', 'ahile']),
            ('plantar-aponeurosis', 'Plantar aponeurosis', 'Aponevroza plantară', 'Aponeurosis plantaris', 'ligament',
             lambda r: r['id'] in ('plantar-aponeurosis-l', 'plantar-aponeurosis-r'),
             ['aponevroza plantara', 'fasciita plantara', 'fascia plantara']),
            ('extensor-retinaculum-of-ankle', 'Extensor retinaculum of ankle', 'Retinaculul extensorilor gleznei',
             'Retinaculum musculorum extensorum pedis', 'ligament',
             lambda r: r['id'] in ('extensor-retinaculum-of-ankle-l', 'extensor-retinaculum-of-ankle-r'),
             ['retinaculul extensorilor gleznei', 'ligamentul frondiform']),
            ('flexor-retinaculum-of-ankle', 'Flexor retinaculum of ankle', 'Retinaculul flexorilor gleznei (lig. laciniat)',
             'Retinaculum musculorum flexorum pedis', 'ligament',
             lambda r: r['id'] in ('flexor-retinaculum-of-ankle-l', 'flexor-retinaculum-of-ankle-r'),
             ['retinaculul flexorilor gleznei', 'ligamentul laciniat', 'canalul tarsian']),
            ('fibular-retinaculum', 'Fibular retinaculum', 'Retinaculul mușchilor fibulari (peronieri)',
             'Retinaculum musculorum fibularium', 'ligament',
             lambda r: r['id'] in ('fibular-retinaculum-l', 'fibular-retinaculum-r'),
             ['retinaculul fibularilor', 'retinaculul peronierilor']),
            ('vertebral-column', 'Vertebral column', 'Coloana vertebrală', 'Columna vertebralis', 'bone',
             lambda r: r['category'] == 'bone' and ('vertebra' in r['english'].lower() or r['id'] in ('sacrum', 'coccyx')),
             ['coloana vertebrala', 'rahis', 'sira spinarii', 'vertebre']),
            ('thoracic-skeleton', 'Thoracic skeleton', 'Scheletul toracelui (cușca toracică)', 'Compages thoracis', 'bone',
             lambda r: r['category'] == 'bone' and (
                 r['id'] in ('manubrium-of-sternum', 'body-of-sternum', 'xiphoid-process')
                 or r['id'].endswith(('-rib-l', '-rib-r')) or 'thoracic vertebra' in r['english'].lower()
             ),
             ['cusca toracica', 'scheletul toracelui', 'torace osos', 'coaste']),
            ('bony-pelvis', 'Bony pelvis', 'Bazinul osos (pelvisul)', 'Pelvis', 'bone',
             lambda r: r['category'] == 'bone' and (
                 r['id'] in ('sacrum', 'coccyx') or re.search(r'\b(ilium|ischium|pubis|hip bone)\b', r['english'].lower())
             ),
             ['bazin', 'bazinul osos', 'pelvis', 'centura pelviana']),
            ('carpal-bones', 'Carpal bones', 'Oasele carpului', 'Ossa carpi', 'bone',
             lambda r: r['id'].removesuffix('-l').removesuffix('-r') in {
                 'scaphoid-bone', 'lunate-bone', 'triquetrum-bone', 'pisiform-bone',
                 'trapezium-bone', 'trapezoid-bone', 'capitate-bone', 'hamate-bone'
             },
             ['carp', 'oasele carpului', 'carpiene', 'masivul carpian']),
            ('tarsal-bones', 'Tarsal bones', 'Oasele tarsului', 'Ossa tarsi', 'bone',
             lambda r: r['id'].removesuffix('-l').removesuffix('-r') in {
                 'talus', 'calcaneus', 'navicular-bone', 'cuboid-bone',
                 'medial-cuneiform-bone', 'intermediate-cuneiform-bone', 'lateral-cuneiform-bone'
             },
             ['tars', 'oasele tarsului', 'tarsiene']),
            ('occipitofrontalis-muscle', 'Occipitofrontalis muscle', 'Mușchiul occipitofrontal (epicranian)',
             'Musculus occipitofrontalis', 'muscle',
             lambda r: r['category'] == 'muscle' and r['id'].startswith(('frontalis-', 'occipitalis-')),
             ['occipitofrontal', 'epicranian', 'epicranius']),
            ('erector-spinae-muscle', 'Erector spinae muscle', 'Mușchiul erector spinal (sacrospinal)',
             'Musculus erector spinae', 'muscle',
             lambda r: r['category'] == 'muscle' and r['id'].startswith(('iliocostalis-', 'longissimus-', 'spinalis-')),
             ['erector spinal', 'masa comuna', 'sacrospinal']),
            ('triceps-surae-muscle', 'Triceps surae muscle', 'Mușchiul triceps sural', 'Musculus triceps surae', 'muscle',
             lambda r: r['category'] == 'muscle' and ('gastrocnemius' in r['id'] or r['id'].startswith('soleus')),
             ['triceps sural', 'molet']),
            ('iliopsoas-muscle', 'Iliopsoas muscle', 'Mușchiul iliopsoas', 'Musculus iliopsoas', 'muscle',
             lambda r: r['category'] == 'muscle' and r['id'].startswith(('psoas-major', 'iliacus')),
             ['iliopsoas', 'psoas iliac']),
            ('quadriceps-femoris-muscle', 'Quadriceps femoris muscle', 'Mușchiul cvadriceps femural',
             'Musculus quadriceps femoris', 'muscle',
             lambda r: r['category'] == 'muscle' and r['id'].startswith(('rectus-femoris', 'vastus-')),
             ['cvadriceps', 'cvadriceps femural', 'quadriceps']),
            ('rotator-cuff', 'Rotator cuff', 'Coafa rotatorilor', 'Musculi rotatorii humeri', 'muscle',
             lambda r: r['category'] == 'muscle' and r['id'].startswith(('supraspinatus', 'infraspinatus', 'teres-minor', 'subscapularis')),
             ['coafa rotatorilor', 'mansonul rotatorilor']),
            ('hamstring-muscles', 'Hamstring muscles', 'Mușchii ischiogambieri', 'Musculi regiones femoris posterioris', 'muscle',
             lambda r: r['category'] == 'muscle' and ('biceps-femoris' in r['id'] or r['id'].startswith(('semitendinosus', 'semimembranosus'))),
             ['ischiogambieri', 'hamstrings']),
            ('pes-anserinus', 'Pes anserinus', 'Laba de gâscă (pes anserinus)', 'Pes anserinus', 'muscle',
             lambda r: r['category'] == 'muscle' and r['id'].startswith(('sartorius', 'gracilis', 'semitendinosus')),
             ['laba de gasca', 'pes anserinus']),
            ('palatine-tonsils', 'Palatine tonsils', 'Amigdalele palatine', 'Tonsillae palatinae', 'lymph',
             lambda r: r['id'].startswith('palatine-tonsil'),
             ['amigdale', 'amigdale palatine']),
            ('waldeyer-tonsillar-ring', 'Tonsillar ring', 'Inelul limfatic faringian (Waldeyer)', 'Anulus lymphoideus pharyngis (Waldeyer)', 'lymph',
             lambda r: r['id'].startswith(('palatine-tonsil', 'pharyngeal-tonsil', 'lingual-tonsil')),
             ['inelul waldeyer', 'inelul limfatic faringian', 'waldeyer']),
            ('jugular-lymphatic-trunk', 'Jugular lymphatic trunk', 'Trunchiul limfatic jugular', 'Truncus jugularis', 'lymph',
             lambda r: r['id'].startswith('jugular-lymphatic-trunk'),
             ['trunchiul jugular', 'trunchiul limfatic jugular']),
            ('subclavian-lymphatic-trunk', 'Subclavian lymphatic trunk', 'Trunchiul limfatic subclavicular', 'Truncus subclavius', 'lymph',
             lambda r: r['id'].startswith('subclavian-lymphatic-trunk'),
             ['trunchiul subclavicular', 'trunchiul limfatic subclavicular']),
            ('bronchomediastinal-lymphatic-trunk', 'Bronchomediastinal lymphatic trunk', 'Trunchiul limfatic bronhomediastinal', 'Truncus bronchomediastinalis', 'lymph',
             lambda r: r['id'].startswith('bronchomediastinal-lymphatic-trunk'),
             ['trunchiul bronhomediastinal', 'trunchiul limfatic bronhomediastinal']),
            ('lumbar-lymphatic-trunk', 'Lumbar lymphatic trunk', 'Trunchiul limfatic lombar', 'Truncus lumbalis', 'lymph',
             lambda r: r['id'].startswith('lumbar-lymphatic-trunk'),
             ['trunchiul lombar', 'trunchiul limfatic lombar']),
            ('submandibular-lymph-nodes', 'Submandibular lymph nodes', 'Ganglionii limfatici submandibulari', 'Nodi lymphoidei submandibulares', 'lymph',
             lambda r: r['id'].startswith('submandibular-lymph-nodes'),
             ['ganglioni submandibulari', 'ganglioni submentonieri']),
            ('cervical-lymph-nodes', 'Cervical lymph nodes', 'Ganglionii limfatici cervicali', 'Nodi lymphoidei cervicales', 'lymph',
             lambda r: r['id'].startswith('cervical-lymph-nodes'),
             ['ganglioni cervicali', 'ganglioni laterocervicali', 'kuttner']),
            ('supraclavicular-lymph-nodes', 'Supraclavicular lymph nodes', 'Ganglionii limfatici supraclaviculari', 'Nodi lymphoidei supraclaviculares', 'lymph',
             lambda r: r['id'].startswith('supraclavicular-lymph-nodes'),
             ['ganglioni supraclaviculari', 'ganglionul virchow', 'virchow troisier', 'troisier']),
            ('axillary-lymph-nodes', 'Axillary lymph nodes', 'Ganglionii limfatici axilari', 'Nodi lymphoidei axillares', 'lymph',
             lambda r: r['id'].startswith('axillary-lymph-nodes'),
             ['ganglioni axilari', 'ganglion santinela', 'ganglionul sorgius']),
            ('cubital-lymph-nodes', 'Cubital lymph nodes', 'Ganglionii limfatici cubitali și vasele brahiale', 'Nodi lymphoidei cubitales', 'lymph',
             lambda r: r['id'].startswith('cubital-lymph-nodes'),
             ['ganglioni cubitali', 'ganglioni epitrohleeni']),
            ('parasternal-lymph-nodes', 'Parasternal lymph nodes', 'Ganglionii limfatici parasternali (mamari interni)', 'Nodi lymphoidei parasternales', 'lymph',
             lambda r: r['id'].startswith('parasternal-lymph-nodes'),
             ['ganglioni parasternali', 'ganglioni mamari interni']),
            ('lumbar-lymph-nodes', 'Lumbar lymph nodes', 'Ganglionii limfatici lombari (paraaortici / paracavi)', 'Nodi lymphoidei lumbales', 'lymph',
             lambda r: r['id'].startswith('lumbar-lymph-nodes'),
             ['ganglioni lombari', 'ganglioni paraaortici', 'ganglioni paracavi']),
            ('iliac-lymph-nodes', 'Iliac lymph nodes', 'Ganglionii limfatici iliaci', 'Nodi lymphoidei iliaci', 'lymph',
             lambda r: r['id'].startswith('iliac-lymph-nodes'),
             ['ganglioni iliaci', 'ganglioni pelvieni']),
            ('inguinal-lymph-nodes', 'Inguinal lymph nodes', 'Ganglionii limfatici inghinali', 'Nodi lymphoidei inguinales', 'lymph',
             lambda r: r['id'].startswith('inguinal-lymph-nodes'),
             ['ganglioni inghinali', 'ganglionul cloquet', 'rosenmuller']),
            ('popliteal-lymph-nodes', 'Popliteal lymph nodes', 'Ganglionii limfatici poplitei', 'Nodi lymphoidei poplitei', 'lymph',
             lambda r: r['id'].startswith('popliteal-lymph-nodes'),
             ['ganglioni poplitei']),
            ('lymphatic-system-trunks', 'Lymphatic trunks and ducts', 'Trunchiurile și colectoarele limfatice mari', 'Trunci et ductus lymphatici', 'lymph',
             lambda r: r['id'] in ('cisterna-chyli', 'thoracic-duct', 'right-lymphatic-duct', 'intestinal-lymphatic-trunk')
             or r['id'].startswith(('jugular-lymphatic-trunk', 'subclavian-lymphatic-trunk', 'bronchomediastinal-lymphatic-trunk', 'lumbar-lymphatic-trunk')),
             ['vase limfatice', 'colectoare limfatice', 'trunchiuri limfatice']),
        ]
        existing_by_id = {r['id']: r for r in writer.rows}
        for gid, eng, ro, lat, cat, pred, al_list in extra_group_specs:
            if gid in existing_by_id:
                ex = existing_by_id[gid]
                ex['name'] = ro
                ex['category'] = cat
                ex['latin'] = lat
                ex['descriptionId'] = gid
                ex['aliases'] = list(dict.fromkeys(ex.get('aliases', []) + al_list))
                continue
            members = [r for r in writer.rows if r.get('count', 0) > 0 and pred(r)]
            if len(members) >= 2:
                grp = terminology.record(eng, cat, None, source=MODELLED, raw='modelat:' + gid)
                grp['id'] = gid
                grp['name'] = ro
                grp['latin'] = lat
                grp['descriptionId'] = gid
                grp['aliases'] = list(dict.fromkeys(grp.get('aliases', []) + al_list))
                writer.group(grp, members)
                existing_by_id[gid] = grp
        writer.finish()
    # System bar data (system / level / regions per structure, top-level systems and regions).
    annotate(args.output)


if __name__ == '__main__':
    main()
