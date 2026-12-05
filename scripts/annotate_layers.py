#!/usr/bin/env python3
"""Annotate an atlas catalog with body-system layers for the system bar.

Writes onto every structure of ``<dir>/catalog.json`` (in place, idempotent):

* ``system``  – one of SYSTEM_KEYS (heart parts: ``arterial`` + ``alsoIn: ["venous"]``)
* ``level``   – integer >= 1 inside its system; the UI shows levels 1..L
* ``regions`` – subset of REGION_KEYS, from landmark planes derived from the skeleton

and the top-level ``systems`` and ``regions`` objects.  Everything is recomputed
from names and ``positions.bin`` on every run, so re-running gives identical output.

Usage:  python scripts/annotate_layers.py [asset_dir ...] [--dump metrics.json]
Import: ``from annotate_layers import annotate; annotate(Path('assets/female'))``
Requires numpy and scipy (same environment as pack_female.py).
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import zlib

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]

SYSTEM_KEYS = ['skeletal', 'connective', 'muscular', 'arterial', 'venous', 'lymphatic', 'nervous',
               'respiratory', 'digestive', 'endocrine', 'urogenital', 'integumentary']
SYSTEM_LABELS = {
    'skeletal': 'Sistem osos', 'connective': 'Țesut conjunctiv', 'muscular': 'Sistem muscular',
    'arterial': 'Sistem arterial', 'venous': 'Sistem venos', 'lymphatic': 'Sistem limfatic',
    'nervous': 'Sistem nervos', 'respiratory': 'Sistem respirator', 'digestive': 'Sistem digestiv',
    'endocrine': 'Sistem endocrin', 'urogenital': 'Sistem urogenital', 'integumentary': 'Tegument',
}
MUSCLE_LEVELS = 7
# Raw level labels; levels a body does not use are dropped and the rest renumbered 1..L.
LEVEL_LABELS = {
    'skeletal': ['Schelet axial', 'Schelet apendicular'],
    'connective': ['Articulații, discuri și cartilaje', 'Ligamente și membrane', 'Fascii'],
    'arterial': ['Trunchiuri principale', 'Ramuri de ordinul I', 'Artere regionale', 'Ramuri mici',
                 'Ramuri fine'],
    'venous': ['Trunchiuri principale', 'Afluenți de ordinul I', 'Vene regionale', 'Afluenți mici',
               'Vene fine'],
    'lymphatic': ['Organe limfoide', 'Ganglioni și vase limfatice'],
    'nervous': ['Sistem nervos central', 'Nervi cranieni, plexuri și trunchiuri', 'Nervi periferici',
                'Ramuri nervoase'],
    'respiratory': ['Căi respiratorii', 'Plămâni'],
    'digestive': ['Tub digestiv, pancreas și căi biliare', 'Ficat, vezică biliară și glande salivare',
                  'Peritoneu, mezouri și omentum'],
    'endocrine': ['Glande endocrine'],
    'urogenital': ['Aparat urinar', 'Organe genitale interne', 'Organe genitale externe și glanda mamară'],
    'integumentary': ['Țesut adipos și sân', 'Piele'],
}

REGION_KEYS = ['head-neck', 'thorax', 'abdomen', 'pelvis-perineum', 'back',
               'upper-limb-r', 'upper-limb-l', 'lower-limb-r', 'lower-limb-l']
REGION_LABELS = {
    'head-neck': 'Cap și gât', 'thorax': 'Torace', 'abdomen': 'Abdomen',
    'pelvis-perineum': 'Pelvis și perineu', 'back': 'Spate',
    'upper-limb-r': 'Membrul superior drept', 'upper-limb-l': 'Membrul superior stâng',
    'lower-limb-r': 'Membrul inferior drept', 'lower-limb-l': 'Membrul inferior stâng',
}
HEAD, THORAX, ABDOMEN, PELVIS, BACK, ULR, ULL, LLR, LLL = range(9)
REGION_SHARE = 0.10        # a structure joins every region holding >= 10 % of its vertices
REGION_VERTICES = 3000     # ... or at least this many (the skin envelope)
CAVITY_SHARE = 0.25        # thorax + abdomen together only when the smaller side holds >= 25 %
ABDOMINAL_VISCERA = (r'kidney', r'renal', r'suprarenal', r'adrenal', r'liver', r'hepat', r'gallbladder', r'stomach',
                     r'spleen', r'splenic', r'pancrea', r'duoden', r'jejun', r'ileum', r'colon', r'caecum', r'append',
                     r'omentum', r'mesocolon', r'biliary', r'bile', r'cystic', r'porta hepatis')
THORACIC_VISCERA = (r'lung', r'bronch', r'pleura', r'heart', r'atrium', r'ventricle', r'pericard', r'thymus',
                    r'papillary', r'valve', r'interventricular', r'cardiac')
BACK_SHARE = 0.25
BACK_SYSTEMS = {'skeletal', 'connective', 'muscular', 'arterial', 'venous', 'lymphatic', 'nervous',
                'integumentary'}
GENERATED = ('system', 'level', 'regions', 'alsoIn')


# --------------------------------------------------------------------------- names

def words(row):
    return ' '.join(str(row.get(key) or '') for key in ('english', 'id')).lower()


def english(row):
    return re.sub(r'\s+', ' ', str(row.get('english') or row.get('id') or '')).strip().lower()


def context(row):
    """English name plus the source organ (HRA parts such as 'Anterosuperior segment' of VH_F_Liver)."""
    return f"{english(row)} {str(row.get('sourceOrgan') or '').lower().replace('_', ' ')}".strip()


def bare(name):
    """English name without side words, so 'left renal artery' == 'renal artery'."""
    name = re.sub(r'\b(left|right)\s+', '', name)
    return re.sub(r'\s+', ' ', name).strip()


def has(text, *patterns):
    return any(re.search(pattern, text) for pattern in patterns)


HEART = (r'\b(left|right) (atrium|ventricle)\b', r'^heart\b', r'cardiac (atrium|chamber)', r'heart (ventricle|valve)',
         r'interventricular septum', r'\b(aortic|mitral|tricuspid|pulmonary) valve', r'papillary muscle')
EYE = (r'\beye\b', r'eyeball', r'choroid', r'ciliary (body|processes|muscle)', r'cornea', r'\biris\b', r'\blens\b',
       r'retina', r'sclera', r'\bpupil\b', r'macula lutea', r'fovea', r'optic disc', r'ora serrata', r'conjunctiva',
       r'vitreous', r'trabecular meshwork', r'aqueous humor', r'scleral venous sinus')
BRAIN = (r'gyr(us|i)\b', r'lobule', r'vermis', r'^pons\b', r'midbrain', r'medulla oblongata', r'corpus callosum',
         r'peduncle', r'flocculus', r'culmen', r'declive', r'lingula of cerebellum', r'tonsil of cerebellum',
         r'cuneus', r'occipital pole', r'temporal (pole|plane)', r'interpeduncular', r'lat_fis', r'spinal cord',
         r'spinal dura', r'dura mater', r'hippocampus', r'cerebell', r'cerebr', r'\bbrain\b')
ENDOCRINE = (r'thyroid gland', r'parathyroid', r'suprarenal gland', r'adrenal', r'hypophysis', r'pituitary',
             r'pineal')
RESPIRATORY_ORGAN = (r'bronch', r'\blungs?\b', r'trachea', r'epiglottis', r'larynx', r'nasopharynx',
                     r'nasal cavity', r'pleura', r'lung hilus')
LARYNX_CONNECTIVE = (r'arytenoid cartilage', r'cricoid', r'thyroid cartilage', r'epiglottic cartilage',
                     r'corniculate', r'trachea cartilage', r'cartilage of .*bronch', r'cricothyroid ligament',
                     r'thyrohyoid ligament', r'quadrangular membrane', r'cricopharyngeal ligament')
DIGESTIVE_PERITONEUM = (r'omentum', r'mesocolon', r'meso-appendix', r'mesentery', r'peritone',
                        r'epiploic appendage', r'uterovesical pouch')
DIGESTIVE_GLAND = (r'\bliver\b', r'hepatis', r'hepatic segment', r'gallbladder', r'parotid', r'submandibular', r'sublingual',
                   r'caudate lobe', r'quadrate lobe', r'^(antero|postero|supero|infero)\w* segment')
DIGESTIVE = (r'oesophag', r'esophag', r'stomach', r'duoden', r'jejun', r'ileum', r'ileocecal', r'colon',
             r'caecum', r'cecum', r'append', r'rectum', r'pancrea', r'bile', r'biliary', r'hepatic duct',
             r'cystic duct', r'hepatopancreatic', r'tongue', r'papilla$', r'gingiva', r'palate', r'buccal mucosa',
             r'frenulum of (upper|lower) lip', r'mouth', r'oropharynx', r'laryngopharynx', r'small intestine')
LIVER_LIGAMENT = (r'falciform', r'coronary ligament of liver', r'triangular ligament of liver',
                  r'round ligament of liver', r'ligamentum venosum', r'hepatoduodenal')
UROGENITAL_LIGAMENT = (r'broad ligament', r'cardinal ligament', r'ovarian ligament', r'round ligament of uterus',
                       r'suspensory ligament of ovary', r'uterosacral', r'mesosalpinx', r'mesovarium',
                       r'median umbilical')
URINARY = (r'kidney', r'renal (pelvis|column|papilla|pyramid|medulla)', r'calyx', r'ureter', r'urinary bladder',
           r'urethra')
GENITAL_INTERNAL = (r'prostate', r'seminal gland', r'ductus deferens', r'ejaculatory', r'epididymis', r'testis',
                    r'uter', r'cervi', r'vagina', r'ovar', r'fallopian', r'oviduct')
GENITAL_EXTERNAL = (r'penis', r'scrotum', r'clitoris', r'labium', r'vulva', r'mons pubis', r'vestibul',
                    r'vaginal orifice')
BREAST = (r'mammary', r'lactiferous', r'nipple', r'areola')
LYMPH_ORGAN = (r'spleen', r'thymus', r'tonsil')
FASCIA = (r'iliotibial tract', r'\bfascia\b(?! latae)', r'^(deep |superficial )?fascia', r'retinacul', r'aponeurosis')
SPINE = (r'vertebra', r'sacrum', r'coccyx', r'intervertebral', r'nucleus pulposus', r'longitudinal ligament',
         r'ligamenta flava', r'interspinous ligament', r'supraspinous ligament', r'nuchal ligament',
         r'spinal cord', r'cauda equina', r'spinal dura', r'spinal ganglion', r'root of spinal nerve')
UPPER_LIMB_BONE = (r'humerus', r'radius', r'ulna\b', r'scaphoid', r'lunate', r'triquetrum', r'triquetral', r'pisiform',
                   r'trapezium', r'trapezoid bone', r'capitate', r'hamate', r'metacarpal', r'of hand', r'\bfinger\b')
LOWER_LIMB_BONE = (r'femur', r'patella', r'tibia', r'fibula', r'talus', r'calcaneus', r'navicular', r'cuboid',
                   r'cuneiform', r'metatarsal', r'of foot', r'\btoe\b', r'hallux', r'sesamoid', r'enthesis', r'intercondylar')


def classify(row, retry=False):
    """Return (system, alsoIn) from category and names.  Groups are resolved later."""
    category, name = row['category'], english(row)
    text = words(row)
    if category == 'skin' or category == 'adipose':
        return 'integumentary', None
    if category in ('bone', 'tooth'):
        return 'skeletal', None
    if category == 'vessel':
        return ('venous' if row.get('subtype') == 'vein' else 'arterial'), None
    if category == 'nerve' or category == 'brain':
        return ('endocrine' if has(name, *ENDOCRINE) else 'nervous'), None
    if category == 'lymph':
        return 'lymphatic', None
    if has(name, *HEART):
        return 'arterial', ['venous']
    if category == 'muscle':
        if has(name, *EYE):
            return 'nervous', None
        if has(name, r'bladder'):
            return 'urogenital', None
        if has(name, *FASCIA):
            return 'connective', None
        return 'muscular', None
    if category in ('ligament', 'joint', 'cartilage'):
        if has(name, *LARYNX_CONNECTIVE):
            return 'respiratory', None
        if has(name, *LIVER_LIGAMENT):
            return 'digestive', None
        if has(name, *UROGENITAL_LIGAMENT):
            return 'connective', None  # peritoneal folds/ligaments: Țesut conjunctiv, not shown with the organs
        if has(name, r'suspensory ligament of breast'):
            return 'integumentary', None
        if has(name, r'suspensory ligament of lens'):
            return 'nervous', None
        return 'connective', None
    # organ
    if has(name, r'\b(brachiocephalic|celiac|coeliac|pulmonary) trunk'):
        return 'arterial', None
    if has(name, *ENDOCRINE):
        return 'endocrine', None
    if has(name, *EYE):
        return 'nervous', None
    if has(name, *UROGENITAL_LIGAMENT):
        return 'connective', None
    if has(name, *DIGESTIVE_PERITONEUM):
        return 'digestive', None
    if has(name, r'uvula of palate', r'soft palate'):
        return 'digestive', None
    if has(name, *BRAIN):
        return 'nervous', None
    if has(name, *RESPIRATORY_ORGAN):
        return 'respiratory', None
    if has(name, *LYMPH_ORGAN):
        return 'lymphatic', None
    if has(name, r'interlobar adipose'):
        return 'integumentary', None
    if has(name, *BREAST):
        return 'urogenital', None
    if has(name, r'labium majus'):
        return 'integumentary', None   # skin fold over a fat pad, like the mons: shown with the integument
    if has(name, r'buccal mucosa', r'frenulum of (upper|lower) lip'):
        # lining of the lips and cheeks (and the lip frenula): in front of both dental arches. With the digestive
        # system it hid the teeth and jaws, so it is shown with the integument (under the skin of the face).
        return 'integumentary', None
    if has(name, *URINARY, *GENITAL_INTERNAL, *GENITAL_EXTERNAL):
        return 'urogenital', None
    if has(name, *DIGESTIVE_GLAND, *DIGESTIVE):
        return 'digestive', None
    if has(name, r'vertebral column', r'^pelvis$', r'^ilium$', r'^ischium$', r'^pubis$'):
        return 'skeletal', None
    if row.get('sourceOrgan') and not retry:   # e.g. HRA "Cornua" belongs to VH_F_Uterus
        source = re.sub(r'^(vh|3d|sbu|nih)[_-]+(f[_-]+)?', '', row['sourceOrgan'].lower()).replace('_', ' ')
        return classify({**row, 'english': f'{row.get("english", "")} {source}'}, retry=True)
    raise ValueError(f'unclassified organ: {row["id"]} / {row.get("english")} ({text})')


# --------------------------------------------------------------------------- name levels

TRUNK_ARTERIES = {'ascending aorta', 'aortic arch', 'arch of aorta', 'thoracic aorta', 'abdominal aorta',
                  'descending aorta', 'aorta', 'pulmonary trunk', 'bifurcation of pulmonary trunk'}
TRUNK_VEINS = {'superior vena cava', 'inferior vena cava', 'inferior vena cava (abdominal part)',
               'inferior vena cava (thoracic part)', 'vena cava', 'superior pulmonary vein',
               'inferior pulmonary vein'}
FIRST_ARTERIES = {'brachiocephalic trunk', 'common carotid artery', 'common carotid artery plus branches',
                  'subclavian artery', 'coeliac trunk', 'celiac trunk', 'superior mesenteric artery',
                  'inferior mesenteric artery', 'renal artery', 'common iliac artery', 'pulmonary artery',
                  'coronary artery'}
FIRST_VEINS = {'brachiocephalic vein', 'internal jugular vein', 'subclavian vein', 'common iliac vein',
               'renal vein', 'hepatic portal vein', 'hepatic veins', 'hepatic vein', 'azygos vein',
               'coronary sinus'}
REGIONAL_ARTERIES = {
    'axillary artery', 'brachial artery', 'deep brachial artery', 'radial artery', 'ulnar artery',
    'femoral artery', 'deep femoral artery', 'popliteal artery', 'anterior tibial artery',
    'posterior tibial artery', 'fibular artery', 'dorsalis pedis artery', 'external carotid artery',
    'internal carotid artery', 'external iliac artery', 'internal iliac artery',
    'anterior division of internal iliac artery', 'posterior division of internal iliac artery',
    'vertebral artery', 'basilar artery', 'splenic artery', 'common hepatic artery', 'hepatic artery',
    'hepatic artery proper', 'proper hepatic artery', 'left gastric artery', 'gastroduodenal artery',
    'internal thoracic artery', 'thyrocervical trunk', 'costocervical trunk', 'subscapular artery',
    'thoraco-acromial artery', 'superior lobar artery of right lung', 'middle lobar artery of right lung',
    'inferior lobar artery of right lung', 'anterior cerebral artery', 'middle cerebral artery (m1-segment)',
    'posterior cerebral artery', 'ileocolic artery', 'right colic artery', 'middle colic artery',
    'left colic artery', 'facial artery', 'lingual artery', 'maxillary artery', 'superficial temporal artery',
    'occipital artery', 'ophthalmic artery', 'testicular artery', 'uterine artery', 'internal pudendal artery',
    'superior gluteal artery', 'inferior gluteal artery', 'obturator artery', 'lateral circumflex femoral artery',
    'medial circumflex femoral artery', 'anterior interventricular artery', 'circumflex artery of heart',
    'circumflex branch of coronary artery', 'anterior descending branch of pulmonary artery',
    'superior anorectal artery', 'superior rectal artery', 'sigmoid arteries', 'sigmoid artery',
    'inferior epigastric artery', 'superior epigastric artery', 'transverse cervical artery',
    'suprascapular artery', 'inferior thyroid artery', 'middle meningeal artery', 'lateral plantar artery',
    'medial plantar artery', 'common interosseous artery', 'inferior phrenic artery', 'median sacral artery',
}
REGIONAL_VEINS = {
    'axillary vein', 'brachial veins', 'cephalic vein', 'basilic vein', 'radial veins', 'ulnar veins',
    'median cubital vein', 'femoral vein', 'deep femoral vein', 'great saphenous vein', 'small saphenous vein',
    'popliteal vein', 'anterior tibial veins', 'posterior tibial veins', 'fibular veins', 'external iliac vein',
    'internal iliac vein', 'splenic vein', 'superior mesenteric vein', 'inferior mesenteric vein',
    'hemi-azygos vein', 'accessory hemi-azygos vein', 'external jugular vein', 'internal thoracic veins',
    'retromandibular vein', 'common facial vein', 'facial vein', 'vertebral vein', 'testicular vein',
    'ascending lumbar vein', 'superior sagittal sinus', 'transverse sinus', 'sigmoid sinus', 'straight sinus',
    'cavernous sinus', 'great cardiac vein', 'great vein of heart', 'middle cardiac vein', 'ophthalmic vein',
    'superior ophthalmic vein', 'uterine vein', 'internal pudendal vein', 'middle hepatic vein',
    'superior rectal vein', 'ileocolic vein', 'middle colic vein', 'right colic vein', 'colic vein',
    'sigmoid veins', 'sigmoid vein', 'inferior epigastric vein', 'superior epigastric veins',
    'lateral circumflex femoral veins', 'medial circumflex femoral veins', 'subscapular vein',
    'superior gluteal veins', 'inferior gluteal veins', 'median sacral vein', 'median antebrachial vein',
}
SEGMENTAL_VESSEL = (r'segmental artery of', r'lingular (artery|vein)', r'\bvein of (left|right) lung')
FINE_VESSEL = (r'digital', r'perforating', r'intrarenal', r'anastomosis', r'septal branches', r'pontine branches',
               r'striate branches', r'calcaneal branches', r'ciliary arter', r'central retinal', r'intercapitular',
               r'branches of (callosomarginal|anterior cerebral|middle cerebral)', r'branch to angular')
BRANCH_VESSEL = (r'\bbranch(es)?\b', r'\bmarginal\b', r'\bmetacarpal\b', r'\bmetatarsal\b', r'\barch\b',
                 r'genicular', r'collateral', r'tarsal', r'network', r'plexus')


def vessel_level(name, system, radius_mm):
    """Arterial/venous level: name tiers first, vessel calibre for the rest."""
    key = bare(name)
    trunks, first, regional = ((TRUNK_ARTERIES, FIRST_ARTERIES, REGIONAL_ARTERIES) if system == 'arterial'
                               else (TRUNK_VEINS, FIRST_VEINS, REGIONAL_VEINS))

    def listed(table):
        return key in table or name in table

    if listed(trunks):
        return 1, 'name'
    if listed(first):
        return 2, 'name'
    if has(key, *FINE_VESSEL):
        return 5, 'name'
    if listed(regional):
        return 3, 'name'
    if has(name, *SEGMENTAL_VESSEL):
        return 4, 'name'
    # Calibre (median inscribed-ball radius of the tube wall, see vessel_radius) separates the remaining
    # named vessels into regional (3) and small (4); only small *branches* drop to the finest level (5).
    if has(key, *BRANCH_VESSEL):
        return (4 if radius_mm >= 0.42 else 5), 'calibre'
    return (3 if radius_mm >= 1.0 else 4), 'calibre'


def nerve_level(name, category):
    if category == 'brain' or has(name, *BRAIN, r'white matter of spinal cord') or has(name, *EYE):
        return 1
    if has(name, r'\((i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\)', r'^optic nerve', r'brachial plexus',
           r'sympathetic trunk', r'spinal ganglion', r'root of spinal nerve', r'cauda equina', r'dura mater'):
        return 2
    if has(name, r'\bbranch(es)?\b', r'digital', r'^nerve to ', r'^muscular', r'communicating', r'chorda tympani',
           r'root of posterior femoral', r'sympathetic nerves'):
        return 4
    return 3


def skeletal_level(name):
    return 2 if has(name, *UPPER_LIMB_BONE, *LOWER_LIMB_BONE, r'scapula', r'clavicle', r'hip bone', r'ilium',
                    r'ischium', r'pubis', r'pelvis') else 1


def organ_level(system, name, category):
    if system == 'connective':
        if has(name, *FASCIA):
            return 3
        return 1 if category in ('joint', 'cartilage') else 2
    if system == 'respiratory':
        if has(name, r'bronch(?!opulmonary)', r'trache', r'laryn', r'cartilage'):
            return 1
        return 2 if has(name, r'\blungs?\b', r'lobe', r'bronchopulmonary segment', r'lung hilus') else 1
    if system == 'digestive':
        if has(name, *DIGESTIVE_PERITONEUM, *LIVER_LIGAMENT):
            return 3
        return 2 if has(name, *DIGESTIVE_GLAND, r'impression of liver', r'(parotid|submandibular) duct') else 1
    if system == 'urogenital':
        if has(name, *GENITAL_EXTERNAL, *BREAST):
            return 3
        return 1 if has(name, *URINARY) else 2
    if system == 'lymphatic':
        return 1 if has(name, *LYMPH_ORGAN) else 2
    if system == 'integumentary':
        return 2 if category == 'skin' else 1
    return 1


# Muscle layers.  Score = mean number of other muscles/bones crossed on the way from the muscle surface
# to the nearest skin point (how many layers must be peeled off before it is exposed).
MUSCLE_SCORE_CUTS = [0.55, 1.0, 1.45, 1.95, 2.6, 3.4]        # level 7 (superficial) ... level 1 (deep)
# Thin subcutaneous muscle lying on the temporal fascia: on its own layer above the superficial one, which the
# UI leaves off by default, so the temple shows the fascia when muscles and connective tissue are both on.
MUSCLE_EXTRA_LEVEL = MUSCLE_LEVELS + 1
MUSCLE_OVERRIDES = [   # (pattern on bare english name, level 1..7); deep layers anatomy fixes
    (r'temporoparietalis', MUSCLE_EXTRA_LEVEL),
    (r'transversus thoracis|diaphragm|psoas|innermost intercostal|subcostal|tensor tympani|stapedius', 1),
    (r'multifidus|rotatores|interspinales|intertransversarii|levatores (breves|longi) costarum', 1),
    (r'articularis (genus|cubiti)|vocalis|deep transverse perineal|external urethral sphincter', 1),
    (r'internal intercostal|iliacus|quadratus lumborum|coccygeus|iliococcygeus|pubococcygeus|pubo-analis|puborectalis', 2),
    (r'semispinalis capitis', 4),
    (r'semispinalis', 2),
    (r'external intercostal', 3),
    (r'tibialis posterior', 4),
    (r'^(superior|inferior|medial|lateral) rectus( muscle)?$|^(superior|inferior) oblique( muscle)?$', 5),
    (r'levator palpebrae|corrugator supercilii|lacrimal part of orbicularis', 6),
    (r'rectus abdominis|\bbrachialis', 6),
    (r'platysma|pectoralis major|latissimus dorsi|trapezius|deltoid|gluteus maximus|external abdominal oblique'
     r'|gastrocnemius|biceps brachii|sternocleidomastoid|sartorius|depressor supercilii|auricularis|transversus menti|palmaris brevis', 7),
]


def muscle_level(name, score):
    for pattern, level in MUSCLE_OVERRIDES:
        if re.search(pattern, bare(name)):
            return level, 'override'
    level = MUSCLE_LEVELS - sum(score >= cut for cut in MUSCLE_SCORE_CUTS)
    return level, 'geometry'


# --------------------------------------------------------------------------- geometry

TRI_WEIGHTS = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])


def rng_for(row):
    return np.random.default_rng(zlib.crc32(row['id'].encode()))


class Body:
    def __init__(self, directory):
        self.dir = Path(directory)
        raw = (self.dir / 'catalog.json').read_text(encoding='utf8')
        self.trailing_newline = raw.endswith('\n')
        self.catalog = json.loads(raw)
        self.rows = self.catalog['structures']
        self.positions = np.fromfile(self.dir / 'positions.bin', dtype='<f4').reshape(-1, 3).astype(np.float64)

    def verts(self, row):
        return self.positions[row['start']:row['start'] + row['count']]

    def surface_samples(self, rows):
        """Triangle vertices plus four interior points per triangle, labelled by row index."""
        points, labels = [], []
        for index, row in rows:
            v = self.verts(row)
            tri = v.reshape(-1, 3, 3)
            dense = np.einsum('wk,tkd->twd', TRI_WEIGHTS, tri).reshape(-1, 3)
            points.append(np.vstack([v, dense]))
            labels.append(np.full(len(v) + len(dense), index))
        if not points:
            return np.zeros((0, 3)), np.zeros(0, int)
        return np.vstack(points), np.concatenate(labels)

    def physical(self, predicate=lambda row: True):
        return [(index, row) for index, row in enumerate(self.rows) if row['count'] > 0 and predicate(row)]


def muscle_scores(body, systems):
    """Mean count of other muscles/bones crossed between each muscle and the nearest skin point."""
    skin, _ = body.surface_samples(body.physical(lambda row: row['category'] == 'skin'))
    muscles = [(i, row) for i, row in body.physical() if systems[i] == 'muscular']
    occluders = muscles + body.physical(lambda row: row['category'] in ('bone', 'cartilage', 'tooth'))
    if not len(skin) or not muscles:
        return {}
    skin_tree = cKDTree(skin)
    occ_points, occ_labels = body.surface_samples(occluders)
    occ_tree = cKDTree(occ_points)
    steps = np.arange(0.0025, 0.35, 0.0015)
    scores = {}
    for index, row in muscles:
        v = body.verts(row)
        if len(v) > 240:
            v = v[rng_for(row).choice(len(v), 240, replace=False)]
        _, nearest = skin_tree.query(v)
        target = skin[nearest]
        length = np.linalg.norm(target - v, axis=1)
        direction = (target - v) / np.maximum(length, 1e-9)[:, None]
        point, step = np.nonzero(steps[None, :] < (length[:, None] - 0.0025))
        if not len(point):
            scores[index] = 0.0
            continue
        line = v[point] + direction[point] * steps[step][:, None]
        dist, hit = occ_tree.query(line, distance_upper_bound=0.002)
        found = np.isfinite(dist)
        crossed = {(p, occ_labels[h]) for p, h in zip(point[found].tolist(), hit[found].tolist())
                   if occ_labels[h] != index}
        counts = Counter(p for p, _ in crossed)
        scores[index] = float(sum(counts.values()) / len(v))
    return scores


def vessel_radius(body, row):
    """Median radius (mm) of the largest empty ball touching the wall, probed both ways along the face normal."""
    tri = body.verts(row).reshape(-1, 3, 3)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    keep = area > 1e-14
    tri, normal = tri[keep], normal[keep] / area[keep][:, None]
    if not len(tri):
        return 0.0
    tree = cKDTree(np.einsum('wk,tkd->twd', TRI_WEIGHTS, tri).reshape(-1, 3))
    pick = rng_for(row).choice(len(tri), min(len(tri), 300), replace=False)
    origin, normal = tri[pick].mean(1), normal[pick]
    radii = np.geomspace(0.0002, 0.03, 60)
    best = []
    for sign in (1, -1):
        probe = origin[:, None, :] - sign * normal[:, None, :] * radii[None, :, None]
        dist, _ = tree.query(probe.reshape(-1, 3))
        empty = dist.reshape(len(pick), len(radii)) >= 0.8 * radii[None, :]
        first_full = np.where(empty.all(1), len(radii), np.argmax(~empty, axis=1))
        best.append(radii[np.maximum(first_full - 1, 0)])
    return float(np.median(np.minimum(*best)) * 1000)


# --------------------------------------------------------------------------- regions

VERTEBRA = re.compile(r'vertebra\s*([ctl])(\d+)|(cervical|thoracic|lumbar) vertebra (\d+)|\((c)(\d)\)')


def vertebra_key(row):
    match = VERTEBRA.search(english(row))
    if not match:
        return None
    if match.group(1):
        return match.group(1).upper() + match.group(2)
    if match.group(3):
        return match.group(3)[0].upper() + match.group(4)
    return 'C' + match.group(6)


class Regions:
    """Landmark planes from the skeleton; per-vertex region labels."""

    def __init__(self, body):
        self.body = body
        bones = body.physical(lambda row: row['category'] == 'bone')
        allv = body.positions
        lo, hi = allv.min(0), allv.max(0)
        height = hi[1] - lo[1]

        def find(*patterns, category=None):
            rows = [row for _, row in body.physical() if has(english(row), *patterns)
                    and (category is None or row['category'] == category)]
            return np.vstack([body.verts(row) for row in rows]) if rows else None

        vertebrae = {}
        for _, row in bones:
            key = vertebra_key(row)
            if key:
                vertebrae[key] = body.verts(row)
        spine = np.vstack(list(vertebrae.values())) if vertebrae else None
        self.x0 = float(np.median(spine[:, 0])) if spine is not None else float((lo[0] + hi[0]) / 2)
        if vertebrae:
            centres = sorted((v.mean(0) for v in vertebrae.values()), key=lambda c: c[1])
            self.spine_y = np.array([c[1] for c in centres])
            self.spine_z = np.array([c[2] for c in centres])
        else:
            self.spine_y, self.spine_z = np.array([lo[1], hi[1]]), np.array([lo[2], lo[2]]) * 0 + (lo[2] + hi[2]) / 2

        def centre(key):
            return vertebrae[key].mean(0) if key in vertebrae else None

        # Neck / thorax: oblique plane from the C7-T1 junction (back) to the top of the manubrium (front).
        c7, t1 = centre('C7'), centre('T1')
        back = (c7 + t1) / 2 if c7 is not None and t1 is not None else t1 if t1 is not None else None
        manubrium = find(r'manubrium', category='bone')
        if back is None:
            back = np.array([self.x0, lo[1] + 0.82 * height, lo[2] + 0.3 * (hi[2] - lo[2])])
        front = (np.array([0, manubrium[:, 1].max(), manubrium[manubrium[:, 1].argmax(), 2]])
                 if manubrium is not None else np.array([0, back[1] - 0.04, back[2] + 0.09]))
        self.neck = self._plane(back, front)
        # Thorax / abdomen: which side of the diaphragm sheet (or of the diaphragmatic surfaces of liver and
        # spleen) a point lies on, never below the plane xiphoid tip (front) - T12/L1 junction (back) beside
        # the spine (the crura); outside the sheet's footprint that plane, bent down along the costal margin.
        t12, l1 = centre('T12'), centre('L1')
        tl = (t12 + l1) / 2 if t12 is not None and l1 is not None else back - [0, 0.3 * height, 0]
        sternum = find(r'xiphoid', category='bone')
        if sternum is None:
            sternum = find(r'sternum', category='bone')
        xiphoid = (np.array([0, sternum[:, 1].min(), sternum[sternum[:, 1].argmin(), 2]]) if sternum is not None
                   else front - [0, 0.2 * height, 0])
        self.diaphragm_plane = self._plane(tl, xiphoid)
        dome = find(r'^diaphragm$', category='muscle')
        if dome is None:
            dome = find(r'diaphragmatic surface of (liver|spleen)')
        # Thoracic side of each sheet triangle: away from a point under the middle of the dome, so the steep
        # costal parts face the recesses (out) and the cupola faces up.
        self.dome = (self._sheet(dome, np.array([self.x0, dome[:, 1].min() - 0.05, dome[:, 2].mean()]))
                     if dome is not None else None)
        # Abdomen / pelvis: oblique plane from the iliac crests (back, at the sacrum) to the top of the pubic
        # symphysis (front), so the gluteal region is pelvic and the iliac fossae abdominal.
        sacrum = find(r'^sacrum$', category='bone')
        hip = find(r'hip bone|ilium|ischium|pubis', category='bone')
        symphysis = find(r'pubic symphysis')
        if symphysis is None:
            symphysis = find(r'pubis', category='bone')
        crest = hip[:, 1].max() if hip is not None else tl[1] - 0.12 * height
        sacrum_z = sacrum[:, 2].mean() if sacrum is not None else tl[2]
        pubis = (np.array([0, symphysis[:, 1].max(), symphysis[symphysis[:, 1].argmax(), 2]])
                 if symphysis is not None else np.array([0, crest - 0.09 * height, sacrum_z + 0.1]))
        self.pelvis = self._plane(np.array([0, crest, sacrum_z]), pubis, limit=1.0)
        self.pelvis_floor = float(hip[:, 1].min()) if hip is not None else pubis[1] - 0.03 * height
        # Limbs: nearest bone decides (limb vs trunk bones); arms without bones use the armpit gap in the skin.
        self.limb_tree, self.limb_label = None, None
        points, labels = [], []
        for _, row in bones:
            name = english(row)
            limb = 'lower' if has(name, *LOWER_LIMB_BONE) else 'upper' if has(name, *UPPER_LIMB_BONE) else None
            v = body.verts(row)[::2]
            if limb:
                side = row.get('side')
                left = side == 'stânga' if side in ('stânga', 'dreapta') else v[:, 0].mean() > self.x0
                code = (ULL if left else ULR) if limb == 'upper' else (LLL if left else LLR)
            else:
                code = -1
            points.append(v)
            labels.append(np.full(len(v), code))
        if points:
            self.limb_tree = cKDTree(np.vstack(points))
            self.limb_label = np.concatenate(labels)
        self.has_arm_bones = self.limb_label is not None and np.isin(self.limb_label, [ULL, ULR]).any()
        # Shoulder: lateral to the medial edge of the humeral head (glenohumeral joint), axilla to acromion.
        humerus = find(r'^humerus$', category='bone')
        self.shoulder = None
        if humerus is not None:
            dx = np.abs(humerus[:, 0] - self.x0)
            head = humerus[humerus[:, 1] > np.percentile(humerus[:, 1], 92)]
            centre = np.abs(head[:, 0] - self.x0).mean(), head[:, 1].mean()
            radius = (head[:, 1].max() - head[:, 1].min()) / 2
            self.shoulder = (float(centre[0] - 1.5 * radius), float(centre[1] - 3 * radius),
                             float(centre[1] + 3 * radius))
        self.has_leg_bones = self.limb_label is not None and np.isin(self.limb_label, [LLL, LLR]).any()
        self.arm_width = None if self.has_arm_bones else self._torso_half_width()

    @staticmethod
    def _plane(back, front, limit=0.8):
        """y threshold through two (y, z) landmarks; slope clamped, flat beyond the landmarks."""
        dz = front[2] - back[2]
        slope = (front[1] - back[1]) / dz if abs(dz) > 1e-6 else 0.0
        slope = float(np.clip(slope, -limit, limit))
        return float(back[1]), float(back[2]), slope, float(front[2])

    @staticmethod
    def _plane_y(plane, z):
        y, z0, slope, z1 = plane
        return y + slope * (np.clip(z, min(z0, z1), max(z0, z1)) - z0)

    def _sheet(self, points, below, cell=0.01):
        """Triangle centres + normals turned away from the abdominal reference, and a 1 cm column top map."""
        tri = points.reshape(-1, 3, 3)
        centres = tri.mean(1)
        # Drop the crura and lowest costal slips (below the floor): their near-vertical faces have no
        # reliable thoracic side.
        keep = centres[:, 1] > self._floor(centres)
        tri, centres = tri[keep], centres[keep]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-15)[:, None]
        normals *= np.where(((centres - below) * normals).sum(1) < 0, -1.0, 1.0)[:, None]
        top = defaultdict(lambda: -np.inf)
        for a, b, y in zip(np.floor((points[:, 0] - self.x0) / cell).astype(int).tolist(),
                           np.floor(points[:, 2] / cell).astype(int).tolist(), points[:, 1].tolist()):
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    top[(a + da, b + db)] = max(top[(a + da, b + db)], y)
        return cKDTree(centres), centres, normals, cell, dict(top)

    def _floor(self, p):
        """Lowest possible thoracic point: the xiphoid - T12/L1 plane, 4 cm lower away from the spine."""
        plane = self._plane_y(self.diaphragm_plane, p[:, 2])
        return plane - np.where(np.abs(p[:, 0] - self.x0) < 0.05, 0.0, 0.04)

    def _thorax(self, p):
        plane = self._plane_y(self.diaphragm_plane, p[:, 2])
        dx = np.abs(p[:, 0] - self.x0)
        # In front, the boundary follows the costal margin down and out from the xiphoid.
        front = p[:, 2] > self.diaphragm_plane[3] - 0.03
        fallback = p[:, 1] > np.where(front, plane - 0.6 * dx, plane)
        if self.dome is None:
            return fallback
        tree, centres, normals, cell, top = self.dome
        ix = np.floor((p[:, 0] - self.x0) / cell).astype(int).tolist()
        iz = np.floor(p[:, 2] / cell).astype(int).tolist()
        column_top = np.array([top.get(key, np.nan) for key in zip(ix, iz)])
        _, nearest = tree.query(p)
        side = ((p - centres[nearest]) * normals[nearest]).sum(1) > 0
        sheet = (p[:, 1] > column_top + 0.005) | (side & (p[:, 1] > self._floor(p)))
        return np.where(np.isnan(column_top), fallback, sheet)

    def _torso_half_width(self):
        """Per-height torso half width from the gap between trunk and abducted arm in the skin."""
        skin = self.body.physical(lambda row: row['category'] == 'skin')
        if not skin:
            return None
        v = np.vstack([self.body.verts(row) for _, row in skin])
        top = self._plane_y(self.neck, 0.0)
        widths = {}
        for y in np.arange(v[:, 1].min(), top, 0.01):
            dx = np.abs(v[(v[:, 1] >= y) & (v[:, 1] < y + 0.01), 0] - self.x0)
            if len(dx) < 10:
                continue
            filled = np.bincount((dx / 0.004).astype(int)) > 0
            if not filled[:3].any():          # legs apart: no trunk at the midline
                continue
            # First run of >= 3 empty bins after the trunk, with skin (the arm) further out.
            gaps = [e for e in range(1, len(filled) - 3) if not filled[e:e + 3].any() and filled[e - 1]]
            if gaps:
                widths[round(float(y), 3)] = gaps[0] * 0.004
        if not widths:
            return None
        # Slices above the shoulders find the neck/shoulder notch instead: keep trunk-sized widths only.
        typical = np.median(list(widths.values()))
        ys = np.array(sorted(y for y, w in widths.items() if w >= 0.7 * typical))
        return ys, np.array([widths[y] for y in ys])

    def label(self, p):
        """Per-vertex (region, posterior flag)."""
        n = len(p)
        region = np.full(n, -1)
        bone_distance = np.full(n, np.inf)
        if self.limb_tree is not None:
            bone_distance, nearest = self.limb_tree.query(p)
            limb = self.limb_label[nearest]
            perineum = (np.abs(p[:, 0] - self.x0) < 0.035) & (p[:, 1] > self.pelvis_floor - 0.10)
            limb = np.where(np.isin(limb, [LLL, LLR]) & perineum, -1, limb)
            region = np.where(limb >= 0, limb, region)
        if self.arm_width is not None:
            # No arm bones: beyond the trunk outline and well away from any bone (hands hang by the thighs).
            ys, half = self.arm_width
            width = np.interp(p[:, 1], ys, half)
            dx = p[:, 0] - self.x0
            arm = ((p[:, 1] >= ys[0] - 0.06) & (np.abs(dx) > width + 0.005)
                   & ((region < 0) | (bone_distance > 0.07)))
            region = np.where(arm, np.where(dx > 0, ULL, ULR), region)
        if self.shoulder is not None:
            inner, low, high = self.shoulder
            dx = p[:, 0] - self.x0
            box = (region < 0) & (np.abs(dx) > inner) & (p[:, 1] > low) & (p[:, 1] < high)
            region = np.where(box, np.where(dx > 0, ULL, ULR), region)
        trunk = region < 0
        neck = p[:, 1] > self._plane_y(self.neck, p[:, 2])
        thorax = self._thorax(p)
        abdomen = p[:, 1] > self._plane_y(self.pelvis, p[:, 2])
        trunk_region = np.where(neck, HEAD, np.where(thorax, THORAX, np.where(abdomen, ABDOMEN, PELVIS)))
        region = np.where(trunk, trunk_region, region)
        spine_z = np.interp(p[:, 1], self.spine_y, self.spine_z)
        posterior = trunk & ~neck & abdomen & (p[:, 2] < spine_z)
        return region, posterior


def visceral_cavity(name, category):
    if category in ('organ', 'lymph', 'adipose') and has(name, *ABDOMINAL_VISCERA):
        return ABDOMEN
    if category in ('organ', 'lymph', 'muscle') and has(name, *THORACIC_VISCERA):
        return THORAX
    return None


def structure_regions(labels, posterior, system, name, category):
    counts = np.bincount(labels, minlength=9)[:9].astype(float)
    share = counts / max(len(labels), 1)
    chosen = {int(np.argmax(counts))} | {i for i in range(9) if i != BACK and (
        share[i] >= REGION_SHARE or counts[i] >= REGION_VERTICES)}
    # The diaphragm is a curved boundary: only a clear share puts a structure on both sides of it, and
    # viscera keep the cavity they belong to.
    if {THORAX, ABDOMEN} <= chosen and not has(name, r'^diaphragm$'):
        minor = THORAX if share[THORAX] < share[ABDOMEN] else ABDOMEN
        if share[minor] < CAVITY_SHARE and counts[minor] < REGION_VERTICES:
            chosen.discard(minor)
        cavity = visceral_cavity(name, category)
        if cavity is not None:
            chosen.discard(ABDOMEN if cavity == THORAX else THORAX)
            chosen.add(cavity)
    if system in BACK_SYSTEMS and visceral_cavity(name, category) is None and len(posterior) and (
            posterior.mean() >= BACK_SHARE
                                                      or posterior.sum() >= REGION_VERTICES):
        chosen.add(BACK)
        trunk_share = sum(share[i] for i in (THORAX, ABDOMEN, PELVIS))
        if trunk_share and posterior.sum() / max(trunk_share * len(labels), 1) > 0.9:
            chosen -= {THORAX, ABDOMEN}          # wholly posterior: the back, not the cavities
    if has(name, *SPINE) and chosen & {THORAX, ABDOMEN, PELVIS}:
        chosen.add(BACK)
    return [REGION_KEYS[i] for i in sorted(chosen)]


# --------------------------------------------------------------------------- annotate

def annotate(directory, dump=None, verbose=True):
    body = Body(directory)
    rows = body.rows
    for row in rows:
        for key in GENERATED:
            row.pop(key, None)
    systems, also = {}, {}
    for index, row in enumerate(rows):
        if row['count'] > 0:
            systems[index], also[index] = classify(row)

    metrics = {}
    scores = muscle_scores(body, systems)
    levels, sources = {}, {}
    for index, row in enumerate(rows):
        if row['count'] == 0:
            continue
        system, name = systems[index], english(row)
        if system == 'muscular':
            levels[index], sources[index] = muscle_level(name, scores.get(index, 0.0))
            metrics[row['id']] = {'cover': round(scores.get(index, 0.0), 3)}
        elif system in ('arterial', 'venous') and row['category'] == 'vessel':
            radius = vessel_radius(body, row)
            levels[index], sources[index] = vessel_level(name, system, radius)
            metrics[row['id']] = {'radius_mm': round(radius, 3)}
        elif system in ('arterial', 'venous'):
            heart = also[index] is not None
            levels[index] = 1 if heart else vessel_level(name, system, 99)[0]
        elif system == 'nervous':
            levels[index] = nerve_level(name, row['category'])
        elif system == 'skeletal':
            levels[index] = skeletal_level(name)
        else:
            levels[index] = organ_level(system, name, row['category'])

    regions = Regions(body)
    vertex_region = np.full(len(body.positions), -1, dtype=np.int8)
    structure_region = {}
    for index, row in body.physical():
        v = body.verts(row)
        label, posterior = regions.label(v)
        vertex_region[row['start']:row['start'] + row['count']] = label
        structure_region[index] = structure_regions(label, posterior, systems[index], context(row),
                                                    row['category'])

    # Groups (count 0): majority system of members, earliest member level, union of regions.
    by_id = {row['id']: index for index, row in enumerate(rows)}
    for index, row in enumerate(rows):
        if row['count'] > 0:
            continue
        members = [by_id[m] for m in row.get('members', []) if m in by_id and rows[by_id[m]]['count'] > 0]
        try:
            system, own = classify(row)
        except ValueError:
            system, own = Counter(systems[m] for m in members).most_common(1)[0][0], None
        systems[index] = system
        extra = sorted(({s for m in members for s in (also[m] or [])} | set(own or [])) - {system})
        also[index] = extra or None
        levels[index] = min((levels[m] for m in members if systems[m] == system), default=1)
        union = {r for m in members for r in structure_region[m]}
        cavity = visceral_cavity(context(row), row['category'])
        if cavity is not None and {'thorax', 'abdomen'} <= union:
            union.discard('abdomen' if cavity == THORAX else 'thorax')
            union.add(REGION_KEYS[cavity])
        structure_region[index] = [key for key in REGION_KEYS if key in union]

    # Renumber each system's used levels to 1..L (a body may lack a raw level, e.g. no breast tissue).
    used = defaultdict(set)
    for index in systems:
        if rows[index]['count'] > 0:
            used[systems[index]].add(levels[index])
            for other in also[index] or []:
                used[other].add(levels[index])
    remap = {system: {raw: new for new, raw in enumerate(sorted(values), 1)} for system, values in used.items()}
    systems_meta = {}
    for system in SYSTEM_KEYS:
        raw_levels = sorted(used.get(system, ()))
        if system == 'muscular':
            labels = [f'Stratul {n}' for n in range(1, len(raw_levels) + 1)]
            extra = bool(raw_levels) and raw_levels[-1] == MUSCLE_EXTRA_LEVEL
            if labels:
                labels[0] += ' (profund)'
                top = len(labels) - (2 if extra else 1)
                if top > 0:
                    labels[top] += ' (superficial)'
                if extra:
                    labels[-1] += ' (temporoparietal)'
        else:
            labels = [LEVEL_LABELS[system][raw - 1] for raw in raw_levels]
        systems_meta[system] = {'label': SYSTEM_LABELS[system], 'levels': len(raw_levels), 'levelLabels': labels}
        if system == 'muscular' and extra and len(raw_levels) > 1:
            # the level a system opens at when it is not its last one
            systems_meta[system]['defaultLevel'] = len(raw_levels) - 1

    for index, row in enumerate(rows):
        row['system'] = systems[index]
        row['level'] = remap[systems[index]][levels[index]] if levels[index] in remap[systems[index]] else 1
        row['regions'] = structure_region[index]
        if also[index]:
            row['alsoIn'] = also[index]

    region_meta = {}
    for code, key in enumerate(REGION_KEYS):
        if code == BACK:
            mask = np.zeros(len(vertex_region), bool)
            for index, row in body.physical():
                if 'back' in row['regions']:
                    v = body.verts(row)
                    _, posterior = regions.label(v)
                    mask[row['start']:row['start'] + row['count']] = posterior | has(english(row), *SPINE)
        else:
            mask = vertex_region == code
        if mask.any():
            pts = body.positions[mask]
            bounds = {'min': [round(float(x), 5) for x in pts.min(0)], 'max': [round(float(x), 5) for x in pts.max(0)]}
        else:
            bounds = None
        region_meta[key] = {'label': REGION_LABELS[key], 'bounds': bounds}

    body.catalog['systems'] = systems_meta
    body.catalog['regions'] = region_meta
    text = json.dumps(body.catalog, ensure_ascii=False, separators=(',', ':'))
    (body.dir / 'catalog.json').write_text(text + ('\n' if body.trailing_newline else ''), encoding='utf8')

    if dump:
        for index, row in enumerate(rows):
            entry = metrics.setdefault(row['id'], {})
            entry.update(english=row.get('english'), system=row['system'], level=row['level'],
                         regions=row['regions'], source=sources.get(index, 'name'))
        Path(dump).write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding='utf8')
    if verbose:
        report(body.catalog)
    return body.catalog


def report(catalog):
    rows = catalog['structures']
    print(f'{len(rows)} structures')
    for system in SYSTEM_KEYS:
        meta = catalog['systems'][system]
        per = Counter(row['level'] for row in rows if row['system'] == system and row['count'] > 0)
        also = sum(1 for row in rows if system in (row.get('alsoIn') or []) and row['count'] > 0)
        cells = ', '.join(f'L{level}={per[level]}' for level in range(1, meta['levels'] + 1))
        print(f'  {system:13s} {sum(per.values()):4d}{f" (+{also} alsoIn)" if also else ""}  {cells}')
    regions = Counter(key for row in rows if row['count'] > 0 for key in row['regions'])
    print('  regions: ' + ', '.join(f'{key}={regions[key]}' for key in REGION_KEYS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dirs', nargs='*', type=Path, default=[ROOT / 'assets', ROOT / 'assets/female'])
    parser.add_argument('--dump', type=Path, help='write per-structure metrics (one file per dir, suffixed)')
    args = parser.parse_args()
    for directory in args.dirs:
        print(f'== {directory}')
        dump = None
        if args.dump:
            dump = args.dump.with_name(f'{args.dump.stem}-{directory.name}{args.dump.suffix}')
        annotate(directory, dump=dump)


if __name__ == '__main__':
    main()
