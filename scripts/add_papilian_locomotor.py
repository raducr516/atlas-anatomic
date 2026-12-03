#!/usr/bin/env python3
"""Complete locomotor integration after Victor Papilian (Anatomia omului, vol. I):
1. Translates all remaining raw-Latin/English ligaments, articular discs, cartilages,
   and organs into natural Romanian medical names (preserving Latin & aliases).
2. Procedurally models 24 missing 3D osteological/aponeurotic/tendinous/fascial structures
   (hand sesamoids, epicranial aponeurosis/galea, temporal & masseteric fascias, linea alba,
   thoracolumbar fascia, palmar & plantar aponeuroses, hand & ankle flexor/extensor/fibular
   retinacula, calcaneal Achilles tendon) + 11 bilateral groups.
3. Adds classic osteological & myological assemblies from Papilian (Craniu, Stern, Coloana
   vertebrală, Scheletul toracelui, Bazinul osos, Oasele carpului/tarsului, Occipitofrontal,
   Erector spinal, Triceps sural, Iliopsoas, Cvadriceps femural, Coafa rotatorilor,
   Ischiogambieri, Laba de gâscă).
4. Enriches descriptions.json with complete Romanian descriptions and Papilian topographical
   relationships (trigonul Scarpa, canalul Hunter, canalul inghinal, trigonul Petit,
   patrulaterul Grynfeltt, spațiile axilare, șanțul pulsului, tabachera anatomică, fosa poplitee).
"""

from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'


# ── 1. Automatic + Curated Romanian Translator for Ligaments, Joints & Untranslated Organs ──

EXACT_RO_NAMES = {
    'acetabular-labrum': 'Labrul acetabular (bureletul cotiloidian)',
    'glenoid-labrum': 'Labrul glenoidian (bureletul glenoidian)',
    'pubic-symphysis': 'Simfiza pubiană',
    'sacrococcygeal-symphysis': 'Articulația (simfiza) sacrococcigiană',
    'triradiate-cartilage': 'Cartilajul triradiat (în „Y”) al acetabulului',
    'ligamenta-flava': 'Ligamentele galbene',
    'nuchal-ligament': 'Ligamentul nucal (septul nucal)',
    'oblique-cord': 'Coarda oblică a antebrațului (Weitbrecht)',
    'obturator-membrane': 'Membrana obturatorie',
    'quadrangular-membrane': 'Membrana patrulateră a laringelui',
    'frenula-capsulae': 'Frâurile capsulare sinoviale',
    'interosseous-membrane-of-forearm': 'Membrana interosoasă a antebrațului',
    'interosseous-membrane-of-leg': 'Membrana interosoasă a gambei (crurală)',
    'external-intercostal-membrane': 'Membrana intercostală externă',
    'internal-intercostal-membrane': 'Membrana intercostală internă',
    'articular-disc-of-temporomandibular-joint': 'Discul articular temporomandibular (meniscul ATM)',
    'articular-disc-of-sternoclavicular-joint': 'Discul articular sternoclavicular',
    'articular-disc-of-acromioclavicular-joint': 'Discul articular acromioclavicular',
    'articular-disc-of-distal-radio-ulnar-joint': 'Discul articular radioulnar distal (ligamentul triunghiular)',
    # Organs & CNS structures that still had raw Latin/English display names
    'adenohypophysis': 'Adenohipofiză (lobul anterior al hipofizei)',
    'neurohypophysis': 'Neurohipofiză (lobul posterior al hipofizei)',
    'corpus-callosum': 'Corpul calos',
    'medulla-oblongata': 'Bulbul rahidian (măduva prelungită)',
    'pons': 'Puntea lui Varolio (protuberanța)',
    'culmen': 'Culmenul vermisului cerebelos',
    'declive': 'Declivele vermisului cerebelos',
    'flocculus': 'Floculusul cerebelos',
    'cuneus': 'Cuneusul (lobul occipital)',
    'precuneus': 'Precuneusul (lobul parietal)',
    'straight-gyrus-gyrus-rectus': 'Girul drept (gyrus rectus)',
    'orbital-part-of-inferior-frontal-gyrus': 'Partea orbitală a girului frontal inferior',
    'superior-temporal-gyrus-lateral-part': 'Girul temporal superior (partea laterală)',
    'cingulate-gyrus-posteroventral-part': 'Girul cingular (partea posteroventrală)',
    'lateral-occipital-gyrus-middle-occipital-gyrus': 'Girul occipital lateral (mijlociu)',
    'medial-occipitotemporal-gyrus-parahippocampal': 'Girul parahipocampal (occipitotemporal medial)',
    'lat-fis-ant-horizont': 'Ramura orizontală anterioară a șanțului lateral (Sylvius)',
    'lat-fis-ant-vertical': 'Ramura ascendentă anterioară a șanțului lateral (Sylvius)',
    'ora-serrata': 'Ora serrata a retinei',
    'ductus-deferens': 'Canalul (ductul) deferent',
    'epididymis': 'Epididim',
    'testis': 'Testicul',
    'glans-penis': 'Glandul penisului',
    'epiglottis': 'Epiglotă',
    'gingiva': 'Gingie',
    'urethra': 'Uretră',
    'mesocolon': 'Mezocolon',
}

ADJ_MAP = {
    'acromioclavicular': 'acromioclavicular',
    'sternoclavicular': 'sternoclavicular',
    'costoclavicular': 'costoclavicular',
    'interclavicular': 'interclavicular',
    'coraco-acromial': 'coracoacromial',
    'coracohumeral': 'coracohumeral',
    'conoid': 'conoid',
    'trapezoid': 'trapezoid',
    'glenohumeral': 'glenohumeral',
    'humeral': 'humeral',
    'costotransverse': 'costotransversar',
    'cricopharyngeal': 'cricofaringian',
    'cricothyroid': 'cricotiroidian',
    'thyrohyoid': 'tirohioidian',
    'stylohyoid': 'stilohioidian',
    'stylomandibular': 'stilomandibular',
    'sphenomandibular': 'sfenomandibular',
    'pterygospinous': 'pterigospinos (Civinini)',
    'temporomandibular': 'temporomandibular',
    'iliolumbar': 'iliolombar',
    'interspinous': 'interspinos',
    'supraspinous': 'supraspinos',
    'intercornual': 'intercornual',
    'sacro-iliac': 'sacroiliac',
    'sacrospinous': 'sacrospinos',
    'sacrotuberous': 'sacrotuberos',
    'pubic': 'pubian',
    'iliofemoral': 'iliofemural (Bertin)',
    'ischiofemoral': 'ischiofemural',
    'pubofemoral': 'pubofemural',
    'acetabular': 'acetabular',
    'quadrate': 'pătrat (Denucé)',
    'radio-ulnar': 'radioulnar',
    'radiocarpal': 'radiocarpian',
    'ulnocarpal': 'ulnocarpian',
    'carpal': 'al carpului',
    'intercarpal': 'intercarpian',
    'carpometacarpal': 'carpometacarpian',
    'metacarpal': 'metacarpian',
    'metacarpophalangeal': 'metacarpofalangian',
    'interphalangeal': 'interfalangian',
    'pisohamate': 'pisohamat',
    'pisometacarpal': 'pisometacarpian',
    'pisotriquetral': 'pisopiramidal',
    'radiocapitate': 'radiocapitat',
    'radioscaphocapitate': 'radioscafocapitat',
    'scaphocapitate': 'scafocapitat',
    'scapholunate': 'scafolunar',
    'scaphotriquetral': 'scafopiramidal',
    'scaphotrapeziotrapezoidal': 'scafotrapezotrapezoidian',
    'lunotriquetral': 'lunopiramidal',
    'capitohamate': 'capitohamat',
    'trapeziotrapezoidal': 'trapezotrapezoidian',
    'trapezoideocapitate': 'trapezoidocapitat',
    'triquetrocapitate': 'piramidocapitat',
    'triquetrohamate': 'piramidohamat',
    'ulnocapitate': 'ulnocapitat',
    'ulnolunate': 'ulnolunar',
    'ulnopisiform': 'ulnopisiform',
    'ulnotriquetral': 'ulnopiramidal',
    'popliteal': 'popliteu',
    'popliteofibular': 'popliteofibular',
    'meniscopatellar': 'meniscopatelar',
    'meniscotibial': 'meniscotibial (coronar)',
    'tibiofibular': 'tibiofibular',
    'talocalcaneal': 'talocalcanean',
    'talonavicular': 'talonavicular',
    'tibiotalar': 'tibiotalar',
    'tibiocalcaneal': 'tibiocalcanean',
    'tibionavicular': 'tibionavicular',
    'calcaneocuboid': 'calcaneocuboidian',
    'calcaneonavicular': 'calcaneonavicular',
    'cuboideonavicular': 'cuboideonavicular',
    'cuneocuboid': 'cuneocuboidian',
    'cuneonavicular': 'cuneonavicular',
    'cuneometatarsal': 'cuneometatarsian',
    'intercuneiform': 'intercuneiform',
    'tarsometatarsal': 'tarsometatarsian (Lisfranc)',
    'metatarsal': 'metatarsian',
    'metatarsophalangeal': 'metatarsofalangian',
    'intersesamoid': 'intersesamoidian',
}

MOD_SG = {
    'anterior': 'anterior',
    'posterior': 'posterior',
    'superior': 'superior',
    'inferior': 'inferior',
    'medial': 'medial',
    'lateral': 'lateral',
    'median': 'median',
    'middle': 'mijlociu',
    'dorsal': 'dorsal',
    'palmar': 'palmar',
    'plantar': 'plantar',
    'deep': 'profund',
    'superficial': 'superficial',
    'transverse': 'transvers',
    'interosseous': 'interosos',
    'collateral': 'colateral',
    'radiate': 'radiat',
    'arcuate': 'arcuat',
    'oblique': 'oblic',
    'long': 'lung',
    'intra-articular': 'intraarticular',
    'radial': 'radial',
    'ulnar': 'ulnar',
}

MOD_PL = {
    'anterior': 'anterioare',
    'posterior': 'posterioare',
    'superior': 'superioare',
    'inferior': 'inferioare',
    'medial': 'mediale',
    'lateral': 'laterale',
    'dorsal': 'dorsale',
    'palmar': 'palmare',
    'plantar': 'plantare',
    'deep': 'profunde',
    'superficial': 'superficiale',
    'transverse': 'transverse',
    'interosseous': 'interosoase',
    'collateral': 'colaterale',
}

PLURAL_ADJ = {
    'carpometacarpian': 'carpometacarpiene',
    'metacarpian': 'metacarpiene',
    'metacarpofalangian': 'metacarpofalangiene',
    'interfalangian': 'interfalangiene',
    'intercarpian': 'intercarpiene',
    'interspinos': 'interspinoase',
    'cuneonavicular': 'cuneonaviculare',
    'cuneometatarsian': 'cuneometatarsiene',
    'intercuneiform': 'intercuneiforme',
    'tarsometatarsian (Lisfranc)': 'tarsometatarsiene (Lisfranc)',
    'metatarsian': 'metatarsiene',
    'metatarsofalangian': 'metatarsofalangiene',
}


def translate_english_ligament(base_id: str, english: str, current_name: str) -> str | None:
    if base_id in EXACT_RO_NAMES:
        return EXACT_RO_NAMES[base_id]
    if m := re.fullmatch(r'Nucleus pulposus ([CTL]\d+-[CTLS]\d+)', english, flags=re.I):
        return f'Nucleul pulpos al discului {m[1].upper()}'
    if m := re.fullmatch(r'Intervertebral disc ([CTL]\d+-[CTLS]\d+)', english, flags=re.I):
        return f'Discul intervertebral {m[1].upper()}'

    # Specific multi-clause ligament patterns
    special = {
        'Anterior ligament of fibular head': 'Ligamentul anterior al capului fibulei',
        'Posterior ligament of fibular head': 'Ligamentul posterior al capului fibulei',
        'Anterior meniscotibial ligament (Lateral meniscus)': 'Ligamentul meniscotibial anterior (meniscul lateral)',
        'Anterior meniscotibial ligament (Medial meniscus)': 'Ligamentul meniscotibial anterior (meniscul medial)',
        'Posterior meniscotibial ligament (Lateral meniscus)': 'Ligamentul meniscotibial posterior (meniscul lateral)',
        'Posterior meniscotibial ligament (Medial meniscus)': 'Ligamentul meniscotibial posterior (meniscul medial)',
        'Superior transverse scapular ligament': 'Ligamentul transvers superior al scapulei',
        'Inferior transverse scapular ligament': 'Ligamentul transvers inferior al scapulei (spinoglenoidian)',
        'Intra-articular ligament of head of rib': 'Ligamentul intraarticular al capului coastei',
        'Radiate ligament of head of rib': 'Ligamentul radiat al capului coastei',
        'Radial collateral ligament of wrist joint': 'Ligamentul colateral radial al carpului',
        'Ulnar collateral ligament of wrist joint': 'Ligamentul colateral ulnar al carpului',
        'Radial collateral ligament': 'Ligamentul colateral radial al cotului',
        'Ulnar collateral ligament': 'Ligamentul colateral ulnar al cotului',
        'Transverse ligament of knee': 'Ligamentul transvers al genunchiului',
        'Collateral interphalangeal ligaments of foot': 'Ligamentele colaterale interfalangiene ale piciorului',
        'Collateral interphalangeal ligaments of hand': 'Ligamentele colaterale interfalangiene ale mâinii',
    }
    if english in special:
        return special[english]

    # Generic "<mod>* <adj> ligament(s)"
    if not re.match(r'^(Ligamentum|Ligamenta|Discus|Capsula|Membrana|Cartilago|Symphysis)\b', current_name):
        return None
    plural = english.lower().endswith('ligaments')
    stem = re.sub(r'\s+ligaments?$', '', english.lower()).strip()
    tokens = stem.split()
    mods, core = [], []
    for t in tokens:
        if t in ADJ_MAP:
            core.append(ADJ_MAP[t])
        elif t in MOD_SG:
            mods.append(t)
        else:
            core.append(t)
    if plural:
        head = 'Ligamentele'
        core_ro = [PLURAL_ADJ.get(c, c) for c in core]
        mods_ro = [MOD_PL.get(m_tok, m_tok) for m_tok in mods]
    else:
        head = 'Ligamentul'
        core_ro = core
        mods_ro = [MOD_SG.get(m_tok, m_tok) for m_tok in mods]
    # Order: head + collateral/interosseous/transverse if modifier + core + directional modifier
    front_mods = [MOD_PL[m] if plural else MOD_SG[m] for m in mods if m in ('collateral', 'transverse', 'radiate')]
    back_mods = [MOD_PL[m] if plural else MOD_SG[m] for m in mods if m not in ('collateral', 'transverse', 'radiate')]
    parts = [head] + front_mods + core_ro + back_mods
    return re.sub(r'\s+', ' ', ' '.join(parts)).strip()


# ── 2. Procedural 3D Geometry Builders for Missing Locomotor Structures ──

def sheet_between_curves(c0: np.ndarray, c1: np.ndarray, thickness: float = 0.0012, normal_hint=None) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth closed two-sided anatomical sheet/band of given thickness between equal-length curves c0 and c1."""
    assert len(c0) == len(c1) and len(c0) >= 2
    n = len(c0)
    # Compute sheet normal at each sample
    across = c1 - c0
    along = np.zeros_like(c0)
    along[0] = 0.5 * ((c0[1] - c0[0]) + (c1[1] - c1[0]))
    along[-1] = 0.5 * ((c0[-1] - c0[-2]) + (c1[-1] - c1[-2]))
    if n > 2:
        along[1:-1] = 0.5 * ((c0[2:] - c0[:-2]) + (c1[2:] - c1[:-2]))
    nrm = np.cross(along, across)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(ln, 1e-12)
    if normal_hint is not None:
        nh = np.asarray(normal_hint, dtype='f8')
        if np.mean(nrm @ nh) < 0:
            nrm = -nrm

    half_t = 0.5 * thickness
    top0, top1 = c0 + nrm * half_t, c1 + nrm * half_t
    bot0, bot1 = c0 - nrm * half_t, c1 - nrm * half_t

    tris, tnrms = [], []
    for i in range(n - 1):
        # Top face
        tris.extend([top0[i], top1[i], top1[i + 1], top0[i], top1[i + 1], top0[i + 1]])
        tnrms.extend([nrm[i], nrm[i], nrm[i + 1], nrm[i], nrm[i + 1], nrm[i + 1]])
        # Bottom face
        tris.extend([bot0[i], bot1[i + 1], bot1[i], bot0[i], bot0[i + 1], bot1[i + 1]])
        tnrms.extend([-nrm[i], -nrm[i + 1], -nrm[i], -nrm[i], -nrm[i + 1], -nrm[i + 1]])
        # Side edges
        e0 = c0[i] - c1[i]
        e0 /= max(np.linalg.norm(e0), 1e-12)
        tris.extend([top0[i], top0[i + 1], bot0[i + 1], top0[i], bot0[i + 1], bot0[i]])
        tnrms.extend([e0, e0, e0, e0, e0, e0])
        tris.extend([top1[i], bot1[i + 1], top1[i + 1], top1[i], bot1[i], bot1[i + 1]])
        tnrms.extend([-e0, -e0, -e0, -e0, -e0, -e0])
    # End caps
    s0 = -along[0] / max(np.linalg.norm(along[0]), 1e-12)
    s1 = along[-1] / max(np.linalg.norm(along[-1]), 1e-12)
    tris.extend([top0[0], bot0[0], bot1[0], top0[0], bot1[0], top1[0]])
    tnrms.extend([s0] * 6)
    tris.extend([top0[-1], top1[-1], bot1[-1], top0[-1], bot1[-1], bot0[-1]])
    tnrms.extend([s1] * 6)
    return np.array(tris, dtype='<f4'), np.array(tnrms, dtype='f8')


def grid_sheet(grid: np.ndarray, thickness: float = 0.0012, normal_out=None) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed smooth sheet from an (Nu, Nv, 3) surface grid."""
    nu, nv, _ = grid.shape
    du = np.gradient(grid, axis=0)
    dv = np.gradient(grid, axis=1)
    nrm = np.cross(du, dv)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-12)
    if normal_out is not None:
        ref = np.asarray(normal_out, dtype='f8')
        if ref.ndim == 1:
            if np.mean(np.sum(nrm * ref[None, None, :], axis=2)) < 0:
                nrm = -nrm
        else:
            if np.mean(np.sum(nrm * ref, axis=2)) < 0:
                nrm = -nrm

    ht = 0.5 * thickness
    top = grid + nrm * ht
    bot = grid - nrm * ht
    tris, tnrms = [], []
    for i in range(nu - 1):
        for j in range(nv - 1):
            tris.extend([
                top[i, j], top[i + 1, j], top[i + 1, j + 1],
                top[i, j], top[i + 1, j + 1], top[i, j + 1],
            ])
            tnrms.extend([
                nrm[i, j], nrm[i + 1, j], nrm[i + 1, j + 1],
                nrm[i, j], nrm[i + 1, j + 1], nrm[i, j + 1],
            ])
            tris.extend([
                bot[i, j], bot[i + 1, j + 1], bot[i + 1, j],
                bot[i, j], bot[i, j + 1], bot[i + 1, j + 1],
            ])
            tnrms.extend([
                -nrm[i, j], -nrm[i + 1, j + 1], -nrm[i + 1, j],
                -nrm[i, j], -nrm[i, j + 1], -nrm[i + 1, j + 1],
            ])
    # Perimeter rim
    for j in range(nv - 1):
        en = -du[0, j] / max(np.linalg.norm(du[0, j]), 1e-12)
        tris.extend([top[0, j], top[0, j + 1], bot[0, j + 1], top[0, j], bot[0, j + 1], bot[0, j]])
        tnrms.extend([en] * 6)
        ep = du[-1, j] / max(np.linalg.norm(du[-1, j]), 1e-12)
        tris.extend([top[-1, j], bot[-1, j + 1], top[-1, j + 1], top[-1, j], bot[-1, j], bot[-1, j + 1]])
        tnrms.extend([ep] * 6)
    for i in range(nu - 1):
        en = -dv[i, 0] / max(np.linalg.norm(dv[i, 0]), 1e-12)
        tris.extend([top[i, 0], bot[i + 1, 0], top[i + 1, 0], top[i, 0], bot[i, 0], bot[i + 1, 0]])
        tnrms.extend([en] * 6)
        ep = dv[i, -1] / max(np.linalg.norm(dv[i, -1]), 1e-12)
        tris.extend([top[i, -1], top[i + 1, -1], bot[i + 1, -1], top[i, -1], bot[i + 1, -1], bot[i, -1]])
        tnrms.extend([ep] * 6)
    return np.array(tris, dtype='<f4'), np.array(tnrms, dtype='f8')


def ellipsoid_mesh(center: np.ndarray, axes: np.ndarray, radii: tuple[float, float, float], nu: int = 12, nv: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Smooth closed ovoid mesh (e.g., sesamoid bone)."""
    u = np.linspace(0.0, np.pi, nu)
    v = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    rx, ry, rz = radii
    pts = np.zeros((nu, nv, 3))
    nrms = np.zeros((nu, nv, 3))
    for i, th in enumerate(u):
        for j, ph in enumerate(v):
            lx = np.sin(th) * np.cos(ph)
            ly = np.cos(th)
            lz = np.sin(th) * np.sin(ph)
            local_p = np.array([rx * lx, ry * ly, rz * lz])
            local_n = np.array([lx / rx, ly / ry, lz / rz])
            local_n /= max(np.linalg.norm(local_n), 1e-12)
            pts[i, j] = center + local_p @ axes.T
            nrms[i, j] = local_n @ axes.T
    tris, tnrms = [], []
    for i in range(nu - 1):
        for j in range(nv):
            jn = (j + 1) % nv
            if i > 0:
                tris.extend([pts[i, j], pts[i + 1, j], pts[i + 1, jn]])
                tnrms.extend([nrms[i, j], nrms[i + 1, j], nrms[i + 1, jn]])
            if i < nu - 2:
                tris.extend([pts[i, j], pts[i + 1, jn], pts[i, jn]])
                tnrms.extend([nrms[i, j], nrms[i + 1, jn], nrms[i, jn]])
    return np.array(tris, dtype='<f4'), np.array(tnrms, dtype='f8')


def lofted_tendon(centers: np.ndarray, widths: np.ndarray, thicknesses: np.ndarray, normal_dir: np.ndarray, sides: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Smooth elliptical tendon (e.g., Achilles tendon) along `centers`."""
    n = len(centers)
    tang = np.gradient(centers, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    nd = normal_dir / max(np.linalg.norm(normal_dir), 1e-12)
    up = nd[None, :] - np.sum(tang * nd[None, :], axis=1, keepdims=True) * tang
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    bi = np.cross(tang, up)
    bi /= np.maximum(np.linalg.norm(bi, axis=1, keepdims=True), 1e-12)

    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    rings = (
        centers[:, None, :]
        + widths[:, None, None] * ca[None, :, None] * bi[:, None, :]
        + thicknesses[:, None, None] * sa[None, :, None] * up[:, None, :]
    )
    rnrms = (
        (ca[None, :, None] / np.maximum(widths[:, None, None], 1e-5)) * bi[:, None, :]
        + (sa[None, :, None] / np.maximum(thicknesses[:, None, None], 1e-5)) * up[:, None, :]
    )
    rnrms /= np.maximum(np.linalg.norm(rnrms, axis=2, keepdims=True), 1e-12)
    tris, tnrms = [], []
    for i in range(n - 1):
        for j in range(sides):
            jn = (j + 1) % sides
            tris.extend([
                rings[i, j], rings[i, jn], rings[i + 1, jn],
                rings[i, j], rings[i + 1, jn], rings[i + 1, j],
            ])
            tnrms.extend([
                rnrms[i, j], rnrms[i, jn], rnrms[i + 1, jn],
                rnrms[i, j], rnrms[i + 1, jn], rnrms[i + 1, j],
            ])
    for j in range(sides):
        jn = (j + 1) % sides
        tris.extend([centers[0], rings[0, jn], rings[0, j]])
        tnrms.extend([-tang[0], rnrms[0, jn], rnrms[0, j]])
        tris.extend([centers[-1], rings[-1, j], rings[-1, jn]])
        tnrms.extend([tang[-1], rnrms[-1, j], rnrms[-1, jn]])
    return np.array(tris, dtype='<f4'), np.array(tnrms, dtype='f8')


# ── 3. Complete Original Romanian Descriptions after Papilian Vol. I ──

LOCOMOTOR_DESCRIPTIONS = {
    'sesamoid-bones-of-hand': {
        'text': (
            'Oasele sesamoide ale mâinii (Ossa sesamoidea manus) sunt mici noduli osoși ovoidali înglobați în tendoanele '
            'flexoare pe fața palmară a articulațiilor metacarpofalangiene. Două dintre ele sunt constante la om — sesamoidul '
            'medial și sesamoidul lateral al policelui — așezate pe capul primului metacarpian, unde servesc drept inserție '
            'pentru mușchii eminenței tenare și protejează tendonul flexorului lung al policelui.'
        ),
        'details': {
            'localizare': 'Fața palmară a capului metacarpianului I (articulația metacarpofalangiană a policelui); inconstant la index și auricular',
            'repere': 'Sesamoidul lateral (radial — inserția capului superficial al m. flexor scurt al policelui și a m. abductor scurt al policelui) și sesamoidul medial (ulnar — inserția m. adductor al policelui și a capului profund al flexorului scurt)',
            'articulatii': 'Fațete articulare cartilaginoase cu șanțurile condiliene palmare ale capului metacarpianului I',
            'clinic': 'Apariția radiologică a sesamoidului adductorului policelui marchează debutul puseului de creștere pubertară.',
        },
        'plates': [439, 442, 447],
    },
    'epicranial-aponeurosis': {
        'text': (
            'Aponevroza epicraniană sau galea aponeurotică (Galea aponeurotica / Aponeurosis epicranialis) este o lamă fibroasă '
            'densă și rezistentă în formă de coif, întinsă peste bolta craniană între pântecele frontale și pântecele occipitale '
            'ale mușchiului occipitofrontal. Aderă strâns prin tracturi fibroase la pielea păroasă a capului, dar alunecă liber '
            'pe pericraniu prin țesutul conjunctiv lax subaponevrotic (spațiul decolabil Merkel).'
        ),
        'details': {
            'localizare': 'Calvaria (bolta craniană), între regiunea frontală, regiunea occipitală și liniile temporale superioare',
            'atasamente': 'Anterior primește fibrele pântecelui frontal al m. occipitofrontal, posterior fibrele pântecelui occipital, iar lateral oferă inserție mușchilor auriculari anterior și superior și se pierde pe fascia temporală',
            'raporturi': 'Formează împreună cu pielea și țesutul subcutanat primele trei straturi solidare ale scalpului („SCALP”)',
            'clinic': 'Plăgile scalpului care secționează galea aponeurotică devin larg dehiscente datorită tracțiunii antagoniste fronto-occipitale; spațiul subaponevrotic permite difuzarea largă a hematoamelor și colecțiilor („spațiul periculos al scalpului”).',
        },
        'plates': [23, 24, 3],
    },
    'temporal-fascia': {
        'text': (
            'Fascia temporală (Fascia temporalis) este o aponevroză alb-sidefie foarte rezistentă care acoperă mușchiul temporal '
            'și transformă fosa temporală într-o lojă osteofibroasă închisă superior și lateral, deschisă doar inferior spre '
            'fosa infratemporală pe sub arcada zigomatică.'
        ),
        'details': {
            'localizare': 'Regiunea temporală, lateral pe craniu',
            'atasamente': 'Superior pe toată întinderea liniei temporale superioare și pe marginea posterosuperioară a osului zigomatic; în pătrimea inferioară se dedublează într-o foiță superficială și una profundă fixate pe marginile laterală și medială ale arcadei zigomatice',
            'raporturi': 'Între cele două foițe inferioare se găsește țesut adipos și artera temporală medie; superficial trec vasele temporale superficiale și nervul auriculotemporal',
            'clinic': 'Utilizată frecvent ca autogrefă în timpanoplastii (reconstrucția membranei timpanice).',
        },
        'plates': [24, 48, 53],
    },
    'masseteric-fascia': {
        'text': (
            'Fascia maseterină (Fascia masseterica) învelește fața laterală a mușchiului maseter, fixându-se pe arcada zigomatică, '
            'marginea posterioară și marginea inferioară a ramurii mandibulei și pe marginea anterioară a procesului coronoid, '
            'delimitând împreună cu ramura mandibulei loja osteofibroasă maseterină.'
        ),
        'details': {
            'localizare': 'Regiunea maseterină (parotidomaseterină) a feței',
            'raporturi': 'Pe fața ei superficială trec prelungirea anterioară a glandei parotide, canalul lui Stenon (care îi ocolește marginea anterioară spre m. buccinator), artera transversă a feței și ramurile bucale și zigomatice ale nervului facial; posterior se continuă cu fascia parotidiană',
        },
        'plates': [24, 53],
    },
    'linea-alba': {
        'text': (
            'Linia albă (Linea alba) este un rafeu tendinos median, nepereche, avascular și foarte rezistent al peretelui '
            'anterolateral al abdomenului, format prin încrucișarea pe linia mediană a fibrelor aponevrozelor celor trei perechi '
            'de mușchi lați abdominali (oblic extern, oblic intern și transvers abdominal).'
        ),
        'details': {
            'localizare': 'Linia mediană anterioară a abdomenului, de la procesul xifoid până la simfiza pubiană',
            'repere': 'Porțiunea supraombilicală lată (1,5–2,5 cm), inelul ombilical fibros (cicatricea ombilicală la mijlocul înălțimii) și porțiunea subombilicală îngustă și groasă (terminată pe simfiză prin adminiculum lineae albae)',
            'clinic': 'Cale clasică de abord chirurgical median rapid și aproape exsangvin (laparotomie mediană); lărgirea ei dă diastazisul drepților abdominali sau hernii epigastrice și ombilicale.',
        },
        'plates': [242, 243, 244],
    },
    'thoracolumbar-fascia': {
        'text': (
            'Fascia toracolombară (Fascia thoracolumbalis) este un vast complex aponevrotic romboidal din regiunea dorsală și '
            'lombară care separă și învelește în teci osteofibroase mușchii profunzi erectori spinali și pătratul lombar, oferind '
            'totodată origine mușchilor mare dorsal, dințat posteroinferior, oblic intern și transvers al abdomenului.'
        ),
        'details': {
            'localizare': 'Regiunea lombară și toracală inferioară a spatelui',
            'structura': 'În regiunea lombară cuprinde trei foițe: posterioară (pe procesele spinoase lombare și creasta sacrală mediană), mijlocie (pe vârfurile proceselor costiforme L1–L5, între erectorul spinal și pătratul lombar) și anterioară (pe fața anterioară a pătratului lombar)',
            'clinic': 'Participă la transferul sarcinilor mecanice între trunchi, bazin și membre; străbătută de vasele și nervii subcostal și iliohipogastric în patrulaterul lombar Grynfeltt-Lesshaft.',
        },
        'plates': [168, 169, 170],
    },
    'palmar-aponeurosis': {
        'text': (
            'Aponevroza palmară (Aponeurosis palmaris) este o lamă fibroasă triunghiulară groasă și extrem de rezistentă situată '
            'imediat sub pielea regiunii centrale a palmei, cu vârful continuând tendonul mușchiului palmar lung și retinaculul '
            'flexorilor, iar baza împărțită în patru bandelete digitale pretendinoase pentru degetele II–V.'
        ),
        'details': {
            'localizare': 'Loja palmară mijlocie, superficial față de arcul arterial palmar superficial și tendoanele flexoarelor degetelor',
            'structura': 'Fibre longitudinale (bandelete pretendinoase legate prin septuri sagitale Bojsen-Møller de scheletul metacarpian) și fibre transversale (fasciculele transversale și ligamentul metacarpian transvers superficial — natator)',
            'clinic': 'Retracția fibro-proliferativă progresivă a aponevrozei palmare produce maladia Dupuytren, cu flexia ireductibilă a degetelor IV și V.',
        },
        'plates': [444, 445, 446],
    },
    'flexor-retinaculum-of-hand': {
        'text': (
            'Retinaculul flexorilor mâinii sau ligamentul carpian transvers (Retinaculum musculorum flexorum) este o punte '
            'fibroasă patrulateră groasă întinsă transversal peste șanțul carpian anterior, pe care îl transformă în canalul '
            'osteofibros carpian.'
        ),
        'details': {
            'localizare': 'Fața anterioară (volară) a gâtului mâinii (regiunea carpiană anterioară)',
            'atasamente': 'Lateral pe tuberculul scafoidului și tuberculul trapezului (eminența radială a carpului); medial pe osul pisiform și cârligul osului cu cârlig (eminența ulnară a carpului)',
            'raporturi': 'Prin canalul carpian trec nervul median și 9 tendoane flexoare (4 ale flexorului superficial, 4 ale flexorului profund și tendonul flexorului lung al policelui); superficial față de retinacul trec artera și nervul ulnar (prin canalul lui Guyon) și tendonul palmarului lung',
            'clinic': 'Compresiunea nervului median sub retinaculul flexorilor determină sindromul de canal carpian (parestezii în degetele I–III și atrofia eminenței tenare).',
        },
        'plates': [442, 446, 447],
    },
    'extensor-retinaculum-of-hand': {
        'text': (
            'Retinaculul extensorilor mâinii (Retinaculum musculorum extensorum) este o bandă aponevrotică oblică de pe fața '
            'dorsală a gâtului mâinii care menține aplicate pe schelet tendoanele mușchilor extensori și trimite septuri '
            'profunde pe radius și ulnă, delimitând șase culise osteofibroase sinoviale.'
        ),
        'details': {
            'localizare': 'Fața posterioară (dorsală) a articulației radiocarpiene',
            'atasamente': 'Lateral pe marginea anterioară a epifizei distale a radiusului; medial și distal pe procesul stiloid al ulnei, osul piramidal și osul pisiform',
            'continut': 'Cele 6 compartimente (de la lateral la medial): I (lung abductor și scurt extensor police — tenosinovita De Quervain), II (extensorii radiali lung și scurt ai carpului), III (lung extensor police, ocolind tuberculul Lister), IV (extensorul degetelor și extensorul indexului), V (extensorul degetului mic), VI (extensorul ulnar al carpului)',
        },
        'plates': [451, 452, 453],
    },
    'extensor-retinaculum-of-ankle': {
        'text': (
            'Retinaculul extensorilor gleznei (Retinaculum musculorum extensorum superius et inferius) cuprinde o bandă '
            'transversală superioară supramaleolară și o chingă inferioară în formă de „Y” culcat (ligamentul frondiform), '
            'care împiedică decolarea în coardă de arc a tendoanelor extensoarelor la nivelul gâtului piciorului.'
        ),
        'details': {
            'localizare': 'Fața anterioară a gleznei și partea posterioară a dosului piciorului',
            'atasamente': 'Retinaculul superior între marginile anterioare ale tibiei și fibulei; retinaculul inferior pleacă lateral din sinusul tarsului (calcaneu) și se bifurcă medial spre maleola medială și osul navicular/cuneiformul medial',
            'raporturi': 'Reține (de la medial la lateral) tendoanele mușchilor tibial anterior, extensor lung al halucelui, extensor lung al degetelor și al treilea fibular, împreună cu artera tibială anterioară (continuată ca arteră dorsală a piciorului — pedioasă) și nervul fibular profund',
        },
        'plates': [504, 513, 514],
    },
    'flexor-retinaculum-of-ankle': {
        'text': (
            'Retinaculul flexorilor gleznei sau ligamentul laciniat (Retinaculum musculorum flexorum) este o lamă fibroasă '
            'evantai întinsă în șanțul retromaleolar medial, care transformă șanțul calcanean medial în canalul tarsian.'
        ),
        'details': {
            'localizare': 'Regiunea retromaleolară medială a gleznei',
            'atasamente': 'Anterosuperior pe maleola medială a tibiei; posteroinferior pe fața medială și procesul medial al tuberozității calcaneului',
            'continut': 'Prin canalul tarsian trec, dinainte-înapoi („Tom, Dick And Very Nervous Harry”): tendonul tibialului posterior, tendonul flexorului lung al degetelor, artera și venele tibiale posterioare, nervul tibial și tendonul flexorului lung al halucelui',
            'clinic': 'Compresiunea nervului tibial sub retinaculul flexorilor produce sindromul de canal tarsian (dureri și parestezii plantare).',
        },
        'plates': [502, 512, 515],
    },
    'fibular-retinaculum': {
        'text': (
            'Retinaculul mușchilor fibulari / peronieri (Retinaculum musculorum fibularium superius et inferius) fixează '
            'tendoanele mușchilor fibular lung și fibular scurt în șanțul retromaleolar lateral și pe fața laterală a calcaneului '
            '(la nivelul trohleei fibulare).'
        ),
        'details': {
            'localizare': 'Regiunea retromaleolară laterală a gleznei',
            'atasamente': 'Retinaculul superior între maleola laterală a fibulei și fața laterală a calcaneului; retinaculul inferior pe fața laterală a calcaneului, trimițând un sept pe trohleea fibulară (tuberculul peronierilor) între cele două tendoane',
            'clinic': 'Ruptura retinaculului superior în entorsele de gleznă în dorsiflexie-eversie duce la luxația recurentă anterioară a tendoanelor peroniere peste maleola laterală.',
        },
        'plates': [503, 513],
    },
    'calcaneal-tendon': {
        'text': (
            'Tendonul calcanean sau tendonul lui Achile (Tendo calcaneus) este cel mai voluminos și mai puternic tendon al '
            'corpului uman, reprezentând tendonul terminal comun al mușchiului triceps sural (mușchii gastrocnemian și solear). '
            'Transmite forța de flexie plantară necesară propulsiei în mers, alergare și săritură.'
        ),
        'details': {
            'localizare': 'Treimea inferioară a regiunii posterioare a gambei, deasupra călcâiului',
            'atasamente': 'Continuă lamele aponevrotice ale gastrocnemianului și solearului (și adesea tendonul mușchiului plantar) și se inseră pe jumătatea inferioară a feței posterioare a tuberozității calcaneului, separat de partea superioară prin bursa seroasă retrocalcaneană',
            'raporturi': 'Mărginit medial și lateral de șanțurile retromaleolare; în profunzime este separat de loja profundă a gambei prin grăsimea preahiliană (triunghiul lui Kager)',
            'clinic': 'Testat prin reflexul osteotendinos ahilian (rădăcina S1); ruptura tendonului lui Achile survine tipic la 4–6 cm deasupra inserției calcaneene (zonă hipovasculară), cu semn Thompson pozitiv.',
        },
        'plates': [501, 502, 512],
    },
    'plantar-aponeurosis': {
        'text': (
            'Aponevroza plantară (Aponeurosis plantaris) este o lamă fibroasă alb-sidefie extrem de groasă situată superficial '
            'în regiunea plantară mijlocie, care acționează ca un tirant pasiv fundamental pentru menținerea bolții plantare '
            'longitudinale (mecanismul de cabestan / windlass la dorsiflexia degetelor).'
        ),
        'details': {
            'localizare': 'Fața plantară a piciorului, sub paniculul adipos plantar gros și superficial față de mușchiul flexor scurt al degetelor',
            'atasamente': 'Posterior pe procesul medial al tuberozității calcaneului; anterior se lărgește și se divide în cinci bandelete digitale pentru degetele I–V, solidarizate prin fascicule transversale',
            'clinic': 'Microtraumatismele de suprasolicitare la inserția calcaneană produc fasciita plantară (însoțită frecvent radiologic de un pinten calcanean plantar).',
        },
        'plates': [517, 518],
    },
    # Composite osteological & myological assemblies from Papilian Vol. I
    'vertebral-column': {
        'text': (
            'Coloana vertebrală sau rahisul (Columna vertebralis) formează axul osos median, segmentat și rezistent dar flexibil '
            'al trunchiului, alcătuit din 33–34 de vertebre suprapuse: 7 cervicale, 12 toracale, 5 lombare (vertebre adevărate, '
            'mobile), 5 sacrale sudate în osul sacru și 4–5 coccigiene sudate în coccis.'
        ),
        'details': {
            'localizare': 'Planul median posterior al gâtului, toracelui, regiunii lombare și bazinului',
            'repere': 'Curburile fiziologice sagitale: lordoza cervicală și lordoza lombară (convexe anterior), cifoza toracală și cifoza sacrococcigiană (convexe posterior); șanțurile vertebrale paraspinoase',
            'orificii': 'Canalul vertebral (adăpostește măduva spinării, conul medular până la L1–L2, coada de cal și meningele spinale) și cele 24–25 perechi de găuri de conjugare intervertebrale (nervii spinali)',
            'articulatii': 'Simfizele corpurilor vertebrale (discurile intervertebrale cu inel fibros și nucleu pulpos), articulațiile zigapofizare, ligamentele longitudinale anterior și posterior, ligamentele galbene, interspinoase, supraspinos și nucal',
        },
        'plates': [15, 16, 150, 151, 155],
    },
    'thoracic-skeleton': {
        'text': (
            'Scheletul toracelui sau cușca toracică (Compages thoracis) este o formațiune osteocartilaginoasă în formă de trunchi '
            'de con turtit anteroposterior, alcătuită din cele 12 vertebre toracale posterior, sternul anterior și cele 12 perechi '
            'de arcuri costale (coaste și cartilaje costale) lateral.'
        ),
        'details': {
            'localizare': 'Segmentul superior al trunchiului, între bază gâtului și diafragmă',
            'repere': 'Coastele adevărate I–VII (vertebro-sternale), coastele false VIII–X (vertebro-condrale, formând rebordul costal și unghiul infrasternal Charpy) și coastele flotante XI–XII; cele 11 perechi de spații intercostale',
            'orificii': 'Apertura toracică superioară (delimitată de T1, coasta I și incizura jugulară a manubriului) și apertura toracică inferioară (închisă de mușchiul diafragmă)',
            'articulatii': 'Articulațiile costovertebrale (ale capului coastei și costotransversare), condrocostale, sternocostale și intercondrale',
        },
        'plates': [178, 179, 180],
    },
    'bony-pelvis': {
        'text': (
            'Bazinul osos sau pelvisul (Pelvis) este inelul osteoarticular masiv format anterolateral de cele două oase coxale '
            'și posterior de osul sacru și coccis, împărțit de linia terminală (strâmtoarea superioară) în bazinul mare (abdominal) '
            'și bazinul mic (pelvisul adevărat, obstetrical).'
        ),
        'details': {
            'localizare': 'Baza trunchiului, făcând legătura mecanică între coloana vertebrală și membrele inferioare',
            'repere': 'Linia terminală (promontoriu, marginea anterioară a aripilor sacrului, linia arcuată, eminența iliopubiană, creasta pectineală și marginea superioară a simfizei pubiene), strâmtoarea superioară, excavația pelviană și strâmtoarea inferioară, arcul subpubian',
            'articulatii': 'Articulațiile sacroiliace (amfiartroze/sinoviale plane puternic ligamentate), simfiza pubiană, ligamentele sacrotuberos și sacrospinos',
            'clinic': 'Diametrele strâmtorii superioare (conjugata vera ~11 cm, oblic ~12 cm, transvers ~13,5 cm la femeie) sunt esențiale în mecanismul nașterii.',
        },
        'plates': [334, 335, 336],
    },
    'carpal-bones': {
        'text': (
            'Oasele carpului (Ossa carpi) sunt cele opt oase scurte dispuse pe două rânduri transversale la baza mâinii: rândul '
            'proximal (de la lateral/police spre medial: scafoid, semilunar, piramidal și pisiform) și rândul distal (trapez, '
            'trapezoid, osul capitat și osul cu cârlig — hamat).'
        ),
        'details': {
            'localizare': 'Regiunea gâtului mâinii (carpiană), între radius/discul ulnocarpian și cele cinci oase metacarpiene',
            'repere': 'Șanțul carpului pe fața palmară concavă, mărginit de eminența carpiană radială (tuberculii scafoidului și trapezului) și eminența carpiană ulnară (pisiformul și cârligul osului hamat), închis de retinaculul flexorilor în canalul carpian',
            'articulatii': 'Articulația radiocarpiană, articulația mediocarpiană (intercarpiană în „S” culcat), articulația pisotriquetrală și articulațiile carpometacarpiene',
        },
        'plates': [439, 440, 441],
    },
    'tarsal-bones': {
        'text': (
            'Oasele tarsului (Ossa tarsi) sunt cele șapte oase scurte și masive ale jumătății posterioare a piciorului, dispuse '
            'într-un tars posterior pe două etaje (talusul deasupra calcaneului) și un tars anterior juxtapus (navicularul medial, '
            'cele trei cuneiforme — medial, intermediar, lateral — înaintea navicularului și osul cuboid lateral).'
        ),
        'details': {
            'localizare': 'Partea posterioară și mijlocie a scheletului piciorului, între scoaba tibioperonieră și metatarsienele I–V',
            'repere': 'Bolta plantară longitudinală (arcul medial de propulsie și arcul lateral de sprijin) și bolta transversală; linia articulară transversală a tarsului Chopart (talonaviculară + calcaneocuboidiană) și linia tarsometatarsiană Lisfranc',
            'articulatii': 'Articulația talocrurală, subtalară, talocalcaneonaviculară, calcaneocuboidiană, cuneonaviculară și tarsometatarsiene',
        },
        'plates': [509, 510, 511],
    },
    'occipitofrontalis-muscle': {
        'text': (
            'Mușchiul occipitofrontal (Musculus occipitofrontalis), componenta principală a mușchiului epicranian, este un mușchi '
            'digastric lat al bolții craniene alcătuit din două pântece frontale anterioare și două pântece occipitale posterioare, '
            'unite printr-un tendon intermediar vast — aponevroza epicraniană (galea aponeurotică).'
        ),
        'details': {
            'origine': 'Pântecele occipital: două treimi laterale ale liniei nucale superioare și partea mastoidiană a temporalului; pântecele frontal: marginea anterioară a aponevrozei epicraniene',
            'insertie': 'Pântecele occipital pe marginea posterioară a aponevrozei epicraniene; pântecele frontal pe fața profundă a pielii sprâncenelor și rădăcinii nasului',
            'inervatie': 'Nervul facial (VII): ramura auriculară posterioară (pântecele occipital) și ramurile temporale (pântecele frontal)',
            'vascularizatie': 'Arterele supraorbitală, supratrohleară, temporală superficială și occipitală',
            'actiune': 'Ridică sprâncenele și încrețește transversal pielea frunții (expresia mirării și atenției), mobilizând scalpul pe pericraniu',
        },
        'plates': [23, 24],
    },
    'erector-spinae-muscle': {
        'text': (
            'Mușchiul erector spinal sau masa comună sacrospinală (Musculus erector spinae) constituie puternicul sistem muscular '
            'longitudinal din șanțurile costovertebrale, care se divide din regiunea lombară superioară în trei coloane paralele '
            '(de la lateral la medial): mușchiul iliocostal, mușchiul longissimus și mușchiul spinal.'
        ),
        'details': {
            'origine': 'Masă tendinoasă comună pe creasta sacrală mediană și laterală, procesele spinoase lombare și toracale inferioare, creasta iliacă și fața profundă a fasciei toracolombare',
            'insertie': 'Unghiurile coastelor și procesele transverse cervicale (iliocostal), procesele transverse toracale/cervicale și mastoida (longissimus), procesele spinoase toracale/cervicale (spinal)',
            'inervatie': 'Ramurile dorsale (posterioare) ale nervilor spinali cervicali, toracali și lombari',
            'vascularizatie': 'Ramurile dorsale ale arterelor intercostale posterioare, subcostale, lombare și sacrale laterale',
            'actiune': 'Bilateral: extensia coloanei vertebrale și a capului și menținerea ortostatismului; unilateral: înclinarea laterală și rotația ipsilaterale a trunchiului',
        },
        'plates': [169, 170],
    },
    'triceps-surae-muscle': {
        'text': (
            'Mușchiul triceps sural (Musculus triceps surae) formează relieful proeminent al pulpei gambei (moletul), fiind '
            'alcătuit din mușchiul gastrocnemian (superficial, biarticular, cu capetele medial și lateral) și mușchiul solear '
            '(profund, monoarticular, bogat în fibre tonice antigravitaționale), ale căror lame aponevrotice fuzionează în '
            'tendonul calcanean (tendonul lui Achile).'
        ),
        'details': {
            'origine': 'Gastrocnemianul pe fețele superioare ale condililor femurali medial și lateral; solearul pe capul și fața posterioară a fibulei, arcada tendinoasă a solearului și linia mușchiului solear de pe tibie',
            'insertie': 'Tuberozitatea calcaneului prin tendonul calcanean (Achile)',
            'inervatie': 'Nervul tibial (rădăcinile S1–S2)',
            'vascularizatie': 'Arterele surale (gemelare, din poplitee) și artera tibială posterioară',
            'actiune': 'Cel mai puternic flexor plantar al piciorului (ridică corpul pe vârfuri și asigură propulsia în mers) și supinator/adductor al piciorului; gastrocnemianul flectează și genunchiul',
        },
        'plates': [501, 502],
    },
    'iliopsoas-muscle': {
        'text': (
            'Mușchiul iliopsoas (Musculus iliopsoas) este cel mai important și mai puternic flexor al coapsei pe bazin, format '
            'prin unirea mușchiului psoas mare (fusiform, paravertebral lombar) cu mușchiul iliac (în evantai, în fosa iliacă), '
            'care ies împreună din bazin pe sub ligamentul inghinal prin lacuna musculară.'
        ),
        'details': {
            'origine': 'Psoasul mare pe corpurile, discurile și procesele costiforme T12–L5; iliacul în fosa iliacă internă și pe aripa sacrului',
            'insertie': 'Trohanterul mic al femurului (cu bursa iliopectinee interpusă față de capsula articulației șoldului)',
            'inervatie': 'Ramuri directe din plexul lombar (L1–L3) pentru psoas și nervul femural (L2–L4) pentru iliac',
            'vascularizatie': 'Arterele lombare, artera iliolombară și artera circumflexă femurală medială',
            'actiune': 'Flexia puternică și rotația externă ușoară a coapsei; cu punct fix pe femur flectează trunchiul și accentuează lordoza lombară',
            'clinic': 'Teaca fascială a iliopsoasului poate conduce colecțiile purulente vertebrale lombare (morbul lui Pott) până în trigonul femural Scarpa.',
        },
        'plates': [253, 479, 482],
    },
    'quadriceps-femoris-muscle': {
        'text': (
            'Mușchiul cvadriceps femural (Musculus quadriceps femoris) este cel mai voluminos și mai puternic mușchi al corpului '
            'uman, ocupând loja anterioară a coapsei prin cele patru capete ale sale: dreptul femural (biarticular) și cei trei '
            'mușchi vaști — vastul lateral, vastul medial și vastul intermediar (monoarticulari).'
        ),
        'details': {
            'origine': 'Dreptul femural pe spina iliacă anteroinferioară (tendonul direct) și șanțul supraacetabular (tendonul reflectat); vaștii pe trohanterul mare, linia intertrohanterică, buzele liniei aspre și fețele diafizei femurale',
            'insertie': 'Baza și marginile patelei prin tendonul cvadricipital, continuat prin ligamentul patelar pe tuberozitatea tibiei',
            'inervatie': 'Nervul femural (L2–L4; reflexul rotulian testează îndeosebi L3–L4)',
            'vascularizatie': 'Artera circumflexă femurală laterală și artera femurală profundă',
            'actiune': 'Extensorul unic și esențial al gambei pe coapsă (indispensabil în ortostatism, urcatul scărilor și ridicare); dreptul femural este și flexor al coapsei pe bazin',
        },
        'plates': [479, 480],
    },
    'rotator-cuff': {
        'text': (
            'Coafa rotatorilor (manșonul musculotendinos al umărului) reunește patru mușchi scapulohumerali profunzi — '
            'supraspinosul, infraspinosul, rotundul mic și subscapularul — ale căror tendoane fuzionează intim cu capsula '
            'articulației glenohumerale, centrând dinamic capul humeral în cavitatea glenoidă în timpul mișcărilor brațului.'
        ),
        'details': {
            'origine': 'Fosa supraspinoasă (supraspinos), fosa infraspinoasă (infraspinos), marginea laterală a scapulei (rotund mic) și fosa subscapulară (subscapular)',
            'insertie': 'Cele trei fațete ale tuberculului mare al humerusului (supraspinos, infraspinos, rotund mic) și tuberculul mic al humerusului (subscapular)',
            'inervatie': 'Nervul suprascapular (supraspinos, infraspinos), nervul axilar (rotund mic) și nervii subscapulari superior și inferior (subscapular)',
            'actiune': 'Coaptare dinamică glenohumerală; inițierea abducției (supraspinos), rotație externă (infraspinos, rotund mic) și rotație internă (subscapular)',
            'clinic': 'Sindromul de impingement subacromial și ruptura tendonului supraspinosului reprezintă cea mai frecventă cauză de umăr dureros.',
        },
        'plates': [405, 406, 408],
    },
    'hamstring-muscles': {
        'text': (
            'Mușchii ischiogambieri constituie grupul muscular al lojei posterioare a coapsei — bicepsul femural, semitendinosul '
            'și semimembranosul — caracterizați prin originea comună pe tuberozitatea ischiadică, traiectul biarticular peste '
            'șold și genunchi și delimitarea superioară a fosei poplitee.'
        ),
        'details': {
            'origine': 'Tuberozitatea ischiadică a osului coxal (capul scurt al bicepsului femural pleacă de pe buza laterală a liniei aspre)',
            'insertie': 'Capul fibulei (bicepsul femural — lateral), partea superioară a feței mediale a tibiei în „laba de gâscă” (semitendinosul) și condilul medial al tibiei + ligamentul popliteu oblic (semimembranosul)',
            'inervatie': 'Nervul ischiadic (sciatic): componenta tibială (capul lung al bicepsului, semitendinos, semimembranos) și componenta fibulară comună (capul scurt al bicepsului)',
            'actiune': 'Extensia coapsei pe bazin și flexia gambei pe coapsă; rotația externă (bicepsul femural) sau internă (semitendinos, semimembranos) a gambei flectate',
        },
        'plates': [483, 484],
    },
    'pes-anserinus': {
        'text': (
            'Laba de gâscă superficială (Pes anserinus) este formațiunea aponevrotică triplă în formă de evantai de pe partea '
            'superioară a feței mediale a tibiei, alcătuită prin convergența tendoanelor a trei mușchi aparținând câte uneia '
            'dintre cele trei loje ale coapsei (și inervați de cei trei mari nervi ai coapsei): croitorul, gracilul și semitendinosul.'
        ),
        'details': {
            'origine': 'Spina iliacă anterosuperioară (m. croitor — loja anterioară), ramura inferioară a pubisului (m. gracil — loja medială) și tuberozitatea ischiadică (m. semitendinos — loja posterioară)',
            'insertie': 'Partea superioară a feței mediale a tibiei, medial de tuberozitatea tibiei, deasupra unei burse seroase proprii (bursa anserină)',
            'inervatie': 'Nervul femural (croitor), nervul obturator (gracil) și nervul tibial/sciatic (semitendinos)',
            'actiune': 'Flexia și rotația internă a gambei pe coapsă, stabilizând medial genunchiul în valgus și rotație externă',
            'clinic': 'Bursita anserină provoacă durere vie pe fața anteromedială a platoului tibial, frecvent confundată cu leziunea meniscului medial.',
        },
        'plates': [479, 481, 493],
    },
}


# Topographical & clinical notes from Papilian Vol. I added to key existing muscles/joints
TOPOGRAPHY_ENRICHMENTS = {
    'sartorius-muscle': (
        'Delimitează lateral trigonul femural al lui Scarpa (împreună cu ligamentul inghinal superior și mușchiul adductor lung '
        'medial) și acoperă în treimea mijlocie a coapsei canalul adductorilor (Hunter), străbătut de vasele femurale și nervul safen.'
    ),
    'adductor-longus': (
        'Marginea sa medială (sau laterală, după convenție) formează latura internă a trigonului femural Scarpa, în aria căruia '
        'trec de la lateral la medial nervul femural, artera femurală și vena femurală.'
    ),
    'adductor-magnus': (
        'Între inserția sa pe linia aspră și inserția pe tuberculul adductorului se delimitează hiatul tendinos al adductorului '
        'mare (inelul Hunter), prin care vasele femurale trec în fosa poplitee devenind vase poplitee.'
    ),
    'piriformis-muscle': (
        'Mușchi-cheie topografic al regiunii fesiere: străbate marea gaură ischiadică împărțind-o în orificiul suprapiriform '
        '(mănunchiul vasculo-nervos fesier superior) și orificiul infrapiriform (nervul sciatic, vasele și nervul fesier inferior, '
        'nervul femurocutanat posterior și mănunchiul rușinos intern).'
    ),
    'teres-major-muscle': (
        'Împreună cu rotundul mic, humerusul și capul lung al tricepsului delimitează spațiile axilare posterioare: patrulaterul '
        'humerotricipital Velpeau (n. axilar și a. circumflexă humerală posterioară), triunghiul omotricipital (a. circumflexă '
        'a scapulei) și triunghiul humerotricipital (n. radial și a. brahială profundă).'
    ),
    'brachioradialis-muscle': (
        'În treimea inferioară a antebrațului delimitează împreună cu tendonul mușchiului flexor radial al carpului șanțul '
        'pulsului, în care se palpează artera radială pe planul osos al radiusului și pe mușchiul pătrat pronator.'
    ),
    'extensor-pollicis-longus': (
        'Tendonul său ocolește ca pe un scripete tuberculul dorsal Lister al radiusului și delimitează medial tabachera anatomică '
        '(mărginită lateral de lungul abductor și scurtul extensor ai policelui), în fundul căreia se află scafoidul și artera radială.'
    ),
    'external-abdominal-oblique-muscle': (
        'Marginea inferioară a aponevrozei sale formează ligamentul inghinal (Poupart) și stâlpii inelului inghinal superficial; '
        'posterior delimitează cu marele dorsal și creasta iliacă trigonul lombar al lui Petit (punct slab herniar).'
    ),
    'internal-abdominal-oblique-muscle': (
        'Împreună cu transversul abdominal formează tendonul conjunct (falx inguinalis), peretele superior al canalului inghinal; '
        'posterior participă la delimitarea patrulaterului lombar Grynfeltt-Lesshaft (sub coasta XII).'
    ),
    'diaphragm': (
        'Prezintă trei mari orificii principale: hiatul aortic la nivelul T12 (aorta și canalul toracic), hiatul esofagian la '
        'nivelul T10 (esofagul și trunchiurile vagale) și orificiul venei cave inferioare la nivelul T8–T9 în centrul tendinos.'
    ),
    'anterior-scalene-muscle': (
        'Între scalenul anterior și scalenul mijlociu (pe coasta I, înapoia tuberculului lui Lisfranc) se delimitează defileul '
        'interscalenic, străbătut de artera subclaviculară și trunchiurile plexului brahial, în timp ce vena subclaviculară trece '
        'pre-scalenic.'
    ),
}


def main():
    catalog_path = ASSETS / 'catalog.json'
    pos_path = ASSETS / 'positions.bin'
    nrm_path = ASSETS / 'normals.bin'
    desc_path = ASSETS / 'descriptions.json'

    catalog = json.loads(catalog_path.read_text(encoding='utf8'))
    pos = np.fromfile(pos_path, dtype='<f4').reshape(-1, 3)
    nrm = np.fromfile(nrm_path, dtype='i1').reshape(-1, 3)
    desc = json.loads(desc_path.read_text(encoding='utf8'))

    # Strip any previous run of add_papilian_locomotor structures/groups (idempotent)
    NEW_BASE_IDS = {
        'sesamoid-bones-of-hand', 'epicranial-aponeurosis', 'temporal-fascia', 'masseteric-fascia',
        'linea-alba', 'thoracolumbar-fascia', 'palmar-aponeurosis', 'flexor-retinaculum-of-hand',
        'extensor-retinaculum-of-hand', 'extensor-retinaculum-of-ankle', 'flexor-retinaculum-of-ankle',
        'fibular-retinaculum', 'calcaneal-tendon', 'plantar-aponeurosis',
        'cranium-and-maxilla', 'sternum', 'vertebral-column', 'thoracic-skeleton', 'bony-pelvis',
        'carpal-bones', 'tarsal-bones', 'sesamoid-bones-of-foot',
        'occipitofrontalis-muscle', 'erector-spinae-muscle', 'triceps-surae-muscle',
        'iliopsoas-muscle', 'quadriceps-femoris-muscle', 'rotator-cuff', 'hamstring-muscles', 'pes-anserinus',
    }

    def is_prev_locomotor(r: dict) -> bool:
        b = r['id'].removesuffix('-l').removesuffix('-r')
        return b in NEW_BASE_IDS and (r.get('source') == 'Modelat' or r.get('count') == 0)

    kept_rows = [r for r in catalog['structures'] if not is_prev_locomotor(r)]
    if len(kept_rows) != len(catalog['structures']):
        phys = sorted([r for r in kept_rows if r['count'] > 0], key=lambda r: r['start'])
        new_p, new_n = [], []
        cur = 0
        for r in phys:
            s, c = r['start'], r['count']
            new_p.append(pos[s:s + c])
            new_n.append(nrm[s:s + c])
            r['start'] = cur
            cur += c
        pos = np.concatenate(new_p, axis=0)
        nrm = np.concatenate(new_n, axis=0)
        for r in kept_rows:
            if r['count'] == 0:
                r['start'] = cur

    # 1. Translate all raw Latin/English ligaments, discs, cartilages, and organs
    translated_count = 0
    for r in kept_rows:
        base = r['id'].removesuffix('-l').removesuffix('-r')
        ro = translate_english_ligament(base, r.get('english', ''), r.get('name', ''))
        if ro and ro != r['name']:
            old_name = r['name']
            if not r.get('latin') and re.match(r'^(Ligament|Discus|Capsula|Membrana|Symphysis|Cartilago|Chorda|Labrum|Nucleus)', old_name):
                r['latin'] = old_name
            r['name'] = ro
            aliases = set(a.lower() for a in r.get('aliases', []))
            for cand in (old_name, r.get('english', '')):
                if cand and cand.lower() not in aliases and cand.lower() != ro.lower():
                    r.setdefault('aliases', []).append(cand)
                    aliases.add(cand.lower())
            translated_count += 1

    by_id = {r['id']: r for r in kept_rows}

    def pts_of(sid: str) -> np.ndarray:
        r = by_id[sid]
        return pos[r['start']:r['start'] + r['count']]

    pos_chunks = [pos]
    nrm_chunks = [nrm]
    cursor = int(len(pos))
    new_phys = []
    new_groups = []

    def add_phys(meta: dict, tv: np.ndarray, tn: np.ndarray):
        nonlocal cursor
        cnt = int(len(tv))
        assert cnt > 0 and cnt % 3 == 0
        pos_chunks.append(tv.astype('<f4'))
        nrm_chunks.append(np.clip(np.rint(tn * 127.0), -127, 127).astype('i1'))
        row = {
            **meta,
            'start': cursor,
            'count': cnt,
            'source': 'Modelat',
            'sourceObject': 'modelat:' + meta['id'],
        }
        cursor += cnt
        new_phys.append(row)

    # 2A. Epicranial aponeurosis (Galea aponeurotica) over calvaria
    calv = np.concatenate([
        pts_of('frontal-bone'), pts_of('parietal-bone-l'), pts_of('parietal-bone-r'), pts_of('occipital-bone')
    ], axis=0)
    cc = calv.mean(0)
    calv_tree = cKDTree(calv)
    u_x = np.linspace(-0.048, 0.048, 17)
    v_ang = np.linspace(0.55, 2.38, 22)  # from upper forehead over vertex to superior occipital
    galea_grid = np.zeros((len(u_x), len(v_ang), 3))
    for ix, xv in enumerate(u_x):
        lat_frac = (xv / 0.052) ** 2
        # Narrower anteriorly and posteriorly, wider over parietal eminences
        for iv, th in enumerate(v_ang):
            w_scale = 1.0 - 0.28 * ((iv / (len(v_ang) - 1) - 0.5) * 2.0) ** 2
            x_cur = xv * w_scale
            ray = np.array([x_cur, np.sin(th) * (1.0 - 0.18 * lat_frac), np.cos(th) * (1.0 - 0.18 * lat_frac)])
            # March outward along ray from cc to find outer cortical table
            probes = cc[None, :] + np.linspace(0.045, 0.115, 45)[:, None] * ray[None, :]
            d_p, _ = calv_tree.query(probes)
            touch = np.flatnonzero(d_p < 0.0045)
            outer_p = probes[touch[-1]] if len(touch) else probes[np.argmin(d_p)]
            out_dir = outer_p - cc
            out_dir /= max(np.linalg.norm(out_dir), 1e-12)
            galea_grid[ix, iv] = outer_p + out_dir * 0.0014
    tv, tn = grid_sheet(galea_grid, thickness=0.0011, normal_out=[0.0, 1.0, 0.0])
    add_phys({
        'id': 'epicranial-aponeurosis',
        'name': 'Aponevroza epicraniană (galea aponeurotică)',
        'english': 'Epicranial aponeurosis',
        'latin': 'Galea aponeurotica (Aponeurosis epicranialis)',
        'aliases': ['galea aponeurotica', 'aponevroza epicraniana', 'galea'],
        'category': 'ligament',
        'depth': 1,
        'descriptionId': 'epicranial-aponeurosis',
    }, tv, tn)

    # 2B. Linea alba (from xiphoid process to pubic symphysis between left & right rectus abdominis)
    ra_l, ra_r = pts_of('rectus-abdominis-muscle-l'), pts_of('rectus-abdominis-muscle-r')
    y_lo = max(ra_l[:, 1].min(), ra_r[:, 1].min()) + 0.004
    y_hi = min(ra_l[:, 1].max(), ra_r[:, 1].max()) - 0.004
    ys = np.linspace(y_lo, y_hi, 28)
    la_c0, la_c1 = [], []
    for yv in ys:
        ml = ra_l[np.abs(ra_l[:, 1] - yv) < 0.012]
        mr = ra_r[np.abs(ra_r[:, 1] - yv) < 0.012]
        if not len(ml) or not len(mr):
            continue
        # Medial edges closest to x=0
        pl = ml[np.argsort(np.abs(ml[:, 0]))[:8]].mean(0)
        pr = mr[np.argsort(np.abs(mr[:, 0]))[:8]].mean(0)
        z_mid = 0.5 * (pl[2] + pr[2]) + 0.0008
        # Supraumbilical wider (~8mm half-width), infraumbilical narrower (~3.5mm half-width)
        frac = (yv - y_lo) / max(y_hi - y_lo, 1e-6)
        hw = 0.0035 + 0.0048 * np.clip((frac - 0.35) / 0.45, 0.0, 1.0)
        la_c0.append([-hw, yv, z_mid])
        la_c1.append([hw, yv, z_mid])
    tv, tn = sheet_between_curves(np.array(la_c0), np.array(la_c1), thickness=0.0018, normal_hint=[0.0, 0.0, 1.0])
    add_phys({
        'id': 'linea-alba',
        'name': 'Linia albă abdominală',
        'english': 'Linea alba',
        'latin': 'Linea alba',
        'aliases': ['linia alba', 'inelul ombilical', 'rafeul abdominal median'],
        'category': 'ligament',
        'depth': 2,
        'descriptionId': 'linea-alba',
    }, tv, tn)

    # 2C. Bilateral structures
    bilateral_added = {}

    def add_bilat(base_id: str, side: str, name: str, english: str, latin: str, aliases: list[str],
                  category: str, depth: int, tv_s: np.ndarray, tn_s: np.ndarray):
        sid = f'{base_id}-{side}'
        add_phys({
            'id': sid,
            'name': name,
            'english': english,
            'latin': latin,
            'side': 'stânga' if side == 'l' else 'dreapta',
            'aliases': aliases,
            'category': category,
            'depth': depth,
            'descriptionId': base_id,
        }, tv_s, tn_s)
        bilateral_added.setdefault(base_id, (name, english, latin, aliases, category, depth, []))[6].append(sid)

    for s in ('l', 'r'):
        sgn = 1.0 if s == 'l' else -1.0

        # 1) Sesamoid bones of hand (medial & lateral on palmar head of 1st metacarpal)
        mc1 = pts_of(f'first-metacarpal-bone-{s}')
        pp1 = pts_of(f'proximal-phalanx-of-first-finger-of-hand-{s}')
        # MCP1 joint center = midpoint of closest points between mc1 and pp1
        d_mcp, i_mcp = cKDTree(pp1).query(mc1)
        head_pts = mc1[d_mcp < np.quantile(d_mcp, 0.18)]
        mcp_center = head_pts.mean(0)
        bone_axis = mcp_center - mc1.mean(0)
        bone_axis /= max(np.linalg.norm(bone_axis), 1e-12)
        # Palmar direction of thumb (toward index/palm center)
        mc2_c = pts_of(f'second-metacarpal-bone-{s}').mean(0)
        palmar_dir = (mc2_c - mcp_center)
        palmar_dir -= (palmar_dir @ bone_axis) * bone_axis
        palmar_dir /= max(np.linalg.norm(palmar_dir), 1e-12)
        lat_dir = np.cross(bone_axis, palmar_dir)
        lat_dir /= max(np.linalg.norm(lat_dir), 1e-12)
        axes_ses = np.column_stack([lat_dir, bone_axis, palmar_dir])
        # Push slightly palmar onto palmar surface of MC1 head
        surf_palmar = head_pts[np.argmax((head_pts - mcp_center) @ palmar_dir)]
        c_ses_base = surf_palmar + palmar_dir * 0.0018 - bone_axis * 0.0020
        tv1, tn1 = ellipsoid_mesh(c_ses_base + lat_dir * 0.0038, axes_ses, (0.0022, 0.0031, 0.0018))
        tv2, tn2 = ellipsoid_mesh(c_ses_base - lat_dir * 0.0038, axes_ses, (0.0022, 0.0031, 0.0018))
        add_bilat(
            'sesamoid-bones-of-hand', s,
            'Oase sesamoide ale mâinii (police)', 'Sesamoid bones of hand', 'Ossa sesamoidea manus',
            ['sesamoide mana', 'sesamoide police', 'oasele sesamoide ale policelui'],
            'bone', 5, np.concatenate([tv1, tv2]), np.concatenate([tn1, tn2])
        )

        # 2) Temporal fascia (over lateral surface of temporalis above zygomatic arch)
        temp_m = pts_of(f'temporalis-muscle-{s}')
        zyg = pts_of(f'zygomatic-bone-{s}')
        y_bot = zyg[:, 1].max() - 0.002
        y_top = temp_m[:, 1].max() - 0.003
        z_lo, z_hi = np.quantile(temp_m[:, 2], [0.08, 0.92])
        tf_grid = np.zeros((10, 12, 3))
        for iy, yv in enumerate(np.linspace(y_bot, y_top, 10)):
            band = temp_m[np.abs(temp_m[:, 1] - yv) < 0.009]
            if len(band) < 6:
                band = temp_m
            zb0, zb1 = np.quantile(band[:, 2], [0.06, 0.94])
            for iz, zv in enumerate(np.linspace(zb0, zb1, 12)):
                sub = band[np.abs(band[:, 2] - zv) < 0.010]
                if not len(sub):
                    sub = band[np.argsort(np.abs(band[:, 2] - zv))[:5]]
                xv = sub[:, 0].max() if s == 'l' else sub[:, 0].min()
                tf_grid[iy, iz] = [xv + sgn * 0.0011, yv, zv]
        tv_tf, tn_tf = grid_sheet(tf_grid, thickness=0.0009, normal_out=[sgn, 0.15, 0.0])
        add_bilat(
            'temporal-fascia', s,
            'Fascia temporală', 'Temporal fascia', 'Fascia temporalis',
            ['fascia temporala', 'aponevroza temporala'],
            'ligament', 1, tv_tf, tn_tf
        )

        # 3) Masseteric fascia (investing superficial masseter)
        mass_id = f'superficial-part-of-masseter-{s}'
        mass_pts = pts_of(mass_id)
        my0, my1 = np.quantile(mass_pts[:, 1], [0.06, 0.94])
        mf_grid = np.zeros((9, 9, 3))
        for iy, yv in enumerate(np.linspace(my0, my1, 9)):
            band = mass_pts[np.abs(mass_pts[:, 1] - yv) < 0.008]
            if len(band) < 4:
                band = mass_pts
            zb0, zb1 = np.quantile(band[:, 2], [0.08, 0.92])
            for iz, zv in enumerate(np.linspace(zb0, zb1, 9)):
                sub = band[np.abs(band[:, 2] - zv) < 0.009]
                if not len(sub):
                    sub = band[np.argsort(np.abs(band[:, 2] - zv))[:4]]
                xv = sub[:, 0].max() if s == 'l' else sub[:, 0].min()
                mf_grid[iy, iz] = [xv + sgn * 0.0010, yv, zv]
        tv_mf, tn_mf = grid_sheet(mf_grid, thickness=0.0008, normal_out=[sgn, -0.1, 0.2])
        add_bilat(
            'masseteric-fascia', s,
            'Fascia maseterină', 'Masseteric fascia', 'Fascia masseterica',
            ['fascia maseterina', 'fascia parotidomaseterina'],
            'ligament', 1, tv_mf, tn_mf
        )

        # 4) Thoracolumbar fascia (posterior diamond lamina over lumbar/lower-thoracic erector spinae)
        es_pts = np.concatenate([
            pts_of(f'iliocostalis-lumborum-muscle-{s}'),
            pts_of(f'longissimus-thoracis-muscle-{s}'),
            pts_of(f'multifidus-lumborum-muscle-{s}'),
        ], axis=0)
        ey0 = np.quantile(es_pts[:, 1], 0.04)
        ey1 = np.quantile(es_pts[:, 1], 0.62)
        tl_grid = np.zeros((14, 10, 3))
        for iy, yv in enumerate(np.linspace(ey0, ey1, 14)):
            band = es_pts[np.abs(es_pts[:, 1] - yv) < 0.015]
            if len(band) < 6:
                band = es_pts
            frac = (yv - ey0) / max(ey1 - ey0, 1e-6)
            # Diamond taper: widest mid-lumbar, narrower sacral & mid-thoracic
            w_env = 0.35 + 0.65 * np.sin(np.pi * np.clip(frac, 0.05, 0.95))
            x_med = sgn * 0.0025
            x_lat_max = np.quantile(np.abs(band[:, 0]), 0.92) * w_env
            for ix, xabs in enumerate(np.linspace(abs(x_med), max(abs(x_med) + 0.015, x_lat_max), 10)):
                xv = sgn * xabs
                sub = band[np.abs(band[:, 0] - xv) < 0.014]
                if not len(sub):
                    sub = band[np.argsort(np.abs(band[:, 0] - xv))[:5]]
                zv = sub[:, 2].min() - 0.0014  # dorsal surface (-Z)
                tl_grid[iy, ix] = [xv, yv, zv]
        tv_tl, tn_tl = grid_sheet(tl_grid, thickness=0.0013, normal_out=[0.0, 0.0, -1.0])
        add_bilat(
            'thoracolumbar-fascia', s,
            'Fascia toracolombară', 'Thoracolumbar fascia', 'Fascia thoracolumbalis',
            ['fascia toracolombara', 'aponevroza lombara', 'fascia lumbodorsala'],
            'ligament', 1, tv_tl, tn_tl
        )

        # 5) Flexor retinaculum of hand (transverse carpal ligament: scaphoid/trapezium <-> pisiform/hamate)
        scaph = pts_of(f'scaphoid-bone-{s}')
        trapz = pts_of(f'trapezium-bone-{s}')
        pisi = pts_of(f'pisiform-bone-{s}')
        hama = pts_of(f'hamate-bone-{s}')
        # Palmar direction at wrist: vector from capitate dorsal to pisiform
        capi = pts_of(f'capitate-bone-{s}').mean(0)
        rad_prox = scaph.mean(0)
        rad_dist = trapz.mean(0)
        uln_prox = pisi.mean(0)
        uln_dist = hama.mean(0)
        palm_v = (pisi.mean(0) - capi)
        palm_v /= max(np.linalg.norm(palm_v), 1e-12)
        if palm_v[2] < 0 and abs(palm_v[2]) > 0.4:
            pass
        fr_c0, fr_c1 = [], []
        for u in np.linspace(0.0, 1.0, 10):
            arch = np.sin(np.pi * u) * 0.0038 * palm_v
            fr_c0.append((1 - u) * rad_prox + u * uln_prox + palm_v * 0.0035 + arch)
            fr_c1.append((1 - u) * rad_dist + u * uln_dist + palm_v * 0.0035 + arch)
        tv_frh, tn_frh = sheet_between_curves(np.array(fr_c0), np.array(fr_c1), thickness=0.0015, normal_hint=palm_v)
        add_bilat(
            'flexor-retinaculum-of-hand', s,
            'Retinaculul flexorilor mâinii (lig. carpian transvers)',
            'Flexor retinaculum of hand', 'Retinaculum musculorum flexorum manus',
            ['retinaculul flexorilor', 'ligamentul carpian transvers', 'canalul carpian', 'ligamentul inelar anterior al carpului'],
            'ligament', 2, tv_frh, tn_frh
        )

        # 6) Extensor retinaculum of hand (dorsal wrist band)
        rad_b = pts_of(f'radius-{s}')
        uln_b = pts_of(f'ulna-{s}')
        triq = pts_of(f'triquetrum-bone-{s}')
        rad_d = rad_b[rad_b[:, 1] < np.quantile(rad_b[:, 1], 0.12)].mean(0)
        uln_d = 0.5 * (uln_b[uln_b[:, 1] < np.quantile(uln_b[:, 1], 0.10)].mean(0) + triq.mean(0))
        dors_v = -palm_v
        hand_ax = capi - 0.5 * (rad_d + uln_d)
        hand_ax /= max(np.linalg.norm(hand_ax), 1e-12)
        er_c0, er_c1 = [], []
        for u in np.linspace(0.0, 1.0, 10):
            arch = np.sin(np.pi * u) * 0.0042 * dors_v
            base_p = (1 - u) * rad_d + u * uln_d + dors_v * 0.0055 + arch
            er_c0.append(base_p - hand_ax * 0.008)
            er_c1.append(base_p + hand_ax * 0.008)
        tv_erh, tn_erh = sheet_between_curves(np.array(er_c0), np.array(er_c1), thickness=0.0012, normal_hint=dors_v)
        add_bilat(
            'extensor-retinaculum-of-hand', s,
            'Retinaculul extensorilor mâinii', 'Extensor retinaculum of hand',
            'Retinaculum musculorum extensorum manus',
            ['retinaculul extensorilor mainii', 'ligamentul inelar dorsal al carpului'],
            'ligament', 2, tv_erh, tn_erh
        )

        # 7) Palmar aponeurosis (triangular fan from flexor retinaculum midpoint to MCP heads II–V)
        apex = 0.5 * (fr_c1[3] + fr_c1[6]) + palm_v * 0.0015
        mcp_heads = []
        for ord_w in ('second', 'third', 'fourth', 'fifth'):
            mb = pts_of(f'{ord_w}-metacarpal-bone-{s}')
            # Distal end (lowest Y in standing anatomical pose)
            hd = mb[mb[:, 1] < np.quantile(mb[:, 1], 0.20)].mean(0)
            mcp_heads.append(hd + palm_v * 0.0065)
        mcp_heads = np.array(mcp_heads)
        pa_grid = np.zeros((9, 8, 3))
        for iu, u in enumerate(np.linspace(0.0, 1.0, 9)):
            # Interpolate across the 4 डिजिटल rays
            for iv, v in enumerate(np.linspace(0.0, 1.0, 8)):
                ray_idx = v * 3.0
                k0 = min(2, int(np.floor(ray_idx)))
                f_k = ray_idx - k0
                dist_pt = (1 - f_k) * mcp_heads[k0] + f_k * mcp_heads[k0 + 1]
                prox_pt = apex + (v - 0.5) * 0.008 * (mcp_heads[-1] - mcp_heads[0]) / max(np.linalg.norm(mcp_heads[-1] - mcp_heads[0]), 1e-6)
                pa_grid[iu, iv] = (1 - u) * prox_pt + u * dist_pt + np.sin(np.pi * u) * 0.0012 * palm_v
        tv_pa, tn_pa = grid_sheet(pa_grid, thickness=0.0011, normal_out=palm_v)
        add_bilat(
            'palmar-aponeurosis', s,
            'Aponevroza palmară', 'Palmar aponeurosis', 'Aponeurosis palmaris',
            ['aponevroza palmara', 'dupuytren'],
            'ligament', 1, tv_pa, tn_pa
        )

        # 8) Calcaneal tendon (Achilles tendon)
        calc = pts_of(f'calcaneus-{s}')
        sol = pts_of(f'soleus-muscle-{s}')
        # Posterior calcaneal tuberosity
        c_post = calc[calc[:, 2] < np.quantile(calc[:, 2], 0.18)]
        ins_pt = c_post.mean(0) + np.array([0.0, -0.002, -0.0025])
        sol_bot_y = sol[:, 1].min()
        y_top_ach = sol_bot_y + 0.075
        ach_ys = np.linspace(ins_pt[1], y_top_ach, 16)
        ach_c, ach_w, ach_t = [], [], []
        for k, yv in enumerate(ach_ys):
            u = k / (len(ach_ys) - 1)
            band = sol[np.abs(sol[:, 1] - max(yv, sol_bot_y + 0.006)) < 0.015]
            if len(band):
                p_sol = np.array([np.median(band[:, 0]), yv, np.quantile(band[:, 2], 0.12) - 0.002])
            else:
                p_sol = np.array([ins_pt[0], yv, ins_pt[2] - 0.003])
            pt = (1 - u) * np.array([ins_pt[0], yv, ins_pt[2]]) + u * p_sol
            # Narrowest 4 cm above calcaneus (classic watershed isthmus), broader at calcaneus & musculotendinous junction
            w = 0.0085 - 0.0032 * np.sin(np.pi * np.clip(u * 1.15, 0, 1)) + 0.0055 * (u ** 2)
            th = 0.0032 + 0.0016 * np.sin(np.pi * u)
            ach_c.append(pt)
            ach_w.append(w)
            ach_t.append(th)
        tv_ach, tn_ach = lofted_tendon(np.array(ach_c), np.array(ach_w), np.array(ach_t), np.array([0.0, 0.0, -1.0]))
        add_bilat(
            'calcaneal-tendon', s,
            'Tendonul calcanean (tendonul lui Achile)', 'Calcaneal tendon', 'Tendo calcaneus (Achillis)',
            ['tendonul lui achile', 'tendonul ahilian', 'tendonul calcanean', 'achilles tendon', 'ahile'],
            'ligament', 2, tv_ach, tn_ach
        )

        # 9) Plantar aponeurosis (from inferior calcaneal tuberosity to metatarsal heads I–V)
        c_inf = calc[calc[:, 1] < np.quantile(calc[:, 1], 0.18)]
        p_origin = c_inf[c_inf[:, 2] < np.median(c_inf[:, 2])].mean(0) + np.array([0.0, -0.0025, 0.0])
        mt_heads = []
        for ord_w in ('first', 'second', 'third', 'fourth', 'fifth'):
            mt = pts_of(f'{ord_w}-metatarsal-bone-{s}')
            hd = mt[mt[:, 2] > np.quantile(mt[:, 2], 0.80)]
            mt_heads.append(np.array([hd[:, 0].mean(), hd[:, 1].min() - 0.0022, hd[:, 2].mean()]))
        mt_heads = np.array(mt_heads)
        pl_grid = np.zeros((11, 9, 3))
        for iu, u in enumerate(np.linspace(0.0, 1.0, 11)):
            for iv, v in enumerate(np.linspace(0.0, 1.0, 9)):
                r_idx = v * 4.0
                k0 = min(3, int(np.floor(r_idx)))
                fk = r_idx - k0
                d_pt = (1 - fk) * mt_heads[k0] + fk * mt_heads[k0 + 1]
                o_pt = p_origin + np.array([(v - 0.5) * 0.012 * sgn, 0.0, 0.0])
                arc_up = np.sin(np.pi * u) * 0.0045
                pl_grid[iu, iv] = (1 - u) * o_pt + u * d_pt + np.array([0.0, arc_up, 0.0])
        tv_pl, tn_pl = grid_sheet(pl_grid, thickness=0.0015, normal_out=[0.0, -1.0, 0.0])
        add_bilat(
            'plantar-aponeurosis', s,
            'Aponevroza plantară', 'Plantar aponeurosis', 'Aponeurosis plantaris',
            ['aponevroza plantara', 'fasciita plantara', 'fascia plantara'],
            'ligament', 1, tv_pl, tn_pl
        )

        # 10) Ankle retinacula: Extensor, Flexor (laciniate), Fibular
        tib = pts_of(f'tibia-{s}')
        fib = pts_of(f'fibula-{s}')
        nav = pts_of(f'navicular-bone-{s}')
        med_mal = tib[tib[:, 1] < np.quantile(tib[:, 1], 0.05)].mean(0)
        lat_mal = fib[fib[:, 1] < np.quantile(fib[:, 1], 0.06)].mean(0)

        # Extensor retinaculum of ankle (anterior ankle band across talocrural joint)
        ant_med = med_mal + np.array([0.0, 0.016, 0.016])
        ant_lat = lat_mal + np.array([0.0, 0.016, 0.018])
        dist_med = nav.mean(0) + np.array([-sgn * 0.008, 0.008, 0.012])
        dist_lat = calc[calc[:, 2] > np.quantile(calc[:, 2], 0.78)].mean(0) + np.array([sgn * 0.010, 0.012, 0.008])
        era_c0, era_c1 = [], []
        for u in np.linspace(0.0, 1.0, 10):
            bow = np.sin(np.pi * u) * np.array([0.0, 0.003, 0.009])
            era_c0.append((1 - u) * ant_med + u * ant_lat + bow)
            era_c1.append((1 - u) * dist_med + u * dist_lat + bow)
        tv_era, tn_era = sheet_between_curves(np.array(era_c0), np.array(era_c1), thickness=0.0013, normal_hint=[0.0, 0.3, 1.0])
        add_bilat(
            'extensor-retinaculum-of-ankle', s,
            'Retinaculul extensorilor gleznei', 'Extensor retinaculum of ankle',
            'Retinaculum musculorum extensorum pedis',
            ['retinaculul extensorilor gleznei', 'ligamentul frondiform', 'retinaculul extensorilor piciorului'],
            'ligament', 2, tv_era, tn_era
        )

        # Flexor retinaculum of ankle (medial malleolus -> medial calcaneal tuberosity)
        calc_med = calc[calc[:, 0] * sgn < np.quantile(calc[:, 0] * sgn, 0.18)].mean(0)
        fra_c0, fra_c1 = [], []
        for u in np.linspace(0.0, 1.0, 9):
            bow = np.sin(np.pi * u) * np.array([-sgn * 0.005, 0.0, -0.003])
            p_m = (1 - u) * (med_mal + np.array([-sgn * 0.005, 0.004, -0.004])) + u * (calc_med + np.array([-sgn * 0.004, -0.004, -0.008])) + bow
            fra_c0.append(p_m + np.array([0.0, 0.006, 0.006]))
            fra_c1.append(p_m + np.array([0.0, -0.006, -0.006]))
        tv_fra, tn_fra = sheet_between_curves(np.array(fra_c0), np.array(fra_c1), thickness=0.0013, normal_hint=[-sgn, -0.2, -0.3])
        add_bilat(
            'flexor-retinaculum-of-ankle', s,
            'Retinaculul flexorilor gleznei (lig. laciniat)', 'Flexor retinaculum of ankle',
            'Retinaculum musculorum flexorum pedis',
            ['retinaculul flexorilor gleznei', 'ligamentul laciniat', 'canalul tarsian'],
            'ligament', 2, tv_fra, tn_fra
        )

        # Fibular retinaculum (lateral malleolus -> lateral calcaneus)
        calc_lat = calc[calc[:, 0] * sgn > np.quantile(calc[:, 0] * sgn, 0.82)].mean(0)
        fbr_c0, fbr_c1 = [], []
        for u in np.linspace(0.0, 1.0, 9):
            bow = np.sin(np.pi * u) * np.array([sgn * 0.005, 0.0, -0.003])
            p_l = (1 - u) * (lat_mal + np.array([sgn * 0.005, 0.002, -0.004])) + u * (calc_lat + np.array([sgn * 0.004, -0.004, -0.006])) + bow
            fbr_c0.append(p_l + np.array([0.0, 0.006, 0.006]))
            fbr_c1.append(p_l + np.array([0.0, -0.006, -0.006]))
        tv_fbr, tn_fbr = sheet_between_curves(np.array(fbr_c0), np.array(fbr_c1), thickness=0.0012, normal_hint=[sgn, -0.2, -0.3])
        add_bilat(
            'fibular-retinaculum', s,
            'Retinaculul mușchilor fibulari (peronieri)', 'Fibular retinaculum',
            'Retinaculum musculorum fibularium',
            ['retinaculul fibularilor', 'retinaculul peronierilor'],
            'ligament', 2, tv_fbr, tn_fbr
        )

    for base_id, (nm, eng, lat, al, cat, dep, mems) in bilateral_added.items():
        new_groups.append({
            'id': base_id,
            'name': nm,
            'english': eng,
            'latin': lat,
            'aliases': al,
            'category': cat,
            'depth': dep,
            'start': 0,
            'count': 0,
            'members': mems,
            'descriptionId': base_id,
            'source': 'Modelat',
            'sourceObject': 'modelat:' + base_id,
        })

    # 3. Add classic osteological & myological composite assemblies (count=0)
    all_phys_ids = {r['id'] for r in kept_rows if r['count'] > 0} | {r['id'] for r in new_phys}

    def pick_members(pred) -> list[str]:
        return sorted(r['id'] for r in (kept_rows + new_phys) if r['count'] > 0 and pred(r))

    SKULL_SET = {
        'frontal-bone', 'ethmoid-bone', 'sphenoid-bone', 'occipital-bone', 'vomer', 'mandible',
        'parietal-bone-l', 'parietal-bone-r', 'temporal-bone-l', 'temporal-bone-r',
        'maxilla-l', 'maxilla-r', 'zygomatic-bone-l', 'zygomatic-bone-r',
        'palatine-bone-l', 'palatine-bone-r', 'nasal-bone-l', 'nasal-bone-r',
        'lacrimal-bone-l', 'lacrimal-bone-r', 'inferior-nasal-concha-bone-l', 'inferior-nasal-concha-bone-r',
    }
    CARPAL_BASES = {'scaphoid-bone', 'lunate-bone', 'triquetrum-bone', 'pisiform-bone',
                    'trapezium-bone', 'trapezoid-bone', 'capitate-bone', 'hamate-bone'}
    TARSAL_BASES = {'talus', 'calcaneus', 'navicular-bone', 'cuboid-bone',
                    'medial-cuneiform-bone', 'intermediate-cuneiform-bone', 'lateral-cuneiform-bone'}

    assembly_specs = [
        ('cranium-and-maxilla', 'Craniu', 'Cranium and maxilla', 'Cranium',
         ['craniu', 'skull', 'neurocraniu', 'viscerocraniu', 'cutia craniana'], 'bone', 5,
         [x for x in sorted(SKULL_SET) if x in all_phys_ids]),
        ('sternum', 'Stern', 'Sternum', 'Sternum',
         ['stern', 'sternul'], 'bone', 5,
         [x for x in ('manubrium-of-sternum', 'body-of-sternum', 'xiphoid-process') if x in all_phys_ids]),
        ('vertebral-column', 'Coloana vertebrală', 'Vertebral column', 'Columna vertebralis',
         ['coloana vertebrala', 'rahis', 'sira spinarii', 'vertebre'], 'bone', 5,
         pick_members(lambda r: r['category'] == 'bone' and (
             r['id'] in ('atlas-c1', 'axis-c2', 'sacrum', 'coccyx') or r['id'].startswith('vertebra-')
         ))),
        ('thoracic-skeleton', 'Scheletul toracelui (cușca toracică)', 'Thoracic skeleton', 'Compages thoracis',
         ['cusca toracica', 'scheletul toracelui', 'torace osos', 'coaste'], 'bone', 5,
         pick_members(lambda r: r['category'] == 'bone' and (
             r['id'] in ('manubrium-of-sternum', 'body-of-sternum', 'xiphoid-process')
             or r['id'].endswith(('-rib-l', '-rib-r')) or r['id'].startswith('vertebra-t')
         ))),
        ('bony-pelvis', 'Bazinul osos (pelvisul)', 'Bony pelvis', 'Pelvis',
         ['bazin', 'bazinul osos', 'pelvis', 'centura pelviana'], 'bone', 5,
         [x for x in ('hip-bone-l', 'hip-bone-r', 'sacrum', 'coccyx') if x in all_phys_ids]),
        ('carpal-bones', 'Oasele carpului', 'Carpal bones', 'Ossa carpi',
         ['carp', 'oasele carpului', 'carpiene', 'masivul carpian'], 'bone', 5,
         pick_members(lambda r: r['id'].removesuffix('-l').removesuffix('-r') in CARPAL_BASES)),
        ('tarsal-bones', 'Oasele tarsului', 'Tarsal bones', 'Ossa tarsi',
         ['tars', 'oasele tarsului', 'tarsiene'], 'bone', 5,
         pick_members(lambda r: r['id'].removesuffix('-l').removesuffix('-r') in TARSAL_BASES)),
        ('sesamoid-bones-of-foot', 'Oase sesamoide ale piciorului', 'Sesamoid bones of foot', 'Ossa sesamoidea pedis',
         ['sesamoide picior', 'sesamoide haluce'], 'bone', 5,
         [x for x in ('sesamoid-bones-of-foot-l', 'sesamoid-bones-of-foot-r') if x in all_phys_ids]),
        ('occipitofrontalis-muscle', 'Mușchiul occipitofrontal (epicranian)', 'Occipitofrontalis muscle', 'Musculus occipitofrontalis',
         ['occipitofrontal', 'epicranian', 'epicranius', 'muschiul fruntii'], 'muscle', 1,
         [x for x in ('frontalis-muscle-l', 'frontalis-muscle-r', 'occipitalis-muscle-l', 'occipitalis-muscle-r') if x in all_phys_ids]),
        ('erector-spinae-muscle', 'Mușchiul erector spinal (sacrospinal)', 'Erector spinae muscle', 'Musculus erector spinae',
         ['erector spinal', 'masa comuna', 'sacrospinal', 'extensorii coloanei'], 'muscle', 3,
         pick_members(lambda r: r['category'] == 'muscle' and r['id'].startswith(('iliocostalis-', 'longissimus-', 'spinalis-')))),
        ('triceps-surae-muscle', 'Mușchiul triceps sural', 'Triceps surae muscle', 'Musculus triceps surae',
         ['triceps sural', 'molet'], 'muscle', 1,
         pick_members(lambda r: r['category'] == 'muscle' and ('gastrocnemius' in r['id'] or r['id'].startswith('soleus-')))),
        ('iliopsoas-muscle', 'Mușchiul iliopsoas', 'Iliopsoas muscle', 'Musculus iliopsoas',
         ['iliopsoas', 'psoas iliac'], 'muscle', 3,
         pick_members(lambda r: r['category'] == 'muscle' and (r['id'].startswith('psoas-major-') or r['id'].startswith('iliacus-')))),
        ('quadriceps-femoris-muscle', 'Mușchiul cvadriceps femural', 'Quadriceps femoris muscle', 'Musculus quadriceps femoris',
         ['cvadriceps', 'cvadriceps femural', 'quadriceps'], 'muscle', 1,
         pick_members(lambda r: r['category'] == 'muscle' and r['id'].startswith(('rectus-femoris-', 'vastus-')))),
        ('rotator-cuff', 'Coafa rotatorilor', 'Rotator cuff', 'Musculi rotatorii humeri',
         ['coafa rotatorilor', 'mansonul rotatorilor'], 'muscle', 2,
         pick_members(lambda r: r['category'] == 'muscle' and r['id'].startswith(('supraspinatus-', 'infraspinatus-', 'teres-minor-', 'subscapularis-')))),
        ('hamstring-muscles', 'Mușchii ischiogambieri', 'Hamstring muscles', 'Musculi regiones femoris posterioris',
         ['ischiogambieri', 'hamstrings', 'loja posterioara a coapsei'], 'muscle', 1,
         pick_members(lambda r: r['category'] == 'muscle' and ('biceps-femoris' in r['id'] or r['id'].startswith(('semitendinosus-', 'semimembranosus-'))))),
        ('pes-anserinus', 'Laba de gâscă (pes anserinus)', 'Pes anserinus', 'Pes anserinus',
         ['laba de gasca', 'pes anserinus'], 'muscle', 1,
         pick_members(lambda r: r['category'] == 'muscle' and r['id'].startswith(('sartorius-', 'gracilis-', 'semitendinosus-')))),
    ]

    existing_ids = {r['id'] for r in kept_rows + new_phys + new_groups}
    for aid, nm, eng, lat, al, cat, dep, mems in assembly_specs:
        if aid not in existing_ids and len(mems) >= 2:
            new_groups.append({
                'id': aid,
                'name': nm,
                'english': eng,
                'latin': lat,
                'aliases': al,
                'category': cat,
                'depth': dep,
                'start': 0,
                'count': 0,
                'members': mems,
                'descriptionId': aid,
                'source': 'Modelat',
                'sourceObject': 'modelat:' + aid,
            })

    # CRITICAL: update start=cursor on every count=0 group
    for r in kept_rows:
        if r['count'] == 0:
            r['start'] = cursor
    for g in new_groups:
        g['start'] = cursor

    full_pos = np.concatenate(pos_chunks, axis=0)
    full_nrm = np.concatenate(nrm_chunks, axis=0)
    full_pos.tofile(pos_path)
    full_nrm.tofile(nrm_path)

    catalog['structures'] = kept_rows + new_phys + new_groups
    catalog['bounds'] = {
        'min': full_pos.min(axis=0).astype(float).tolist(),
        'max': full_pos.max(axis=0).astype(float).tolist(),
    }
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')

    # 4. Update descriptions.json
    for k, v in LOCOMOTOR_DESCRIPTIONS.items():
        desc['items'][k] = v
    for r in new_phys + new_groups:
        did = r.get('descriptionId') or r['id']
        if did in desc['items']:
            desc['byEnglish'][r['english']] = desc['items'][did]

    topo_updated = 0
    for base_m, note in TOPOGRAPHY_ENRICHMENTS.items():
        for variant in (base_m, base_m + '-l', base_m + '-r', base_m + '-muscle', base_m + '-muscle-l', base_m + '-muscle-r'):
            if variant in desc['items']:
                det = desc['items'][variant].setdefault('details', {})
                if not det.get('clinic') or note[:35] not in det.get('clinic', ''):
                    det['clinic'] = note if not det.get('clinic') else det['clinic'].rstrip('.') + '. ' + note
                    topo_updated += 1
    desc_path.write_text(json.dumps(desc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')

    added_tris = sum(r['count'] for r in new_phys) // 3
    print(f'Translated {translated_count} raw Latin/English structures; '
          f'added {len(new_phys)} 3D locomotor structures + {len(new_groups)} groups '
          f'({added_tris:,} triangles; {topo_updated} topographical notes added; total={len(catalog["structures"])})')


if __name__ == '__main__':
    main()
