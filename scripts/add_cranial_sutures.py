#!/usr/bin/env python3
"""Generate 3D cranial and facial suture meshes along exact skull bone interfaces
for the anatomical atlas, plus complete original Romanian descriptions synthesized
after Victor Papilian (Anatomia omului, vol. I) and Netter (ed. 3).

Idempotent: strips previously generated suture structures before appending fresh geometry.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'


def subdivide_tris(tris: np.ndarray, max_edge: float = 0.0016) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide triangles until all edges <= max_edge; returns (centers_or_samples, unit_normals)."""
    cur = tris.astype('f8')
    for _ in range(4):
        e0 = np.linalg.norm(cur[:, 1] - cur[:, 0], axis=1)
        e1 = np.linalg.norm(cur[:, 2] - cur[:, 1], axis=1)
        e2 = np.linalg.norm(cur[:, 0] - cur[:, 2], axis=1)
        mx = np.maximum(e0, np.maximum(e1, e2))
        big = mx > max_edge
        if not big.any():
            break
        keep = cur[~big]
        sub = cur[big]
        a, b, c = sub[:, 0], sub[:, 1], sub[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        split = np.concatenate([
            np.stack([a, ab, ca], axis=1),
            np.stack([b, bc, ab], axis=1),
            np.stack([c, ca, bc], axis=1),
            np.stack([ab, bc, ca], axis=1),
        ], axis=0)
        cur = np.concatenate([keep, split], axis=0) if len(keep) else split
    nrm = np.cross(cur[:, 1] - cur[:, 0], cur[:, 2] - cur[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    valid = (ln[:, 0] > 1e-14)
    cur = cur[valid]
    nrm = nrm[valid] / ln[valid]
    pts = cur.mean(axis=1)
    return pts, nrm


def order_polyline(pts: np.ndarray, nrms: np.ndarray, step: float = 0.0018) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert a cloud of seam points + normals into 1..3 clean ordered polylines."""
    if len(pts) < 2:
        return []
    # Grid-thin to ~step spacing
    keys = np.rint(pts / step).astype('i8')
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    # Average points/normals in each cell
    p_thin, n_thin = [], []
    for k in keys[uniq_idx]:
        mask = (keys == k).all(axis=1)
        p_thin.append(pts[mask].mean(0))
        nm = nrms[mask].mean(0)
        nm /= max(np.linalg.norm(nm), 1e-12)
        n_thin.append(nm)
    P = np.array(p_thin, dtype='f8')
    N = np.array(n_thin, dtype='f8')
    if len(P) < 2:
        return []

    # Connect points within 6.5 mm (or nearest neighbor if slight gap <= 11 mm)
    dmat = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    adj = np.where((dmat > 0) & (dmat < 0.0085), dmat, 0.0)
    n_comp, comp_labels = connected_components(csr_matrix(adj > 0), directed=False)

    polylines = []
    # Keep significant connected components (>= max(3, 18% of points))
    min_sz = max(2, int(len(P) * 0.16))
    comp_sizes = [(c, int((comp_labels == c).sum())) for c in range(n_comp)]
    comp_sizes.sort(key=lambda x: -x[1])
    for comp_id, sz in comp_sizes[:2]:
        if sz < min_sz and polylines:
            continue
        idx = np.flatnonzero(comp_labels == comp_id)
        if len(idx) < 2:
            continue
        subP, subN = P[idx], N[idx]
        subD = np.linalg.norm(subP[:, None, :] - subP[None, :, :], axis=2)
        mst = minimum_spanning_tree(csr_matrix(subD)).toarray()
        mst = np.maximum(mst, mst.T)
        # Find tree diameter (longest shortest-path along MST) via 2 BFS passes
        def farthest_path(start: int) -> list[int]:
            parent = {start: -1}
            dist = {start: 0.0}
            stack = [start]
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(mst[u] > 0):
                    v = int(v)
                    if v not in dist:
                        dist[v] = dist[u] + float(mst[u, v])
                        parent[v] = u
                        stack.append(v)
            end = max(dist, key=dist.get)
            path = []
            cur_v = end
            while cur_v != -1:
                path.append(cur_v)
                cur_v = parent[cur_v]
            return path[::-1]

        p0 = farthest_path(0)
        main_path = farthest_path(p0[-1])
        polyP = subP[main_path]
        polyN = subN[main_path]
        # Resample uniformly at ~1.4 mm and gently smooth interior points
        if len(polyP) >= 3:
            for _ in range(2):
                sm = polyP.copy()
                sm[1:-1] = 0.25 * polyP[:-2] + 0.50 * polyP[1:-1] + 0.25 * polyP[2:]
                polyP = sm
        segs = np.linalg.norm(np.diff(polyP, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(segs)]
        total_len = float(cum[-1])
        if total_len < 0.0015:
            continue
        n_samp = max(4, int(np.ceil(total_len / 0.0013)) + 1)
        s_grid = np.linspace(0.0, total_len, n_samp)
        resP = np.column_stack([np.interp(s_grid, cum, polyP[:, ax]) for ax in range(3)])
        resN = np.column_stack([np.interp(s_grid, cum, polyN[:, ax]) for ax in range(3)])
        resN /= np.maximum(np.linalg.norm(resN, axis=1, keepdims=True), 1e-12)
        polylines.append((resP, resN))
    return polylines


def tube_along_polyline(
    pts: np.ndarray,
    nrms: np.ndarray,
    radius: float = 0.00095,
    outward_shift: float = 0.00032,
    serrated_amp: float = 0.0,
    serrated_wavelength: float = 0.0042,
    sides: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep a smooth flattened anatomical suture bead along (pts, nrms).
    Returns triangle soup (N*3, 3) and corner normals (N*3, 3)."""
    n = len(pts)
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    # Orthogonalize normal to tangent & build binormal (tangent across bone surface)
    up = nrms - (np.sum(nrms * tangents, axis=1, keepdims=True)) * tangents
    bad = np.linalg.norm(up, axis=1) < 1e-6
    if bad.any():
        fallback = np.array([0.0, 0.0, 1.0])
        up[bad] = fallback - np.sum(fallback * tangents[bad], axis=1, keepdims=True) * tangents[bad]
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    binom = np.cross(tangents, up)
    binom /= np.maximum(np.linalg.norm(binom, axis=1, keepdims=True), 1e-12)

    # Arc-length for optional dentate serration (tapers smoothly to 0 at endpoints)
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(segs)]
    total = max(float(arc[-1]), 1e-6)
    centers = pts + up * outward_shift
    if serrated_amp > 0.0 and total > 0.008:
        env = np.sin(np.pi * np.clip(arc / total, 0.0, 1.0)) ** 0.7
        wave = serrated_amp * env * (
            0.72 * np.sin(2.0 * np.pi * arc / serrated_wavelength)
            + 0.28 * np.sin(6.0 * np.pi * arc / serrated_wavelength + 0.7)
        )
        centers = centers + binom * wave[:, None]
        # Recompute tangents after serration
        tangents[0] = centers[1] - centers[0]
        tangents[-1] = centers[-1] - centers[-2]
        if n > 2:
            tangents[1:-1] = centers[2:] - centers[:-2]
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
        binom = np.cross(tangents, up)
        binom /= np.maximum(np.linalg.norm(binom, axis=1, keepdims=True), 1e-12)

    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    # Slightly elliptical cross-section: wider tangent to bone (1.15*r), flatter normal to bone (0.68*r)
    rw = radius * 1.15
    rh = radius * 0.68
    taper = np.ones(n)
    taper[0] = 0.45
    taper[-1] = 0.45
    if n >= 5:
        taper[1] = 0.82
        taper[-2] = 0.82

    rings = (
        centers[:, None, :]
        + (rw * taper)[:, None, None] * ca[None, :, None] * binom[:, None, :]
        + (rh * taper)[:, None, None] * sa[None, :, None] * up[:, None, :]
    )
    ring_nrms = (
        (ca[None, :, None] / 1.15) * binom[:, None, :]
        + (sa[None, :, None] / 0.68) * up[:, None, :]
    )
    ring_nrms /= np.maximum(np.linalg.norm(ring_nrms, axis=2, keepdims=True), 1e-12)

    tris, tnrms = [], []
    for i in range(n - 1):
        for j in range(sides):
            jn = (j + 1) % sides
            p00, p01 = rings[i, j], rings[i, jn]
            p10, p11 = rings[i + 1, j], rings[i + 1, jn]
            n00, n01 = ring_nrms[i, j], ring_nrms[i, jn]
            n10, n11 = ring_nrms[i + 1, j], ring_nrms[i + 1, jn]
            tris.extend([p00, p01, p11, p00, p11, p10])
            tnrms.extend([n00, n01, n11, n00, n11, n10])
    # End caps
    c0, c1 = centers[0] - tangents[0] * (radius * 0.3), centers[-1] + tangents[-1] * (radius * 0.3)
    for j in range(sides):
        jn = (j + 1) % sides
        tris.extend([c0, rings[0, jn], rings[0, j]])
        tnrms.extend([-tangents[0], ring_nrms[0, jn], ring_nrms[0, j]])
        tris.extend([c1, rings[-1, j], rings[-1, jn]])
        tnrms.extend([tangents[-1], ring_nrms[-1, j], ring_nrms[-1, jn]])

    return np.array(tris, dtype='<f4'), np.array(tnrms, dtype='f8')


SUTURE_DESCRIPTIONS = {
    'cranial-sutures': {
        'text': (
            'Suturile craniului (Suturae cranii) sunt articulații fibroase imobile (sinartroze / sindesmoze suturale) '
            'care unesc oasele neurocraniului și viscerocraniului prin țesut conjunctiv fibros dens (ligament sutural). '
            'La nou-născut, la intersecția suturilor calvariei persistă spații membranoase neosificate numite fontanele '
            '(anterioară sau bregmatică, posterioară sau lambdoidă, anterolaterală sau sfenoidală/pterică și posterolaterală '
            'sau mastoidiană/asterică), care permit creșterea encefalului și modelarea capului fetal la naștere.'
        ),
        'details': {
            'tip': 'Articulații fibroase suturale: dințate (sutura serrata), solzoase/scuamoase (sutura squamosa), plane/armonice (sutura plana) și schindileza vomero-sfenoidală',
            'localizare': 'Între oasele bolții craniene (calvaria), bazei craniului și masivului facial',
            'repere': 'Bregma (întâlnirea suturilor coronală și sagitală), lambda (sagitală cu lambdoidă), pterion (regiunea sfenoparietală), asterion (parietomastoidiană cu occipitomastoidiană și lambdoidă), nasion (frontonazală cu internazală)',
            'clinic': 'Închiderea prematură a uneia sau mai multor suturi determină craniosinostoză (scafocelie prin sinostoza sagitală, plagiocefalie/brahicefalie prin sinostoza coronală, trigonocefalie prin sinostoza metopică)',
        },
        'plates': [2, 4, 6, 7, 8, 9, 11],
    },
    'frontal-suture': {
        'text': (
            'Sutura frontală sau metopică (Sutura frontalis / Sutura metopica) este linia mediană de unire a celor două '
            'jumătăți embrionare ale solzului osului frontal. Prezentă constant la naștere (participând superior la fontanela '
            'anterioară bregmatică), se sinostozează de regulă între vârsta de 1–2 ani și 6–8 ani, lăsând adesea un mic vestigiu '
            'dințat supranazal imediat deasupra suturii frontonazale (nasion) și în dreptul glabelei.'
        ),
        'details': {
            'tip': 'Sutură dințată mediană tranzitorie (vestigiu supranazal la adult; persistentă complet la ~5–8% din adulți — metopism)',
            'localizare': 'Pe linia mediană a feței exocraniene a solzului frontal, între nasion (inferior) și bregma (superior)',
            'articulatii': 'Cele două hemisolzuri ale osului frontal; inferior continuă linia suturii internazale la nasion, superior atinge sutura coronală la bregma',
            'clinic': 'Metopismul (persistența completă la adult) nu trebuie confundat radiologic cu o fractură mediană a frontalului; sinostoza intrauterină prematură produce trigonocefalie',
        },
        'plates': [2, 11],
    },
    'coronal-suture': {
        'text': (
            'Sutura coronală sau coronară (Sutura coronalis) este marea sutură transversală anterioară a bolții craniene, '
            'dispusă în plan frontal (coronal), care unește marginea parietală dințată a solzului osului frontal cu marginile '
            'frontale ale celor două oase parietale.'
        ),
        'details': {
            'tip': 'Sutură dințată (Sutura serrata) în porțiunea superioară și teșită invers în porțiunea inferolaterală',
            'localizare': 'Bolta craniană anterioară, între bregma (median) și regiunea pterionului (bilateral)',
            'articulatii': 'Osul frontal (anterior) cu oasele parietale drept și stâng (posterior)',
            'raporturi': 'La intersecția cu sutura sagitală formează punctul craniometric bregma (sediul fontanelei anterioare, închisă la 18–24 luni)',
            'clinic': 'Sinostoza prematură unilaterală dă plagiocefalie anterioară, iar cea bilaterală dă brahicefalie/turicefalie',
        },
        'plates': [2, 4, 7, 11],
    },
    'sagittal-suture': {
        'text': (
            'Sutura sagitală (Sutura sagittalis) este sutura mediană anteroposterioară a calvariei, întinsă de la bregma '
            'până la lambda, prin care se articulează marginile sagitale puternic dințate ale celor două oase parietale.'
        ),
        'details': {
            'tip': 'Sutură intens dințată (Sutura serrata)',
            'localizare': 'Linia mediană superioară a bolții craniene (vertex, obelion)',
            'articulatii': 'Osul parietal stâng cu osul parietal drept; anterior întâlnește sutura coronală (bregma), posterior sutura lambdoidă (lambda)',
            'raporturi': 'Fața endocraniană corespunde șanțului sinusului venos sagital superior și inserției coasei creierului; în treimea posterioară este flancată de găurile parietale (obelion)',
            'clinic': 'Închiderea prematură produce scafocelie (dolicocefalie), cea mai frecventă formă de craniosinostoză',
        },
        'plates': [4, 7, 11],
    },
    'lambdoid-suture': {
        'text': (
            'Sutura lambdoidă (Sutura lambdoidea), numită astfel după litera grecească Λ (lambda), unește marginile occipitale '
            'ale celor două oase parietale cu marginea superioară (lambdoidă) a solzului osului occipital.'
        ),
        'details': {
            'tip': 'Sutură profund dințată (Sutura serrata), frecvent sediu al oaselor suturale (wormiene / incașe)',
            'localizare': 'Regiunea posterioară a bolții craniene, de la lambda (median) până la asterion (bilateral)',
            'articulatii': 'Oasele parietale stâng și drept cu osul occipital; inferolateral se continuă cu sutura occipitomastoidiană',
            'raporturi': 'La vârful său median (lambda) se află la nou-născut fontanela posterioară (triunghiulară, închisă la 2–3 luni)',
            'clinic': 'Prezența oaselor suturale wormiene este o variantă anatomică frecventă ce nu trebuie confundată cu linii de fractură occipitală',
        },
        'plates': [4, 6, 7, 11],
    },
    'squamous-suture': {
        'text': (
            'Sutura scuamoasă sau solzoasă (Sutura squamosa) este articulația arcuită de pe fața laterală a neurocraniului '
            'dintre solzul osului temporal (tăiat oblic pe seama tăbliei interne, acoperind parietalul ca un solz de pește) '
            'și marginea scuamoasă a osului parietal.'
        ),
        'details': {
            'tip': 'Sutură solzoasă / scuamoasă (Sutura squamosa) — margini teșite oblic complementar, rezistente la presiunea laterală',
            'localizare': 'Fosa temporală, pe peretele lateral al craniului',
            'articulatii': 'Solzul osului temporal cu marginea inferioară (scuamoasă) a osului parietal; posterior se continuă la incizura parietală cu sutura parietomastoidiană',
            'raporturi': 'Acoperită de mușchiul temporal și fascia temporală; profund raportează ramurile arterei meningee medii',
        },
        'plates': [4, 11],
    },
    'parietomastoid-suture': {
        'text': (
            'Sutura parietomastoidiană (Sutura parietomastoidea) este segmentul aproape orizontal care prelungește posterior '
            'sutura scuamoasă, unind unghiul mastoidian (posteroinferior) al osului parietal cu marginea superioară a porțiunii '
            'mastoidiene a osului temporal, de la incizura parietală până la asterion.'
        ),
        'details': {
            'tip': 'Sutură dințată groasă',
            'localizare': 'Regiunea retroauriculară / mastoidiană a craniului lateral',
            'articulatii': 'Unghiul mastoidian al osului parietal cu porțiunea mastoidiană a osului temporal; posterior întâlnește suturile lambdoidă și occipitomastoidiană la asterion',
            'raporturi': 'Endocranian corespunde trecerii sinusului transvers în sinusul sigmoidian (reper neurochirurgical major — asterion)',
        },
        'plates': [4, 11],
    },
    'occipitomastoid-suture': {
        'text': (
            'Sutura occipitomastoidiană (Sutura occipitomastoidea) prelungește inferolateral sutura lambdoidă de la asterion '
            'spre gaura jugulară, articulând marginea mastoidiană a solzului occipital cu porțiunea mastoidiană a osului temporal.'
        ),
        'details': {
            'tip': 'Sutură armonică / ușor dințată',
            'localizare': 'Regiunea posterolaterală și exobazală retro-mastoidiană',
            'articulatii': 'Osul occipital cu porțiunea mastoidiană a osului temporal',
            'raporturi': 'În vecinătatea sa sau chiar în sutură se deschide frecvent gaura mastoidiană (pentru vena emisară mastoidiană și ramura meningee a arterei occipitale)',
        },
        'plates': [4, 6, 8],
    },
    'sphenofrontal-suture': {
        'text': (
            'Sutura sfenofrontală (Sutura sphenofrontalis) unește osul frontal cu osul sfenoid atât pe fața laterală a craniului '
            '(în fosa temporală, între frontal și aripa mare a sfenoidului), cât și endocranian în etajul anterior al bazei craniului '
            '(între părțile orbitale ale frontalului și aripile mici ale sfenoidului).'
        ),
        'details': {
            'tip': 'Sutură dințată lateral și armonică endocranian',
            'localizare': 'Fosa temporală (regiunea pterionului), tavanul orbitei și fosa craniană anterioară',
            'articulatii': 'Osul frontal cu aripa mare și aripa mică a osului sfenoid',
            'raporturi': 'Participă la alcătuirea regiunii craniometrice pterion, în dreptul ramurii anterioare a arterei meningee medii',
        },
        'plates': [2, 4, 9],
    },
    'sphenoparietal-suture': {
        'text': (
            'Sutura sfenoparietală (Sutura sphenoparietalis) este sutura scurtă orizontală din fundul fosei temporale care '
            'unește unghiul sfenoidal (anteroinferior) al osului parietal cu marginea superioară a aripii mari a sfenoidului, '
            'constituind bara centrală a regiunii în „H” numite pterion.'
        ),
        'details': {
            'tip': 'Sutură solzoasă / dințată scurtă (centrul regiunii pterionului)',
            'localizare': 'Fosa temporală, ~3,5–4 cm superior de arcada zigomatică și ~3 cm posterior de procesul zigomatic al frontalului',
            'articulatii': 'Unghiul sfenoidal al osului parietal cu aripa mare a osului sfenoid (separând frontalul de solzul temporalului; la nou-născut corespunde fontanelei sfenoidale / pterice)',
            'clinic': 'Pterionul este cel mai subțire punct lateral al calvariei; fractura sa lezează ramura anterioară a arterei meningee medii, producând hematomul epidural acut',
        },
        'plates': [4, 11],
    },
    'sphenosquamosal-suture': {
        'text': (
            'Sutura sfenoscuamoasă (Sutura sphenosquamosa) unește marginea posterioară a aripii mari a osului sfenoid cu '
            'marginea anterioară a solzului osului temporal, coborând din fosa temporală până pe fața infratemporală a bazei craniului, '
            'lateral de spina sfenoidului.'
        ),
        'details': {
            'tip': 'Sutură solzoasă superior și dințată inferior',
            'localizare': 'Fosa temporală și tavanul fosei infratemporale',
            'articulatii': 'Aripa mare a osului sfenoid cu solzul osului temporal',
            'raporturi': 'Inferior trece imediat lateral de gaura spinoasă și spina sfenoidului',
        },
        'plates': [4, 8, 9],
    },
    'sphenozygomatic-suture': {
        'text': (
            'Sutura sfenozigomatică (Sutura sphenozygomatica) este sutura verticală din peretele lateral al orbitei și '
            'peretele anterior al fosei temporale, prin care fața orbitală a osului zigomatic se articulează cu marginea '
            'zigomatică a aripii mari a osului sfenoid.'
        ),
        'details': {
            'tip': 'Sutură dințată verticală',
            'localizare': 'Peretele lateral al orbitei și versantul anterior al fosei temporale',
            'articulatii': 'Osul zigomatic cu aripa mare a osului sfenoid (între sutura frontozigomatică superior și fisura orbitală inferioară inferior)',
            'clinic': 'Reper chirurgical cheie în reducerea anatomică tridimensională a fracturilor complexului zigomatico-orbital: alinierea suturii sfenozigomatice confirmă rotația corectă a zigomaticului',
        },
        'plates': [2, 4],
    },
    'frontonasal-suture': {
        'text': (
            'Sutura frontonazală (Sutura frontonasalis) articulează marginea nazală dințată a osului frontal cu marginile '
            'superioare groase ale celor două oase nazale, la rădăcina nasului.'
        ),
        'details': {
            'tip': 'Sutură dințată (Sutura serrata)',
            'localizare': 'Rădăcina piramidei nazale, sub glabelă',
            'articulatii': 'Partea nazală a osului frontal cu oasele nazale drept și stâng; pe linia mediană formează cu sutura internazală punctul craniometric nasion',
            'raporturi': 'Profund se sprijină pe spina nazală a osului frontal și lama perpendiculară a etmoidului',
        },
        'plates': [2, 4],
    },
    'frontomaxillary-suture': {
        'text': (
            'Sutura frontomaxilară (Sutura frontomaxillaris) unește partea nazală a osului frontal cu vârful procesului '
            'frontal (ascendent) al maxilei, între sutura frontonazală medial și sutura frontolacrimală lateral.'
        ),
        'details': {
            'tip': 'Sutură dințată',
            'localizare': 'Unghiul superomedial al aditusului orbital și rădăcina nasului',
            'articulatii': 'Osul frontal cu procesul frontal al maxilei',
            'clinic': 'Stâlpul nazo-fronto-maxilar transmite forțele masticatorii de la canin și incisivi la osul frontal; implicată în fracturile Le Fort II și III',
        },
        'plates': [2, 4],
    },
    'frontolacrimal-suture': {
        'text': (
            'Sutura frontolacrimală (Sutura frontolacrimalis) este sutura orizontală scurtă din peretele medial al orbitei '
            'care articulează partea orbitală a osului frontal cu marginea superioară a osului lacrimal.'
        ),
        'details': {
            'tip': 'Sutură plană / armonică (Sutura plana)',
            'localizare': 'Partea anterosuperioară a peretelui medial al orbitei (regiunea dacrionului)',
            'articulatii': 'Osul frontal cu osul lacrimal; la întâlnirea frontalului, lacrimalului și procesului frontal al maxilei se află punctul craniometric dacryon',
        },
        'plates': [2, 34],
    },
    'frontoethmoidal-suture': {
        'text': (
            'Sutura frontoetmoidală (Sutura frontoethmoidalis) unește marginile incizurii etmoidale și ale părții orbitale a '
            'osului frontal cu labirintul etmoidal (lama orbitală / papyracea) în lungul unghiului superomedial al orbitei, '
            'închizând semicelulele fronto-etmoidale și delimitând găurile etmoidale anterioară și posterioară.'
        ),
        'details': {
            'tip': 'Sutură plană / armonică (Sutura plana)',
            'localizare': 'Peretele medial al orbitei (limita superioară a lamei orbitale a etmoidului) și baza fosei craniene anterioare',
            'articulatii': 'Osul frontal cu osul etmoid',
            'raporturi': 'Chiar pe linia suturii frontoetmoidale se deschid gaura etmoidală anterioară și gaura etmoidală posterioară (pentru vasele și nervii etmoidali omonimi) — reper esențial în chirurgia endoscopică sinusală și orbitală',
        },
        'plates': [2, 9, 34],
    },
    'frontozygomatic-suture': {
        'text': (
            'Sutura frontozigomatică (Sutura frontozygomatica) unește procesul zigomatic al osului frontal cu procesul frontal '
            'al osului zigomatic pe rebordul superolateral al orbitei.'
        ),
        'details': {
            'tip': 'Sutură dințată puternică',
            'localizare': 'Rebordul orbital lateral (palpabilă direct sub piele la coada sprâncenei)',
            'articulatii': 'Procesul zigomatic al osului frontal cu procesul frontal al osului zigomatic',
            'clinic': 'Stâlpul frontozigomatic este un pilier major de rezistență a viscerocraniului; diastazisul suturii frontozigomatice apare în fracturile de malar (tripod/tetrapod) și fracturile Le Fort III',
        },
        'plates': [2, 4],
    },
    'zygomaticomaxillary-suture': {
        'text': (
            'Sutura zigomaticomaxilară (Sutura zygomaticomaxillaris) articulează baza rugoasă largă a osului zigomatic cu '
            'procesul zigomatic piramidal al maxilei, traversând rebordul orbital inferior chiar deasupra găurii infraorbitale '
            'și coborând pe creasta zigomatico-alveolară.'
        ),
        'details': {
            'tip': 'Sutură dințată rugoasă',
            'localizare': 'Rebordul orbital inferior și peretele anterolateral al sinusului maxilar',
            'articulatii': 'Osul zigomatic cu osul maxilar',
            'raporturi': 'Trece deasupra canalului și găurii infraorbitale, motiv pentru care fracturile zigomaticomaxilare produc frecvent hipoestezie în teritoriul nervului infraorbital',
        },
        'plates': [2, 4],
    },
    'temporozygomatic-suture': {
        'text': (
            'Sutura temporozigomatică (Sutura temporozygomatica) este sutura oblică în jos și înapoi situată la mijlocul '
            'arcadei zigomatice, care unește procesul temporal al osului zigomatic cu procesul zigomatic al osului temporal.'
        ),
        'details': {
            'tip': 'Sutură dințată oblică',
            'localizare': 'Arcada zigomatică (puntea osoasă laterală a feței)',
            'articulatii': 'Procesul temporal al osului zigomatic (anterior) cu procesul zigomatic al osului temporal (posterior)',
            'raporturi': 'Pe marginea superioară a arcadei se inseră fascia temporală, iar pe marginea inferioară și fața medială își are originea mușchiul maseter',
        },
        'plates': [2, 4, 8],
    },
    'internasal-suture': {
        'text': (
            'Sutura internazală (Sutura internasalis) unește pe linia mediană marginile mediale ale celor două oase nazale, '
            'formând dosul osos al piramidei nazale de la nasion (superior) până la rinion (vârful deschiderii piriforme).'
        ),
        'details': {
            'tip': 'Sutură plană / armonică (Sutura plana)',
            'localizare': 'Linia mediană a dosului nasului',
            'articulatii': 'Osul nazal stâng cu osul nazal drept; pe fața profundă formează o creastă care se sprijină pe spina nazală a frontalului și lama perpendiculară a etmoidului',
        },
        'plates': [2, 34],
    },
    'nasomaxillary-suture': {
        'text': (
            'Sutura nazomaxilară (Sutura nasomaxillaris) unește marginea laterală a osului nazal cu marginea anterioară a '
            'procesului frontal (ascendent) al maxilei pe versantul lateral al piramidei nazale.'
        ),
        'details': {
            'tip': 'Sutură plană / armonică (Sutura plana)',
            'localizare': 'Versantul lateral al rădăcinii și dosului nasului',
            'articulatii': 'Osul nazal cu procesul frontal al maxilei',
        },
        'plates': [2, 4],
    },
    'lacrimomaxillary-suture': {
        'text': (
            'Sutura lacrimomaxilară (Sutura lacrimomaxillaris) articulează marginea anterioară și inferioară a osului lacrimal '
            'cu procesul frontal și fața orbitală a maxilei, delimitând fosa sacului lacrimal și intrarea în canalul nazolacrimal.'
        ),
        'details': {
            'tip': 'Sutură plană / armonică (Sutura plana)',
            'localizare': 'Fosa sacului lacrimal și partea anteromedială a planșeului/peretelui medial al orbitei',
            'articulatii': 'Osul lacrimal cu osul maxilar',
            'raporturi': 'Traversează vertical fosa sacului lacrimal (între creasta lacrimală anterioară a maxilei și creasta lacrimală posterioară a lacrimalului) — reper în dacriocistorinostomie',
        },
        'plates': [2, 4, 34],
    },
    'intermaxillary-suture': {
        'text': (
            'Sutura intermaxilară (Sutura intermaxillaris) este linia mediană verticală care unește anterior procesele alveolare '
            'și corpurile celor două oase maxilare, între spina nazală anterioară (superior) și spațiul dintre incisivii centrali '
            'superiori (inferior), continuându-se posterior pe bolta palatină cu sutura palatină mediană.'
        ),
        'details': {
            'tip': 'Sutură armonică / fin dințată mediană',
            'localizare': 'Fața anterioară subnazală a masivului facial, de la spina nazală anterioară la prosthion (interincisiv)',
            'articulatii': 'Maxila dreaptă cu maxila stângă',
            'clinic': 'Permite disjuncția maxilară rapidă ortodontică la copii și adolescenți înainte de osificarea completă a suturilor medio-palatine',
        },
        'plates': [2, 8],
    },
    'median-palatine-suture': {
        'text': (
            'Sutura palatină mediană (Sutura palatina mediana) străbate sagital linia mediană a palatului dur, de la fosa '
            'incisivă (anterior) până la spina nazală posterioară (posterior), unind procesele palatine ale celor două maxile '
            'în cele trei pătrimi anterioare și lamele orizontale ale oaselor palatine în pătrimea posterioară.'
        ),
        'details': {
            'tip': 'Sutură armonică / fin dințată; pe fața nazală ridică creasta nazală pe care se articulează vomerul',
            'localizare': 'Linia mediană a bolții palatine (palatul osos) și a planșeului foselor nazale',
            'articulatii': 'Procesele palatine ale maxilelor între ele (anterior) și lamele orizontale ale oaselor palatine între ele (posterior); intersectează în cruce sutura palatină transversă',
            'clinic': 'Pe linia suturii palatine mediane poate apărea o proeminență osoasă benignă frecventă — torusul palatin (Torus palatinus)',
        },
        'plates': [8, 36, 48],
    },
    'transverse-palatine-suture': {
        'text': (
            'Sutura palatină transversă (Sutura palatina transversa) unește transversal marginea posterioară dințată a '
            'proceselor palatine ale maxilelor cu marginea anterioară a lamelor orizontale ale oaselor palatine, în treimea '
            'posterioară a palatului dur.'
        ),
        'details': {
            'tip': 'Sutură dințată transversală',
            'localizare': 'Treimea posterioară a palatului osos (aproximativ la nivelul molarului al doilea superior)',
            'articulatii': 'Procesul palatin al maxilei (anterior) cu lama orizontală a osului palatin (posterior); încrucișează sutura palatină mediană',
            'raporturi': 'Postero-lateral de capetele sale se deschid găurile palatine mare și mici (pachetul vasculo-nervos palatin mare și nervii palatini mici)',
        },
        'plates': [8, 48],
    },
}


def extract_seam_cloud(
    pts_a: np.ndarray,
    nrm_a: np.ndarray,
    pts_b: np.ndarray,
    nrm_b: np.ndarray,
    thr: float,
    cran_center: np.ndarray,
    prefer_dir: np.ndarray | None = None,
    filter_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Find contact midpoints & outward normals between subdivided surfaces A and B."""
    tree_b = cKDTree(pts_b)
    d, idx = tree_b.query(pts_a)
    keep = d < thr
    if not keep.any():
        return np.zeros((0, 3)), np.zeros((0, 3))
    pa, na = pts_a[keep], nrm_a[keep]
    pb, nb = pts_b[idx[keep]], nrm_b[idx[keep]]
    mid = 0.5 * (pa + pb)

    if filter_fn is not None:
        fmask = filter_fn(mid)
        mid, na, nb = mid[fmask], na[fmask], nb[fmask]
        if not len(mid):
            return np.zeros((0, 3)), np.zeros((0, 3))

    # Determine outward normal direction (away from cranium centroid or along prefer_dir)
    if prefer_dir is not None:
        ref = np.broadcast_to(prefer_dir / np.linalg.norm(prefer_dir), mid.shape).copy()
    else:
        ref = mid - cran_center[None, :]
        ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)

    # Keep outer-table triangles (whose surface normals align with ref rather than opposing seam internals)
    n_sum = na + nb
    n_len = np.linalg.norm(n_sum, axis=1, keepdims=True)
    out_n = np.where(n_len > 0.25, n_sum / np.maximum(n_len, 1e-12), ref)
    align = np.sum(out_n * ref, axis=1)
    outer = align > 0.10
    if outer.sum() >= 6:
        mid, out_n, ref = mid[outer], out_n[outer], ref[outer]
    else:
        # Ensure normal points toward ref
        flip = align < 0
        out_n[flip] = ref[flip]

    # Blend 65% surface normal + 35% radial ref for rock-steady orientation
    out_n = 0.65 * out_n + 0.35 * ref
    out_n /= np.maximum(np.linalg.norm(out_n, axis=1, keepdims=True), 1e-12)
    return mid, out_n


def build_metopic_suture(pts_f: np.ndarray, nrm_f: np.ndarray, cran_center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trace the metopic (frontal) suture along x=0 on the outer cortical table of the frontal bone."""
    mid_band = (np.abs(pts_f[:, 0]) < 0.0032) & (pts_f[:, 2] > 0.025) & (pts_f[:, 1] > 1.602)
    pf, nf = pts_f[mid_band], nrm_f[mid_band]
    ref = pf - cran_center[None, :]
    ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
    # Outer cortical table only: normal pointing outward AND farthest from cran_center in each angular slice
    outer = np.sum(nf * ref, axis=1) > 0.45
    pf, nf = pf[outer], nf[outer]
    angles = np.arctan2(pf[:, 1] - cran_center[1], pf[:, 2] - cran_center[2])
    a_bins = np.linspace(angles.min() + 0.01, angles.max() - 0.01, 46)
    curve_p, curve_n = [], []
    for k in range(len(a_bins) - 1):
        m = (angles >= a_bins[k]) & (angles < a_bins[k + 1])
        if not m.any():
            continue
        sub_p, sub_n = pf[m], nf[m]
        radii = np.linalg.norm(sub_p - cran_center[None, :], axis=1)
        top = radii >= np.quantile(radii, 0.70)
        p_pt = sub_p[top].mean(0)
        p_pt[0] = 0.0  # exact anatomical midline
        n_pt = sub_n[top].mean(0)
        n_pt[0] = 0.0
        n_pt /= max(np.linalg.norm(n_pt), 1e-12)
        curve_p.append(p_pt)
        curve_n.append(n_pt)
    polyP = np.array(curve_p, dtype='f8')
    polyN = np.array(curve_n, dtype='f8')
    return tube_along_polyline(polyP, polyN, radius=0.00072, outward_shift=0.00028, serrated_amp=0.00032)


def main():
    catalog_path = ASSETS / 'catalog.json'
    pos_path = ASSETS / 'positions.bin'
    nrm_path = ASSETS / 'normals.bin'
    desc_path = ASSETS / 'descriptions.json'

    catalog = json.loads(catalog_path.read_text(encoding='utf8'))
    pos = np.fromfile(pos_path, dtype='<f4').reshape(-1, 3)
    nrm = np.fromfile(nrm_path, dtype='i1').reshape(-1, 3)

    # Strip any previously added cranial sutures (idempotent rebuild)
    def is_suture(r: dict) -> bool:
        return r.get('source') == 'Modelat' and (
            r['id'].endswith('-suture') or '-suture-' in r['id'] or r['id'] == 'cranial-sutures'
        )

    kept_rows = [r for r in catalog['structures'] if not is_suture(r)]
    if len(kept_rows) != len(catalog['structures']):
        # Re-pack positions & normals for physical kept_rows
        phys = [r for r in kept_rows if r['count'] > 0]
        phys.sort(key=lambda r: r['start'])
        new_pos, new_nrm = [], []
        cursor = 0
        for r in phys:
            s, c = r['start'], r['count']
            new_pos.append(pos[s:s + c])
            new_nrm.append(nrm[s:s + c])
            r['start'] = cursor
            cursor += c
        pos = np.concatenate(new_pos, axis=0)
        nrm = np.concatenate(new_nrm, axis=0)
        for r in kept_rows:
            if r['count'] == 0:
                r['start'] = cursor
        print(f'Stripped previous sutures; base catalog has {len(kept_rows)} structures ({cursor} verts)')

    by_id = {r['id']: r for r in kept_rows}
    skull_ids = [
        'frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone',
        'temporal-bone-l', 'temporal-bone-r', 'sphenoid-bone', 'ethmoid-bone',
        'nasal-bone-l', 'nasal-bone-r', 'lacrimal-bone-l', 'lacrimal-bone-r',
        'maxilla-l', 'maxilla-r', 'zygomatic-bone-l', 'zygomatic-bone-r',
        'palatine-bone-l', 'palatine-bone-r',
    ]
    sub = {}
    for sid in skull_ids:
        r = by_id[sid]
        tris = pos[r['start']:r['start'] + r['count']].reshape(-1, 3, 3)
        sub[sid] = subdivide_tris(tris, max_edge=0.0016)

    cran_center = np.concatenate([
        sub[k][0] for k in ('frontal-bone', 'parietal-bone-l', 'parietal-bone-r', 'occipital-bone', 'sphenoid-bone')
    ], axis=0).mean(0)

    def combine(*ids):
        return (
            np.concatenate([sub[i][0] for i in ids], axis=0),
            np.concatenate([sub[i][1] for i in ids], axis=0),
        )

    def build_seam(
        ids_a: tuple[str, ...],
        ids_b: tuple[str, ...],
        thr: float = 0.0028,
        radius: float = 0.00095,
        serrated: float = 0.0,
        prefer_dir: list[float] | None = None,
        filter_fn=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        pa, na = combine(*ids_a)
        pb, nb = combine(*ids_b)
        pdir = np.array(prefer_dir, dtype='f8') if prefer_dir is not None else None
        mid, out_n = extract_seam_cloud(pa, na, pb, nb, thr, cran_center, prefer_dir=pdir, filter_fn=filter_fn)
        if len(mid) < 2:
            mid, out_n = extract_seam_cloud(pa, na, pb, nb, thr * 1.65, cran_center, prefer_dir=pdir, filter_fn=filter_fn)
        polys = order_polyline(mid, out_n)
        if not polys:
            raise RuntimeError(f'Empty suture seam between {ids_a} and {ids_b}')
        all_t, all_n = [], []
        for polyP, polyN in polys:
            t, tn = tube_along_polyline(
                polyP, polyN, radius=radius, outward_shift=radius * 0.34, serrated_amp=serrated
            )
            all_t.append(t)
            all_n.append(tn)
        return np.concatenate(all_t, axis=0), np.concatenate(all_n, axis=0)

    # Specifications of all 24 sutures (midline + bilateral)
    midline_specs = [
        {
            'id': 'frontal-suture',
            'name': 'Sutura frontală (metopică)',
            'english': 'Frontal suture',
            'latin': 'Sutura frontalis (metopica)',
            'aliases': ['sutura metopica', 'sutura frontala', 'metopic suture', 'metopica'],
            'builder': lambda: build_metopic_suture(*sub['frontal-bone'], cran_center),
        },
        {
            'id': 'coronal-suture',
            'name': 'Sutura coronală (coronară)',
            'english': 'Coronal suture',
            'latin': 'Sutura coronalis',
            'aliases': ['sutura coronala', 'sutura coronara', 'frontoparietala'],
            'builder': lambda: build_seam(
                ('frontal-bone',), ('parietal-bone-l', 'parietal-bone-r'),
                thr=0.0026, radius=0.00105, serrated=0.00060
            ),
        },
        {
            'id': 'sagittal-suture',
            'name': 'Sutura sagitală',
            'english': 'Sagittal suture',
            'latin': 'Sutura sagittalis',
            'aliases': ['sutura sagitala', 'interparietala'],
            'builder': lambda: build_seam(
                ('parietal-bone-l',), ('parietal-bone-r',),
                thr=0.0025, radius=0.00108, serrated=0.00068, prefer_dir=[0.0, 1.0, -0.15]
            ),
        },
        {
            'id': 'lambdoid-suture',
            'name': 'Sutura lambdoidă',
            'english': 'Lambdoid suture',
            'latin': 'Sutura lambdoidea',
            'aliases': ['sutura lambdoida', 'occipitoparietala'],
            'builder': lambda: build_seam(
                ('occipital-bone',), ('parietal-bone-l', 'parietal-bone-r'),
                thr=0.0026, radius=0.00108, serrated=0.00068
            ),
        },
        {
            'id': 'frontonasal-suture',
            'name': 'Sutura frontonazală',
            'english': 'Frontonasal suture',
            'latin': 'Sutura frontonasalis',
            'aliases': ['sutura frontonazala', 'nasion'],
            'builder': lambda: build_seam(
                ('frontal-bone',), ('nasal-bone-l', 'nasal-bone-r'),
                thr=0.0028, radius=0.00072, serrated=0.00022, prefer_dir=[0.0, 0.15, 1.0]
            ),
        },
        {
            'id': 'internasal-suture',
            'name': 'Sutura internazală',
            'english': 'Internasal suture',
            'latin': 'Sutura internasalis',
            'aliases': ['sutura internazala'],
            'builder': lambda: build_seam(
                ('nasal-bone-l',), ('nasal-bone-r',),
                thr=0.0022, radius=0.00068, prefer_dir=[0.0, 0.25, 1.0]
            ),
        },
        {
            'id': 'intermaxillary-suture',
            'name': 'Sutura intermaxilară',
            'english': 'Intermaxillary suture',
            'latin': 'Sutura intermaxillaris',
            'aliases': ['sutura intermaxilara'],
            'builder': lambda: build_seam(
                ('maxilla-l',), ('maxilla-r',),
                thr=0.0024, radius=0.00072, prefer_dir=[0.0, -0.1, 1.0],
                filter_fn=lambda m: (m[:, 2] >= 0.079) & (m[:, 1] <= 1.568)
            ),
        },
        {
            'id': 'median-palatine-suture',
            'name': 'Sutura palatină mediană',
            'english': 'Median palatine suture',
            'latin': 'Sutura palatina mediana',
            'aliases': ['sutura palatina mediana', 'medio-palatina', 'mediopalatina'],
            'builder': lambda: build_seam(
                ('maxilla-l', 'palatine-bone-l'), ('maxilla-r', 'palatine-bone-r'),
                thr=0.0032, radius=0.00075, prefer_dir=[0.0, -1.0, 0.0],
                filter_fn=lambda m: (m[:, 2] <= 0.080) & (m[:, 1] <= 1.556)
            ),
        },
    ]

    bilateral_specs = [
        {
            'base': 'squamous-suture',
            'name': 'Sutura scuamoasă (solzoasă)',
            'english': 'Squamous suture',
            'latin': 'Sutura squamosa',
            'aliases': ['sutura scuamoasa', 'sutura solzoasa', 'temporoparietala'],
            'pair': lambda s: (('parietal-bone-' + s,), ('temporal-bone-' + s,)),
            'thr': 0.0032, 'radius': 0.00092, 'serrated': 0.00020,
            'prefer': lambda s: [1.0 if s == 'l' else -1.0, 0.25, 0.05],
            'filter': lambda m: m[:, 2] >= -0.025,
        },
        {
            'base': 'parietomastoid-suture',
            'name': 'Sutura parietomastoidiană',
            'english': 'Parietomastoid suture',
            'latin': 'Sutura parietomastoidea',
            'aliases': ['sutura parietomastoidiana', 'asterion'],
            'pair': lambda s: (('parietal-bone-' + s,), ('temporal-bone-' + s,)),
            'thr': 0.0032, 'radius': 0.00092, 'serrated': 0.00035,
            'prefer': lambda s: [1.0 if s == 'l' else -1.0, -0.05, -0.45],
            'filter': lambda m: m[:, 2] <= -0.023,
        },
        {
            'base': 'occipitomastoid-suture',
            'name': 'Sutura occipitomastoidiană',
            'english': 'Occipitomastoid suture',
            'latin': 'Sutura occipitomastoidea',
            'aliases': ['sutura occipitomastoidiana'],
            'pair': lambda s: (('occipital-bone',), ('temporal-bone-' + s,)),
            'thr': 0.0032, 'radius': 0.00090, 'serrated': 0.00030,
            'prefer': lambda s: [0.70 if s == 'l' else -0.70, -0.45, -0.65],
            'filter': None,
        },
        {
            'base': 'sphenofrontal-suture',
            'name': 'Sutura sfenofrontală',
            'english': 'Sphenofrontal suture',
            'latin': 'Sutura sphenofrontalis',
            'aliases': ['sutura sfenofrontala'],
            'pair': lambda s: (('frontal-bone',), ('sphenoid-bone',)),
            'thr': 0.0030, 'radius': 0.00080, 'serrated': 0.00022,
            'prefer': lambda s: [0.90 if s == 'l' else -0.90, 0.20, 0.20],
            'filter': lambda m, side=None: None,  # set per side below
            'side_x': 0.026,
        },
        {
            'base': 'sphenoparietal-suture',
            'name': 'Sutura sfenoparietală',
            'english': 'Sphenoparietal suture',
            'latin': 'Sutura sphenoparietalis',
            'aliases': ['sutura sfenoparietala', 'pterion'],
            'pair': lambda s: (('parietal-bone-' + s,), ('sphenoid-bone',)),
            'thr': 0.0036, 'radius': 0.00088, 'serrated': 0.00020,
            'prefer': lambda s: [1.0 if s == 'l' else -1.0, 0.10, 0.15],
            'filter': None,
        },
        {
            'base': 'sphenosquamosal-suture',
            'name': 'Sutura sfenoscuamoasă',
            'english': 'Sphenosquamosal suture',
            'latin': 'Sutura sphenosquamosa',
            'aliases': ['sutura sfenoscuamoasa', 'sfenotemporala'],
            'pair': lambda s: (('temporal-bone-' + s,), ('sphenoid-bone',)),
            'thr': 0.0030, 'radius': 0.00085, 'serrated': 0.00022,
            'prefer': lambda s: [0.95 if s == 'l' else -0.95, -0.25, 0.20],
            'side_x': 0.032,
        },
        {
            'base': 'sphenozygomatic-suture',
            'name': 'Sutura sfenozigomatică',
            'english': 'Sphenozygomatic suture',
            'latin': 'Sutura sphenozygomatica',
            'aliases': ['sutura sfenozigomatica'],
            'pair': lambda s: (('zygomatic-bone-' + s,), ('sphenoid-bone',)),
            'thr': 0.0032, 'radius': 0.00078, 'serrated': 0.00020,
            'prefer': lambda s: [0.80 if s == 'l' else -0.80, 0.05, 0.55],
            'filter': None,
        },
        {
            'base': 'frontomaxillary-suture',
            'name': 'Sutura frontomaxilară',
            'english': 'Frontomaxillary suture',
            'latin': 'Sutura frontomaxillaris',
            'aliases': ['sutura frontomaxilara'],
            'pair': lambda s: (('frontal-bone',), ('maxilla-' + s,)),
            'thr': 0.0028, 'radius': 0.00072, 'serrated': 0.00020,
            'prefer': lambda s: [0.45 if s == 'l' else -0.45, 0.15, 0.90],
            'filter': None,
        },
        {
            'base': 'frontolacrimal-suture',
            'name': 'Sutura frontolacrimală',
            'english': 'Frontolacrimal suture',
            'latin': 'Sutura frontolacrimalis',
            'aliases': ['sutura frontolacrimala', 'dacrion', 'dacryon'],
            'pair': lambda s: (('frontal-bone',), ('lacrimal-bone-' + s,)),
            'thr': 0.0030, 'radius': 0.00068, 'serrated': 0.0,
            'prefer': lambda s: [0.65 if s == 'l' else -0.65, -0.35, 0.65],
            'filter': None,
        },
        {
            'base': 'frontoethmoidal-suture',
            'name': 'Sutura frontoetmoidală',
            'english': 'Frontoethmoidal suture',
            'latin': 'Sutura frontoethmoidalis',
            'aliases': ['sutura frontoetmoidala'],
            'pair': lambda s: (('frontal-bone',), ('ethmoid-bone',)),
            'thr': 0.0030, 'radius': 0.00070, 'serrated': 0.0,
            'prefer': lambda s: [0.85 if s == 'l' else -0.85, -0.45, 0.25],
            'side_x': 0.006,
        },
        {
            'base': 'frontozygomatic-suture',
            'name': 'Sutura frontozigomatică',
            'english': 'Frontozygomatic suture',
            'latin': 'Sutura frontozygomatica',
            'aliases': ['sutura frontozigomatica'],
            'pair': lambda s: (('frontal-bone',), ('zygomatic-bone-' + s,)),
            'thr': 0.0030, 'radius': 0.00082, 'serrated': 0.00022,
            'prefer': lambda s: [0.80 if s == 'l' else -0.80, 0.10, 0.65],
            'filter': None,
        },
        {
            'base': 'zygomaticomaxillary-suture',
            'name': 'Sutura zigomaticomaxilară',
            'english': 'Zygomaticomaxillary suture',
            'latin': 'Sutura zygomaticomaxillaris',
            'aliases': ['sutura zigomaticomaxilara'],
            'pair': lambda s: (('zygomatic-bone-' + s,), ('maxilla-' + s,)),
            'thr': 0.0028, 'radius': 0.00080, 'serrated': 0.00022,
            'prefer': lambda s: [0.60 if s == 'l' else -0.60, -0.15, 0.80],
            'filter': None,
        },
        {
            'base': 'temporozygomatic-suture',
            'name': 'Sutura temporozigomatică',
            'english': 'Temporozygomatic suture',
            'latin': 'Sutura temporozygomatica',
            'aliases': ['sutura temporozigomatica', 'zigomaticotemporala'],
            'pair': lambda s: (('temporal-bone-' + s,), ('zygomatic-bone-' + s,)),
            'thr': 0.0035, 'radius': 0.00078, 'serrated': 0.00020,
            'prefer': lambda s: [1.0 if s == 'l' else -1.0, 0.05, 0.15],
            'filter': None,
        },
        {
            'base': 'nasomaxillary-suture',
            'name': 'Sutura nazomaxilară',
            'english': 'Nasomaxillary suture',
            'latin': 'Sutura nasomaxillaris',
            'aliases': ['sutura nazomaxilara'],
            'pair': lambda s: (('nasal-bone-' + s,), ('maxilla-' + s,)),
            'thr': 0.0026, 'radius': 0.00068, 'serrated': 0.0,
            'prefer': lambda s: [0.45 if s == 'l' else -0.45, 0.20, 0.90],
            'filter': None,
        },
        {
            'base': 'lacrimomaxillary-suture',
            'name': 'Sutura lacrimomaxilară',
            'english': 'Lacrimomaxillary suture',
            'latin': 'Sutura lacrimomaxillaris',
            'aliases': ['sutura lacrimomaxilara'],
            'pair': lambda s: (('lacrimal-bone-' + s,), ('maxilla-' + s,)),
            'thr': 0.0028, 'radius': 0.00066, 'serrated': 0.0,
            'prefer': lambda s: [0.60 if s == 'l' else -0.60, -0.20, 0.75],
            'filter': None,
        },
        {
            'base': 'transverse-palatine-suture',
            'name': 'Sutura palatină transversă',
            'english': 'Transverse palatine suture',
            'latin': 'Sutura palatina transversa',
            'aliases': ['sutura palatina transversa'],
            'pair': lambda s: (('maxilla-' + s,), ('palatine-bone-' + s,)),
            'thr': 0.0028, 'radius': 0.00072, 'serrated': 0.00018,
            'prefer': lambda s: [0.0, -1.0, 0.0],
            'filter': lambda m: m[:, 1] <= 1.554,
        },
    ]

    pos_chunks = [pos]
    nrm_chunks = [nrm]
    cursor = int(len(pos))
    new_phys_rows = []
    new_group_rows = []
    all_suture_phys_ids = []

    def append_phys(row_meta: dict, tris_v: np.ndarray, tris_n: np.ndarray):
        nonlocal cursor
        cnt = int(len(tris_v))
        assert cnt > 0 and cnt % 3 == 0
        pos_chunks.append(tris_v.astype('<f4'))
        nrm_q = np.clip(np.rint(tris_n * 127.0), -127, 127).astype('i1')
        nrm_chunks.append(nrm_q)
        row = {
            **row_meta,
            'category': 'joint',
            'depth': 4,
            'start': cursor,
            'count': cnt,
            'source': 'Modelat',
            'sourceObject': 'modelat:' + row_meta['id'],
        }
        cursor += cnt
        new_phys_rows.append(row)
        all_suture_phys_ids.append(row['id'])

    for spec in midline_specs:
        tv, tn = spec['builder']()
        append_phys({
            'id': spec['id'],
            'name': spec['name'],
            'english': spec['english'],
            'latin': spec['latin'],
            'aliases': spec['aliases'],
            'descriptionId': spec['id'],
        }, tv, tn)

    for bspec in bilateral_specs:
        member_ids = []
        for s, side_ro in (('l', 'stânga'), ('r', 'dreapta')):
            ids_a, ids_b = bspec['pair'](s)
            flt = bspec.get('filter')
            if 'side_x' in bspec:
                sx = bspec['side_x']
                flt = (lambda m, thr_x=sx: m[:, 0] >= thr_x) if s == 'l' else (lambda m, thr_x=sx: m[:, 0] <= -thr_x)
            tv, tn = build_seam(
                ids_a, ids_b,
                thr=bspec['thr'],
                radius=bspec['radius'],
                serrated=bspec['serrated'],
                prefer_dir=bspec['prefer'](s),
                filter_fn=flt,
            )
            sid = f"{bspec['base']}-{s}"
            append_phys({
                'id': sid,
                'name': bspec['name'],
                'english': bspec['english'],
                'latin': bspec['latin'],
                'side': side_ro,
                'aliases': bspec['aliases'],
                'descriptionId': bspec['base'],
            }, tv, tn)
            member_ids.append(sid)
        new_group_rows.append({
            'id': bspec['base'],
            'name': bspec['name'],
            'english': bspec['english'],
            'latin': bspec['latin'],
            'aliases': bspec['aliases'],
            'category': 'joint',
            'depth': 4,
            'start': 0,  # updated to final cursor below
            'count': 0,
            'members': member_ids,
            'descriptionId': bspec['base'],
            'source': 'Modelat',
            'sourceObject': 'modelat:' + bspec['base'],
        })

    new_group_rows.append({
        'id': 'cranial-sutures',
        'name': 'Suturile craniului',
        'english': 'Cranial sutures',
        'latin': 'Suturae cranii',
        'aliases': ['suturile craniului', 'suturi craniene', 'suturae cranii', 'suturile capului', 'fontanele'],
        'category': 'joint',
        'depth': 4,
        'start': 0,
        'count': 0,
        'members': all_suture_phys_ids,
        'descriptionId': 'cranial-sutures',
        'source': 'Modelat',
        'sourceObject': 'modelat:cranial-sutures',
    })

    # CRITICAL: all count=0 groups MUST have start = cursor so validateCatalog passes!
    for r in kept_rows:
        if r['count'] == 0:
            r['start'] = cursor
    for g in new_group_rows:
        g['start'] = cursor

    full_pos = np.concatenate(pos_chunks, axis=0)
    full_nrm = np.concatenate(nrm_chunks, axis=0)
    full_pos.tofile(pos_path)
    full_nrm.tofile(nrm_path)

    catalog['structures'] = kept_rows + new_phys_rows + new_group_rows
    catalog['bounds'] = {
        'min': full_pos.min(axis=0).astype(float).tolist(),
        'max': full_pos.max(axis=0).astype(float).tolist(),
    }
    catalog.setdefault('sources', {})['Modelat'] = {
        'label': 'Modelat procedural pentru acest atlas (mușchi complementari și suturile craniului)',
        'license': 'CC BY 4.0',
    }
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')

    # Update descriptions.json
    desc = json.loads(desc_path.read_text(encoding='utf8'))
    for key, val in SUTURE_DESCRIPTIONS.items():
        desc['items'][key] = val
    # Also populate byEnglish for every suture
    for r in new_phys_rows + new_group_rows:
        did = r.get('descriptionId') or r['id']
        if did in SUTURE_DESCRIPTIONS:
            desc['byEnglish'][r['english']] = SUTURE_DESCRIPTIONS[did]
    desc_path.write_text(json.dumps(desc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')

    added_tris = sum(r['count'] for r in new_phys_rows) // 3
    print(f'Added {len(new_phys_rows)} physical cranial sutures + {len(new_group_rows)} suture groups '
          f'({added_tris:,} triangles; total male structures={len(catalog["structures"])})')


if __name__ == '__main__':
    main()
