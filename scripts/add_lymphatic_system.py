#!/usr/bin/env python3
"""Build a complete, anatomically anchored 3D Lymphatic System for the atlas:
- Primary & secondary lymphoid organs (Level 1): Spleen, Thymus (left & right lobes),
  Palatine tonsils, Pharyngeal tonsil (adenoid), Lingual tonsil + Waldeyer's ring.
- Major lymphatic ducts & trunks (Level 2): Cisterna chyli (Pecquet), Thoracic duct,
  Right lymphatic duct, Jugular, Subclavian, Bronchomediastinal, Lumbar & Intestinal trunks.
- Regional lymph node chains & beaded collector vessels (Level 2): Submandibular,
  Deep/Superficial Cervical, Supraclavicular (Virchow-Troisier), Axillary (5 groups),
  Cubital/Upper-limb collectors, Parasternal (internal mammary), Tracheobronchial/Mediastinal,
  Celiac & Mesenteric, Lumbar (para-aortic/paracaval), Iliac, Inguinal (superficial & deep
  Cloquet + saphenous collectors), and Popliteal/Lower-limb collectors.

Idempotent: strips any previous 'Modelat' lymphatic entries before rebuilding.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'


# ── Geometry primitives ──

def smooth_closed_uv_surface(pts_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert an (Nu, Nv, 3) closed polar surface (poles at u=0 and u=Nu-1, periodic in v)
    into triangle soup (N*3, 3) and smooth vertex normals (N*3, 3)."""
    nu, nv, _ = pts_grid.shape
    # Vertex normals by finite differences on grid
    nrms = np.zeros_like(pts_grid)
    for i in range(1, nu - 1):
        du = pts_grid[i + 1] - pts_grid[i - 1]
        dv = np.roll(pts_grid[i], -1, axis=0) - np.roll(pts_grid[i], 1, axis=0)
        n = np.cross(du, dv)
        # Ensure outward orientation (away from centroid)
        c = pts_grid.reshape(-1, 3).mean(0)
        flip = np.sum(n * (pts_grid[i] - c[None, :]), axis=1) < 0
        n[flip] = -n[flip]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        nrms[i] = n
    c_all = pts_grid.reshape(-1, 3).mean(0)
    for pole in (0, nu - 1):
        pn = pts_grid[pole, 0] - c_all
        pn /= max(np.linalg.norm(pn), 1e-12)
        nrms[pole] = pn[None, :]

    tris, tnrms = [], []
    for i in range(nu - 1):
        for j in range(nv):
            jn = (j + 1) % nv
            if i > 0:
                tris.extend([pts_grid[i, j], pts_grid[i + 1, j], pts_grid[i + 1, jn]])
                tnrms.extend([nrms[i, j], nrms[i + 1, j], nrms[i + 1, jn]])
            if i < nu - 2:
                tris.extend([pts_grid[i, j], pts_grid[i + 1, jn], pts_grid[i, jn]])
                tnrms.extend([nrms[i, j], nrms[i + 1, jn], nrms[i, jn]])
    # Ensure consistent CCW winding relative to outward normals
    t_arr = np.array(tris, dtype='f8').reshape(-1, 3, 3)
    n_arr = np.array(tnrms, dtype='f8').reshape(-1, 3, 3)
    fn = np.cross(t_arr[:, 1] - t_arr[:, 0], t_arr[:, 2] - t_arr[:, 0])
    bad = np.sum(fn * n_arr.mean(1), axis=1) < 0
    if bad.any():
        t_arr[bad] = t_arr[bad][:, [0, 2, 1]]
        n_arr[bad] = n_arr[bad][:, [0, 2, 1]]
    return t_arr.reshape(-1, 3).astype('<f4'), n_arr.reshape(-1, 3)


def bean_node_mesh(center: np.ndarray, axis_long: np.ndarray, hilum_dir: np.ndarray,
                   radii: tuple[float, float, float] = (0.0038, 0.0062, 0.0032),
                   nu: int = 11, nv: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Reniform / bean-shaped anatomical lymph node (indented at hilum_dir)."""
    ey = axis_long / max(np.linalg.norm(axis_long), 1e-12)
    ez = hilum_dir - (hilum_dir @ ey) * ey
    if np.linalg.norm(ez) < 1e-6:
        ez = np.array([0.0, 0.0, 1.0]) - (ey[2]) * ey
    ez /= max(np.linalg.norm(ez), 1e-12)
    ex = np.cross(ey, ez)
    ex /= max(np.linalg.norm(ex), 1e-12)
    R = np.column_stack([ex, ey, ez])

    rx, ry, rz = radii
    u = np.linspace(0.0, np.pi, nu)
    v = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    grid = np.zeros((nu, nv, 3))
    for i, th in enumerate(u):
        for j, ph in enumerate(v):
            lx = np.sin(th) * np.cos(ph)
            ly = np.cos(th)
            lz = np.sin(th) * np.sin(ph)
            # Reniform hilum indentation on +lz side + slight C-curve of poles toward +lz
            indent = 1.0 - 0.36 * max(0.0, lz) * (np.sin(th) ** 2)
            bow_z = 0.22 * rz * (ly ** 2)
            p_loc = np.array([rx * lx * indent, ry * ly, rz * lz * indent + bow_z])
            grid[i, j] = center + p_loc @ R.T
    return smooth_closed_uv_surface(grid)


def beaded_vessel_tube(pts: np.ndarray, base_r: float = 0.0011, bead_amp: float = 0.22,
                       bead_step: float = 0.016, sides: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Smooth lymphatic vessel/duct along `pts` with subtle physiological valvular beadings."""
    if len(pts) < 2:
        return np.zeros((0, 3), dtype='<f4'), np.zeros((0, 3), dtype='f8')
    # Densify & Catmull-like smooth
    cur = np.asarray(pts, dtype='f8')
    if len(cur) >= 3:
        for _ in range(2):
            up_pts = np.zeros((len(cur) * 2 - 1, 3))
            up_pts[0::2] = cur
            up_pts[1::2] = 0.5 * (cur[:-1] + cur[1:])
            sm = up_pts.copy()
            sm[1:-1] = 0.25 * up_pts[:-2] + 0.50 * up_pts[1:-1] + 0.25 * up_pts[2:]
            cur = sm
    segs = np.linalg.norm(np.diff(cur, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(segs)]
    tot = float(cum[-1])
    if tot < 1e-4:
        return np.zeros((0, 3), dtype='<f4'), np.zeros((0, 3), dtype='f8')
    n_s = max(5, int(np.ceil(tot / 0.0035)) + 1)
    s_grid = np.linspace(0.0, tot, n_s)
    P = np.column_stack([np.interp(s_grid, cum, cur[:, ax]) for ax in range(3)])

    tang = np.gradient(P, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    # Parallel-transport frame so tube never twists
    ref0 = np.array([0.0, 0.0, 1.0]) if abs(tang[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    n0 = ref0 - (ref0 @ tang[0]) * tang[0]
    n0 /= max(np.linalg.norm(n0), 1e-12)
    normals = np.zeros_like(P)
    normals[0] = n0
    for i in range(1, n_s):
        v = normals[i - 1] - (normals[i - 1] @ tang[i]) * tang[i]
        v /= max(np.linalg.norm(v), 1e-12)
        normals[i] = v
    binorms = np.cross(tang, normals)

    # Valvular beadings along arc length
    radii = base_r * (1.0 + bead_amp * np.sin(2.0 * np.pi * s_grid / max(bead_step, 0.006)))
    radii[0] *= 0.65
    radii[-1] *= 0.65

    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    rings = (
        P[:, None, :]
        + radii[:, None, None] * ca[None, :, None] * normals[:, None, :]
        + radii[:, None, None] * sa[None, :, None] * binorms[:, None, :]
    )
    rnrms = ca[None, :, None] * normals[:, None, :] + sa[None, :, None] * binorms[:, None, :]

    tris, tnrms = [], []
    for i in range(n_s - 1):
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
        tris.extend([P[0], rings[0, jn], rings[0, j]])
        tnrms.extend([-tang[0], rnrms[0, jn], rnrms[0, j]])
        tris.extend([P[-1], rings[-1, j], rings[-1, jn]])
        tnrms.extend([tang[-1], rnrms[-1, j], rnrms[-1, jn]])
    return np.array(tris, dtype='<f4'), np.array(tnrms, dtype='f8')


def build_spleen(hilum_pt: np.ndarray, rib10_pts: np.ndarray, stomach_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sculpt an anatomical spleen in the left hypochondrium along the 10th rib axis,
    concave toward stomach/hilum and convex against the left costal diaphragm."""
    # Long axis parallel to oblique 10th rib (~downward, forward, lateral)
    e_long = np.array([0.36, -0.68, 0.64])
    e_long /= np.linalg.norm(e_long)
    # Outward diaphragmatic normal: posterolateral-superior
    e_diaph = np.array([0.76, 0.24, -0.60])
    e_diaph -= (e_diaph @ e_long) * e_long
    e_diaph /= np.linalg.norm(e_diaph)
    e_ant = np.cross(e_diaph, e_long)
    e_ant /= np.linalg.norm(e_ant)
    R = np.column_stack([e_ant, e_long, e_diaph])

    center = hilum_pt + e_diaph * 0.0085 + np.array([-0.003, 0.004, -0.008])
    rx, ry, rz = 0.029, 0.049, 0.0175  # ~5.8 cm wide x 9.8 cm long x 3.5 cm thick
    nu, nv = 22, 28
    u = np.linspace(0.0, np.pi, nu)
    v = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    grid = np.zeros((nu, nv, 3))
    for i, th in enumerate(u):
        for j, ph in enumerate(v):
            lx = np.sin(th) * np.cos(ph)
            ly = np.cos(th)
            lz = np.sin(th) * np.sin(ph)
            # Coffee-bean visceral concavity on -lz (hilar) side, convex on +lz (diaphragmatic) side
            visc_indent = 1.0 - 0.34 * max(0.0, -lz) * (np.sin(th) ** 1.6)
            # Characteristic crenation along superior/anterior border (+lx)
            notch = 1.0 + 0.035 * max(0.0, lx) * np.sin(3.0 * th)
            cup_z = 0.005 * (lx ** 2 + 0.6 * ly ** 2)
            p_loc = np.array([
                rx * lx * notch,
                ry * ly,
                rz * lz * visc_indent + cup_z,
            ])
            grid[i, j] = center + p_loc @ R.T
    return smooth_closed_uv_surface(grid)


def build_thymus_lobe(side: str, manub_pts: np.ndarray, bv_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sculpt left or right lobe of the thymus in the superior/anterior mediastinum behind the manubrium."""
    sgn = 1.0 if side == 'l' else -1.0
    m_c = manub_pts.mean(0)
    z_post_sternum = np.quantile(manub_pts[:, 2], 0.25) - 0.008
    z_ant_vessels = np.quantile(bv_pts[:, 2], 0.80) + 0.004
    z_mid = 0.5 * (z_post_sternum + max(z_ant_vessels, z_post_sternum - 0.008))

    center = np.array([sgn * 0.0085, m_c[1] - 0.006, z_mid])
    nu, nv = 16, 20
    u = np.linspace(0.0, np.pi, nu)
    v = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    grid = np.zeros((nu, nv, 3))
    for i, th in enumerate(u):
        for j, ph in enumerate(v):
            lx = np.sin(th) * np.cos(ph)
            ly = np.cos(th)  # +1 superior cervical horn, -1 inferior pericardial base
            lz = np.sin(th) * np.sin(ph)
            # Pear/pyramidal taper: narrower superiorly, broader inferiorly
            taper_w = 0.62 + 0.42 * (0.5 * (1.0 - ly))
            lobul = 1.0 + 0.05 * np.sin(5.0 * th + 2.0 * ph)
            px = 0.0088 * lx * taper_w * lobul + sgn * 0.0025 * max(0.0, ly)
            py = 0.032 * ly
            pz = 0.0062 * lz * taper_w * lobul - 0.004 * ly
            grid[i, j] = center + np.array([px, py, pz])
    return smooth_closed_uv_surface(grid)


def node_chain_along_vessel(
    vessel_pts: np.ndarray,
    n_nodes: int,
    offset_dir: np.ndarray,
    offset_dist: float = 0.0065,
    node_scale: float = 1.0,
    y_range: tuple[float, float] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Place `n_nodes` reniform lymph nodes + connecting beaded lymphatic collectors along `vessel_pts`."""
    pts = vessel_pts
    if y_range is not None:
        sub = pts[(pts[:, 1] >= y_range[0]) & (pts[:, 1] <= y_range[1])]
        if len(sub) >= 12:
            pts = sub

    # Principal axis of vessel segment to distribute nodes cleanly along its course
    c0 = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c0, full_matrices=False)
    axis = vt[0]
    if axis[1] < 0:
        axis = -axis
    proj = (pts - c0) @ axis
    p_lo, p_hi = np.quantile(proj, [0.08, 0.92])
    od = np.asarray(offset_dir, dtype='f8')
    od /= max(np.linalg.norm(od), 1e-12)
    perp2 = np.cross(axis, od)
    if np.linalg.norm(perp2) < 1e-6:
        perp2 = np.array([1.0, 0.0, 0.0])
    perp2 /= np.linalg.norm(perp2)

    rng = np.random.default_rng(seed)
    smooth_centers = []
    all_v, all_n = [], []
    for k, target_s in enumerate(np.linspace(p_lo, p_hi, n_nodes)):
        band = pts[np.abs(proj - target_s) <= max(0.012, (p_hi - p_lo) / max(n_nodes, 2))]
        base_p = band.mean(0) if len(band) else (c0 + target_s * axis)
        sc = base_p + od * offset_dist
        smooth_centers.append(sc)
        jitter = perp2 * (rng.uniform(-0.0022, 0.0022) if n_nodes > 2 else 0.0)
        nc = sc + jitter
        r_var = node_scale * rng.uniform(0.88, 1.14)
        nv_m, nn_m = bean_node_mesh(
            nc, axis_long=axis, hilum_dir=-od,
            radii=(0.0028 * r_var, 0.0048 * r_var, 0.0023 * r_var),
        )
        all_v.append(nv_m)
        all_n.append(nn_m)

    if len(smooth_centers) >= 2:
        ext0 = smooth_centers[0] - axis * 0.012
        ext1 = smooth_centers[-1] + axis * 0.012
        chain_pts = np.vstack([ext0, np.array(smooth_centers), ext1])
        tv_c, tn_c = beaded_vessel_tube(chain_pts, base_r=0.00092 * node_scale, bead_amp=0.20, bead_step=0.012)
        all_v.append(tv_c)
        all_n.append(tn_c)

    return np.concatenate(all_v, axis=0), np.concatenate(all_n, axis=0)


# ── Complete Romanian Descriptions ──

LYMPH_DESCRIPTIONS = {
    'spleen': {
        'text': (
            'Splina (Splen / Lien) este cel mai voluminos organ limfoid secundar al corpului uman, bogat vascularizat, situat '
            'intraperitoneal în loja splenică a hipocondrului stâng, în spatele stomacului și în dreptul coastelor IX–XI (axul '
            'său lung urmărește coasta a X-a). Filtrează sângele prin pulpa roșie (hemocateretică — distrugerea hematiilor '
            'îmbătrânite și rezervor de trombocite) și inițiază răspunsul imun umoral și celular prin pulpa albă.'
        ),
        'details': {
            'localizare': 'Hipocondrul stâng (etajul supramezocolic), în paralel cu coastele IX, X și XI stângi',
            'repere': 'Fața diafragmatică convexă netedă și fața viscerală concavă împărțită de hilul splinei în trei fețe: gastrică (anterioară), renală (posteroinferioară) și colică (inferioară, sprijinită pe ligamentul frenocolic stâng); marginea superioară crenelată și marginea inferioară obtuză',
            'vascularizatie': 'Artera splenică (cea mai voluminoasă ramură a trunchiului celiac) și vena splenică (origine a venei porte hepatice)',
            'inervatie': 'Plexul celiac / plexul periarterial splenic (fibre simpatice și vagale)',
            'fixare': 'Ligamentul gastrosplenic (conține vasele gastrice scurte și gastroepiploice stângi), ligamentul splenorenal/lienorenal (conține coada pancreasului și vasele splenice) și ligamentul frenocolic stâng (sustentaculum lienis)',
            'clinic': 'Fracturile coastelor IX–XI stângi produc frecvent rupturi traumatice de splină cu hemoperitoneu masiv; splenomegalia se palpează sub rebordul costal stâng prin marginea sa superioară crenelată.',
        },
        'plates': [289, 290, 267],
    },
    'thymus': {
        'text': (
            'Timusul (Thymus) este un organ limfoid primar (central) bilobat, situat în mediastinul superior și mediastinul '
            'anterior, imediat înapoia manubriului și corpului sternal. Are dezvoltare maximă în copilărie (până la pubertate), '
            'după care suferă o involuție adipoasă treptată, păstrând însă insule active unde limfocitele T își dobândesc '
            'imunocompetența și autotoleranța.'
        ),
        'details': {
            'localizare': 'Mediastinul superior și anterior, între stern (anterior) și pericardul fibros / marile vase (posterior)',
            'repere': 'Lobul drept și lobul stâng uniți pe linia mediană, fiecare având un corn superior cervical (spre polii inferiori ai tiroidei) și o bază inferioară pericardică',
            'vascularizatie': 'Ramuri timice din arterele toracice interne și tiroidiene inferioare; venele timice drenează în vena brahiocefalică stângă și venele toracice interne',
            'rol': 'Diferențierea, selecția pozitivă și selecția negativă a limfocitelor T (CD4+ și CD8+) sub acțiunea hormonilor timici (timozină, timopoietină)',
            'clinic': 'Hiperplazia timică și timomul sunt frecvent asociate cu miastenia gravis.',
        },
        'plates': [185, 206, 73],
    },
    'palatine-tonsil': {
        'text': (
            'Amigdala palatină (Tonsilla palatina) este o formațiune limfoidă pereche, ovoidală (în formă de migdală), situată '
            'în fosa tonsilară a istmului bucofaringian, între arcul palatoglos (stâlpul anterior) și arcul palatofaringian '
            '(stâlpul posterior). Suprafața sa medială este presărată cu 10–20 de cripte tonsilare adânci.'
        ),
        'details': {
            'localizare': 'Fosa (loja) tonsilară a peretelui lateral al orofaringelui',
            'vascularizatie': 'Ramura tonsilară a arterei faciale (principală), plus ramuri din arterele faringiană ascendentă, linguală și palatine',
            'inervatie': 'Nervul glosofaringian (IX) și nervii palatini mici (din V2) — explică otalgia reflexă în amigdalite',
            'raporturi': 'Lateral este separată prin capsula tonsilară și mușchiul constrictor superior al faringelui de spațiul parafaringian și artera carotidă internă (~2–2,5 cm posterolateral)',
            'clinic': 'Sediul frecvent al anginei/amigdalitei acute și al flegmonului periamigdalian.',
        },
        'plates': [59, 61, 63],
    },
    'pharyngeal-tonsil': {
        'text': (
            'Amigdala faringiană a lui Luschka (Tonsilla pharyngealis) este o masă limfoidă mediană plicaturată situată în '
            'mucoasa bolții și peretelui posterosuperior al nazofaringelui (rinofaringelui), imediat sub corpul sfenoidului și '
            'partea bazilară a occipitalului.'
        ),
        'details': {
            'localizare': 'Tavanul nazofaringelui, înapoia coanelor și între orificiile faringiene ale trompelor auditive Eustachio',
            'rol': 'Apărare imună mucoasă (IgA secretor) la poarta de intrare respiratorie nazală; componenta superioară a inelului Waldeyer',
            'clinic': 'Hipertrofia ei la copil constituie „vegetațiile adenoide” (adenoidita cronică), provocând obstrucție nazală, respirație orală („facies adenoidian”) și otite medii seroase prin blocarea trompei auditive.',
        },
        'plates': [60, 61],
    },
    'lingual-tonsil': {
        'text': (
            'Amigdala linguală (Tonsilla lingualis) reunește totalitatea foliculilor limfoizi proeminenți din mucoasa treimii '
            'posterioare (rădăcinii / bazei faringiene) a limbii, înapoia „V”-ului lingual (șanțului terminal) și înaintea '
            'epiglotei, închizând inferior inelul limfatic faringian Waldeyer.'
        ),
        'details': {
            'localizare': 'Fața faringiană (baza) limbii, anterior de valeculele glosoepiglotice',
            'vascularizatie': 'Ramurile dorsale ale limbii din artera linguală',
            'inervatie': 'Nervul glosofaringian (IX) și nervul laringeu superior (din X)',
        },
        'plates': [58, 60, 61],
    },
    'waldeyer-tonsillar-ring': {
        'text': (
            'Inelul limfatic faringian al lui Waldeyer este coroana circulară de țesut limfoid asociat mucoaselor (MALT) '
            'dispusă la răspântia aerodigestivă faringiană: amigdala faringiană (superior), amigdalele tubare Gerlach '
            '(superolateral), amigdalele palatine (lateral) și amigdala linguală (inferior).'
        ),
        'details': {
            'localizare': 'Circumferința nazo- și orofaringelui',
            'rol': 'Prima linie de recunoaștere antigenică și sinteză de anticorpi față de agenții patogeni inhalați sau ingerați',
        },
        'plates': [60, 61],
    },
    'cisterna-chyli': {
        'text': (
            'Cisterna chyli sau cisterna lui Pecquet (Cisterna chyli) este rezervorul sacular retroperitoneal (lung de ~4–5 cm) '
            'de la originea canalului toracic, situat prevertebral în dreptul vertebrelor L1–L2, între pilierul drept al '
            'diafragmei și marginea dreaptă a aortei abdominale.'
        ),
        'details': {
            'localizare': 'Retroperitoneal median, anterior de corpurile vertebrale L1–L2 și postero-medial de pilierul diafragmatic drept',
            'drenaj': 'Primește trunchiurile limfatice lombare drept și stâng (limfa membrelor inferioare, bazinului, rinichilor și pereților abdominali) și trunchiul limfatic intestinal (limfa chiliferă bogată în lipide absorbită din intestin); se continuă superior cu canalul toracic',
        },
        'plates': [259, 307, 198],
    },
    'thoracic-duct': {
        'text': (
            'Canalul (ductul) toracic (Ductus thoracicus) este cel mai mare colector limfatic al organismului (lungime ~38–45 cm), '
            'care drenează limfa din trei pătrimi ale corpului: întreaga jumătate subdiafragmatică și jumătatea stângă '
            'supradiafragmatică (hemicraniul și hemigâtul stâng, hemitoracele stâng și membrul superior stâng).'
        ),
        'details': {
            'traiect': 'Pleacă din cisterna chyli (L1–L2), pătrunde în torace prin hiatul aortic al diafragmei (T12) între aortă și vena azygos, urcă prevertebral în mediastinul posterior, încrucișează spre stânga înapoia esofagului la T5, iese la baza gâtului unde descrie o crosă peste artera subclaviculară stângă (C7) și se varsă în unghiul venos jugulosubclavicular stâng (Pirogov)',
            'drenaj': 'Primește la vărsare trunchiurile jugular stâng, subclavicular stâng și bronhomediastinal stâng; prevăzut cu valve semilunare ce împiedică refluxul venos',
            'clinic': 'Lezarea chirurgicală sau neoplazică a canalului toracic în mediastin produce chilotorax; invazia retrogradă la vărsare dă adenopatia supraclaviculară stângă (semnul Virchow-Troisier).',
        },
        'plates': [198, 232, 72],
    },
    'right-lymphatic-duct': {
        'text': (
            'Ductul (canalul) limfatic drept sau marea venă limfatică (Ductus lymphaticus dexter) este un trunchi colector '
            'scurt (~1–1,5 cm) situat la baza gâtului pe partea dreaptă, care drenează limfa din pătrimea superioară dreaptă a '
            'corpului în unghiul venos jugulosubclavicular drept (Pirogov).'
        ),
        'details': {
            'localizare': 'Fosa supraclaviculară / baza gâtului drept, pe marginea medială a mușchiului scalen anterior',
            'drenaj': 'Reunește trunchiul jugular drept (hemicap și hemigât drept), trunchiul subclavicular drept (membrul superior drept și partea laterală a glandei mamare drepte) și trunchiul bronhomediastinal drept (plămânul drept, hemitoracele drept și fața diafragmatică a ficatului)',
        },
        'plates': [72, 198],
    },
    'jugular-lymphatic-trunk': {
        'text': (
            'Trunchiul limfatic jugular (Truncus jugularis) este colectorul final al lanțului ganglionar cervical profund '
            '(jugular intern), care coboară alături de vena jugulară internă și drenează limfa jumătății respective a capului '
            'și gâtului în canalul toracic (pe stânga) sau în ductul limfatic drept (pe dreapta).'
        ),
        'details': {
            'localizare': 'Regiunea sternocleidomastoidiană inferioară, în teaca vasculară a gâtului',
            'drenaj': 'Colectează eferențele ganglionilor cervicali profunzi inferiori și se varsă în unghiul venos Pirogov sau în colectorul terminal omonim',
        },
        'plates': [72, 73],
    },
    'subclavian-lymphatic-trunk': {
        'text': (
            'Trunchiul limfatic subclavicular (Truncus subclavius) se formează din vasele eferente ale grupului ganglionar '
            'axilar apical (subclavicular), însoțește vena subclaviculară pe sub claviculă și drenează limfa întregului membru '
            'superior și a celei mai mari părți a regiunii mamare și pectorale.'
        ),
        'details': {
            'localizare': 'Vârful axilei și defileul costoclavicular, anterior de vena subclaviculară',
            'drenaj': 'Se varsă în canalul toracic (stânga) sau în ductul limfatic drept / direct în unghiul venos jugulosubclavicular (dreapta)',
        },
        'plates': [72, 182, 412],
    },
    'bronchomediastinal-lymphatic-trunk': {
        'text': (
            'Trunchiul limfatic bronhomediastinal (Truncus bronchomediastinalis) urcă de-a lungul traheei din confluența '
            'eferențelor ganglionilor traheobronșici, paratraheali, mediastinali anteriori și parasternali, colectând limfa '
            'viscerelor toracice și a peretelui toracic profund.'
        ),
        'details': {
            'localizare': 'Mediastinul superior, paratraheal și înapoia venelor brahiocefalice',
            'drenaj': 'Drenează plămânii, arborele bronșic, inima, esofagul toracic și spațiile intercostale anterioare spre unghiul venos Pirogov',
        },
        'plates': [198, 205],
    },
    'lumbar-lymphatic-trunk': {
        'text': (
            'Trunchiul limfatic lombar (Truncus lumbalis) este perechea de colectoare voluminoase formate din eferențele '
            'ganglionilor lombari (paraaortici și paracavi), care converg la nivelul L1–L2 pentru a forma cisterna chyli.'
        ),
        'details': {
            'localizare': 'Retroperitoneal lombar superior, pe flancurile aortei abdominale și venei cave inferioare',
            'teritoriu': 'Membrele inferioare, pereții și viscerele pelviene, rinichii, glandele suprarenale și gonadele (testiculele / ovarele drenează direct în ganglionii lombari!)',
        },
        'plates': [259, 307],
    },
    'intestinal-lymphatic-trunk': {
        'text': (
            'Trunchiul limfatic intestinal (Truncus intestinalis) colectează limfa chiliferă lactescentă (bogată în chilomicroni '
            'absorbiți postprandial) de la ganglionii celiaci și mezenterici superiori și o varsă în cisterna chyli.'
        ),
        'details': {
            'localizare': 'Retroperitoneal, la rădăcina mezenterului și în jurul trunchiului celiac / arterei mezenterice superioare',
            'teritoriu': 'Stomacul, duodenul, jejuno-ileonul, colonul drept și transvers, ficatul, pancreasul și splina',
        },
        'plates': [259, 306, 307],
    },
    'submandibular-lymph-nodes': {
        'text': (
            'Ganglionii limfatici submandibulari și submentonieri (Nodi lymphoidei submandibulares et submentales) sunt '
            'situați în loja submandibulară în lungul marginii inferioare a mandibulei și al vaselor faciale, constituind '
            'primul releu limfatic al feței, buzelor, gingiilor, dinților, planșeului bucal și părții anterioare a limbii.'
        ),
        'details': {
            'localizare': 'Trigonul submandibular (în jurul glandei submandibulare) și trigonul submentonier (între pântecele anterioare ale digastricilor)',
            'drenaj': 'Vasele eferente drenează în lanțul ganglionar cervical profund (îndeosebi în ganglionul jugulodigastric și juguloomohioidian)',
            'clinic': 'Palpabili bimanual sub marginea bazilară a mandibulei în infecțiile odontogene, stomatite și neoplaziile cavității bucale.',
        },
        'plates': [72, 73],
    },
    'cervical-lymph-nodes': {
        'text': (
            'Ganglionii limfatici cervicali (Nodi lymphoidei cervicales) sunt grupați într-un lanț superficial (de-a lungul '
            'venei jugulare externe) și un lanț cervical profund major (15–30 de ganglioni înșirați în teaca carotică de-a '
            'lungul venei jugulare interne, de la baza craniului până la fosa supraclaviculară).'
        ),
        'details': {
            'localizare': 'Regiunea sternocleidomastoidiană, de-a lungul venei jugulare interne și nervului accesor (XI)',
            'repere': 'Ganglionul jugulodigastric Küttner (sub pântecele posterior al digastricului — drenează amigdala palatină și baza limbii) și ganglionul juguloomohioidian (la încrucișarea omohioidianului — drenează vârful limbii)',
            'drenaj': 'Eferențele formează trunchiul limfatic jugular',
        },
        'plates': [72, 73],
    },
    'supraclavicular-lymph-nodes': {
        'text': (
            'Ganglionii limfatici supraclaviculari (Nodi lymphoidei supraclaviculares) ocupă trigonul omoclavicular deasupra '
            'claviculei, la confluența lanțului cervical profund cu colectoarele mediastinale și canalul toracic.'
        ),
        'details': {
            'localizare': 'Fosa supraclaviculară mare, posterior de inserția claviculară a mușchiului sternocleidomastoidian',
            'clinic': 'Adenopatia supraclaviculară stângă (ganglionul santinelă Virchow-Troisier) este un semn clinic clasic de metastazare la distanță pe calea canalului toracic a unui cancer gastric, pancreatic, pulmonar sau pelvian.',
        },
        'plates': [72, 73, 182],
    },
    'axillary-lymph-nodes': {
        'text': (
            'Ganglionii limfatici axilari (Nodi lymphoidei axillares, 20–30 de ganglioni) sunt dispuși în grăsimea fosei '
            'axilare în cinci grupe piramidale convergente care colectează limfa întregului membru superior, a pereților '
            'anterolateral și dorsal ai toracelui supraombilical și peste 75% din limfa glandei mamare.'
        ),
        'details': {
            'localizare': 'Fosa axilară, în jurul venei axilare și ramurilor ei',
            'structura': 'Cinci grupe: pectoral / anterior (de-a lungul vaselor toracice laterale, inclusiv ganglionul Sorgius pe dințatul anterior — primul releu mamar), subscapular / posterior, humeral / lateral (pentru membrul superior), central (în centrul axilei) și apical / infraclavicular (la vârful axilei, originea trunchiului subclavicular)',
            'clinic': 'Biopsia ganglionului santinelă axilar este esențială în stadializarea cancerului mamar; evidarea axilară poate fi urmată de limfedem al brațului.',
        },
        'plates': [182, 412],
    },
    'cubital-lymph-nodes': {
        'text': (
            'Ganglionii limfatici cubitali / supratrohleeni și colectoarele membrului superior (Nodi lymphoidei cubitales) '
            'sunt așezați medial în plica cotului, deasupra epicondilului medial humeral alături de vena bazilică, filtrând '
            'limfa marginii ulnare a antebrațului și a degetelor IV–V în drum spre ganglionii axilari humerali.'
        ),
        'details': {
            'localizare': 'Șanțul bicipital medial / regiunea supraepitrohleană și traiectul venelor bazilică, cefalică și brahiale',
            'drenaj': 'Drenează în grupul humeral (lateral) și apical al ganglionilor axilari',
        },
        'plates': [412, 464],
    },
    'parasternal-lymph-nodes': {
        'text': (
            'Ganglionii limfatici parasternali sau mamari interni (Nodi lymphoidei parasternales) sunt dispuși pe fața '
            'endotoracică a primelor 4–5 spații intercostale, de-a lungul arterei și venelor toracice interne, lateral de marginile sternului.'
        ),
        'details': {
            'localizare': 'Spațiile intercostale anterioare I–V, între pleura costală/mușchiul transvers toracic și cartilajele costale',
            'drenaj': 'Primesc limfa cadranelor mediale ale glandei mamare (~20–25%), a peretelui toracic anterior, a pleurei parietale și a feței superioare a ficatului (prin diafragmă), vărsându-se în trunchiul bronhomediastinal',
        },
        'plates': [182, 186, 205],
    },
    'tracheobronchial-lymph-nodes': {
        'text': (
            'Ganglionii limfatici traheobronșici și paratraheali (Nodi lymphoidei tracheobronchiales et paratracheales) '
            'formează stația centrală mediastinală de drenaj a plămânilor, bronhiilor, traheei toracice, esofagului și inimii, '
            'concentrați în unghiurile traheobronșice drept și stâng și sub bifurcația traheei (ganglionii carinali).'
        ),
        'details': {
            'localizare': 'Mediastinul mijlociu și superior, în jurul carinei traheale și bronhiilor principale',
            'clinic': 'Adenopatiile mediastinale voluminoase pot comprima nervul laringeu recurent stâng (voce bitonală / răgușeală) sau vena cavă superioară.',
        },
        'plates': [205, 198],
    },
    'celiac-and-mesenteric-lymph-nodes': {
        'text': (
            'Ganglionii limfatici celiaci și mezenterici (Nodi lymphoidei coeliaci et mesenterici — peste 100–150 de ganglioni '
            'în mezenter!) sunt dispuși în jurul emergențelor trunchiului celiac și arterelor mezenterice superioară și '
            'inferioară, filtrând limfa întregului tub digestiv abdominal și a glandelor anexe înainte de vărsarea în '
            'trunchiul intestinal.'
        ),
        'details': {
            'localizare': 'Rădăcina mezenterului, ligamentul hepatoduodenal și regiunea celiacă preaortică',
            'drenaj': 'Converg în ganglionii celiaci și mezenterici centrali → trunchiul limfatic intestinal → cisterna chyli',
        },
        'plates': [304, 305, 306, 307],
    },
    'lumbar-lymph-nodes': {
        'text': (
            'Ganglionii limfatici lombari — paraaortici (lateroaortici stângi), preaortici și paracavi/inter-aortico-cavi '
            '(Nodi lymphoidei lumbales) — formează două lanțuri verticale retroperitoneale majore în lungul aortei abdominale '
            'și al venei cave inferioare.'
        ),
        'details': {
            'localizare': 'Spațiul retroperitoneal median, de la bifurcația aortei (L4) până la pilierii diafragmei (L1)',
            'teritoriu': 'Primesc eferențele ganglionilor iliaci comuni (membre inferioare și bazin) și direct limfaticele rinichilor, suprarenalelor, corpului uterin superior, trompelor uterine, ovarelor și testiculelor!',
            'clinic': 'Tumora testiculară sau ovariană metastazează primar în ganglionii lombari paraaortici/paracavi (la nivelul L1–L2), nu în ganglionii inghinali.',
        },
        'plates': [259, 315, 365],
    },
    'iliac-lymph-nodes': {
        'text': (
            'Ganglionii limfatici iliaci — externi, interni (hipogastrici) și comuni (Nodi lymphoidei iliaci) — însoțesc '
            'vasele iliace omonime pe strâmtoarea superioară și pereții laterali ai pelvisului, colectând limfa membrelor '
            'inferioare (via ganglionii inghinali) și a tuturor viscerelor pelviene.'
        ),
        'details': {
            'localizare': 'Fosa iliacă și excavația pelviană, în lungul vaselor iliace externe, interne și comune',
            'teritoriu': 'Vezica urinară, prostata/colul uterin și vaginul superior, rectul mijlociu și eferențele inghinale → drenează superior în ganglionii lombari',
        },
        'plates': [259, 365, 366],
    },
    'inguinal-lymph-nodes': {
        'text': (
            'Ganglionii limfatici inghinali (Nodi lymphoidei inguinales) ocupă baza trigonului femural Scarpa sub ligamentul '
            'inghinal, fiind împărțiți de fascia cribriformă într-un grup superficial în „T” (orizontal subligamentar și '
            'vertical la crosa venei safene mari) și un grup profund situat medial de vena femurală.'
        ),
        'details': {
            'localizare': 'Trigonul femural Scarpa și lacuna vasculară (unde cel mai superior ganglion profund este ganglionul lui Cloquet-Rosenmüller, în inelul femural)',
            'teritoriu': 'Întregul membru inferior, peretele abdominal subombilical, regiunea fesieră, perineul, canalul anal inferior, vulva/vaginul inferior sau tegumentul penian și scrotal (dar NU testiculul!)',
        },
        'plates': [486, 365, 259],
    },
    'popliteal-lymph-nodes': {
        'text': (
            'Ganglionii limfatici poplitei (Nodi lymphoidei poplitei) sunt 5–7 ganglioni mici profunzi așezați în grăsimea '
            'fosei poplitee în jurul vaselor poplitee și la vărsarea venei safene mici, filtrând limfa piciorului lateral, a '
            'călcâiului și a compartimentelor profunde ale gambei.'
        ),
        'details': {
            'localizare': 'Fosa poplitee (fața posterioară a genunchiului)',
            'drenaj': 'Vasele eferente urcă alături de vasele femurale prin canalul adductorilor (Hunter) spre ganglionii inghinali profunzi',
        },
        'plates': [486, 502],
    },
    'lymphatic-system-trunks': {
        'text': (
            'Trunchiurile și colectoarele limfatice mari alcătuiesc arborele central de drenaj al limfei din țesuturi înapoi '
            'în circulația venoasă sistemică (la nivelul unghiurilor venoase jugulosubclaviculare Pirogov stâng și drept), '
            'asigurând echilibrul hidric interstițial, transportul lipidelor absorbite intestinal (chilului) și supravegherea imunologică.'
        ),
        'details': {
            'structura': 'Cisterna chyli (Pecquet), canalul toracic (pentru 3/4 din corp), ductul limfatic drept (pentru 1/4 superioară dreaptă) și perechile de trunchiuri jugulare, subclaviculare, bronhomediastinale, lombare și trunchiul intestinal',
            'localizare': 'Spațiul retroperitoneal, mediastinul posterior/superior și baza gâtului',
        },
        'plates': [198, 259, 72],
    },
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

    LYMPH_IDS = set(LYMPH_DESCRIPTIONS.keys()) | {'palatine-tonsils'}

    def is_prev_lymph(r: dict) -> bool:
        b = r['id'].removesuffix('-l').removesuffix('-r')
        return r.get('source') == 'Modelat' and (r['category'] == 'lymph' or b in LYMPH_IDS)

    kept_rows = [r for r in catalog['structures'] if not is_prev_lymph(r)]
    if len(kept_rows) != len(catalog['structures']):
        phys = sorted([r for r in kept_rows if r['count'] > 0], key=lambda r: r['start'])
        np_list, nn_list = [], []
        cur = 0
        for r in phys:
            s, c = r['start'], r['count']
            np_list.append(pos[s:s + c])
            nn_list.append(nrm[s:s + c])
            r['start'] = cur
            cur += c
        pos = np.concatenate(np_list, axis=0)
        nrm = np.concatenate(nn_list, axis=0)
        for r in kept_rows:
            if r['count'] == 0:
                r['start'] = cur

    by_id = {r['id']: r for r in kept_rows}

    def pts_of(sid: str) -> np.ndarray:
        r = by_id[sid]
        return pos[r['start']:r['start'] + r['count']]

    # Skin tree for safety tucking so superficial inguinal/cubital/cervical nodes never poke through skin
    skin_pts = pts_of('skin') if 'skin' in by_id else None
    skin_center_xz = skin_pts.mean(0) if skin_pts is not None else np.zeros(3)

    def keep_inside_skin(tris_v: np.ndarray) -> np.ndarray:
        if skin_pts is None or not len(tris_v):
            return tris_v
        # Fast radial slice check against skin envelope
        out = tris_v.copy()
        y_min, y_max = out[:, 1].min() - 0.015, out[:, 1].max() + 0.015
        band = skin_pts[(skin_pts[:, 1] >= y_min) & (skin_pts[:, 1] <= y_max)]
        if len(band) < 30:
            return out
        # Only pull inward if a vertex actually exceeds the local skin envelope along its outward normal
        stree = cKDTree(band)
        d, idx = stree.query(out)
        # Check if vertex is further from local slice centroid than nearest skin point
        sc = np.array([np.median(band[:, 0]), out[:, 1].mean(), np.median(band[:, 2])])
        r_v = np.linalg.norm(out[:, [0, 2]] - sc[[0, 2]], axis=1)
        r_s = np.linalg.norm(band[idx][:, [0, 2]] - sc[[0, 2]], axis=1)
        over = r_v > (r_s - 0.0025)
        if over.any():
            dir_xz = out[over][:, [0, 2]] - sc[[0, 2]]
            dir_xz /= np.maximum(np.linalg.norm(dir_xz, axis=1, keepdims=True), 1e-12)
            out[over, 0] = sc[0] + dir_xz[:, 0] * (r_s[over] - 0.003)
            out[over, 2] = sc[2] + dir_xz[:, 1] * (r_s[over] - 0.003)
        return out

    pos_chunks = [pos]
    nrm_chunks = [nrm]
    cursor = int(len(pos))
    new_phys = []
    new_groups = []

    def add_phys(meta: dict, tv: np.ndarray, tn: np.ndarray, tuck_skin: bool = True):
        nonlocal cursor
        if tuck_skin:
            tv = keep_inside_skin(tv)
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

    # ── LEVEL 1: LYMPHOID ORGANS ──

    # 1. Spleen (anchored to lateral splenic artery/vein hilum & tucked inside 9th-11th left ribs)
    sp_a = pts_of('splenic-artery')
    hilum_pt = sp_a[sp_a[:, 0] > np.quantile(sp_a[:, 0], 0.88)].mean(0)
    ribs_l = np.concatenate([pts_of('ninth-rib-l'), pts_of('tenth-rib-l'), pts_of('eleventh-rib-l')], axis=0)
    tv_sp, tn_sp = build_spleen(hilum_pt, ribs_l, pts_of('stomach'))
    add_phys({
        'id': 'spleen',
        'name': 'Splină',
        'english': 'Spleen',
        'latin': 'Splen (Lien)',
        'aliases': ['splina', 'lien', 'splen'],
        'category': 'organ',
        'depth': 3,
        'descriptionId': 'spleen',
    }, tv_sp, tn_sp)

    # 2. Thymus (left & right lobes behind manubrium)
    manub = pts_of('manubrium-of-sternum')
    lbv = pts_of('left-brachiocephalic-vein')
    for s, s_ro in (('l', 'stânga'), ('r', 'dreapta')):
        tv_th, tn_th = build_thymus_lobe(s, manub, lbv)
        add_phys({
            'id': f'thymus-lobe-{s}',
            'name': 'Lobul timusului',
            'english': 'Thymus lobe',
            'latin': 'Lobus thymi',
            'side': s_ro,
            'aliases': ['timus', 'glanda timus', 'lob timic'],
            'category': 'lymph',
            'depth': 3,
            'descriptionId': 'thymus',
        }, tv_th, tn_th)
    new_groups.append({
        'id': 'thymus',
        'name': 'Timus',
        'english': 'Thymus',
        'latin': 'Thymus',
        'aliases': ['timusul', 'glanda timus'],
        'category': 'organ',
        'depth': 3,
        'start': 0, 'count': 0,
        'members': ['thymus-lobe-l', 'thymus-lobe-r'],
        'descriptionId': 'thymus',
        'source': 'Modelat', 'sourceObject': 'modelat:thymus',
    })

    # 3. Waldeyer's Tonsillar Ring: Palatine (L/R), Pharyngeal, Lingual tonsils
    waldeyer_members = []
    for s, s_ro in (('l', 'stânga'), ('r', 'dreapta')):
        sgn = 1.0 if s == 'l' else -1.0
        pg = pts_of(f'palatoglossus-muscle-{s}')
        pp = pts_of(f'palatopharyngeus-muscle-{s}')
        tc = 0.5 * (pg.mean(0) + pp.mean(0)) + np.array([sgn * 0.002, -0.003, -0.002])
        tv_pt, tn_pt = bean_node_mesh(
            tc, axis_long=np.array([0.0, 1.0, 0.1]), hilum_dir=np.array([-sgn, 0.0, 0.1]),
            radii=(0.0052, 0.0105, 0.0068),
        )
        add_phys({
            'id': f'palatine-tonsil-{s}',
            'name': 'Amigdală palatină',
            'english': 'Palatine tonsil',
            'latin': 'Tonsilla palatina',
            'side': s_ro,
            'aliases': ['amigdala', 'amigdale', 'tonsila palatina'],
            'category': 'lymph',
            'depth': 3,
            'descriptionId': 'palatine-tonsil',
        }, tv_pt, tn_pt, tuck_skin=False)
        waldeyer_members.append(f'palatine-tonsil-{s}')

    new_groups.append({
        'id': 'palatine-tonsils',
        'name': 'Amigdalele palatine',
        'english': 'Palatine tonsils',
        'latin': 'Tonsillae palatinae',
        'aliases': ['amigdale', 'amigdale palatine'],
        'category': 'lymph',
        'depth': 3,
        'start': 0, 'count': 0,
        'members': ['palatine-tonsil-l', 'palatine-tonsil-r'],
        'descriptionId': 'palatine-tonsil',
        'source': 'Modelat', 'sourceObject': 'modelat:palatine-tonsils',
    })

    # Pharyngeal tonsil (adenoid, on roof of nasopharynx under sphenoid/occipital basilar)
    occ = pts_of('occipital-bone')
    occ_ant = occ[occ[:, 2] > np.quantile(occ[:, 2], 0.90)].mean(0)
    phar_c = np.array([0.0, occ_ant[1] - 0.008, occ_ant[2] + 0.006])
    tv_pht, tn_pht = bean_node_mesh(
        phar_c, axis_long=np.array([0.0, -0.55, 0.83]), hilum_dir=np.array([0.0, -0.83, -0.55]),
        radii=(0.0075, 0.0105, 0.0045),
    )
    add_phys({
        'id': 'pharyngeal-tonsil',
        'name': 'Amigdală faringiană (vegetații adenoide)',
        'english': 'Pharyngeal tonsil',
        'latin': 'Tonsilla pharyngealis (adenoidea)',
        'aliases': ['amigdala faringiana', 'vegetatii adenoide', 'polipi nazofaringieni', 'luschka'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'pharyngeal-tonsil',
    }, tv_pht, tn_pht, tuck_skin=False)
    waldeyer_members.append('pharyngeal-tonsil')

    # Lingual tonsil (at pharyngeal base/root of tongue)
    tng = pts_of('tongue')
    tng_post = tng[tng[:, 2] < np.quantile(tng[:, 2], 0.22)].mean(0)
    ling_c = np.array([0.0, tng_post[1] + 0.003, tng_post[2] - 0.002])
    tv_lt, tn_lt = bean_node_mesh(
        ling_c, axis_long=np.array([1.0, 0.0, 0.0]), hilum_dir=np.array([0.0, 0.35, -0.93]),
        radii=(0.0055, 0.0115, 0.0045),
    )
    add_phys({
        'id': 'lingual-tonsil',
        'name': 'Amigdală linguală',
        'english': 'Lingual tonsil',
        'latin': 'Tonsilla lingualis',
        'aliases': ['amigdala linguala'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'lingual-tonsil',
    }, tv_lt, tn_lt, tuck_skin=False)
    waldeyer_members.append('lingual-tonsil')

    new_groups.append({
        'id': 'waldeyer-tonsillar-ring',
        'name': 'Inelul limfatic faringian (Waldeyer)',
        'english': 'Tonsillar ring',
        'latin': 'Anulus lymphoideus pharyngis (Waldeyer)',
        'aliases': ['inelul waldeyer', 'inelul limfatic faringian', 'waldeyer'],
        'category': 'lymph',
        'depth': 3,
        'start': 0, 'count': 0,
        'members': waldeyer_members,
        'descriptionId': 'waldeyer-tonsillar-ring',
        'source': 'Modelat', 'sourceObject': 'modelat:waldeyer-tonsillar-ring',
    })

    # ── LEVEL 2: MAJOR DUCTS & COLLECTOR TRUNKS ──
    trunk_members = []

    # 4. Cisterna chyli (Pecquet) anterior-right to L1–L2 behind/right of abdominal aorta
    l1_pts = pts_of('vertebra-l1')
    aa_pts = pts_of('abdominal-aorta')
    z_pre_l1 = np.quantile(l1_pts[:, 2], 0.96) + 0.004
    cist_c = np.array([-0.0025, l1_pts[:, 1].mean() + 0.004, z_pre_l1])
    tv_cc, tn_cc = bean_node_mesh(
        cist_c, axis_long=np.array([0.0, 1.0, 0.04]), hilum_dir=np.array([0.0, 0.0, -1.0]),
        radii=(0.0048, 0.021, 0.0042),
    )
    add_phys({
        'id': 'cisterna-chyli',
        'name': 'Cisterna chyli (cisterna lui Pecquet)',
        'english': 'Cisterna chyli',
        'latin': 'Cisterna chyli',
        'aliases': ['cisterna chyli', 'cisterna pecquet', 'rezervorul pecquet'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'cisterna-chyli',
    }, tv_cc, tn_cc)
    trunk_members.append('cisterna-chyli')

    # 5. Thoracic duct (from cisterna chyli L1 -> T12 aortic hiatus -> T5 crosses left -> C7 arch -> left Pirogov angle)
    ta_pts = pts_of('thoracic-aorta')
    azy_pts = pts_of('azygos-vein')
    ijv_l = pts_of('internal-jugular-vein-l')
    lsv = pts_of('left-subclavian-vein')
    # Left jugulosubclavian angle (Pirogov): where bottom of IJV-L meets medial LSV
    pirogov_l = 0.5 * (
        ijv_l[ijv_l[:, 1] < np.quantile(ijv_l[:, 1], 0.08)].mean(0)
        + lsv[lsv[:, 0] < np.quantile(lsv[:, 0], 0.14)].mean(0)
    )
    td_waypoints = [
        cist_c + np.array([0.0, 0.018, 0.0]),
    ]
    for y_step in np.linspace(cist_c[1] + 0.045, 1.385, 8):
        # Between thoracic aorta and azygos vein up to T5 (y~1.34), then gently shifting left behind esophagus
        ta_b = ta_pts[np.abs(ta_pts[:, 1] - y_step) < 0.025]
        az_b = azy_pts[np.abs(azy_pts[:, 1] - y_step) < 0.025]
        if len(ta_b) and len(az_b) and y_step < 1.335:
            p_mid = 0.5 * (ta_b.mean(0) + az_b.mean(0)) + np.array([0.0, 0.0, -0.002])
        elif len(ta_b):
            shift_l = np.clip((y_step - 1.32) / 0.07, 0.0, 1.0) * 0.016
            p_mid = np.array([0.004 + shift_l, y_step, ta_b[:, 2].mean() + 0.004])
        else:
            p_mid = np.array([0.018, y_step, -0.006])
        td_waypoints.append(p_mid)
    # Cervical arch of thoracic duct at C7 (rises ~14mm above Pirogov then curves forward-down into Pirogov)
    td_waypoints.append(pirogov_l + np.array([0.004, 0.016, -0.012]))
    td_waypoints.append(pirogov_l + np.array([0.006, 0.012, -0.003]))
    td_waypoints.append(pirogov_l)
    tv_td, tn_td = beaded_vessel_tube(np.array(td_waypoints), base_r=0.0019, bead_amp=0.18, bead_step=0.018, sides=10)
    add_phys({
        'id': 'thoracic-duct',
        'name': 'Canalul (ductul) toracic',
        'english': 'Thoracic duct',
        'latin': 'Ductus thoracicus',
        'aliases': ['canalul toracic', 'ductul toracic'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'thoracic-duct',
    }, tv_td, tn_td)
    trunk_members.append('thoracic-duct')

    # 6. Right lymphatic duct (into right Pirogov venous angle)
    ijv_r = pts_of('internal-jugular-vein-r')
    rsv = pts_of('right-subclavian-vein')
    pirogov_r = 0.5 * (
        ijv_r[ijv_r[:, 1] < np.quantile(ijv_r[:, 1], 0.08)].mean(0)
        + rsv[rsv[:, 0] > np.quantile(rsv[:, 0], 0.86)].mean(0)
    )
    rld_pts = np.array([
        pirogov_r + np.array([-0.008, 0.018, -0.006]),
        pirogov_r + np.array([-0.005, 0.010, -0.002]),
        pirogov_r,
    ])
    tv_rld, tn_rld = beaded_vessel_tube(rld_pts, base_r=0.0016, bead_amp=0.15, bead_step=0.010, sides=9)
    add_phys({
        'id': 'right-lymphatic-duct',
        'name': 'Ductul (canalul) limfatic drept',
        'english': 'Right lymphatic duct',
        'latin': 'Ductus lymphaticus dexter',
        'aliases': ['ductul limfatic drept', 'canalul limfatic drept', 'marea vena limfatica'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'right-lymphatic-duct',
    }, tv_rld, tn_rld)
    trunk_members.append('right-lymphatic-duct')

    # 7. Intestinal lymphatic trunk (celiac/SMA -> cisterna chyli)
    coel = pts_of('coeliac-trunk').mean(0)
    sma = pts_of('superior-mesenteric-artery')
    sma_top = sma[sma[:, 1] > np.quantile(sma[:, 1], 0.72)].mean(0)
    int_pts = np.array([
        sma_top + np.array([0.003, 0.0, 0.006]),
        0.5 * (sma_top + coel) + np.array([0.002, 0.0, 0.004]),
        cist_c + np.array([0.0, -0.004, 0.003]),
    ])
    tv_int, tn_int = beaded_vessel_tube(int_pts, base_r=0.0014, bead_amp=0.20, bead_step=0.012)
    add_phys({
        'id': 'intestinal-lymphatic-trunk',
        'name': 'Trunchiul limfatic intestinal',
        'english': 'Intestinal lymphatic trunk',
        'latin': 'Truncus intestinalis',
        'aliases': ['trunchiul intestinal', 'trunchiul limfatic intestinal'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'intestinal-lymphatic-trunk',
    }, tv_int, tn_int)
    trunk_members.append('intestinal-lymphatic-trunk')

    # Bilateral collector trunks + regional lymph node chains
    bilat_groups: dict[str, tuple[str, str, str, list[str], list[str]]] = {}

    def add_bilat_lymph(base_id: str, side: str, name: str, english: str, latin: str, aliases: list[str],
                        tv_b: np.ndarray, tn_b: np.ndarray, is_trunk: bool = False):
        sid = f'{base_id}-{side}'
        add_phys({
            'id': sid,
            'name': name,
            'english': english,
            'latin': latin,
            'side': 'stânga' if side == 'l' else 'dreapta',
            'aliases': aliases,
            'category': 'lymph',
            'depth': 3,
            'descriptionId': base_id,
        }, tv_b, tn_b)
        bilat_groups.setdefault(base_id, (name, english, latin, aliases, []))[4].append(sid)
        if is_trunk:
            trunk_members.append(sid)

    for s in ('l', 'r'):
        sgn = 1.0 if s == 'l' else -1.0
        pirogov = pirogov_l if s == 'l' else pirogov_r
        ijv = ijv_l if s == 'l' else ijv_r
        subv = lsv if s == 'l' else rsv

        # A) Jugular, Subclavian, Bronchomediastinal, and Lumbar trunks
        ijv_mid = ijv[(ijv[:, 1] > 1.425) & (ijv[:, 1] < 1.465)].mean(0)
        jt_pts = np.array([
            ijv_mid + np.array([sgn * 0.004, 0.012, 0.003]),
            0.5 * (ijv_mid + pirogov) + np.array([sgn * 0.004, 0.0, 0.003]),
            pirogov,
        ])
        add_bilat_lymph(
            'jugular-lymphatic-trunk', s,
            'Trunchiul limfatic jugular', 'Jugular lymphatic trunk', 'Truncus jugularis',
            ['trunchiul jugular', 'trunchiul limfatic jugular'],
            *beaded_vessel_tube(jt_pts, base_r=0.0013), is_trunk=True
        )

        sub_lat = subv[np.abs(subv[:, 0]) > np.quantile(np.abs(subv[:, 0]), 0.72)].mean(0)
        st_pts = np.array([
            sub_lat + np.array([0.0, -0.003, 0.004]),
            0.5 * (sub_lat + pirogov) + np.array([0.0, 0.002, 0.004]),
            pirogov,
        ])
        add_bilat_lymph(
            'subclavian-lymphatic-trunk', s,
            'Trunchiul limfatic subclavicular', 'Subclavian lymphatic trunk', 'Truncus subclavius',
            ['trunchiul subclavicular', 'trunchiul limfatic subclavicular'],
            *beaded_vessel_tube(st_pts, base_r=0.0013), is_trunk=True
        )

        bm_pts = np.array([
            np.array([sgn * 0.014, 1.335, 0.008]),
            np.array([sgn * 0.016, 1.375, 0.012]),
            pirogov,
        ])
        add_bilat_lymph(
            'bronchomediastinal-lymphatic-trunk', s,
            'Trunchiul limfatic bronhomediastinal', 'Bronchomediastinal lymphatic trunk', 'Truncus bronchomediastinalis',
            ['trunchiul bronhomediastinal', 'trunchiul limfatic bronhomediastinal'],
            *beaded_vessel_tube(bm_pts, base_r=0.0013), is_trunk=True
        )

        lt_pts = np.array([
            np.array([sgn * 0.014, 1.052, 0.016]),
            np.array([sgn * 0.010, 1.082, 0.015]),
            cist_c + np.array([sgn * 0.003, -0.010, 0.0]),
        ])
        add_bilat_lymph(
            'lumbar-lymphatic-trunk', s,
            'Trunchiul limfatic lombar', 'Lumbar lymphatic trunk', 'Truncus lumbalis',
            ['trunchiul lombar', 'trunchiul limfatic lombar'],
            *beaded_vessel_tube(lt_pts, base_r=0.0014), is_trunk=True
        )

        # B) Regional Lymph Node Chains
        # 1. Submandibular & submental lymph nodes (under body of mandible)
        mand = pts_of('mandible')
        mand_side = mand[(mand[:, 0] * sgn > 0.005) & (mand[:, 0] * sgn < 0.042) & (mand[:, 1] < np.quantile(mand[:, 1], 0.25))]
        add_bilat_lymph(
            'submandibular-lymph-nodes', s,
            'Ganglionii limfatici submandibulari', 'Submandibular lymph nodes', 'Nodi lymphoidei submandibulares',
            ['ganglioni submandibulari', 'ganglioni submentonieri', 'adenopatie submandibulara'],
            *node_chain_along_vessel(mand_side, n_nodes=5, offset_dir=[-0.3 * sgn, -0.85, -0.3], offset_dist=0.007, node_scale=0.85, seed=10 + (s == 'r'))
        )

        # 2. Deep & superficial cervical lymph nodes (along internal jugular vein)
        add_bilat_lymph(
            'cervical-lymph-nodes', s,
            'Ganglionii limfatici cervicali', 'Cervical lymph nodes', 'Nodi lymphoidei cervicales',
            ['ganglioni cervicali', 'ganglioni laterocervicali', 'ganglionul jugulodigastric', 'kuttner'],
            *node_chain_along_vessel(ijv, n_nodes=8, offset_dir=[sgn * 0.85, 0.0, 0.45], offset_dist=0.0065, node_scale=0.95, y_range=(1.435, 1.545), seed=20 + (s == 'r'))
        )

        # 3. Supraclavicular lymph nodes (Virchow-Troisier on left!)
        add_bilat_lymph(
            'supraclavicular-lymph-nodes', s,
            'Ganglionii limfatici supraclaviculari', 'Supraclavicular lymph nodes', 'Nodi lymphoidei supraclaviculares',
            ['ganglioni supraclaviculari', 'ganglionul virchow', 'virchow troisier', 'troisier'],
            *node_chain_along_vessel(subv, n_nodes=4, offset_dir=[0.2 * sgn, 0.90, 0.35], offset_dist=0.008, node_scale=0.90, seed=30 + (s == 'r'))
        )

        # 4. Axillary lymph nodes (5-group cluster in axillary fossa around axillary vessels)
        axa = pts_of(f'axillary-artery-{s}')
        tv_ax1, tn_ax1 = node_chain_along_vessel(axa, n_nodes=6, offset_dir=[0.1 * sgn, -0.80, 0.55], offset_dist=0.008, node_scale=1.10, seed=40 + (s == 'r'))
        tv_ax2, tn_ax2 = node_chain_along_vessel(axa, n_nodes=4, offset_dir=[-0.5 * sgn, -0.75, -0.35], offset_dist=0.013, node_scale=1.00, seed=45 + (s == 'r'))
        add_bilat_lymph(
            'axillary-lymph-nodes', s,
            'Ganglionii limfatici axilari', 'Axillary lymph nodes', 'Nodi lymphoidei axillares',
            ['ganglioni axilari', 'ganglion santinela', 'ganglionul sorgius'],
            np.concatenate([tv_ax1, tv_ax2]), np.concatenate([tn_ax1, tn_ax2])
        )

        # 5. Cubital lymph nodes & brachial lymphatic collectors
        bra = pts_of(f'brachial-artery-{s}')
        add_bilat_lymph(
            'cubital-lymph-nodes', s,
            'Ganglionii limfatici cubitali și vasele brahiale', 'Cubital lymph nodes', 'Nodi lymphoidei cubitales',
            ['ganglioni cubitali', 'ganglioni epitrohleeni', 'vase limfatice brat'],
            *node_chain_along_vessel(bra, n_nodes=5, offset_dir=[-0.75 * sgn, 0.0, 0.65], offset_dist=0.006, node_scale=0.82, y_range=(1.10, 1.32), seed=50 + (s == 'r'))
        )

        # 6. Parasternal (internal mammary) lymph nodes
        ita = pts_of(f'internal-thoracic-artery-{s}')
        add_bilat_lymph(
            'parasternal-lymph-nodes', s,
            'Ganglionii limfatici parasternali (mamari interni)', 'Parasternal lymph nodes', 'Nodi lymphoidei parasternales',
            ['ganglioni parasternali', 'ganglioni mamari interni'],
            *node_chain_along_vessel(ita, n_nodes=6, offset_dir=[sgn * 0.5, 0.0, -0.85], offset_dist=0.0045, node_scale=0.80, y_range=(1.26, 1.38), seed=60 + (s == 'r'))
        )

        # 7. Lumbar (para-aortic / paracaval) lymph nodes
        lumb_ref = aa_pts if s == 'l' else pts_of('inferior-vena-cava-abdominal-part')
        add_bilat_lymph(
            'lumbar-lymph-nodes', s,
            'Ganglionii limfatici lombari (paraaortici / paracavi)', 'Lumbar lymph nodes', 'Nodi lymphoidei lumbales',
            ['ganglioni lombari', 'ganglioni paraaortici', 'ganglioni lomboaortici', 'ganglioni paracavi'],
            *node_chain_along_vessel(lumb_ref, n_nodes=7, offset_dir=[sgn * 0.85, 0.0, 0.50], offset_dist=0.009, node_scale=1.05, y_range=(1.03, 1.15), seed=70 + (s == 'r'))
        )

        # 8. Iliac lymph nodes (common + external iliac chain)
        il_pts = np.concatenate([pts_of(f'common-iliac-artery-{s}'), pts_of(f'external-iliac-artery-{s}')], axis=0)
        add_bilat_lymph(
            'iliac-lymph-nodes', s,
            'Ganglionii limfatici iliaci', 'Iliac lymph nodes', 'Nodi lymphoidei iliaci',
            ['ganglioni iliaci', 'ganglioni pelvieni'],
            *node_chain_along_vessel(il_pts, n_nodes=7, offset_dir=[sgn * 0.65, 0.25, 0.70], offset_dist=0.0075, node_scale=1.00, seed=80 + (s == 'r'))
        )

        # 9. Inguinal lymph nodes (superficial & deep Cloquet in Scarpa's femoral triangle + thigh collectors)
        fema = pts_of(f'femoral-artery-{s}')
        tv_ig1, tn_ig1 = node_chain_along_vessel(fema, n_nodes=6, offset_dir=[-0.45 * sgn, 0.10, 0.88], offset_dist=0.009, node_scale=1.08, y_range=(0.74, 0.89), seed=90 + (s == 'r'))
        # Horizontal subinguinal limb of the 'T'
        top_fem = fema[fema[:, 1] > np.quantile(fema[:, 1], 0.88)].mean(0)
        horiz_pts = np.column_stack([
            np.linspace(top_fem[0] - sgn * 0.018, top_fem[0] + sgn * 0.032, 16),
            np.linspace(top_fem[1] - 0.010, top_fem[1] + 0.014, 16),
            np.full(16, top_fem[2] + 0.008),
        ])
        tv_ig2, tn_ig2 = node_chain_along_vessel(horiz_pts, n_nodes=4, offset_dir=[0.0, 0.0, 1.0], offset_dist=0.002, node_scale=0.95, seed=95 + (s == 'r'))
        add_bilat_lymph(
            'inguinal-lymph-nodes', s,
            'Ganglionii limfatici inghinali', 'Inguinal lymph nodes', 'Nodi lymphoidei inguinales',
            ['ganglioni inghinali', 'ganglionul cloquet', 'rosenmuller', 'adenopatie inghinala'],
            np.concatenate([tv_ig1, tv_ig2]), np.concatenate([tn_ig1, tn_ig2])
        )

        # 10. Popliteal lymph nodes (in popliteal fossa)
        popa = pts_of(f'popliteal-artery-{s}')
        add_bilat_lymph(
            'popliteal-lymph-nodes', s,
            'Ganglionii limfatici poplitei', 'Popliteal lymph nodes', 'Nodi lymphoidei poplitei',
            ['ganglioni poplitei'],
            *node_chain_along_vessel(popa, n_nodes=5, offset_dir=[0.2 * sgn, 0.0, -0.98], offset_dist=0.0065, node_scale=0.88, y_range=(0.41, 0.51), seed=100 + (s == 'r'))
        )

    # Midline mediastinal & mesenteric node groups
    trach = pts_of('trachea')
    carina_y = trach[:, 1].min()
    tb_pts = np.vstack([
        trach[trach[:, 1] < carina_y + 0.065],
        np.column_stack([np.linspace(-0.028, 0.028, 14), np.full(14, carina_y - 0.006), np.full(14, trach[:, 2].mean())]),
    ])
    tv_tb, tn_tb = node_chain_along_vessel(tb_pts, n_nodes=9, offset_dir=[0.0, -0.2, 0.98], offset_dist=0.007, node_scale=0.95, seed=110)
    add_phys({
        'id': 'tracheobronchial-lymph-nodes',
        'name': 'Ganglionii limfatici traheobronșici și mediastinali',
        'english': 'Tracheobronchial lymph nodes',
        'latin': 'Nodi lymphoidei tracheobronchiales',
        'aliases': ['ganglioni traheobronsici', 'ganglioni mediastinali', 'ganglioni hilari', 'ganglioni paratraheali'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'tracheobronchial-lymph-nodes',
    }, tv_tb, tn_tb)

    mes_pts = np.concatenate([pts_of('coeliac-trunk'), pts_of('superior-mesenteric-artery'), pts_of('inferior-mesenteric-artery')], axis=0)
    tv_cm, tn_cm = node_chain_along_vessel(mes_pts, n_nodes=10, offset_dir=[0.15, 0.0, 0.98], offset_dist=0.008, node_scale=0.95, seed=120)
    add_phys({
        'id': 'celiac-and-mesenteric-lymph-nodes',
        'name': 'Ganglionii limfatici celiaci și mezenterici',
        'english': 'Celiac and mesenteric lymph nodes',
        'latin': 'Nodi lymphoidei coeliaci et mesenterici',
        'aliases': ['ganglioni mezenterici', 'ganglioni celiaci', 'ganglioni abdominali'],
        'category': 'lymph',
        'depth': 3,
        'descriptionId': 'celiac-and-mesenteric-lymph-nodes',
    }, tv_cm, tn_cm)

    for base_id, (nm, eng, lat, al, mems) in bilat_groups.items():
        new_groups.append({
            'id': base_id,
            'name': nm,
            'english': eng,
            'latin': lat,
            'aliases': al,
            'category': 'lymph',
            'depth': 3,
            'start': 0, 'count': 0,
            'members': mems,
            'descriptionId': base_id,
            'source': 'Modelat',
            'sourceObject': 'modelat:' + base_id,
        })

    new_groups.append({
        'id': 'lymphatic-system-trunks',
        'name': 'Trunchiurile și colectoarele limfatice mari',
        'english': 'Lymphatic trunks and ducts',
        'latin': 'Trunci et ductus lymphatici',
        'aliases': ['vase limfatice', 'colectoare limfatice', 'trunchiuri limfatice'],
        'category': 'lymph',
        'depth': 3,
        'start': 0, 'count': 0,
        'members': trunk_members,
        'descriptionId': 'lymphatic-system-trunks',
        'source': 'Modelat',
        'sourceObject': 'modelat:lymphatic-system-trunks',
    })

    # CRITICAL: update start=cursor on ALL count=0 groups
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

    for k, v in LYMPH_DESCRIPTIONS.items():
        desc['items'][k] = v
    for r in new_phys + new_groups:
        did = r.get('descriptionId') or r['id']
        if did in desc['items']:
            desc['byEnglish'][r['english']] = desc['items'][did]
    desc_path.write_text(json.dumps(desc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf8')

    added_tris = sum(r['count'] for r in new_phys) // 3
    print(f'Added {len(new_phys)} physical lymphatic structures + {len(new_groups)} groups '
          f'({added_tris:,} triangles; total male structures={len(catalog["structures"])})')


if __name__ == '__main__':
    main()
