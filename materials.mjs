// Original procedural tissue materials for the atlas (no textures, no external assets).
// Every structure gets: a display colour (sRGB hex), a material kind and a few shading
// parameters. The GLSL below turns them into ivory porous bone, striated muscle, glossy
// vessels, wet organs, soft skin... all computed per pixel from object-space position.

export const KIND = {
  organ: 0, bone: 1, muscle: 2, tendon: 3, vessel: 4, nerve: 5, fibrous: 6, skin: 7,
  brain: 8, tooth: 9, lymph: 10, fat: 11, glass: 12,
  // pelvic organs
  serosa: 13, rugae: 14, detrusor: 15, ovary: 16, erectile: 17, gland: 18,
};

// kind -> [roughness, specular, wrap/subsurface, pattern strength]
const KIND_PARAMS = {
  [KIND.organ]:   [.36, .75, .45, .55],
  [KIND.bone]:    [.62, .45, .30, 1.0],
  [KIND.muscle]:  [.58, .42, .50, 1.0],
  [KIND.tendon]:  [.30, .85, .25, .70],
  [KIND.vessel]:  [.26, .90, .35, .35],
  [KIND.nerve]:   [.40, .65, .30, .80],
  [KIND.fibrous]: [.30, .85, .30, .65],
  [KIND.skin]:    [.58, .32, .60, .45],
  [KIND.brain]:   [.48, .55, .40, .55],
  [KIND.tooth]:   [.20, 1.0, .25, .30],
  [KIND.lymph]:   [.34, .80, .45, .50],
  [KIND.fat]:     [.34, .80, .50, .90],
  [KIND.glass]:   [.10, 1.0, .20, .00],
  [KIND.serosa]:  [.22, .95, .45, .55],
  [KIND.rugae]:   [.34, .80, .45, .32],
  [KIND.detrusor]: [.40, .66, .42, .6],
  [KIND.ovary]:   [.42, .58, .58, .85],
  [KIND.erectile]: [.30, .85, .40, .85],
  [KIND.gland]:   [.38, .70, .50, 1.0],
};

// ordered keyword rules for organs (english name, lower case)
const ORGAN_RULES = [
  // female pelvis (modelled parts): specific names first
  [/corpus luteum/, '#e7ad45', KIND.gland],
  [/greater vestibular gland|bartholin/, '#e2bf72', KIND.gland],
  [/bulb of vestibule/, '#cc8590', KIND.erectile],
  [/crus of clitoris|body of clitoris/, '#b4606d', KIND.erectile],
  [/glans of clitoris/, '#c47a8a', KIND.erectile],
  [/prepuce of clitoris|labium minus/, '#c27377', KIND.organ],
  [/labium majus/, '#d8a08f', KIND.skin],
  [/vaginal orifice|hymen/, '#d48b93', KIND.organ],
  [/external urethral orifice/, '#c06f7b', KIND.organ],
  [/vestibule of vagina/, '#e3a3a3', KIND.organ],
  [/(^|[^a-z])vaginal part of cervix|external cervical os|external os/, '#d9838c', KIND.serosa],
  [/^vagina$|vaginal wall|fornix/, '#d98a92', KIND.organ],
  [/fimbri|abdominal ostium/, '#e8868d', KIND.organ],
  [/uterine tube|fallopian|ampulla of|isthmus of uterine|infundibulum/, '#e59d97', KIND.serosa],
  [/ovary/, '#f4e6d4', KIND.ovary],
  [/uterus|cervix|uteri/, '#df958f', KIND.serosa],
  [/umbilical ligament|urachus/, '#e8d8cf', KIND.fibrous],
  [/trigone|ureteral orifice/, '#e2a596', KIND.organ],
  [/urinary bladder|detrusor/, '#c68f78', KIND.detrusor],
  [/female urethra|urethra/, '#d99b8e', KIND.organ],
  [/anal canal|anus/, '#c9777a', KIND.organ],
  [/valve|cusp|chordae/, '#eadbc4', KIND.tendon],
  [/pulmonary trunk|pulmonary arter/, '#4c6fc4', KIND.vessel],
  [/pulmonary vein/, '#c8343a', KIND.vessel],
  [/celiac trunk|aort|brachiocephalic trunk|arter/, '#c92a30', KIND.vessel],
  [/vena cava|vein/, '#3a63c4', KIND.vessel],
  [/gallbladder|cystic duct|bile|biliary|common hepatic duct|hepatic duct/, '#5a8f4c', KIND.organ],
  [/liver|hepat|porta hepatis|caudate lobe|quadrate lobe/, '#7d3027', KIND.organ],
  [/trachea|bronch(?!opulmonary)|tracheobronchial|larynx|epiglott|thyroid cartilage|cricoid/, '#dbe1e3', KIND.fibrous],
  [/lung|bronchopulmonary|lingula|pulmonary/, '#e6a3a6', KIND.organ],
  [/suprarenal|adrenal/, '#d8a552', KIND.organ],
  [/renal pelvis|calyx/, '#e6c49a', KIND.organ],
  [/ureter/, '#ead6bd', KIND.organ],
  [/kidney|renal|nephr|hilum of kidney|papilla|pyramid/, '#8e302c', KIND.organ],
  [/urinary bladder|bladder|urethra|trigone/, '#dfa294', KIND.organ],
  [/heart|cardiac|atrium|ventricle|auricle|myocard/, '#9e3a36', KIND.muscle],
  [/spleen|splenic(?! flexure)/, '#7a2f45', KIND.organ],
  [/pancrea/, '#e0b47e', KIND.organ],
  [/oesophag|esophag/, '#cf857c', KIND.organ],
  [/stomach|gastric|pylor|fundus of stomach|cardia/, '#d4847f', KIND.organ],
  [/duoden|jejun|ileum|intestin|caecum|cecum|appendix|epiploic|appendage/, '#e2a08e', KIND.organ],
  [/colon|rect|sigmoid|flexure|anal|anus/, '#d58f7f', KIND.organ],
  [/omentum|mesenter|meso/, '#e7c690', KIND.fat],
  [/tongue/, '#c8646a', KIND.muscle],
  [/gingiva|gum|mouth|palate|uvula|tonsil|pharyn|nasal|lip\b/, '#d68783', KIND.organ],
  [/parathyroid/, '#c08a58', KIND.organ],
  [/thyroid/, '#a3454a', KIND.organ],
  [/thymus/, '#e3c3ab', KIND.organ],
  [/tonsil/, '#cf7f7c', KIND.organ],
  [/hypophysis|pituitary|pineal/, '#c88d86', KIND.organ],
  [/areola|nipple/, '#b47160', KIND.skin],
  [/mammary|lactiferous|breast/, '#efc6a2', KIND.fat],
  [/cornea|lens|humor|vitreous/, '#dbe7ee', KIND.glass],
  [/iris|pupil/, '#557a8e', KIND.organ],
  [/choroid|retina|macula|fovea|optic disc/, '#a4524a', KIND.organ],
  [/sclera|eye|eyeball|bulb/, '#f1eee6', KIND.tooth],
  [/conjunctiv|eyelid|palpebral|tarsal/, '#dea08f', KIND.skin],
  [/ovary|ovarian/, '#e7c0ae', KIND.organ],
  [/fimbri|uterine tube|salpin|infundibulum|ampulla|isthmus|ostium/, '#e29d93', KIND.organ],
  [/uter|cervix|myometr|endometr|fundus of uterus/, '#d78a88', KIND.organ],
  [/vagin|vulv|labi|clitor|vestibul|hymen|bulb of vestibule/, '#d48c95', KIND.organ],
  [/testis|testicle/, '#e7c9b8', KIND.organ],
  [/epididym|ductus deferens|vas deferens|ejaculatory|seminal/, '#e3cfb6', KIND.organ],
  [/prostat/, '#c78a79', KIND.organ],
  [/penis|corpus cavernosum|corpus spongiosum|glans|scrot/, '#d09a8b', KIND.organ],
  [/parotid|submandibular|sublingual|lacrimal|gland/, '#d7a07d', KIND.organ],
  [/dura\b|dura mater|arachnoid|menin|spinal cord|cauda equina|filum/, '#ece0c6', KIND.nerve],
];

const BRAIN_RULES = [
  [/white matter|corpus callosum|capsule|tract|fornix|commissure|radiation|corona|peduncle|fasciculus|lemniscus/, '#ede4da'],
  [/nucle|thalam|putamen|pallid|caudate|amygdal|claustrum|subthalam|substantia|geniculate|hypothal|hth|mammillary|red nucleus|olive/, '#b89290'],
  [/ventricle|plexus|aqueduct/, '#c6a0b4'],
  [/cerebell|vermis|flocculus|lobule|culmen|declive|folium|tuber|pyramis|uvula|nodulus|tonsil/, '#d6aa9e'],
];

const EYE = /retina|fovea|macula|optic disc|choroid|sclera|conjunctiv|eyelid|palpebral|iris|pupil|lens|humor|cornea|ciliary|ora serrata|eye/;
// rules that win from the name even inside another organ's source mesh group
const NAME_FIRST = /valve|pulmonary|celiac|aort|vein|suprarenal|gallbladder|trachea|renal pelvis|valve|parathyroid|areola|cornea|iris|choroid|sclera|conjunctiv|corpus luteum|gland|clitoris|bulb of vestibule|cervix|vagina|fimbri|ostium|ovary|trigone|ureteral|umbilical ligament|urethra/;
function organRule(name, source) {
  const byName = ORGAN_RULES.find(([rule]) => rule.test(name));
  if (!source) return byName;
  const cleaned = String(source).toLowerCase().replace(/^(vh|3d-vh|sbu|nih)[-_]f[-_]/, '').replace(/[-_]/g, ' ').replace(/ [lr]$/, '');
  const bySource = ORGAN_RULES.find(([rule]) => rule.test(cleaned));
  if (byName && (NAME_FIRST.test(byName[0].source) || !bySource)) return byName;
  return bySource || byName;
}

function hex(color) { return color.toLowerCase(); }

// skeletal muscle: warm orange-red belly (the tendinous parts are whitened in the shader)
const MUSCLE_COLOR = '#bf5e46';

/** Display colour + shading parameters for one catalog structure. */
export function materialFor(structure, fallbackColor = '#c8a8a0') {
  const category = structure.category;
  const name = String(structure.english || structure.name || '').toLowerCase();
  const system = structure.system;
  let color = fallbackColor;
  let kind = KIND.organ;
  if (category === 'bone' || ((category === 'organ' || category === 'joint') && system === 'skeletal')) {
    color = '#e2d2b4'; kind = KIND.bone;
  } else if (category === 'tooth') {
    color = '#efe5cb'; kind = KIND.tooth;
  } else if (category === 'muscle') {
    if (/tendon|aponeuros|retinacul|tendinous|central tendon|iliotibial tract/.test(name)) { color = '#e4dccd'; kind = KIND.tendon; }
    else if (/heart|cardiac|myocard/.test(name)) { color = '#9e3a36'; kind = KIND.muscle; }
    else { color = MUSCLE_COLOR; kind = KIND.muscle; }
  } else if (category === 'vessel') {
    const vein = structure.subtype === 'vein' || system === 'venous';
    color = vein ? '#3a63c4' : '#d1282f'; kind = KIND.vessel;
    if (/pulmonary arter|pulmonary trunk/.test(name)) color = '#4c6fc4';
    else if (/pulmonary vein/.test(name)) color = '#c8343a';
  } else if (category === 'nerve') {
    color = '#f0c846'; kind = KIND.nerve;
    if (system === 'nervous' && /cord|dura/.test(name)) color = '#ece0c6';
  } else if (category === 'lymph' || (category === 'organ' && system === 'lymphatic')) {
    const rule = organRule(name, structure.sourceOrgan);
    if (rule && /spleen|thymus|tonsil/.test(rule[0].source)) { color = rule[1]; kind = rule[2]; }
    else { color = /vessel|duct|trunk|cisterna/.test(name) ? '#8fcf7c' : '#79c06a'; kind = KIND.lymph; }
  } else if (category === 'ligament') {
    color = '#d3dfe1'; kind = KIND.fibrous;
    // ligaments of the uterus and ovary: white-pink peritoneal cords
    if (/round ligament of uterus|ovarian ligament|suspensory ligament of ovary|umbilical ligament/.test(name)) color = '#e7cfc6';
  } else if (category === 'joint') {
    color = /disc|menisc|labrum/.test(name) ? '#cbd9df' : '#bfcde0'; kind = KIND.fibrous;
  } else if (category === 'cartilage') {
    color = /nucleus pulposus/.test(name) ? '#e3dccb' : '#bcd5dc'; kind = KIND.fibrous;
  } else if (category === 'skin') {
    color = '#d3a48e'; kind = KIND.skin;
  } else if (category === 'adipose') {
    color = '#eecd76'; kind = KIND.fat;
  } else if (category === 'brain' || (category === 'organ' && system === 'nervous' && !EYE.test(name))) {
    color = '#d9b4ac'; kind = KIND.brain;
    for (const [rule, c] of BRAIN_RULES) if (rule.test(name)) { color = c; break; }
    if (/dura\b|dura mater|spinal cord|cauda equina/.test(name)) { color = '#ece0c6'; kind = KIND.nerve; }
  } else if (category === 'organ') {
    color = '#cf8f8a'; kind = KIND.organ;
    const rule = organRule(name, structure.sourceOrgan);
    if (rule) { color = rule[1]; kind = rule[2]; }
    if (system === 'respiratory' && kind === KIND.organ && color === '#cf8f8a') color = '#e6a3a6';
  }
  const [roughness, specular, wrap, pattern] = KIND_PARAMS[kind];
  return { color: hex(color), kind, roughness, specular, wrap, pattern };
}

/** Kinds whose surface pattern follows the structure's long axis. */
export const AXIAL_KINDS = new Set([KIND.muscle, KIND.tendon, KIND.nerve, KIND.fibrous, KIND.vessel, KIND.rugae, KIND.detrusor]);

/**
 * Principal (longest) axis of a vertex range via covariance + power iteration.
 * Soup vertices are fine: duplicates only weight the estimate.
 */
export function principalAxis(positions, start, count) {
  const step = Math.max(1, Math.floor(count / 6000));
  let n = 0, mx = 0, my = 0, mz = 0;
  for (let v = start; v < start + count; v += step) {
    const i = v * 3; mx += positions[i]; my += positions[i + 1]; mz += positions[i + 2]; n++;
  }
  if (!n) return { axis: [0, 1, 0], center: [0, 0, 0], radius: .01 };
  mx /= n; my /= n; mz /= n;
  let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
  for (let v = start; v < start + count; v += step) {
    const i = v * 3;
    const x = positions[i] - mx, y = positions[i + 1] - my, z = positions[i + 2] - mz;
    xx += x * x; xy += x * y; xz += x * z; yy += y * y; yz += y * z; zz += z * z;
  }
  let a = [0.3, 0.9, 0.2];
  for (let k = 0; k < 24; k++) {
    const b = [xx * a[0] + xy * a[1] + xz * a[2], xy * a[0] + yy * a[1] + yz * a[2], xz * a[0] + yz * a[1] + zz * a[2]];
    const l = Math.hypot(b[0], b[1], b[2]) || 1;
    a = [b[0] / l, b[1] / l, b[2] / l];
  }
  let radius = 0;
  for (let v = start; v < start + count; v += step) {
    const i = v * 3;
    const x = positions[i] - mx, y = positions[i + 1] - my, z = positions[i + 2] - mz;
    const along = x * a[0] + y * a[1] + z * a[2];
    radius += Math.sqrt(Math.max(0, x * x + y * y + z * z - along * along));
  }
  return { axis: a, center: [mx, my, mz], radius: Math.max(radius / n, .001) };
}


// ---------------------------------------------------------------------------------------
// Fibre field of a muscle: which way its fibres run and where it is tendinous.

/** Eigenvectors of a symmetric 3x3 matrix (Jacobi), sorted by decreasing eigenvalue. */
function eigenSym3(m) {
  const a = [[m[0], m[1], m[2]], [m[1], m[3], m[4]], [m[2], m[4], m[5]]];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 12; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-18) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), sn = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - sn * akq; a[k][q] = sn * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - sn * aqk; a[q][k] = sn * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - sn * vkq; v[k][q] = sn * vkp + c * vkq;
      }
    }
  }
  return [0, 1, 2].map((i) => ({ value: a[i][i], vector: [v[0][i], v[1][i], v[2][i]] })).sort((x, y) => y.value - x.value);
}

const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit3 = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const smooth = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
const BINS = 16;
// broad sheets whose longest direction is not their fibre direction
// (directions are given for the left side of the body, +x = lateral; mirrored on the right)
const FIBRE_AXIS = [
  [/frontalis|occipitalis|procerus/, [0, 1, 0]],
  [/transverse part of trapezius|quadratus femoris/, [1, 0, 0]],
  [/gluteus maximus/, [.75, -.65, 0]],
  [/rhomboid/, [.8, -.6, 0]],
  [/serratus posterior superior/, [.8, -.6, 0]],
  [/serratus posterior inferior/, [.8, .6, 0]],
  [/bucinator|buccinator/, [0, 0, 1]],
  [/mylohyoid/, [1, -.25, 0]],
];
// fans: direction from the muscle towards the point its fibres converge on, and how far beyond the
// narrow end that point lies (as a fraction of the muscle's extent in that direction)
const FIBRE_FAN = [
  [/temporalis/, [0, -1, .2], .22],
  [/platysma/, [-.3, 1, 0], .9],
  [/pectoralis major/, [1, .12, 0], .3],
  [/pectoralis minor/, [.5, .85, 0], .2],
  [/latissimus dorsi/, [.75, .65, .05], .25],
  [/descending part of trapezius/, [.9, -.4, 0], .5],
  [/ascending part of trapezius/, [.7, .7, 0], .35],
  [/gluteus (medius|minimus)/, [.45, -.9, 0], .2],
  [/infraspinatus|subscapularis/, [1, .25, 0], .25],
  [/iliacus/, [0, -1, .3], .3],
  [/adductor (longus|brevis|magnus)|pectineus/, [-.5, .85, 0], .3],
];

// muscles whose ends are not whitened (sphincters, sheets inserting into skin or raphes, multi-part groups)
const NO_TENDON = /orbicularis|sphincter|papillary|ciliary|pupillae|constrictor|coccygeus|puborectalis|pubo-analis|mylohyoid|bucinator|platysma|intercostal|abdominal oblique|transvers|uvulae|stapedius|arytenoid|cricothyroid|thyro-|vocalis|glossus|muscle of tongue|perineal|bulbospongiosus|ischiocavernosus|cremaster|rotatores|interspinales|intertransversarii|levatores|multifidus|interossei|lumbrical|diaphragm|frontalis|occipitalis|auricularis|procerus|nasalis|mentalis|risorius|corrugator|depressor|levator (labii|anguli|nasolabialis|palpebrae|veli)|tensor veli|pterygoid|masseter|rect(us|i) (muscle|inferior|superior|medial|lateral)|oblique muscle$|^(inferior|superior|medial|lateral) (rectus|oblique)/;

/**
 * Triangles of a structure, reduced to centroid + area vector (at most ~6000 samples).
 * The area vector (half the cross product) points along the outward face normal.
 */
function sampleTriangles(positions, start, count) {
  const tris = Math.floor(count / 3);
  const step = Math.max(1, Math.floor(tris / 6000));
  const n = Math.ceil(tris / step);
  const c = new Float32Array(n * 3), av = new Float32Array(n * 3);
  let k = 0;
  for (let t = 0; t < tris; t += step, k++) {
    const i = (start + t * 3) * 3;
    const ax = positions[i], ay = positions[i + 1], az = positions[i + 2];
    const bx = positions[i + 3] - ax, by = positions[i + 4] - ay, bz = positions[i + 5] - az;
    const cx = positions[i + 6] - ax, cy = positions[i + 7] - ay, cz = positions[i + 8] - az;
    c[k * 3] = ax + (bx + cx) / 3; c[k * 3 + 1] = ay + (by + cy) / 3; c[k * 3 + 2] = az + (bz + cz) / 3;
    av[k * 3] = (by * cz - bz * cy) * .5; av[k * 3 + 1] = (bz * cx - bx * cz) * .5; av[k * 3 + 2] = (bx * cy - by * cx) * .5;
  }
  return { n: k, c, av };
}

/** Cross-section along an axis: per bin the area-weighted centroid, lateral spread and enclosed area. */
function axisProfile(sample, center, axis) {
  const { n, c, av } = sample;
  const proj = new Float32Array(n);
  for (let k = 0; k < n; k++) proj[k] = (c[k * 3] - center[0]) * axis[0] + (c[k * 3 + 1] - center[1]) * axis[1] + (c[k * 3 + 2] - center[2]) * axis[2];
  const sorted = Float32Array.from(proj).sort();
  const lo = sorted[Math.floor(n * .01)], hi = sorted[Math.min(n - 1, Math.ceil(n * .99))];
  const len = Math.max(hi - lo, 1e-6);
  const weight = new Float64Array(BINS), cen = new Float64Array(BINS * 3), spread = new Float64Array(BINS), volume = new Float64Array(BINS);
  const bin = new Int8Array(n), area = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const b = Math.min(BINS - 1, Math.max(0, Math.floor((proj[k] - lo) / len * BINS)));
    const a = Math.hypot(av[k * 3], av[k * 3 + 1], av[k * 3 + 2]);
    bin[k] = b; area[k] = a; weight[b] += a;
    for (let j = 0; j < 3; j++) cen[b * 3 + j] += c[k * 3 + j] * a;
  }
  for (let b = 0; b < BINS; b++) if (weight[b] > 0) for (let j = 0; j < 3; j++) cen[b * 3 + j] /= weight[b];
  for (let k = 0; k < n; k++) {
    const b = bin[k];
    const r = [c[k * 3] - cen[b * 3], c[k * 3 + 1] - cen[b * 3 + 1], c[k * 3 + 2] - cen[b * 3 + 2]];
    const along = dot3(r, axis);
    const rp = [r[0] - along * axis[0], r[1] - along * axis[1], r[2] - along * axis[2]];
    spread[b] += dot3(rp, rp) * area[k];
    // divergence theorem in the cross-section plane: area = ½ ∮ r·n dl
    volume[b] += .5 * (rp[0] * av[k * 3] + rp[1] * av[k * 3 + 1] + rp[2] * av[k * 3 + 2]);
  }
  const width = Array.from(spread, (v, b) => (weight[b] > 0 ? Math.sqrt(v / weight[b]) : 0));
  return { lo, hi, len, weight, cen, width, volume };
}

/** Does the lateral spread grow steadily from one end to the other (a fan)? */
function taper(profile) {
  const xs = [], ys = [];
  for (let b = 0; b < BINS; b++) if (profile.weight[b] > 0) { xs.push(b + .5); ys.push(profile.width[b]); }
  if (xs.length < 6) return null;
  const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < xs.length; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; syy += (ys[i] - my) ** 2; }
  if (syy < 1e-12) return null;
  const slope = sxy / sxx, r2 = sxy * sxy / (sxx * syy);
  const atLo = my + slope * (xs[0] - mx), atHi = my + slope * (xs[xs.length - 1] - mx);
  const narrow = Math.min(atLo, atHi), wide = Math.max(atLo, atHi);
  const ratio = narrow <= 0 ? 9 : Math.min(9, wide / narrow);
  // bin coordinate where the fitted width reaches zero
  const zero = mx - my / slope;
  return { r2, ratio, narrowAtLo: slope > 0, zero, first: xs[0], last: xs[xs.length - 1] };
}

/**
 * Fibre field of one muscle. mode 0: parallel to `axis`; 1: radiating from `aux` (fan);
 * 2: winding around `axis` through `center` at a pitch (obliques, intercostals); 3: closed ring (sphincters).
 * `profile`: 16 samples of "how tendinous" along the axis between lo and hi; tips: whitened lengths at both ends.
 */
export function fibreField(positions, start, count, structure) {
  const name = String(structure.english || structure.name || '').toLowerCase();
  const isMuscle = structure.category === 'muscle';
  const sample = sampleTriangles(positions, start, count);
  const field = { mode: 0, axis: [0, 1, 0], center: [0, 0, 0], radius: .01, aux: [0, 0, 0], ext: [0, 0, 0, 0], thin: [0, 0, 1], squeeze: 1, profile: new Float32Array(BINS) };
  if (sample.n < 4) return field;
  const { n, c, av } = sample;
  let total = 0; const center = [0, 0, 0]; const areaSum = [0, 0, 0];
  for (let k = 0; k < n; k++) {
    const a = Math.hypot(av[k * 3], av[k * 3 + 1], av[k * 3 + 2]);
    total += a;
    for (let j = 0; j < 3; j++) { center[j] += c[k * 3 + j] * a; areaSum[j] += av[k * 3 + j]; }
  }
  if (!(total > 0)) return field;
  for (let j = 0; j < 3; j++) center[j] /= total;
  const cov = [0, 0, 0, 0, 0, 0];
  for (let k = 0; k < n; k++) {
    const a = Math.hypot(av[k * 3], av[k * 3 + 1], av[k * 3 + 2]);
    const x = c[k * 3] - center[0], y = c[k * 3 + 1] - center[1], z = c[k * 3 + 2] - center[2];
    cov[0] += a * x * x; cov[1] += a * x * y; cov[2] += a * x * z; cov[3] += a * y * y; cov[4] += a * y * z; cov[5] += a * z * z;
  }
  const eig = eigenSym3(cov.map((v) => v / total));
  field.center = center;
  field.axis = unit3(eig[0].vector);
  const meanRadius = (axis, origin) => {
    let sum = 0;
    for (let k = 0; k < n; k++) {
      const d = [c[k * 3] - origin[0], c[k * 3 + 1] - origin[1], c[k * 3 + 2] - origin[2]];
      const along = dot3(d, axis);
      sum += Math.sqrt(Math.max(0, dot3(d, d) - along * along)) * Math.hypot(av[k * 3], av[k * 3 + 1], av[k * 3 + 2]);
    }
    return Math.max(sum / total, .001);
  };
  field.radius = meanRadius(field.axis, center);
  // thinnest direction of the muscle, made perpendicular to the fibre axis
  const setThin = () => {
    const e3 = eig[2].vector, along = dot3(e3, field.axis);
    let t = [e3[0] - along * field.axis[0], e3[1] - along * field.axis[1], e3[2] - along * field.axis[2]];
    if (Math.hypot(...t) < .2) { const e2 = eig[1].vector, al = dot3(e2, field.axis); t = [e2[0] - al * field.axis[0], e2[1] - al * field.axis[1], e2[2] - al * field.axis[2]]; }
    field.thin = unit3(t);
  };
  setThin();

  // --- fibres that wind around an axis ---
  const wind = (axis, origin, pitchDeg, ring) => {
    const d = [center[0] - origin[0], center[1] - origin[1], center[2] - origin[2]];
    const along = dot3(d, axis);
    let u = [d[0] - along * axis[0], d[1] - along * axis[1], d[2] - along * axis[2]];
    if (Math.hypot(...u) < 1e-4) u = Math.abs(axis[1]) < .9 ? [axis[2], 0, -axis[0]] : [0, axis[2], -axis[1]];
    u = unit3(u);
    const w = [axis[1] * u[2] - axis[2] * u[1], axis[2] * u[0] - axis[0] * u[2], axis[0] * u[1] - axis[1] * u[0]];
    // the pitch is given for an arc coordinate that grows towards anterior
    const pitch = (w[2] < 0 ? -pitchDeg : pitchDeg) * Math.PI / 180;
    field.mode = ring ? 3 : 2;
    field.axis = axis; field.center = origin; field.aux = u;
    field.radius = meanRadius(axis, origin);
    field.ext = [Math.cos(pitch), Math.sin(pitch), 0, 0];
    return field;
  };
  const bounds = structure.bounds;
  const trunkAxis = () => [0, center[1], bounds ? (bounds.min[2] + bounds.max[2]) / 2 : center[2]];
  if (/orbicularis|sphincter/.test(name)) {
    // a flat ring turns around its thinnest direction, a sleeve (sphincter) around its longest
    const sleeve = /sphincter/.test(name) && eig[0].value > eig[1].value * 3.5;
    wind(unit3(eig[sleeve ? 0 : 2].vector), center, 0, true);
    if (!sleeve) {
      // oval ring (mouth, eyelids): squeeze the long direction so the fibres follow the oval
      field.thin = unit3(eig[0].vector);
      field.squeeze = Math.min(1, Math.max(.35, Math.sqrt(eig[1].value / eig[0].value)));
    }
    return field;
  }
  if (isMuscle && /external intercostal|external abdominal oblique/.test(name)) return wind([0, 1, 0], trunkAxis(), /intercostal/.test(name) ? -58 : -42, false);
  if (isMuscle && /(internal|innermost) intercostal|internal abdominal oblique/.test(name)) return wind([0, 1, 0], trunkAxis(), /intercostal/.test(name) ? 58 : 42, false);
  if (isMuscle && /transversus abdominis|transversus thoracis|pharyngeal constrictor/.test(name)) return wind([0, 1, 0], trunkAxis(), 0, false);

  if (isMuscle && /serratus anterior/.test(name)) return wind([0, 1, 0], trunkAxis(), -22, false);

  // --- fan or parallel ---
  const lateral = center[0] < 0 ? -1 : 1;
  const fixed = isMuscle && FIBRE_AXIS.find(([rule]) => rule.test(name));
  if (fixed) {
    // known fibre direction of a broad sheet, laid into the sheet
    const e3 = eig[2].vector, v = [fixed[1][0] * lateral, fixed[1][1], fixed[1][2]], off = dot3(v, e3);
    field.axis = unit3([v[0] - off * e3[0], v[1] - off * e3[1], v[2] - off * e3[2]]);
    field.radius = meanRadius(field.axis, center);
    setThin();
  }
  let profile = axisProfile(sample, center, field.axis);
  if (isMuscle && /diaphragm/.test(name) && bounds) {
    // fibres run from the central tendon (top of the dome) down to the ribs and spine
    field.mode = 1; field.axis = [0, -1, 0];
    field.aux = [center[0], bounds.max[1] + .01, center[2]];
    field.radius = Math.max(.02, field.aux[1] - center[1]);
    profile = axisProfile(sample, center, field.axis);
    field.ext = [profile.lo, profile.hi, profile.len * .2, 0];
    field.thin = [0, 0, 1];
    return field;
  }
  const fan = isMuscle && !fixed && FIBRE_FAN.find(([rule]) => rule.test(name));
  if (fan) {
    // known fan: the focus lies beyond the end of the muscle that points along the given direction
    const v = unit3([fan[1][0] * lateral, fan[1][1], fan[1][2]]);
    const proj = new Float32Array(n);
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < n; k++) {
      proj[k] = (c[k * 3] - center[0]) * v[0] + (c[k * 3 + 1] - center[1]) * v[1] + (c[k * 3 + 2] - center[2]) * v[2];
      lo = Math.min(lo, proj[k]); hi = Math.max(hi, proj[k]);
    }
    const span = hi - lo, tip = [0, 0, 0];
    let weight = 0;
    for (let k = 0; k < n; k++) {
      if (proj[k] < hi - span * .08) continue;
      const a = Math.hypot(av[k * 3], av[k * 3 + 1], av[k * 3 + 2]);
      weight += a;
      for (let j = 0; j < 3; j++) tip[j] += c[k * 3 + j] * a;
    }
    const focus = tip.map((value, j) => value / weight + v[j] * span * fan[2]);
    field.mode = 1;
    field.aux = focus;
    field.axis = unit3([center[0] - focus[0], center[1] - focus[1], center[2] - focus[2]]);
    field.radius = Math.max(.005, Math.hypot(center[0] - focus[0], center[1] - focus[1], center[2] - focus[2]));
    profile = axisProfile(sample, center, field.axis);
    setThin();
  }
  if (isMuscle && !fixed && !fan && profile.len > .03) {
    let best = null;
    const candidates = [field.axis];
    if (eig[1].value > eig[0].value * .22) candidates.push(unit3(eig[1].vector));
    for (const axis of candidates) {
      const prof = axis === field.axis ? profile : axisProfile(sample, center, axis);
      const t = taper(prof);
      if (!t || t.r2 < .72 || t.ratio < 2.3) continue;
      const score = t.r2 * Math.min(t.ratio, 6);
      if (!best || score > best.score) best = { score, axis, prof, t };
    }
    if (best) {
      const { prof, t } = best;
      const binLen = prof.len / BINS;
      const end = t.narrowAtLo ? t.first : t.last;
      const beyond = Math.abs(t.zero - end) * binLen;
      const reach = Math.min(prof.len * 2, Math.max(prof.len * .12, Number.isFinite(beyond) ? beyond : prof.len));
      // centroid of the narrow end, pushed outwards along the axis
      const order = [...Array(BINS).keys()].filter((b) => prof.weight[b] > 0);
      const pick = t.narrowAtLo ? order.slice(0, 2) : order.slice(-2);
      const tip = [0, 1, 2].map((j) => pick.reduce((sum, b) => sum + prof.cen[b * 3 + j], 0) / pick.length);
      const out = t.narrowAtLo ? -1 : 1;
      const focus = tip.map((v, j) => v + best.axis[j] * out * reach);
      field.mode = 1;
      field.aux = focus;
      field.axis = unit3([center[0] - focus[0], center[1] - focus[1], center[2] - focus[2]]);
      field.radius = Math.max(.005, Math.hypot(center[0] - focus[0], center[1] - focus[1], center[2] - focus[2]));
      profile = axisProfile(sample, center, field.axis);
      setThin();
    }
  }
  field.ext = [profile.lo, profile.hi, 0, 0];
  if (!isMuscle || NO_TENDON.test(name)) return field;

  // --- tendinous parts: where the muscle gets thin towards an end ---
  const closed = Math.hypot(...areaSum) < total * .06;
  const volume = profile.volume.reduce((a, b) => a + b, 0);
  if (closed && Math.abs(volume) > 1e-9) {
    const sign = Math.sign(volume);
    const binLen = profile.len / BINS;
    let d = Array.from(profile.volume, (v) => Math.sqrt(Math.max(0, v * sign / binLen)));
    d = d.map((v, i) => (d[Math.max(0, i - 1)] + 2 * v + d[Math.min(BINS - 1, i + 1)]) / 4);
    const peak = d.indexOf(Math.max(...d));
    if (d[peak] > 0) {
      // only what stays thin all the way to the end counts (no white band across a belly)
      const envelope = d.slice();
      for (let i = 1; i <= peak; i++) envelope[i] = Math.max(envelope[i], envelope[i - 1]);
      for (let i = BINS - 2; i >= peak; i--) envelope[i] = Math.max(envelope[i], envelope[i + 1]);
      for (let i = 0; i < BINS; i++) field.profile[i] = smooth(.55, .27, envelope[i] / d[peak]);
    }
  }
  const tipLength = Math.min(.012, Math.max(.002, profile.len * .05));
  field.ext[2] = tipLength; field.ext[3] = tipLength;
  return field;
}

// ---------------------------------------------------------------------------------------
// GLSL

export const shadingChunk = /* glsl */ `
  uniform sampler2D materials;
  uniform highp sampler2D shapes;
  uniform float pixelWorld;
  uniform float detail;
  uniform float aoStrength;
  uniform bool isolated;
  uniform int hovered;
  uniform vec3 accent;
  uniform float exposure;
  uniform int toneMode;

  vec3 toLinear(vec3 c) { return c * (c * (c * .305306011 + .682171111) + .012522878); }
  vec3 toSRGB(vec3 c) {
    c = max(c, 0.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - .055, step(.0031308, c));
  }
  // Khronos PBR Neutral: keeps base colours faithful (important for an atlas colour key)
  vec3 toneNeutral(vec3 color) {
    float x = min(color.r, min(color.g, color.b));
    float offset = x < .08 ? x - 6.25 * x * x : .04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < .76) return color;
    float d = .24;
    float newPeak = 1. - d * d / (peak + d - .76);
    color *= newPeak / peak;
    float g = 1. - 1. / (.15 * (peak - newPeak) + 1.);
    return mix(color, vec3(newPeak), g);
  }
  vec3 toneACES(vec3 c) {
    c *= .6;
    return clamp((c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14), 0., 1.);
  }

  float hash13(vec3 p) {
    p = fract(p * .1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
  }
  float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3. - 2. * f);
    return mix(
      mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), f.x), mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), f.x), f.y),
      mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), f.x), mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), f.x), f.y),
      f.z);
  }
  // visibility of a pattern with the given world period (fades out before it aliases)
  float lod(float period) { return smoothstep(2.2, 5.0, period / pixelWorld); }

  vec3 bumpNormal(vec3 surfPos, vec3 n, float h) {
    vec3 sx = dFdx(surfPos), sy = dFdy(surfPos);
    vec2 dh = vec2(dFdx(h), dFdy(h));
    vec3 r1 = cross(sy, n), r2 = cross(n, sx);
    float det = dot(sx, r1);
    vec3 grad = sign(det) * (dh.x * r1 + dh.y * r2);
    return normalize(abs(det) * n - grad);
  }

  struct Surface { vec3 albedo; float height; float rough; float cavity; };

  // procedural micro-structure. p: object position (metres), axis: structure long axis
  Surface tissue(int kind, vec3 p, vec3 axis, vec4 shape, float strength, vec3 albedo, float rough) {
    Surface s = Surface(albedo, 0.0, rough, 1.0);
    if (detail <= 0.0 || strength <= 0.0) return s;
    vec3 helper = abs(axis.y) < .9 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    vec3 u = normalize(cross(axis, helper));
    vec3 w = cross(axis, u);
    vec3 q = vec3(dot(p, axis), dot(p, u), dot(p, w));
    if (kind == 2 || kind == 3 || kind == 5 || kind == 6) {
      // fibres: grooves running along the long axis, spaced evenly around it (cylindrical
      // coordinate), with a slow wobble so they read as fascicles rather than ruled lines
      vec3 d = p - shape.xyz;
      float theta = atan(dot(d, w), dot(d, u)) * .15915494;
      float circumference = 6.2831853 * shape.w;
      float wob = vnoise(q * vec3(5.0, 45.0, 45.0)) - .5;
      float coarseP = kind == 2 ? .0062 : .0035;
      float fineP = kind == 2 ? .0016 : .0012;
      float nc = max(3.0, floor(circumference / coarseP + .5));
      float nf = max(6.0, floor(circumference / fineP + .5));
      float sc = theta * nc + wob * 2.2;
      float sf = theta * nf + wob * 4.0 + vnoise(q * vec3(12.0, 300.0, 300.0)) * 1.8;
      // antialias: fade a stripe family once it gets denser than ~3 px per period
      float lc = 1.0 - smoothstep(.18, .4, fwidth(sc));
      float lf = (1.0 - smoothstep(.18, .4, fwidth(sf))) * detail;
      float gc = abs(fract(sc) - .5) * 2.0;
      float gf = abs(fract(sf) - .5) * 2.0;
      float groove = smoothstep(.6, 1.0, gc) * lc;
      float fineGroove = smoothstep(.45, 1.0, gf) * lf;
      float bundle = vnoise(q * vec3(4.0, 70.0, 70.0));
      float relief = groove * .75 + fineGroove * .3;
      s.height = -relief * strength + (bundle - .5) * .4;
      float k = kind == 2 ? .3 : .16;
      s.albedo *= (1.0 - relief * k * strength) * (1.0 + (bundle - .5) * .22 * strength);
      if (kind == 2) s.albedo = mix(s.albedo, s.albedo * vec3(1.15, .82, .82), (bundle - .3) * .5);
      s.rough = rough + relief * .15;
      s.cavity = 1.0 - relief * .3 * strength;
    } else if (kind == 1) {
      // bone: soft mottling + faint lamellar banding. No procedural pores: students read them
      // as real foramina, and they hid the landmarks drawn on the bone.
      float mott = vnoise(p * 90.0) * .6 + vnoise(p * 260.0 + 9.0) * .4;
      float lam = vnoise(q * vec3(40.0, 380.0, 380.0));
      s.height = (mott - .5) * .4 * lod(1.0 / 260.0) + (lam - .5) * .25 * lod(1.0 / 380.0);
      s.albedo *= 1.0 + (mott - .5) * .16;
      s.albedo = mix(s.albedo, s.albedo * vec3(1.02, .97, .9), smoothstep(.35, .8, mott) * .5);
      s.rough = rough - (mott - .5) * .1;
    } else if (kind == 7) {
      float pore = vnoise(p * 1800.0);
      float m = vnoise(p * 40.0);
      s.height = (pore - .5) * .5 * lod(1.0 / 1800.0) * detail;
      s.albedo *= 1.0 + (m - .5) * .10;
      s.albedo = mix(s.albedo, s.albedo * vec3(1.05, .93, .92), smoothstep(.4, .9, m) * .35);
    } else if (kind == 11) {
      float lob = vnoise(p * 260.0);
      s.height = (lob - .5) * 1.2 * lod(1.0 / 260.0);
      s.albedo *= 1.0 + (lob - .5) * .18;
    } else if (kind == 0 || kind == 8 || kind == 10) {
      float m = vnoise(p * 120.0) * .65 + vnoise(p * 420.0 + 5.0) * .35;
      s.height = (m - .5) * .35 * lod(1.0 / 420.0) * strength;
      s.albedo *= 1.0 + (m - .5) * .18 * strength;
      s.rough = rough + (m - .5) * .12;
    } else if (kind == 13) {
      // serosa (uterus, tubes): smooth and glossy, faint subserosal vessels
      float m = vnoise(p * 90.0) * .7 + vnoise(p * 330.0 + 7.0) * .3;
      float v1 = abs(vnoise(p * 210.0 + 3.0) - .5);
      float vessel = (1.0 - smoothstep(.0, .018, v1)) * lod(1.0 / 210.0) * detail * smoothstep(.45, .7, vnoise(p * 60.0 + 1.0));
      s.albedo *= 1.0 + (m - .5) * .12;
      s.albedo = mix(s.albedo, s.albedo * vec3(.86, .62, .68), vessel * .22 * strength);
      s.height = (m - .5) * .18 * lod(1.0 / 330.0) - vessel * .06;
      s.rough = rough + (m - .5) * .06;
    } else if (kind == 14) {
      // vaginal wall: transverse rugae across the long axis, soft mucosal mottling
      float wob = vnoise(q * vec3(35.0, 140.0, 140.0));
      float ph = q.x / .0042 + wob * 1.3 + vnoise(q * vec3(8.0, 60.0, 60.0)) * .8;
      float lr = 1.0 - smoothstep(.18, .4, fwidth(ph));
      float fold = smoothstep(.25, 1.0, sin(ph * 6.2831853)) * lr;
      float m = vnoise(p * 300.0);
      s.height = fold * .9 * strength + (m - .5) * .25 * lod(1.0 / 300.0);
      s.albedo *= (1.0 + fold * .05 * strength) * (1.0 + (m - .5) * .12);
      s.albedo = mix(s.albedo, s.albedo * vec3(.92, .82, .85), (1.0 - fold) * lr * .1 * strength);
      s.cavity = 1.0 - (1.0 - fold) * lr * .12;
      s.rough = rough - fold * .06;
    } else if (kind == 15) {
      // detrusor: fine, low-relief bundles running mostly meridionally (neck -> apex), with a
      // faint oblique interlacing layer; no large waves
      vec3 ax = normalize(vec3(0.0, .75, .66));
      vec3 u2 = normalize(cross(ax, vec3(1.0, 0.0, 0.0)));
      vec3 w2 = cross(ax, u2);
      vec3 d = p - shape.xyz;
      float theta = atan(dot(d, w2), dot(d, u2)) * .15915494;
      float along = dot(d, ax);
      float wob = vnoise(p * vec3(140.0, 140.0, 140.0)) - .5;
      float sm = theta * 105.0 + wob * 1.1 + along * 45.0;
      float so = theta * 95.0 - along * 260.0 + (vnoise(p * 210.0 + 4.0) - .5) * .8;
      float lm = (1.0 - smoothstep(.18, .4, fwidth(sm))) * detail;
      float lo = (1.0 - smoothstep(.18, .4, fwidth(so))) * detail;
      float gm = smoothstep(.55, 1.0, abs(fract(sm) - .5) * 2.0) * lm;
      float go = smoothstep(.7, 1.0, abs(fract(so) - .5) * 2.0) * lo * smoothstep(.4, .75, vnoise(p * 80.0 + 2.0));
      float bundle = vnoise(p * 220.0);
      float relief = (gm * .55 + go * .25) * (.55 + .9 * vnoise(p * vec3(40.0, 40.0, 40.0) + 7.0));
      s.height = -relief * .6 * strength + (bundle - .5) * .25;
      s.albedo *= (1.0 - relief * .1 * strength) * (1.0 + (bundle - .5) * .1);
      s.albedo = mix(s.albedo, s.albedo * vec3(1.06, .9, .88), (bundle - .4) * .3);
      s.rough = rough + relief * .08;
      s.cavity = 1.0 - relief * .12;
    } else if (kind == 16) {
      // ovary: nodular, pale surface; scattered follicles and small scars
      float n1 = vnoise(p * 420.0);
      float n2 = vnoise(p * 1100.0 + 3.0);
      float nod = smoothstep(.35, .8, n1) * lod(1.0 / 420.0);
      float fol = smoothstep(.8, .9, vnoise(p * 230.0 + 11.0)) * lod(1.0 / 230.0);
      float scar = smoothstep(.83, .9, vnoise(p * 300.0 + 27.0)) * lod(1.0 / 300.0);
      s.height = (nod * .7 + fol * 1.1 - scar * .6) * strength + (n2 - .5) * .3 * lod(1.0 / 1100.0);
      s.albedo *= 1.0 + (n1 - .5) * .1 + (n2 - .5) * .05;
      s.albedo = mix(s.albedo, vec3(.97, .93, .82), fol * .45);
      s.albedo = mix(s.albedo, s.albedo * vec3(.92, .9, .95), scar * .5);
      s.rough = rough - fol * .25;
      s.cavity = 1.0 - (1.0 - nod) * .08;
    } else if (kind == 17) {
      // erectile tissue: spongy, small dark cavernous spaces under a glossy surface
      float m = vnoise(p * 900.0);
      float big = vnoise(p * 180.0 + 5.0);
      float cav = smoothstep(.62, .82, m) * lod(1.0 / 900.0);
      s.height = -cav * .2 * strength + (big - .5) * .15;
      s.albedo *= (1.0 - cav * .03 * strength) * (1.0 + (big - .5) * .06);
      s.albedo = mix(s.albedo, s.albedo * vec3(.92, .82, .88), smoothstep(.45, .8, big) * .08);
      s.rough = rough + cav * .06;
      s.cavity = 1.0 - cav * .08;
    } else if (kind == 18) {
      // glandular: small lobules separated by fine grooves
      float lob = vnoise(p * 520.0);
      float edge = 1.0 - smoothstep(.0, .06, abs(vnoise(p * 330.0 + 9.0) - .5));
      float le = lod(1.0 / 330.0);
      s.height = ((lob - .5) * .7 - edge * .9 * le) * strength;
      s.albedo *= (1.0 + (lob - .5) * .16) * (1.0 - edge * le * .18);
      s.rough = rough + edge * .1;
      s.cavity = 1.0 - edge * le * .25;
    } else if (kind == 4) {
      float m = vnoise(q * vec3(30.0, 500.0, 500.0));
      s.albedo *= 1.0 + (m - .5) * .08;
      s.height = (m - .5) * .15 * lod(1.0 / 500.0) * detail;
    }
    return s;
  }

  float hash12(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * .1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
  }
  float vnoise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3. - 2. * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), f.x), mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), f.x), f.y);
  }
  // one scale of muscle fibres. u: across the fibres, v: along them, both in fibre widths.
  // returns (tone, pale fibre line, dark line between fibres)
  vec3 strand(float u, float v) {
    u += (vnoise2(vec2(u * .11 + 3.7, v * .03)) - .5) * 2.4;             // fibres waver a little
    float a = vnoise2(vec2(u, v * .011 + 11.3));
    float b = vnoise2(vec2(u * .61 + 19.7, v * .017));
    float pale = pow(1.0 - abs(a - .5) * 2.0, 3.0);
    float dark = 1.0 - smoothstep(0.05, .42, abs(b - .5) * 2.0);
    return vec3(a, pale, dark);
  }
  // muscle fibres at a scale that follows the zoom, so they stay a few pixels wide: fine threads from
  // close up, bundles from afar. 'along' and 'across' in metres; px: one pixel in units of 'across';
  // spread: metres per unit of 'across'.
  // returns (tone, pale line, dark line, seam between fascicles); 'height' gets the relief in metres
  const float FIBRE = .00016;
  vec4 fibres(float along, float across, float px, float spread, out float height) {
    float level = clamp(log2(px * 3.4 / FIBRE), 0.0, 5.5);
    float k = floor(level), t = level - k;
    float w = FIBRE * exp2(k);
    vec3 s0 = strand(across / w, along / w);
    vec3 s1 = strand(across * .5 / w, along * .5 / w);
    vec3 fine = mix(s0, s1, t);
    // fascicles: bundles five fibres wide
    float b0 = vnoise2(vec2(across * .2 / w + 7.1, along * .0024 / w));
    float b1 = vnoise2(vec2(across * .1 / w + 7.1, along * .0012 / w));
    float bundle = mix(b0, b1, t);
    float seam = 1.0 - smoothstep(0.0, .2, abs(bundle - .5) * 2.0);
    // pale fibres come in wisps (fixed size, so the muscle keeps its look while zooming)
    float wisp = smoothstep(.5, .85, vnoise2(vec2(across / .0045 + 31.0, along / .11)));
    float calm = 1.0 - smoothstep(3.5, 5.5, level) * .45;                     // calmer on the whole body
    float tone = (fine.x - .5) * .75 + (bundle - .5) * .35 + .5;
    float pale = fine.y * (.42 + wisp * 1.15);
    height = ((s1.x - .5) * .35 + (bundle - .5) * .8 - seam * .7) * w * (1.0 + t) * spread * calm * detail * .5;
    return vec4(mix(.5, tone, calm), pale * calm, fine.z * calm, seam * calm);
  }
  // two projections around the fibre direction, weighted by how well each lies in the surface
  vec4 fibrePair(float along, vec2 across, vec2 px, vec2 weight, float spread, out float height) {
    vec4 f = vec4(0.0);
    float h = 0.0;
    height = 0.0;
    if (weight.x > .02) { f += fibres(along, across.x, px.x, spread, h) * weight.x; height += h * weight.x; }
    if (weight.y > .02) { f += fibres(along, across.y + .37, px.y, spread, h) * weight.y; height += h * weight.y; }
    return f;
  }
  float tendonSample(ivec2 cell, int i) {
    return texelFetch(shapes, ivec2(cell.x * 8 + 4 + (i >> 2), cell.y), 0)[i & 3];
  }

  // skeletal muscle: orange-red fascicles with pale fibre lines, white where the muscle is tendinous.
  // N: surface normal in object space
  Surface muscle(vec3 p, vec3 N, ivec2 cell, vec3 axis, vec4 shape, float strength, vec3 albedo, float rough) {
    Surface s = Surface(albedo, 0.0, rough, 1.0);
    vec4 aux = texelFetch(shapes, ivec2(cell.x * 8 + 1, cell.y), 0);
    vec4 ext = texelFetch(shapes, ivec2(cell.x * 8 + 2, cell.y), 0);
    vec3 thin = texelFetch(shapes, ivec2(cell.x * 8 + 3, cell.y), 0).xyz;  // thinnest direction, ⟂ axis
    int mode = int(aux.w + .5);
    vec3 side = cross(axis, thin);
    float along, along2 = 0.0, seam = 0.0, spread = 1.0;
    vec2 across, weight;
    if (mode == 1) {
      // fan: fibres radiate from the focus
      vec3 d = p - aux.xyz;
      float r = max(length(d), 1e-4);
      float da = dot(d, axis);
      along = r;
      across = vec2(atan(dot(d, side), da), atan(dot(d, thin), da)) * shape.w;
      weight = vec2(1.0 - pow(dot(N, side), 2.0), 1.0 - pow(dot(N, thin), 2.0));
      spread = clamp(r / shape.w, .3, 3.0);
    } else if (mode >= 2) {
      // fibres winding around the axis at a pitch (ext.xy = cos, sin)
      vec3 d = p - shape.xyz;
      float h = dot(d, axis);
      vec3 rv = d - h * axis;
      vec4 oval = texelFetch(shapes, ivec2(cell.x * 8 + 3, cell.y), 0);
      if (mode == 3 && oval.w < 1.0) rv -= (1.0 - oval.w) * dot(rv, oval.xyz) * oval.xyz;
      float rho = max(length(rv), 1e-4);
      float theta = atan(dot(rv, cross(axis, aux.xyz)), dot(rv, aux.xyz));
      float arc = theta * shape.w;
      along = arc * ext.x + h * ext.y;
      across = vec2(h * ext.x - arc * ext.y, rho);
      weight = mode == 3 ? vec2(1.0 - pow(dot(N, axis), 2.0), 1.0 - pow(dot(N, rv / rho), 2.0)) : vec2(1.0, 0.0);
      if (mode == 3) {
        // closed ring: blend across the seam of the angle so the fibres run on
        seam = smoothstep(2.3, 3.14159, abs(theta)) * .5;
        along2 = along - sign(theta) * 6.2831853 * shape.w;
      }
    } else {
      along = dot(p, axis);
      across = vec2(dot(p, side), dot(p, thin));
      weight = vec2(1.0 - pow(dot(N, side), 2.0), 1.0 - pow(dot(N, thin), 2.0));
    }
    weight = pow(max(weight, 0.0), vec2(4.0));
    weight /= max(weight.x + weight.y, 1e-4);
    vec4 f = vec4(.5, 0.0, 0.0, 0.0);
    float relief = 0.0;
    if (detail > 0.0 && strength > 0.0) {
      // one pixel across the fibres, as seen: wider where the surface turns away in that direction.
      // (from the smooth normal, not from screen derivatives, which would jump from facet to facet)
      vec3 V = transpose(mat3(viewMatrix)) * vec3(0.0, 0.0, 1.0);
      vec2 px = vec2(pixelWorld / spread);
      if (mode < 2) {
        vec3 gx = side - dot(side, N) * N, gy = thin - dot(thin, N) * N;
        px *= vec2(1.0 / max(length(gx - dot(gx, V) * V), .3 * length(gx) + 1e-4), 1.0 / max(length(gy - dot(gy, V) * V), .3 * length(gy) + 1e-4)) * vec2(dot(gx, gx), dot(gy, gy));
        px = max(px, vec2(pixelWorld / spread) * .5);
      } else {
        px /= max(abs(dot(N, V)), .35);
      }
      f = fibrePair(along, across, px, weight, spread, relief);
      if (seam > 0.0) {
        float relief2;
        f = mix(f, fibrePair(along2, across, px, weight, spread, relief2), seam);
        relief = mix(relief, relief2, seam);
      }
    }

    // tendon: read the profile along the axis; single fibres turn white earlier or later, so the
    // junction is a comb of long streaks
    float tend = 0.0, nearTendon = 0.0;
    if (mode < 2 && ext.y > ext.x) {
      float a = dot(p - shape.xyz, axis);
      float x = clamp((a - ext.x) / (ext.y - ext.x) * 16.0 - .5, 0.0, 15.0);
      int i0 = int(floor(x));
      float raw = mix(tendonSample(cell, i0), tendonSample(cell, min(i0 + 1, 15)), fract(x));
      if (ext.z > 0.0) raw = max(raw, 1.0 - smoothstep(0.0, 1.0, (a - ext.x) / ext.z));
      if (ext.w > 0.0) raw = max(raw, 1.0 - smoothstep(0.0, 1.0, (ext.y - a) / ext.w));
      vec2 u = across;
      float jit = dot(vec2(vnoise2(vec2(u.x / .0009, along * 4.0)), vnoise2(vec2(u.y / .0009 + 5.3, along * 4.0))), weight) * .55
                + dot(vec2(vnoise2(vec2(u.x / .0035 + 9.1, along * 2.0)), vnoise2(vec2(u.y / .0035 + 2.7, along * 2.0))), weight) * .45 - .5;
      jit += (f.y - .2) * .25;
      nearTendon = smoothstep(0.0, .5, raw);
      tend = smoothstep(.36, .64, raw + jit * 3.4 * raw * (1.0 - raw));
    }

    vec3 base = albedo * (1.0 + (f.x - .5) * .36 * strength);
    base = mix(base, base * vec3(.74, .56, .54), f.z * .5 * strength);
    base *= 1.0 - f.w * .24 * strength;
    base = mix(base, vec3(.80, .47, .35), min(f.y * (.55 + nearTendon * 1.3), .9) * strength);

    vec3 tendon = vec3(.84, .80, .71) * (1.0 + (f.x - .5) * .18 - f.z * .16 - f.w * .12 + f.y * .08);
    s.albedo = mix(base, tendon, tend);
    s.height = relief * strength * mix(1.0, .5, tend);
    s.rough = mix(rough + f.w * .08 - f.y * .04, .42, tend);
    s.cavity = 1.0 - (f.w * .22 + f.z * .1) * strength * (1.0 - tend * .5);
    return s;
  }
`;

export const lightingChunk = /* glsl */ `
  const vec3 KEY_DIR = normalize(vec3(-.55, .62, .56));
  const vec3 FILL_DIR = normalize(vec3(.8, -.05, .5));
  const vec3 RIM_DIR = normalize(vec3(.35, .45, -.82));
  const vec3 KEY_COLOR = vec3(1.0, .955, .9) * 2.0;
  const vec3 FILL_COLOR = vec3(.72, .82, 1.0) * .42;
  const vec3 RIM_COLOR = vec3(.85, .92, 1.0) * 1.2;
  const vec3 SKY = vec3(.30, .33, .38);
  const vec3 GROUND = vec3(.12, .10, .09);

  float specLobe(vec3 n, vec3 l, vec3 v, float rough) {
    vec3 h = normalize(l + v);
    float a = max(rough * rough, .02);
    float a2 = a * a;
    float nh = max(dot(n, h), 0.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159 * d * d);
    float nl = max(dot(n, l), 0.0);
    return D * nl * .25 / max(dot(l, h), .2);
  }

  // studio environment: bright overhead softbox, darker floor, two side strips
  vec3 studio(vec3 r, float rough) {
    float sharp = mix(28.0, 2.0, rough);
    vec3 env = mix(vec3(.05, .05, .06), vec3(.55, .58, .62), smoothstep(-.3, .9, r.y));
    env += vec3(1.3, 1.25, 1.18) * pow(max(dot(r, KEY_DIR), 0.0), sharp) * (1.0 - rough * .6);
    env += vec3(.35, .42, .55) * pow(max(dot(r, FILL_DIR), 0.0), sharp * .6);
    return env;
  }

  vec3 shadeSurface(vec3 n, vec3 worldN, vec3 albedo, float rough, float spec, float wrap, vec3 sssTint, float ao, float cavity) {
    vec3 v = vec3(0, 0, 1);
    float nv = max(dot(n, v), 0.0);
    float nk = dot(n, KEY_DIR), nf = dot(n, FILL_DIR), nr = dot(n, RIM_DIR);
    // wrapped diffuse, the extra wrap energy tinted (cheap subsurface look)
    float k0 = max(nk, 0.0), kw = max((nk + wrap) / (1.0 + wrap), 0.0);
    float f0 = max(nf, 0.0), fw = max((nf + wrap) / (1.0 + wrap), 0.0);
    vec3 diffuse = KEY_COLOR * (k0 + sssTint * (kw - k0) * .9) + FILL_COLOR * (f0 + sssTint * (fw - f0) * .9);
    diffuse += RIM_COLOR * max(nr, 0.0) * .55;
    float directOcc = mix(1.0, ao, .75) * cavity;
    vec3 ambient = mix(GROUND, SKY, worldN.y * .5 + .5);
    vec3 color = albedo * (diffuse * directOcc + ambient * ao * cavity) * (1.0 / 3.14159) * 2.2;
    // specular
    float F0 = .04 * spec;
    float fres = F0 + (max(1.0 - rough, F0) - F0) * pow(1.0 - nv, 5.0);
    vec3 specular = KEY_COLOR * specLobe(n, KEY_DIR, v, rough) * (F0 + (1.0 - F0) * pow(1.0 - max(dot(KEY_DIR, normalize(KEY_DIR + v)), 0.0), 5.0));
    specular += FILL_COLOR * specLobe(n, FILL_DIR, v, rough) * F0;
    specular *= spec * 1.6;
    vec3 r = reflect(-v, n);
    specular += studio(r, rough) * fres * spec;
    float specOcc = clamp(ao * ao * cavity, 0.0, 1.0);
    color += specular * specOcc;
    // soft back-light rim
    color += RIM_COLOR * pow(1.0 - nv, 3.0) * max(nr + .3, 0.0) * .18 * ao * (albedo + .25);
    return color;
  }
`;
