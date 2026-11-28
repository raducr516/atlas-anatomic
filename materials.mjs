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
  [KIND.muscle]:  [.48, .62, .40, 1.0],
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
  [KIND.ovary]:   [.50, .50, .50, 1.0],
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
  [/ovary/, '#ecdccb', KIND.ovary],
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
    if (/tendon|aponeuros|retinacul|tendinous|central tendon/.test(name)) { color = '#e4dccd'; kind = KIND.tendon; }
    else if (/heart|cardiac|myocard/.test(name)) { color = '#9e3a36'; kind = KIND.muscle; }
    else { color = '#8a3432'; kind = KIND.muscle; }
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
    else { color = /vessel|duct/.test(name) ? '#8fcf7c' : '#79c06a'; kind = KIND.lymph; }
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
      // bone: fine pores + soft mottling + faint lamellar banding
      float pore = vnoise(p * 1400.0);
      float lp = lod(1.0 / 1400.0) * detail;
      float mott = vnoise(p * 90.0) * .6 + vnoise(p * 260.0 + 9.0) * .4;
      float lam = vnoise(q * vec3(40.0, 380.0, 380.0));
      float pit = smoothstep(.62, .9, pore) * lp;
      s.height = (mott - .5) * .4 * lod(1.0 / 260.0) - pit * .9 + (lam - .5) * .25 * lod(1.0 / 380.0);
      s.albedo *= (1.0 + (mott - .5) * .16) * (1.0 - pit * .22);
      s.albedo = mix(s.albedo, s.albedo * vec3(1.02, .97, .9), smoothstep(.35, .8, mott) * .5);
      s.rough = rough + pit * .25 - (mott - .5) * .1;
      s.cavity = 1.0 - pit * .35;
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
