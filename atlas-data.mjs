export const categories = {
  bone:     { label: 'Oase', singular: 'Os', color: '#e2cbb0' },
  vessel:   { label: 'Vase', singular: 'Vas de sânge', color: '#ed646f' },
  nerve:    { label: 'Nervi', singular: 'Nerv', color: '#eac265' },
  muscle:   { label: 'Mușchi', singular: 'Mușchi', color: '#b44950' },
  ligament: { label: 'Ligamente', singular: 'Ligament', color: '#8cd0c4' },
  joint:    { label: 'Articulații', singular: 'Articulație', color: '#9aa6df' },
  organ:    { label: 'Organe', singular: 'Organ', color: '#cf899e' },
  cartilage:{ label: 'Cartilaje', singular: 'Cartilaj', color: '#77b9ae' },
  tooth:    { label: 'Dinți', singular: 'Dinte', color: '#f5dfb1' },
  skin:     { label: 'Piele', singular: 'Piele', color: '#dcb190' },
  brain:    { label: 'Encefal', singular: 'Structură cerebrală', color: '#c59778' },
  lymph:    { label: 'Limfatic', singular: 'Structură limfatică', color: '#a5c69a' },
  adipose:  { label: 'Țesut adipos', singular: 'Țesut adipos', color: '#e4bf72' },
};

export const sectionModes = {
  axial: { axis: 1, label: 'Axial', positive: 'Superior', negative: 'Inferior' },
  sagittal: { axis: 0, label: 'Sagital', positive: 'Stânga', negative: 'Dreapta' },
  coronal: { axis: 2, label: 'Coronal', positive: 'Anterior', negative: 'Posterior' },
};

export function structureName(structure) {
  return structure.nameRo || structure.name_ro || structure.ro || structure.name;
}

export function normalize(value) {
  return String(value || '').normalize('NFD').replace(/\p{Diacritic}/gu, '').toLowerCase();
}

export function foldDoubleConsonants(value) {
  return String(value || '').replace(/([bcdfghjklmnpqrstvwxz])\1+/g, '$1');
}

export function catalogSearch(structures, query, indexes) {
  const terms = normalize(query).trim().split(/\s+/).filter(Boolean);
  if (!terms.length) return structures;
  const foldedTerms = terms.map(foldDoubleConsonants);
  return structures.filter((structure) => {
    const index = indexes?.get(structure.id) || searchIndex(structure);
    return terms.every((term, i) => index.includes(term) || index.includes(foldedTerms[i]));
  });
}

export function searchIndex(structure, info = null) {
  const side = String(structure.side || '').toLowerCase();
  const sides = {
    l: 'stânga left sinister', left: 'stânga left sinister',
    r: 'dreapta right dexter', right: 'dreapta right dexter',
    stânga: 'stânga left sinister', dreapta: 'dreapta right dexter',
    both: 'bilateral', midline: 'median central',
  };
  const extraLandmarks = (structure.category === 'bone' || structure.category === 'joint') && info?.details
    ? [info.details.repere, info.details.orificii]
    : [];
  const base = normalize([
    structureName(structure), structure.name, structure.english, structure.latin, structure.id,
    ...(structure.aliases || []),
    ...extraLandmarks,
    sides[side] || side, categories[structure.category]?.label, systems[structure.system]?.label,
  ].filter(Boolean).join(' '));
  const folded = foldDoubleConsonants(base);
  return folded === base ? base : base + ' ' + folded;
}

// Systems, in the order of the system bar. `short` is the bar label, `label` the full name.
export const systems = {
  skeletal:      { short: 'Osos', label: 'Sistem osos', color: '#e2cbb0' },
  connective:    { short: 'Țesut conjunctiv', label: 'Țesut conjunctiv', color: '#8cd0c4' },
  muscular:      { short: 'Muscular', label: 'Sistem muscular', color: '#d4646c' },
  arterial:      { short: 'Arterial', label: 'Sistem arterial', color: '#ed646f' },
  venous:        { short: 'Venos', label: 'Sistem venos', color: '#6f9fe6' },
  lymphatic:     { short: 'Limfatic', label: 'Sistem limfatic', color: '#a5c69a' },
  nervous:       { short: 'Nervos', label: 'Sistem nervos', color: '#eac265' },
  respiratory:   { short: 'Respirator', label: 'Sistem respirator', color: '#9cc4dc' },
  digestive:     { short: 'Digestiv', label: 'Sistem digestiv', color: '#d99a7a' },
  endocrine:     { short: 'Endocrin', label: 'Sistem endocrin', color: '#c7a3e0' },
  urogenital:    { short: 'Urogenital', label: 'Sistem urogenital', color: '#cf899e' },
  integumentary: { short: 'Tegument', label: 'Tegument', color: '#dcb190' },
};

export const regions = {
  'head-neck': 'Cap și gât',
  thorax: 'Torace',
  abdomen: 'Abdomen',
  'pelvis-perineum': 'Pelvis și perineu',
  back: 'Spate',
  'upper-limb-r': 'Membru superior drept',
  'upper-limb-l': 'Membru superior stâng',
  'lower-limb-r': 'Membru inferior drept',
  'lower-limb-l': 'Membru inferior stâng',
};

// Curated atlas presets: region + systems (level or 'max') + camera direction + optional ghosted occluders.
export const atlasPresets = [
  {
    id: 'skeleton',
    label: 'Schelet complet',
    region: 'all',
    direction: [0, 0, 1],
    systems: { skeletal: 'max', connective: 1 },
  },
  {
    id: 'muscles-deep',
    label: 'Musculatură profundă',
    region: 'all',
    direction: [0, 0, 1],
    systems: { skeletal: 'max', muscular: 2 },
  },
  {
    id: 'muscles-superficial',
    label: 'Musculatură superficială',
    region: 'all',
    direction: [0.22, 0.04, 0.97],
    systems: { skeletal: 'max', connective: 2, muscular: 'max' },
  },
  {
    id: 'cardiovascular',
    label: 'Arbore cardiovascular',
    region: 'all',
    direction: [0.16, 0.05, 0.98],
    systems: { skeletal: 1, arterial: 3, venous: 3 },
    ghost: /sternum|manubrium|xiphoid|\brib\b/,
  },
  {
    id: 'lymphatic-tree',
    label: 'Sistem limfatic · splină, timus, canal toracic și ganglioni',
    region: 'all',
    direction: [0.18, 0.05, 0.98],
    systems: { skeletal: 'max', lymphatic: 'max', venous: 2 },
    ghost: /sternum|manubrium|xiphoid|\brib\b|clavicle/,
  },
  {
    id: 'skull-sutures',
    label: 'Craniu · oase și suturi',
    region: 'head-neck',
    direction: [0.42, 0.22, 0.88],
    systems: { skeletal: 1, connective: 1 },
  },
  {
    id: 'skull-base',
    label: 'Baza craniului · exobază și găuri',
    region: 'head-neck',
    direction: [0.0, -0.88, 0.47],
    systems: { skeletal: 1 },
    ghost: /\bmandible\b|\bhyoid\b|vertebra|atlas|axis/,
  },
  {
    id: 'head-mimic-mastication',
    label: 'Cap și gât · mimică și masticație (Papilian I–II)',
    region: 'head-neck',
    direction: [0.38, 0.06, 0.92],
    systems: { skeletal: 'max', connective: 3, muscular: 'max' },
  },
  {
    id: 'head-neck-nv',
    label: 'Cap și gât · neurovascular',
    region: 'head-neck',
    direction: [0.58, 0.1, 0.81],
    systems: { skeletal: 'max', muscular: 4, arterial: 3, venous: 3, nervous: 3, endocrine: 'max' },
  },
  {
    id: 'trunk-anterior-wall',
    label: 'Trunchi · torace, teaca drepților și linia albă (Papilian III)',
    region: 'abdomen',
    direction: [0.12, 0.04, 0.99],
    systems: { skeletal: 'max', connective: 3, muscular: 6 },
  },
  {
    id: 'diaphragm-posterior-wall',
    label: 'Diafragma și iliopsoasul (Papilian V)',
    region: 'abdomen',
    direction: [0.08, -0.34, 0.94],
    systems: { skeletal: 'max', connective: 2, muscular: 2, arterial: 1, venous: 1 },
  },
  {
    id: 'thorax-organs',
    label: 'Torace · inimă și plămâni',
    region: 'thorax',
    direction: [0.18, 0.08, 0.98],
    systems: { skeletal: 'max', respiratory: 'max', arterial: 2, venous: 2 },
    ghost: /sternum|manubrium|xiphoid|first rib|second rib|third rib|fourth rib|fifth rib|sixth rib/,
  },
  {
    id: 'abdomen-viscera',
    label: 'Abdomen · organe și vase mari',
    region: 'abdomen',
    direction: [0.15, 0.08, 0.98],
    systems: { skeletal: 1, digestive: 2, arterial: 2, venous: 2 },
  },
  {
    id: 'pelvis-urogenital',
    label: 'Pelvis · urogenital (vedere laterală)',
    region: 'pelvis-perineum',
    direction: [0.94, 0.12, 0.32],
    systems: { skeletal: 'max', urogenital: 'max', digestive: 1, arterial: 3 },
    ghostSide: 'stânga',
    ghost: /hip bone|ilium|ischium|pubis|femur/,
  },
  {
    id: 'pelvis-perineum-inf',
    label: 'Perineu · vedere inferioară',
    region: 'pelvis-perineum',
    direction: [0, -0.92, 0.39],
    systems: { skeletal: 'max', muscular: 3, urogenital: 'max' },
  },
  {
    id: 'back-deep',
    label: 'Spate · coloană, erector spinal și fascii (Papilian IV)',
    region: 'back',
    direction: [0, 0.06, -1],
    systems: { skeletal: 'max', connective: 3, muscular: 4, nervous: 2 },
  },
  {
    id: 'upper-limb-r-nv',
    label: 'Membru sup. dr. · plex, mușchi și retinacule (Papilian VI–IX)',
    region: 'upper-limb-r',
    direction: [-0.25, 0.05, 0.96],
    systems: { skeletal: 'max', connective: 3, muscular: 5, arterial: 4, nervous: 3 },
  },
  {
    id: 'upper-limb-l-nv',
    label: 'Membru sup. stg. · plex, mușchi și retinacule (Papilian VI–IX)',
    region: 'upper-limb-l',
    direction: [0.25, 0.05, 0.96],
    systems: { skeletal: 'max', connective: 3, muscular: 5, arterial: 4, nervous: 3 },
  },
  {
    id: 'lower-limb-r-nv',
    label: 'Membru inf. dr. · trigonul Scarpa și vase (Papilian XI–XII)',
    region: 'lower-limb-r',
    direction: [-0.22, 0.04, 0.97],
    systems: { skeletal: 'max', connective: 3, muscular: 6, arterial: 4, venous: 3, nervous: 3 },
  },
  {
    id: 'lower-limb-l-nv',
    label: 'Membru inf. stg. · trigonul Scarpa și vase (Papilian XI–XII)',
    region: 'lower-limb-l',
    direction: [0.22, 0.04, 0.97],
    systems: { skeletal: 'max', connective: 3, muscular: 6, arterial: 4, venous: 3, nervous: 3 },
  },
  {
    id: 'lower-limb-posterior',
    label: 'Membru inf. · fese, ischiogambieri și tendonul Achile (Papilian XIII–XV)',
    region: 'lower-limb-l',
    direction: [0.16, -0.04, -0.98],
    systems: { skeletal: 'max', connective: 3, muscular: 7, nervous: 3 },
  },
];

// Default preset per region when clicking "Vedere presetată" for the active region.
export const regionDefaultPreset = {
  all: 'skeleton',
  'head-neck': 'head-neck-nv',
  thorax: 'thorax-organs',
  abdomen: 'abdomen-viscera',
  'pelvis-perineum': 'pelvis-urogenital',
  back: 'back-deep',
  'upper-limb-r': 'upper-limb-r-nv',
  'upper-limb-l': 'upper-limb-l-nv',
  'lower-limb-r': 'lower-limb-r-nv',
  'lower-limb-l': 'lower-limb-l-nv',
};

const ORGAN_SYSTEMS = [
  ['arterial', /heart|atri(um|al)|ventric|cardi|valve|papillary|pericard|aort/],
  ['respiratory', /lung|bronch|trache|laryn|nasal|nose|pleur|alveol|epiglott|glottis/],
  ['endocrine', /thyroid|parathyroid|adrenal|suprarenal|pituitar|hypophys|pineal/],
  ['lymphatic', /lymph|spleen|splen|thymus|tonsil/],
  ['urogenital', /kidney|renal|ureter|bladder|urethr|uter|ovar|vagin|vulv|clitor|fallop|fimbri|cervix|testi|prostat|penis|scrot|epididym|seminal|deferens|labi(um|a) m|mammar|breast|nipple|areol/],
  ['nervous', /brain|cerebr|spinal cord|eye|retina|lens|cochlea|ear\b|tympan|optic|olfact/],
  ['digestive', /./],
];

function fallbackSystem(structure) {
  const { category, subtype } = structure;
  if (category === 'vessel') return subtype === 'vein' ? 'venous' : 'arterial';
  if (category === 'bone' || category === 'tooth') return 'skeletal';
  if (category === 'ligament' || category === 'joint' || category === 'cartilage') return 'connective';
  if (category === 'muscle') return 'muscular';
  if (category === 'brain' || category === 'nerve') return 'nervous';
  if (category === 'lymph') return 'lymphatic';
  if (category === 'skin' || category === 'adipose') return 'integumentary';
  const name = normalize([structure.english, structure.name].join(' '));
  return ORGAN_SYSTEMS.find(([, pattern]) => pattern.test(name))[0];
}

// Fill system/level/systems when the catalog was not annotated yet. Annotated
// catalogs pass through untouched, so the real data takes over automatically.
export function prepareCatalog(catalog) {
  const rows = catalog.structures;
  const missing = rows.filter((row) => !systems[row.system] || !Number.isInteger(row.level) || row.level < 1);
  if (missing.length) {
    for (const row of missing) {
      row.system = systems[row.system] ? row.system : fallbackSystem(row);
      if (row.system === 'arterial' && row.category === 'organ' && !row.alsoIn) row.alsoIn = ['venous'];
    }
    const depths = {};
    for (const row of missing) (depths[row.system] ||= new Set()).add(row.depth ?? 0);
    for (const row of missing) {
      // Muscles count from the deepest plane outwards; other systems from the main trunks.
      const order = [...depths[row.system]].sort((a, b) => row.system === 'muscular' ? b - a : a - b);
      row.level = order.indexOf(row.depth ?? 0) + 1;
    }
  }
  const meta = catalog.systems || {};
  catalog.systems = {};
  for (const key of Object.keys(systems)) {
    const present = rows.filter((row) => row.count > 0 && (row.system === key || row.alsoIn?.includes(key)));
    const maxLevel = present.reduce((max, row) => Math.max(max, row.level), 0);
    const levels = present.length ? Math.max(maxLevel, meta[key]?.levels || 0) : 0;
    const given = meta[key]?.levelLabels || [];
    const levelLabels = Array.from({ length: levels }, (_, index) => given[index] ||
      (key === 'muscular' ? 'Stratul ' + (index + 1) : 'Nivelul ' + (index + 1)));
    // defaultLevel: where the system opens; layers above it are shown only when the user steps up or searches
    const defaultLevel = Math.min(levels, Number.isInteger(meta[key]?.defaultLevel) ? meta[key].defaultLevel : levels);
    catalog.systems[key] = { label: meta[key]?.label || systems[key].label, levels, levelLabels, defaultLevel };
  }
  return catalog;
}

// Region boxes and membership, derived from geometry when the catalog has none.
// Needs `bounds` on each physical structure (the viewer computes them).
export function prepareRegions(catalog) {
  const { min, max } = catalog.bounds;
  const size = min.map((value, axis) => max[axis] - value);
  const at = (axis, fraction) => min[axis] + size[axis] * fraction;
  const box = (x0, x1, y0, y1, z0 = 0, z1 = 1) => ({ min: [at(0, x0), at(1, y0), at(2, z0)], max: [at(0, x1), at(1, y1), at(2, z1)] });
  const fallback = {
    'head-neck': box(.3, .7, .82, 1),
    thorax: box(.22, .78, .65, .85),
    abdomen: box(.25, .75, .53, .7),
    'pelvis-perineum': box(.25, .75, .42, .58),
    back: box(.22, .78, .48, .9, 0, .5),
    'upper-limb-r': box(0, .3, .4, .84),
    'upper-limb-l': box(.7, 1, .4, .84),
    'lower-limb-r': box(.24, .5, 0, .53),
    'lower-limb-l': box(.5, .76, 0, .53),
  };
  const given = catalog.regions || {};
  catalog.regions = {};
  for (const key of Object.keys(regions)) {
    const bounds = given[key]?.bounds;
    const valid = bounds && ['min', 'max'].every((end) => Array.isArray(bounds[end]) && bounds[end].length === 3 && bounds[end].every(Number.isFinite));
    catalog.regions[key] = { label: regions[key], bounds: valid ? bounds : fallback[key] };
  }
  const inside = (point, { min: lo, max: hi }) => point.every((value, axis) => value >= lo[axis] && value <= hi[axis]);
  const byId = new Map(catalog.structures.map((row) => [row.id, row]));
  for (const row of catalog.structures) {
    if (Array.isArray(row.regions)) continue;
    if (row.count > 0 && row.bounds) {
      const center = row.bounds.min.map((value, axis) => (value + row.bounds.max[axis]) / 2);
      row.regions = Object.keys(regions).filter((key) => inside(center, catalog.regions[key].bounds));
    }
  }
  for (const row of catalog.structures) {
    if (Array.isArray(row.regions)) continue;
    row.regions = [...new Set((row.members || []).flatMap((id) => byId.get(id)?.regions || []))];
  }
}

export function systemShows(structure, view) {
  const shows = (key) => view[key]?.on && structure.level <= view[key].level;
  return shows(structure.system) || Boolean(structure.alsoIn?.some(shows));
}

export function visibleStructures(structures, view, region, isolated, hidden = null, peekingHidden = false) {
  if (isolated !== null) {
    const entry = structures.find((structure) => structure.id === isolated);
    const members = new Set(entry?.members || []);
    return structures.filter((structure) => structure.count > 0 &&
      (structure.id === isolated || members.has(structure.id)) &&
      (peekingHidden || structure.id === isolated || !hidden?.has(structure.id)));
  }
  return structures.filter((structure) => {
    if (structure.count <= 0) return false;
    const inRegion = region === 'all' || structure.regions?.includes(region);
    if (hidden?.has(structure.id)) return Boolean(peekingHidden && inRegion);
    return systemShows(structure, view) && inRegion;
  });
}

export function sectionPosition(bounds, axis, percent) {
  return bounds.min[axis] + (bounds.max[axis] - bounds.min[axis]) * percent / 100;
}

export function geometryBounds(positions, start, count) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  const end = (start + count) * 3;
  for (let i = start * 3; i < end; i += 3) {
    for (let axis = 0; axis < 3; axis++) {
      const value = positions[i + axis];
      if (value < min[axis]) min[axis] = value;
      if (value > max[axis]) max[axis] = value;
    }
  }
  return { min, max };
}

export function validateCatalog(catalog, buffer) {
  const { structures, bounds, layers } = catalog;
  if (!Array.isArray(structures) || !structures.length ||
      !bounds || !['min', 'max'].every((key) => Array.isArray(bounds[key]) && bounds[key].length === 3 && bounds[key].every(Number.isFinite)) ||
      bounds.min.some((min, axis) => min >= bounds.max[axis]) || buffer.byteLength % 36) {
    throw new Error('Catalogul sau fișierul de geometrie are un format neașteptat.');
  }
  let previousEnd = 0;
  const ids = new Set();
  for (const row of [...structures].sort((a, b) => a.start - b.start)) {
    const depthOk = Number.isInteger(row.depth) && row.depth >= 0 && row.depth < (layers?.length || 0);
    if (ids.has(row.id) || !row.name || !categories[row.category] ||
        (!depthOk && !(Number.isInteger(row.level) && row.level >= 1)) ||
        !Number.isInteger(row.start) || row.start % 3 || row.start < previousEnd ||
        !Number.isInteger(row.count) || row.count < 0 || row.count % 3 ||
        (row.count === 0 && (!Array.isArray(row.members) || !row.members.length)) ||
        (row.start + row.count) * 12 > buffer.byteLength) {
      throw new Error('Structură anatomică invalidă în catalog.');
    }
    ids.add(row.id);
    previousEnd = row.start + row.count;
  }
  const physicalIds = new Set(structures.filter((row) => row.count > 0).map((row) => row.id));
  for (const row of structures) {
    if (row.members != null && (!Array.isArray(row.members) ||
        row.members.some((id) => id === row.id || !physicalIds.has(id)))) {
      throw new Error('Grup anatomic invalid în catalog.');
    }
  }
}

export function sectionContours(positions, structures, axis, value) {
  const lines = [];
  const points = new Float64Array(6);
  for (const structure of structures) {
    const { min, max } = structure.bounds || {};
    if (min && (value < min[axis] || value > max[axis])) continue;
    const end = (structure.start + structure.count) * 3;
    for (let i = structure.start * 3; i < end; i += 9) {
      const a = positions[i + axis] - value;
      const b = positions[i + 3 + axis] - value;
      const c = positions[i + 6 + axis] - value;
      // Half-open edges count vertices on the plane once. Coplanar triangles have no crossing.
      if ((a >= 0 && b >= 0 && c >= 0) || (a < 0 && b < 0 && c < 0)) continue;
      let offset = 0;
      if ((a < 0) !== (b < 0)) offset = interpolate(positions, i, i + 3, a, b, points, offset);
      if ((b < 0) !== (c < 0)) offset = interpolate(positions, i + 3, i + 6, b, c, points, offset);
      if ((c < 0) !== (a < 0)) interpolate(positions, i + 6, i, c, a, points, offset);
      lines.push(points[0], points[1], points[2], points[3], points[4], points[5]);
    }
  }
  return Float32Array.from(lines);
}

function interpolate(source, begin, end, a, b, result, offset) {
  const weight = a / (a - b);
  for (let axis = 0; axis < 3; axis++) {
    result[offset + axis] = source[begin + axis] + (source[end + axis] - source[begin + axis]) * weight;
  }
  return offset + 3;
}

// ── Etapa 2: muscle attachments, vessel/nerve branches & interactive text links ──

const BONE_HINTS = [
  [/scapul|omoplat|acromion|coracoid|glenoid|supraglenoid|infraglenoid|supraspinoas|infraspinoas|subscapular/, /scapula/],
  [/clavicul/, /clavicle/],
  [/humer|deltoidian|intertubercular|epicondil.*(medial|lateral)|trohle|capitul|olecranian/, /humerus/],
  [/tuberozitatea radi|stilo.*radi|\bradiu|\bradial(?!a\b)/, /radius/],
  [/olecran|coronoid.*uln|tuberozitatea uln|\bulna\b|\bulnar/, /ulna\b/],
  [/metacarp/, /metacarpal/],
  [/scafoid|semilunar|pisiform|trapez|capitat|osul cu carlig/, /scaphoid|lunate|triquetr|pisiform|trapez|capitate|hamate/],
  [/falang/, /phalanx|phalanges/],
  [/manubri|xifoid|\bstern/, /sternum|manubrium|xiphoid/],
  [/\bcoast|cartilaj.*costal/, /\brib\b|costal cartilage/],
  [/vertebr|spinos|transvers|atlas|axis|cervical|toracal|toracic|lombar/, /vertebra|atlas|axis/],
  [/\bsacr/, /\bsacrum\b/],
  [/coccis|coccig/, /coccyx/],
  [/ilion|iliac|creasta iliaca|spina iliaca|fosa iliaca|coxal|acetabul/, /ilium|hip bone/],
  [/ischion|ischiadic/, /ischium|hip bone/],
  [/pubis|pubian|simfiz|pectine/, /pubis|hip bone/],
  [/femur|trohanter|linia aspra|intertrohanter| supracondilian|fosa trohanteric/, /femur/],
  [/patel|rotul/, /patella/],
  [/tibi|condil.*tibi|maleol.*medial|linia solear/, /tibia/],
  [/fibul|perone|maleol.*lateral/, /fibula/],
  [/calcane|ahile/, /calcaneus/],
  [/talus|astragal|navicular|cuboid|cuneiform|metatars/, /talus|navicular|cuboid|cuneiform|metatarsal/],
  [/mandibul|coronoid.*mandib|unghiul mandib|menton/, /mandible/],
  [/hioid/, /hyoid/],
  [/mastoid|stiloid|zigomatic|temporal|occipital|frontal|parietal|sfenoid|pterigoid|maxil|orbit|palatin|craniu/, /temporal|occipital|zygomatic|maxilla|frontal|parietal|sphenoid|palatine|ethmoid|lacrimal|nasal|vomer|cranium/],
];

function matchingBonePatterns(text) {
  const norm = normalize(text);
  if (!norm) return [];
  return BONE_HINTS.filter(([ro]) => ro.test(norm)).map(([, en]) => en);
}

function boxesOverlap(a, b, pad = 0) {
  if (!a || !b) return false;
  for (let k = 0; k < 3; k++) {
    if (a.max[k] + pad < b.min[k] || a.min[k] - pad > b.max[k]) return false;
  }
  return true;
}

/**
 * Compute 3D origin & insertion footprints on neighbouring bones for a selected muscle.
 * Combines anatomical text hints (`details.origine`, `details.insertie`) with 3D vertex proximity.
 */
export function computeMuscleAttachments(positions, structures, entry, info) {
  if (!entry || entry.category !== 'muscle') return null;
  const byId = new Map(structures.map((s) => [s.id, s]));
  const parts = entry.count > 0 ? [entry] : (entry.members || []).map((id) => byId.get(id)).filter((s) => s?.count > 0);
  if (!parts.length) return null;

  // Sample up to ~900 vertices across the muscle
  const samples = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  const totalVerts = parts.reduce((sum, p) => sum + p.count, 0);
  const step = Math.max(1, Math.floor(totalVerts / 900));
  let mx = 0, my = 0, mz = 0;
  for (const p of parts) {
    const end = p.start + p.count;
    for (let v = p.start; v < end; v += step) {
      const i = v * 3;
      const x = positions[i], y = positions[i + 1], z = positions[i + 2];
      samples.push(x, y, z);
      mx += x; my += y; mz += z;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  const n = samples.length / 3;
  if (n < 6) return null;
  mx /= n; my /= n; mz /= n;
  const mBox = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };

  // Principal axis via power iteration
  let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
  for (let i = 0; i < samples.length; i += 3) {
    const dx = samples[i] - mx, dy = samples[i + 1] - my, dz = samples[i + 2] - mz;
    xx += dx * dx; xy += dx * dy; xz += dx * dz; yy += dy * dy; yz += dy * dz; zz += dz * dz;
  }
  let ax = [0.25, 0.92, 0.2];
  for (let k = 0; k < 20; k++) {
    const bx = xx * ax[0] + xy * ax[1] + xz * ax[2];
    const by = xy * ax[0] + yy * ax[1] + yz * ax[2];
    const bz = xz * ax[0] + yz * ax[1] + zz * ax[2];
    const len = Math.hypot(bx, by, bz) || 1;
    ax = [bx / len, by / len, bz / len];
  }
  // Orient axis from anatomical origin (t=0) -> insertion (t=1):
  // In limbs, proximal (higher Y) is origin, distal (lower Y) is insertion; in trunk-girdle, medial (|x| small) is origin.
  const isLimb = entry.regions?.some((r) => r.includes('limb'));
  if (isLimb) {
    if (ax[1] > 0.15) ax = [-ax[0], -ax[1], -ax[2]];
  } else if (Math.abs(mx) > 0.03 && Math.abs(ax[0]) > Math.abs(ax[1]) * 0.7) {
    if (mx * ax[0] < 0) ax = [-ax[0], -ax[1], -ax[2]];
  } else if (ax[1] > 0) {
    ax = [-ax[0], -ax[1], -ax[2]];
  }

  let tMin = Infinity, tMax = -Infinity;
  const proj = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const i = k * 3;
    const t = (samples[i] - mx) * ax[0] + (samples[i + 1] - my) * ax[1] + (samples[i + 2] - mz) * ax[2];
    proj[k] = t;
    if (t < tMin) tMin = t;
    if (t > tMax) tMax = t;
  }
  const tSpan = Math.max(tMax - tMin, 1e-4);

  // Spatial hash grid (9 mm cells) for fast triangle -> muscle distance
  const CELL = 0.009;
  const grid = new Map();
  for (let k = 0; k < n; k++) {
    const i = k * 3;
    const key = `${Math.floor(samples[i] / CELL)},${Math.floor(samples[i + 1] / CELL)},${Math.floor(samples[i + 2] / CELL)}`;
    let bucket = grid.get(key);
    if (!bucket) { bucket = []; grid.set(key, bucket); }
    bucket.push(k);
  }

  const origMatchers = matchingBonePatterns(info?.details?.origine);
  const insMatchers = matchingBonePatterns(info?.details?.insertie);

  const candidates = structures.filter((s) =>
    s.count > 0 && (s.category === 'bone' || (s.category === 'cartilage' && /costal/.test(s.english || ''))) &&
    (!entry.side || !s.side || s.side === entry.side) &&
    boxesOverlap(mBox, s.bounds, 0.024),
  );
  if (!candidates.length) return null;

  const origPos = [], insertPos = [];
  const boneIds = new Set();

  for (const bone of candidates) {
    const bName = String(bone.english || bone.name || '').toLowerCase();
    const matchOrig = origMatchers.some((re) => re.test(bName));
    const matchIns = insMatchers.some((re) => re.test(bName));
    const maxDist = (matchOrig || matchIns) ? 0.019 : 0.013;
    const maxDist2 = maxDist * maxDist;
    const end = (bone.start + bone.count) * 3;

    for (let i = bone.start * 3; i < end; i += 9) {
      const cx = (positions[i] + positions[i + 3] + positions[i + 6]) / 3;
      const cy = (positions[i + 1] + positions[i + 4] + positions[i + 7]) / 3;
      const cz = (positions[i + 2] + positions[i + 5] + positions[i + 8]) / 3;
      const gx = Math.floor(cx / CELL), gy = Math.floor(cy / CELL), gz = Math.floor(cz / CELL);
      let bestD2 = maxDist2 + 1, bestT = 0.5;
      for (let dx = -2; dx <= 2; dx++) {
        for (let dy = -2; dy <= 2; dy++) {
          for (let dz = -2; dz <= 2; dz++) {
            const bucket = grid.get(`${gx + dx},${gy + dy},${gz + dz}`);
            if (!bucket) continue;
            for (let b = 0; b < bucket.length; b++) {
              const k = bucket[b], si = k * 3;
              const ex = cx - samples[si], ey = cy - samples[si + 1], ez = cz - samples[si + 2];
              const d2 = ex * ex + ey * ey + ez * ez;
              if (d2 < bestD2) {
                bestD2 = d2;
                bestT = (proj[k] - tMin) / tSpan;
              }
            }
          }
        }
      }
      if (bestD2 > maxDist2) continue;
      let kind = 0; // 1 = origin, 2 = insertion
      if (matchOrig && !matchIns) {
        if (bestT <= 0.78) kind = 1;
      } else if (matchIns && !matchOrig) {
        if (bestT >= 0.22) kind = 2;
      } else if (bestT <= 0.34) {
        kind = 1;
      } else if (bestT >= 0.66) {
        kind = 2;
      }
      if (!kind) continue;
      const target = kind === 1 ? origPos : insertPos;
      for (let c = 0; c < 9; c++) target.push(positions[i + c]);
      boneIds.add(bone.id);
    }
  }

  // Tendon-reach fallback: if a muscle inserts via a long tendon (e.g. rectus femoris -> patella,
  // gastrocnemius -> calcaneus) and no insertion bone was within 19 mm, search matching insertion bones up to 55 mm
  if (!insertPos.length && insMatchers.length) {
    const distalSamples = [];
    for (let k = 0; k < n; k++) {
      if ((proj[k] - tMin) / tSpan >= 0.84) {
        const si = k * 3;
        distalSamples.push(samples[si], samples[si + 1], samples[si + 2]);
      }
    }
    const insBones = structures.filter((s) =>
      s.count > 0 && s.category === 'bone' &&
      (!entry.side || !s.side || s.side === entry.side) &&
      insMatchers.some((re) => re.test(String(s.english || s.name || '').toLowerCase())) &&
      boxesOverlap(mBox, s.bounds, 0.065),
    );
    const maxTendon2 = 0.058 * 0.058;
    for (const bone of insBones) {
      const end = (bone.start + bone.count) * 3;
      for (let i = bone.start * 3; i < end; i += 9) {
        const cx = (positions[i] + positions[i + 3] + positions[i + 6]) / 3;
        const cy = (positions[i + 1] + positions[i + 4] + positions[i + 7]) / 3;
        const cz = (positions[i + 2] + positions[i + 5] + positions[i + 8]) / 3;
        let hit = false;
        for (let ds = 0; ds < distalSamples.length; ds += 3) {
          const d2 = (cx - distalSamples[ds]) ** 2 + (cy - distalSamples[ds + 1]) ** 2 + (cz - distalSamples[ds + 2]) ** 2;
          if (d2 <= maxTendon2) { hit = true; break; }
        }
        if (hit) {
          for (let c = 0; c < 9; c++) insertPos.push(positions[i + c]);
          boneIds.add(bone.id);
        }
      }
    }
  }

  if (!origPos.length && !insertPos.length) return null;
  return {
    origin: new Float32Array(origPos),
    insertion: new Float32Array(insertPos),
    boneIds: [...boneIds],
  };
}

/**
 * Find downstream / named branches of a selected blood vessel or nerve.
 */
export function findBranches(positions, structures, entry, info) {
  if (!entry || (entry.category !== 'vessel' && entry.category !== 'nerve')) return [];
  const sameKind = (s) => s.count > 0 && s.id !== entry.id && s.category === entry.category &&
    (entry.category !== 'vessel' || s.subtype === entry.subtype);

  const found = new Set();
  const ramuriText = normalize(info?.details?.ramuri || '');
  if (ramuriText && ramuriText.length > 3) {
    for (const s of structures) {
      if (!sameKind(s)) continue;
      if (entry.side && s.side && s.side !== entry.side) continue;
      const base = normalize(structureName(s))
        .replace(/^(artera|arterele|vena|venele|nervul|nervii|ramura|ramurile)\s+/, '')
        .trim();
      if (base.length >= 5 && ramuriText.includes(base)) found.add(s.id);
    }
  }

  // Geometric continuation / child branches touching within 6 mm at same or finer level
  if (entry.count > 0 && entry.bounds) {
    const CELL = 0.006;
    const grid = new Map();
    const step = Math.max(1, Math.floor(entry.count / 700));
    const end = entry.start + entry.count;
    for (let v = entry.start; v < end; v += step) {
      const i = v * 3;
      const key = `${Math.floor(positions[i] / CELL)},${Math.floor(positions[i + 1] / CELL)},${Math.floor(positions[i + 2] / CELL)}`;
      let bucket = grid.get(key);
      if (!bucket) { bucket = []; grid.set(key, bucket); }
      bucket.push(i);
    }
    const r2Max = 0.0065 * 0.0065;
    for (const s of structures) {
      if (!sameKind(s) || found.has(s.id)) continue;
      if ((s.level ?? 1) < (entry.level ?? 1)) continue;
      if (!boxesOverlap(entry.bounds, s.bounds, 0.008)) continue;
      const sStep = Math.max(1, Math.floor(s.count / 180));
      const sEnd = s.start + s.count;
      let touches = false;
      for (let v = s.start; v < sEnd && !touches; v += sStep) {
        const i = v * 3;
        const x = positions[i], y = positions[i + 1], z = positions[i + 2];
        const gx = Math.floor(x / CELL), gy = Math.floor(y / CELL), gz = Math.floor(z / CELL);
        for (let dx = -1; dx <= 1 && !touches; dx++) {
          for (let dy = -1; dy <= 1 && !touches; dy++) {
            for (let dz = -1; dz <= 1 && !touches; dz++) {
              const bucket = grid.get(`${gx + dx},${gy + dy},${gz + dz}`);
              if (!bucket) continue;
              for (const pi of bucket) {
                const d2 = (x - positions[pi]) ** 2 + (y - positions[pi + 1]) ** 2 + (z - positions[pi + 2]) ** 2;
                if (d2 <= r2Max) { touches = true; break; }
              }
            }
          }
        }
      }
      if (touches) found.add(s.id);
    }
  }
  return [...found];
}

function stemRo(phrase) {
  return normalize(phrase)
    .replace(/\([^)]*\)/g, ' ')
    .replace(/\bm\.\s*/g, 'muschi ')
    .replace(/\bmm\.\s*/g, 'muschi ')
    .replace(/\bn\.\s*/g, 'nerv ')
    .replace(/\ba\.\s*/g, 'arter ')
    .replace(/\bv\.\s*/g, 'ven ')
    .replace(/\b(muschiul|muschii)\b/g, 'muschi')
    .replace(/\b(nervul|nervului|nervii)\b/g, 'nerv')
    .replace(/\b(artera|arterei|arterele)\b/g, 'arter')
    .replace(/\b(vena|venei|venele)\b/g, 'ven')
    .replace(/\b(osul|osului)\b/g, 'os')
    .replace(/\b(articulatia|articulatiei)\b/g, 'articulat')
    .split(/\s+/)
    .filter((w) => w.length >= 3)
    .map((w) => w.length >= 6 ? w.replace(/(ului|ilor|elor|iei|lei|ele|ale|ii|ul|le|ea|ei|a|e|i)$/, '') : w)
    .filter((w) => w.length >= 3)
    .join(' ');
}

/**
 * Build a fast index for linking anatomical terms in InfoBox details (inervație, vascularizație, ramuri, articulații).
 */
export function buildTermLinker(structures) {
  const entries = [];
  for (const s of structures) {
    const raw = structureName(s).replace(/\([^)]*\)/g, '').trim();
    const stem = stemRo(raw);
    if (stem.length < 5) continue;
    entries.push({ s, stem, words: stem.split(' '), len: stem.length });
  }
  entries.sort((a, b) => b.len - a.len);

  return function matchStructuresInText(text, preferredSide = null, allowedCategories = null) {
    const normText = stemRo(text);
    if (!normText) return [];
    const results = [];
    const usedStems = new Set();
    for (const item of entries) {
      if (allowedCategories && !allowedCategories.includes(item.s.category)) continue;
      const key = item.s.category + ':' + item.stem;
      if (usedStems.has(key)) continue;
      if (!normText.includes(item.stem)) continue;
      // Pick preferred side variant of the SAME category if available
      let chosen = item.s;
      if (preferredSide && chosen.side && chosen.side !== preferredSide) {
        const twin = entries.find((e) =>
          e.stem === item.stem && e.s.category === item.s.category &&
          e.s.subtype === item.s.subtype && e.s.side === preferredSide,
        );
        if (twin) chosen = twin.s;
      }
      usedStems.add(key);
      if (!results.some((r) => r.id === chosen.id)) results.push(chosen);
      if (results.length >= 8) break;
    }
    return results;
  };
}
