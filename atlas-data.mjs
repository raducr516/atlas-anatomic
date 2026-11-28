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

export function catalogSearch(structures, query, indexes) {
  const terms = normalize(query).trim().split(/\s+/).filter(Boolean);
  if (!terms.length) return structures;
  return structures.filter((structure) => {
    const index = indexes?.get(structure.id) || searchIndex(structure);
    return terms.every((term) => index.includes(term));
  });
}

export function searchIndex(structure) {
  const side = String(structure.side || '').toLowerCase();
  const sides = {
    l: 'stânga left sinister', left: 'stânga left sinister',
    r: 'dreapta right dexter', right: 'dreapta right dexter',
    stânga: 'stânga left sinister', dreapta: 'dreapta right dexter',
    both: 'bilateral', midline: 'median central',
  };
  return normalize([
    structureName(structure), structure.name, structure.english, structure.latin, structure.id,
    ...(structure.aliases || []),
    sides[side] || side, categories[structure.category]?.label, systems[structure.system]?.label,
  ].filter(Boolean).join(' '));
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
    catalog.systems[key] = { label: meta[key]?.label || systems[key].label, levels, levelLabels };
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

export function visibleStructures(structures, view, region, isolated) {
  if (isolated !== null) {
    const entry = structures.find((structure) => structure.id === isolated);
    const members = new Set(entry?.members || []);
    return structures.filter((structure) => structure.count > 0 && (structure.id === isolated || members.has(structure.id)));
  }
  return structures.filter((structure) => structure.count > 0 && systemShows(structure, view) &&
    (region === 'all' || structure.regions?.includes(region)));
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
