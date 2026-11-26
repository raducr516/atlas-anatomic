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
    both: 'bilateral', midline: 'median central',
  };
  return normalize([
    structureName(structure), structure.name, structure.english, structure.latin, structure.id,
    sides[side] || side, categories[structure.category]?.label,
  ].filter(Boolean).join(' '));
}

export function visibleStructures(structures, activeCategories, depth, isolated) {
  if (isolated !== null) {
    const entry = structures.find((structure) => structure.id === isolated);
    const members = new Set(entry?.members || []);
    return structures.filter((structure) => structure.id === isolated || members.has(structure.id));
  }
  return structures.filter((structure) => activeCategories.has(structure.category) && structure.depth >= depth);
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
  if (!Array.isArray(structures) || !structures.length || !Array.isArray(layers) || !layers.length ||
      !bounds || !['min', 'max'].every((key) => Array.isArray(bounds[key]) && bounds[key].length === 3 && bounds[key].every(Number.isFinite)) ||
      bounds.min.some((min, axis) => min >= bounds.max[axis]) || buffer.byteLength % 36) {
    throw new Error('Catalogul sau fișierul de geometrie are un format neașteptat.');
  }
  let previousEnd = 0;
  const ids = new Set();
  for (const row of [...structures].sort((a, b) => a.start - b.start)) {
    if (ids.has(row.id) || !row.name || !categories[row.category] ||
        !Number.isInteger(row.depth) || row.depth < 0 || row.depth >= layers.length ||
        !Number.isInteger(row.start) || row.start % 3 || row.start < previousEnd ||
        !Number.isInteger(row.count) || row.count < 3 || row.count % 3 ||
        (row.start + row.count) * 12 > buffer.byteLength) {
      throw new Error('Structură anatomică invalidă în catalog.');
    }
    ids.add(row.id);
    previousEnd = row.start + row.count;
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
