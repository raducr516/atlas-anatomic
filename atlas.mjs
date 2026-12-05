import * as THREE from './vendor/three.module.min.js';
import {
  atlasPresets, buildTermLinker, categories, catalogSearch, computeMuscleAttachments, findBranches,
  normalize, prepareCatalog, prepareRegions, regionDefaultPreset, regions, searchIndex, sectionModes,
  sectionPosition, structureName, systemShows, systems, validateCatalog, visibleStructures,
} from './atlas-data.mjs';
import { colorFor, Viewer } from './viewer.mjs';

const $ = (id) => document.getElementById(id);
const viewButtons = [...document.querySelectorAll('[data-view]')];
const sectionButtons = [...document.querySelectorAll('[data-section]')];
const systemItems = new Map();
const labels = new Intl.NumberFormat('ro-RO');
const percentLabel = new Intl.NumberFormat('ro-RO', { maximumFractionDigits: 1 });
const romSort = new Intl.Collator('ro', { sensitivity: 'base', numeric: true });
const PAGE_SIZE = 65;
const MAX_UNDO = 32;

const state = {
  // key → { on, level }: a structure shows when its system is on and its level ≤ the system's level.
  systems: {},
  region: 'all',
  selected: null,
  isolated: null,
  hidden: new Set(),
  ghosted: new Set(),
  // the selected structure stays solid, everything else visible is faded to a translucent context
  spotlight: false,
  peekingHidden: false,
  attachmentMode: false,
  attachmentBones: new Set(),
  preAttachment: null,
  activeLandmark: null,
  section: 'off',
  positions: new Map(Object.keys(sectionModes).map((mode) => [mode, 50])),
  sign: 1,
  slice: false,
  panning: false,
  query: '',
  limit: PAGE_SIZE,
};
const undoStack = [];
const BODY = new URLSearchParams(location.search).get('corp') === 'femeie' ? 'f' : 'm';
const ASSET_VERSION = 'za-15';
const FEMALE_ASSET_VERSION = 'vhf-15';
const DETAIL_LABELS = {
  origine: 'Origine', insertie: 'Inserție', inervatie: 'Inervație', vascularizatie: 'Vascularizație',
  actiune: 'Acțiune', localizare: 'Localizare', repere: 'Repere', orificii: 'Găuri, canale și fisuri',
  articulatii: 'Articulații', raporturi: 'Raporturi', teritoriu: 'Teritoriu', ramuri: 'Ramuri', functie: 'Funcție',
  clinic: 'Aplicație clinică', traiect: 'Traiect', rol: 'Rol', tip: 'Tip', atasamente: 'Atașamente',
  structura: 'Structură', drenaj: 'Drenaj', continut: 'Conținut', fixare: 'Mijloace de fixare', 'drenaj limfatic': 'Drenaj limfatic',
};
let descriptions = { items: {}, byEnglish: {} };
let boneLandmarks = { m: {}, f: {} };
let catalog, viewer, positionsArray, sortedRows, rowById, searchIndexes, matchTerms;
let visible = new Set();
let effectiveGhosted = new Set();
let matches = [];
let renderedCount = 0;
let isolatedBounds = null;
let spotlightActive = false;
let toastTimer = 0;

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#icon-' + name);
  svg.append(use);
  return svg;
}

function span(text, className) {
  const node = document.createElement('span');
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Physical member IDs for a structure or group.
function physicalIds(entry) {
  if (!entry) return [];
  if (entry.count > 0) return [entry.id];
  return (entry.members || []).filter((id) => rowById.get(id)?.count > 0);
}

function snapshotState() {
  return {
    systems: Object.fromEntries(Object.entries(state.systems).map(([k, v]) => [k, { ...v }])),
    region: state.region,
    selected: state.selected,
    isolated: state.isolated,
    hidden: new Set(state.hidden),
    ghosted: new Set(state.ghosted),
    peekingHidden: state.peekingHidden,
    attachmentMode: state.attachmentMode,
    attachmentBones: new Set(state.attachmentBones),
  };
}

function pushUndo() {
  undoStack.push(snapshotState());
  if (undoStack.length > MAX_UNDO) undoStack.shift();
}

function undo() {
  const prev = undoStack.pop();
  if (!prev) return;
  state.systems = prev.systems;
  state.region = prev.region;
  $('regionSelect').value = prev.region;
  state.selected = prev.selected;
  state.isolated = prev.isolated;
  state.hidden = prev.hidden;
  state.ghosted = prev.ghosted;
  state.peekingHidden = prev.peekingHidden;
  state.attachmentMode = Boolean(prev.attachmentMode);
  state.attachmentBones = new Set(prev.attachmentBones || []);
  state.preAttachment = null;
  state.activeLandmark = null;
  applyGeometry();
  renderCatalog(false);
  showToast('Modificare anulată');
}

// Start like an atlas plate: the whole skeleton, every other system off.
function initialSystems() {
  return Object.fromEntries(Object.entries(catalog.systems).map(([key, meta]) =>
    [key, { on: key === 'skeletal' && meta.levels > 0, level: meta.defaultLevel }]));
}

function structureTitle(entry) {
  const side = ({ left: 'stânga', right: 'dreapta', l: 'stânga', r: 'dreapta' })[entry.side] || entry.side;
  return [structureName(entry), side].filter(Boolean).join(' · ');
}

function categoryTitle(entry) {
  if (entry.category === 'vessel' && entry.subtype === 'artery') return 'Arteră';
  if (entry.category === 'vessel' && entry.subtype === 'vein') return 'Venă';
  return categories[entry.category].singular;
}

function iconUse(id, className = 'icon') {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  svg.setAttribute('class', className);
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#' + id);
  svg.append(use);
  return svg;
}

function levelText(key) {
  const meta = catalog.systems[key];
  const level = state.systems[key].level;
  return { count: level + ' / ' + meta.levels, label: meta.levelLabels[level - 1] || 'Nivelul ' + level };
}

function buildSystemBar() {
  const bar = $('systemBar');
  bar.replaceChildren();
  systemItems.clear();
  for (const [key, ui] of Object.entries(systems)) {
    const meta = catalog.systems[key];
    const item = element('li', 'system');
    item.dataset.system = key;
    item.style.setProperty('--system', ui.color);
    const toggle = element('button', 'system-toggle');
    toggle.type = 'button';
    toggle.setAttribute('aria-pressed', 'false');
    toggle.append(iconUse('sys-' + key, 'icon system-icon'), span(ui.short, 'system-name'));
    if (!meta.levels) {
      toggle.disabled = true;
      toggle.title = 'Modelul acesta nu are structuri din ' + ui.label.toLowerCase();
    } else {
      toggle.title = ui.label;
    }
    toggle.addEventListener('click', () => toggleSystem(key));
    const stepper = element('div', 'system-stepper');
    stepper.setAttribute('role', 'group');
    stepper.setAttribute('aria-label', 'Niveluri · ' + ui.label);
    const deeper = key === 'muscular' ? 'Scoate stratul cel mai superficial' : 'Scade nivelul';
    const more = key === 'muscular' ? 'Adaugă un strat spre suprafață' : 'Crește nivelul';
    const minus = element('button', 'step');
    minus.type = 'button';
    minus.setAttribute('aria-label', deeper + ' · ' + ui.label);
    minus.append(iconUse('icon-minus'));
    minus.addEventListener('click', () => stepSystem(key, -1));
    const value = element('output', 'system-level');
    value.setAttribute('aria-live', 'off');
    const plus = element('button', 'step');
    plus.type = 'button';
    plus.setAttribute('aria-label', more + ' · ' + ui.label);
    plus.append(iconUse('icon-plus'));
    plus.addEventListener('click', () => stepSystem(key, 1));
    stepper.append(minus, value, plus);
    const caption = span('', 'system-caption');
    item.append(toggle, stepper, caption);
    systemItems.set(key, { item, toggle, stepper, minus, plus, value, caption });
    bar.append(item);
  }
}

function toggleSystem(key) {
  pushUndo();
  const system = state.systems[key];
  system.on = !system.on;
  state.isolated = null;
  state.limit = PAGE_SIZE;
  applyGeometry();
  renderCatalog();
  if (system.on) announceLevel(key);
  else showToast(systems[key].label + ' · oprit');
  frameVisible();
}

function stepSystem(key, delta) {
  const system = state.systems[key];
  const next = Math.min(catalog.systems[key].levels, Math.max(1, system.level + delta));
  if (next === system.level) return;
  pushUndo();
  system.level = next;
  system.on = true;
  state.isolated = null;
  state.limit = PAGE_SIZE;
  applyGeometry();
  renderCatalog();
  announceLevel(key);
}

function announceLevel(key) {
  const { count, label } = levelText(key);
  showToast(systems[key].label + ' · ' + label + (catalog.systems[key].levels > 1 ? ' (' + count + ')' : ''));
}

function showToast(text) {
  const toast = $('levelToast');
  toast.textContent = text;
  toast.classList.add('is-shown');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('is-shown'), 2600);
}

function updateSystemBar() {
  for (const [key, ui] of systemItems) {
    const system = state.systems[key];
    const meta = catalog.systems[key];
    const active = state.isolated === null
      ? system.on
      : catalog.structures.some((entry) => entry.system === key && visible.has(entry.id));
    ui.item.classList.toggle('is-on', active);
    ui.toggle.setAttribute('aria-pressed', String(active));
    const stepped = active && state.isolated === null && meta.levels > 1;
    ui.stepper.hidden = !stepped;
    ui.caption.hidden = !(active && state.isolated === null && meta.levels);
    if (!meta.levels) continue;
    const { count, label } = levelText(key);
    ui.value.textContent = count;
    ui.value.setAttribute('aria-label', label + ', ' + count.replace(' / ', ' din '));
    ui.caption.textContent = label;
    ui.minus.disabled = system.level <= 1;
    ui.plus.disabled = system.level >= meta.levels;
    ui.toggle.title = ui.item.dataset.title = systems[key].label + (active ? ' · ' + label : '');
  }
}

function buildRegions() {
  const select = $('regionSelect');
  select.replaceChildren(new Option('Corp întreg', 'all'));
  for (const key of Object.keys(regions)) {
    const option = new Option(regions[key], key);
    option.disabled = !catalog.structures.some((entry) => entry.count > 0 && entry.regions?.includes(key));
    select.append(option);
  }
  select.addEventListener('change', () => setRegion(select.value));

  const presetSel = $('presetSelect');
  presetSel.replaceChildren(new Option('Vederi presetate…', ''));
  const globalGroup = document.createElement('optgroup');
  globalGroup.label = 'Corp întreg';
  const regionalGroup = document.createElement('optgroup');
  regionalGroup.label = 'Planșe pe regiuni';
  for (const preset of atlasPresets) {
    const opt = new Option(preset.label, preset.id);
    (preset.region === 'all' ? globalGroup : regionalGroup).append(opt);
  }
  presetSel.append(globalGroup, regionalGroup);
  presetSel.addEventListener('change', () => {
    if (!presetSel.value) return;
    applyPreset(presetSel.value);
    presetSel.value = '';
  });
}

function applyPreset(presetId) {
  const preset = atlasPresets.find((p) => p.id === presetId);
  if (!preset) return;
  pushUndo();
  state.isolated = null;
  state.hidden.clear();
  state.ghosted.clear();
  state.peekingHidden = false;
  state.region = preset.region;
  $('regionSelect').value = preset.region;
  for (const [key, meta] of Object.entries(catalog.systems)) {
    const spec = preset.systems[key];
    if (spec && meta.levels > 0) {
      state.systems[key] = {
        on: true,
        level: spec === 'max' ? meta.defaultLevel : Math.min(meta.levels, Math.max(1, spec)),
      };
    } else {
      state.systems[key] = { on: false, level: meta.defaultLevel };
    }
  }
  if (preset.ghost) {
    for (const s of catalog.structures) {
      if (s.count <= 0) continue;
      if (preset.ghostSide && s.side && s.side !== preset.ghostSide) continue;
      if (preset.ghost.test(String(s.english || s.name || '').toLowerCase())) {
        state.ghosted.add(s.id);
      }
    }
  }
  state.limit = PAGE_SIZE;
  applyGeometry();
  renderCatalog();
  const dir = preset.direction ? new THREE.Vector3(...preset.direction).normalize() : VIEWS.front;
  if (state.region === 'all') frameBody(dir);
  else void viewer.frame(regionBox(state.region), { direction: dir, duration: 520 });
  showToast('Planșă · ' + preset.label);
}

function regionBox(key) {
  if (key === 'all') return null;
  const box = new THREE.Box3();
  for (const entry of viewer.visible) if (entry.bounds) box.union(new THREE.Box3(new THREE.Vector3(...entry.bounds.min), new THREE.Vector3(...entry.bounds.max)));
  const { min, max } = catalog.regions[key].bounds;
  const area = new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
  const framed = box.isEmpty() || box.clone().intersect(area).isEmpty() ? area : box.intersect(area);
  return framed.expandByVector(framed.getSize(new THREE.Vector3()).multiplyScalar(.2));
}

const VIEWS = {
  front: new THREE.Vector3(0, 0, 1), back: new THREE.Vector3(0, 0, -1),
  left: new THREE.Vector3(1, 0, 0), right: new THREE.Vector3(-1, 0, 0),
};

function frameBody(direction) {
  const { min, max } = catalog.bounds;
  const box = new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
  const stage = $('stage');
  if (stage.clientWidth < 600) box.max.y += (max[1] - min[1]) * .16;
  viewer.fit(box, direction);
}

function frameVisible() {
  if (state.region !== 'all' || !visible.size) return;
  const box = new THREE.Box3();
  for (const id of visible) {
    const bounds = viewer.boundsFor(id);
    if (bounds) box.union(new THREE.Box3(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max)));
  }
  if (box.isEmpty()) return;
  const full = catalog.bounds;
  const size = box.getSize(new THREE.Vector3());
  if (size.y > (full.max[1] - full.min[1]) * .85) return frameBody(viewer.getDirection().clone());
  viewer.fit(box, viewer.getDirection().clone());
}

function frameRegion() {
  if (state.region === 'all') return frameBody();
  const direction = state.region === 'back' ? new THREE.Vector3(0, 0, -1)
    : Math.abs(viewer.getDirection().y) > .9 ? new THREE.Vector3(0, 0, 1) : undefined;
  viewer.fit(regionBox(state.region), direction);
}

function setRegion(key, frame = true) {
  pushUndo();
  state.region = key;
  state.isolated = null;
  state.limit = PAGE_SIZE;
  $('regionSelect').value = key;
  applyGeometry();
  renderCatalog();
  if (frame) frameRegion();
}

function isHiddenEntry(entry) {
  const ids = physicalIds(entry);
  return ids.length > 0 && ids.every((id) => state.hidden.has(id));
}

function isGhostedEntry(entry) {
  const ids = physicalIds(entry);
  return ids.length > 0 && ids.every((id) => state.ghosted.has(id));
}

function toggleHideSelected() {
  const entry = rowById.get(state.selected);
  if (!entry) return;
  const ids = physicalIds(entry);
  if (!ids.length) return;
  pushUndo();
  const currentlyHidden = ids.every((id) => state.hidden.has(id));
  if (currentlyHidden) {
    for (const id of ids) state.hidden.delete(id);
    showToast(structureName(entry) + ' · reafișat');
  } else {
    for (const id of ids) {
      state.hidden.add(id);
      state.ghosted.delete(id);
    }
    if (state.isolated === entry.id) state.isolated = null;
    if (!state.peekingHidden) state.selected = null;
    showToast(structureName(entry) + ' · ascuns');
  }
  applyGeometry();
  renderCatalog(false);
}

function toggleGhostSelected() {
  const entry = rowById.get(state.selected);
  if (!entry) return;
  const ids = physicalIds(entry);
  if (!ids.length) return;
  pushUndo();
  const allGhosted = ids.every((id) => state.ghosted.has(id));
  for (const id of ids) {
    state.hidden.delete(id);
    if (allGhosted) state.ghosted.delete(id);
    else state.ghosted.add(id);
  }
  applyGeometry();
  renderCatalog(false);
  showToast(structureName(entry) + (allGhosted ? ' · opac' : ' · estompat'));
}

const FADE_KEY = 'atlas.fadeOnSearch';
function fadeOnSearch() {
  try { return localStorage.getItem(FADE_KEY) !== '0'; } catch { return true; }
}

function toggleSpotlight() {
  if (!state.selected || state.isolated !== null) return;
  state.spotlight = !state.spotlight;
  applyGeometry();
  showToast(state.spotlight ? 'Celelalte structuri sunt estompate' : 'Structurile sunt din nou opace');
}

function showAllStructures() {
  if (!state.hidden.size && !state.ghosted.size && state.isolated === null && !state.peekingHidden) return;
  pushUndo();
  state.isolated = null;
  state.hidden.clear();
  state.ghosted.clear();
  state.peekingHidden = false;
  applyGeometry();
  renderCatalog(false);
  showToast('Toate structurile ascunse și estompate au fost restabilite');
}

function togglePeekHidden() {
  if (!state.hidden.size && !state.peekingHidden) return;
  state.peekingHidden = !state.peekingHidden;
  applyGeometry();
  renderCatalog(false);
  showToast(state.peekingHidden ? 'Structurile ascunse sunt afișate transparent' : 'Structurile ascunse sunt din nou mascate');
}

const sketch = {
  active: false,
  eraser: false,
  color: '#f4b03c',
  strokes: [],
  current: null,
};

function redrawSketch() {
  const canvas = $('sketchCanvas');
  if (!canvas) return;
  const stage = $('stage');
  const w = stage.clientWidth || 1;
  const h = stage.clientHeight || 1;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const all = sketch.current ? [...sketch.strokes, sketch.current] : sketch.strokes;
  for (const s of all) {
    if (!s.pts.length) continue;
    ctx.save();
    ctx.globalCompositeOperation = s.eraser ? 'destination-out' : 'source-over';
    ctx.strokeStyle = s.eraser ? '#000' : s.color;
    ctx.fillStyle = s.eraser ? '#000' : s.color;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const baseW = s.eraser ? 20 : 3.2;
    if (s.pts.length === 1) {
      const [u, v, pr] = s.pts[0];
      ctx.beginPath();
      ctx.arc(u * w, v * h, baseW * (0.4 + 0.5 * pr), 0, Math.PI * 2);
      ctx.fill();
    } else {
      for (let i = 1; i < s.pts.length; i++) {
        const [u0, v0, p0] = s.pts[i - 1];
        const [u1, v1, p1] = s.pts[i];
        ctx.lineWidth = baseW * (0.55 + 0.85 * ((p0 + p1) * 0.5));
        ctx.beginPath();
        ctx.moveTo(u0 * w, v0 * h);
        ctx.lineTo(u1 * w, v1 * h);
        ctx.stroke();
      }
    }
    ctx.restore();
  }
  canvas.hidden = !sketch.active && sketch.strokes.length === 0 && !sketch.current;
  $('sketchUndo').disabled = sketch.strokes.length === 0;
  $('sketchClear').disabled = sketch.strokes.length === 0;
  updateVisibilityBar();
}

function setDrawMode(on) {
  sketch.active = Boolean(on);
  $('stage').classList.toggle('is-drawing', sketch.active);
  $('drawButton').setAttribute('aria-pressed', String(sketch.active));
  $('sketchBar').hidden = !sketch.active;
  if (sketch.active && state.panning) setPan(false);
  viewer?.setOrbitEnabled(!sketch.active);
  redrawSketch();
  if (sketch.active) showToast('Mod creion activ · desenează pe ecran (D sau Gata pentru ieșire)');
}

function clearSketch(silent = false) {
  sketch.strokes.length = 0;
  sketch.current = null;
  redrawSketch();
  if (!silent) showToast('Adnotările au fost șterse');
}

function exportStudyPng() {
  if (!viewer) return;
  const stage = $('stage');
  const w = stage.clientWidth || 1280;
  const h = stage.clientHeight || 800;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const out = document.createElement('canvas');
  out.width = Math.round(w * dpr);
  out.height = Math.round(h * dpr);
  const ctx = out.getContext('2d');
  ctx.scale(dpr, dpr);
  const grad = ctx.createRadialGradient(w * 0.5, h * 0.45, 10, w * 0.5, h * 0.45, Math.max(w, h) * 0.65);
  grad.addColorStop(0, '#0d1317');
  grad.addColorStop(1, '#030506');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
  viewer.drawToCanvas(ctx, w, h);
  const sc = $('sketchCanvas');
  if (sc && !sc.hidden && sketch.strokes.length) ctx.drawImage(sc, 0, 0, w, h);
  const entry = rowById?.get(state.selected);
  const caption = [
    'Atlas anatomic 3D',
    BODY === 'f' ? 'Corp feminin' : 'Corp masculin',
    entry ? structureTitle(entry) : (state.region === 'all' ? 'Ansamblu' : regions[state.region]),
  ].filter(Boolean).join(' · ');
  ctx.font = '500 12px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillStyle = 'rgba(147, 161, 171, 0.85)';
  ctx.fillText(caption, 20, h - 16);
  const slugName = entry ? entry.id : state.region;
  const link = document.createElement('a');
  link.download = `atlas-3d-${BODY === 'f' ? 'femeie' : 'barbat'}-${slugName}.png`;
  link.href = out.toDataURL('image/png');
  link.click();
  showToast('Planșa a fost salvată ca PNG');
}

function setupSketchEvents() {
  const canvas = $('sketchCanvas');
  let activePointer = null;
  const normPt = (e) => {
    const r = canvas.getBoundingClientRect();
    const pr = e.pointerType === 'pen' ? Math.max(0.15, e.pressure || 0.5) : 0.55;
    return [(e.clientX - r.left) / Math.max(1, r.width), (e.clientY - r.top) / Math.max(1, r.height), pr];
  };
  canvas.addEventListener('pointerdown', (e) => {
    if (!sketch.active || (e.pointerType === 'mouse' && e.button !== 0)) return;
    if (activePointer !== null) return;
    activePointer = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    sketch.current = { color: sketch.color, eraser: sketch.eraser, pts: [normPt(e)] };
    redrawSketch();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (e.pointerId !== activePointer || !sketch.current) return;
    const pt = normPt(e);
    const prev = sketch.current.pts[sketch.current.pts.length - 1];
    if (Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > 0.0015) {
      sketch.current.pts.push(pt);
      redrawSketch();
    }
  });
  const finish = (e) => {
    if (e.pointerId !== activePointer) return;
    if (sketch.current?.pts.length) sketch.strokes.push(sketch.current);
    sketch.current = null;
    activePointer = null;
    redrawSketch();
  };
  canvas.addEventListener('pointerup', finish);
  canvas.addEventListener('pointercancel', finish);
  new ResizeObserver(() => { if (sketch.strokes.length || sketch.active) redrawSketch(); }).observe($('stage'));
}

function updateVisibilityBar() {
  const hasMods = state.hidden.size > 0 || state.ghosted.size > 0 || state.isolated !== null || state.peekingHidden;
  const hasSketch = !sketch.active && sketch.strokes.length > 0;
  $('visibilityBar').hidden = sketch.active || (!hasMods && undoStack.length === 0 && !hasSketch);
  $('undoButton').disabled = undoStack.length === 0;
  $('peekHiddenButton').hidden = state.hidden.size === 0 && !state.peekingHidden;
  $('peekHiddenButton').setAttribute('aria-pressed', String(state.peekingHidden));
  $('peekHiddenLabel').textContent = state.hidden.size > 0
    ? `Arată ascunsele (${labels.format(state.hidden.size)})`
    : 'Arată ascunsele';
  $('showAllButton').hidden = !hasMods;
  $('clearSketchQuick').hidden = !hasSketch;
}

function resultRow(entry) {
  const li = document.createElement('li');
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'result-row';
  button.dataset.id = entry.id;
  button.dataset.visible = String(visible.has(entry.id));
  if (isHiddenEntry(entry)) button.dataset.hidden = 'true';
  else if (isGhostedEntry(entry)) button.dataset.ghosted = 'true';
  button.style.setProperty('--category', colorFor(entry));
  if (entry.id === state.selected) button.setAttribute('aria-current', 'true');
  const label = span(structureTitle(entry), 'row-name');
  const group = span('', 'row-text');
  group.append(label, span(categoryTitle(entry), 'row-caption'));
  button.append(span('', 'category-dot'), group, icon('angle'));
  button.addEventListener('click', () => {
    select(entry.id, true);
    if (window.matchMedia('(max-width: 650px)').matches) $('stage').scrollIntoView({ block: 'start' });
  });
  li.append(button);
  return li;
}

function renderCatalog(resetScroll = true) {
  const query = state.query.trim();
  const eligible = query
    ? sortedRows
    : sortedRows.filter((e) => isVisible(e) || (state.peekingHidden && isHiddenEntry(e)));
  matches = catalogSearch(eligible, query, searchIndexes);
  if (query) prioritizeNames(query);
  const selected = matches.findIndex((entry) => entry.id === state.selected);
  if (!resetScroll && selected >= state.limit) state.limit = selected + 1;
  if (resetScroll) $('resultScroll').scrollTop = 0;
  $('resultList').replaceChildren();
  renderedCount = 0;
  appendResults();
  $('catalogCount').textContent = labels.format(matches.length);
  $('emptyResults').hidden = matches.length > 0;
  $('emptyResults').textContent = query
    ? 'Nu am găsit structuri pentru această căutare.'
    : 'Activează un sistem sau caută o structură în atlas.';
}

function prioritizeNames(query) {
  const words = normalize(query).trim().split(/\s+/);
  const sides = new Set(['stanga', 'dreapta', 'left', 'right', 'sinister', 'dexter', 'bilateral']);
  const noSide = words.filter((word) => !sides.has(word));
  const phrase = noSide.join(' ');
  if (!phrase) return;
  const weighted = matches.map((entry) => {
    const primary = [structureName(entry), entry.english, entry.latin].map(normalize);
    const withAliases = [...primary, ...(entry.aliases || []).map(normalize)];
    const joined = withAliases.join(' ');
    const score = primary.includes(phrase) ? 0
      : primary.some((name) => name.startsWith(phrase)) ? 1
      : noSide.every((w) => joined.includes(w)) ? 2
      : 3;
    return { entry, score };
  });
  matches = weighted.sort((a, b) => a.score - b.score).map(({ entry }) => entry);
}

function appendResults() {
  const fragment = document.createDocumentFragment();
  const end = Math.min(matches.length, state.limit);
  for (; renderedCount < end; renderedCount++) fragment.append(resultRow(matches[renderedCount]));
  $('resultList').append(fragment);
  $('moreButton').hidden = renderedCount >= matches.length;
}

function exitAttachmentMode(restoreScene = false) {
  if (!state.attachmentMode) return;
  const prev = state.preAttachment;
  state.attachmentMode = false;
  state.attachmentBones.clear();
  state.preAttachment = null;
  if (restoreScene && prev) {
    state.systems = prev.systems;
    state.region = prev.region;
    $('regionSelect').value = prev.region;
    state.isolated = prev.isolated;
    state.hidden = prev.hidden;
    state.ghosted = prev.ghosted;
    state.peekingHidden = prev.peekingHidden;
  }
}

function applyGeometry() {
  let rows = visibleStructures(catalog.structures, state.systems, state.region, state.isolated, state.hidden, state.peekingHidden);
  const selEntry = rowById.get(state.selected);
  if (state.attachmentMode && selEntry?.category === 'muscle') {
    const selIds = new Set(physicalIds(selEntry));
    const rowSet = new Set(rows.map((r) => r.id));
    if (state.isolated === null) {
      rows = rows.filter((r) => r.category !== 'muscle' || selIds.has(r.id));
    }
    for (const bid of state.attachmentBones) {
      const bRow = rowById.get(bid);
      if (bRow && bRow.count > 0 && !rowSet.has(bid)) {
        rows.push(bRow);
        rowSet.add(bid);
      }
    }
    for (const pid of selIds) {
      const mRow = rowById.get(pid);
      if (mRow && !rowSet.has(pid)) rows.push(mRow);
    }
  } else if (state.attachmentMode) {
    exitAttachmentMode(false);
  }
  visible = new Set(rows.map((row) => row.id));
  effectiveGhosted = new Set(state.ghosted);
  if (state.peekingHidden) {
    for (const id of state.hidden) effectiveGhosted.add(id);
  }
  if (state.attachmentMode && selEntry?.category === 'muscle') {
    for (const pid of physicalIds(selEntry)) effectiveGhosted.add(pid);
  }
  if (state.isolated === null && !isVisible(selEntry)) state.selected = null;
  if (!state.selected) state.spotlight = false;
  spotlightActive = state.spotlight && state.isolated === null && !state.attachmentMode && !state.peekingHidden;
  if (spotlightActive) {
    const keep = new Set(physicalIds(selEntry));
    for (const id of state.ghosted) keep.delete(id);
    if (keep.size) effectiveGhosted = new Set(rows.filter((row) => !keep.has(row.id)).map((row) => row.id));
    else spotlightActive = false;
  }
  viewer.setVisible(rows, effectiveGhosted, spotlightActive);
  isolatedBounds = state.isolated === null ? null : viewer.boundsFor(state.isolated);
  if (state.section !== 'off') updateSection();
  updateSystemBar();
  updateVisibilityBar();
  updateReadout();
  updateSelection();
  $('visibleCount').textContent = rows.length === 1
    ? '1 structură vizibilă'
    : labels.format(rows.length) + ' structuri vizibile';
  showNotice(rows.length ? '' : state.region === 'all'
    ? 'Pornește un sistem din bară sau alege o structură din catalog.'
    : 'Niciun sistem pornit nu are structuri în regiunea aleasă.');
}

function isVisible(entry) {
  return Boolean(entry && (visible.has(entry.id) ||
    (entry.count === 0 && entry.members.some((id) => visible.has(id)))));
}

function select(id, fromCatalog = false) {
  const entry = rowById.get(id);
  state.activeLandmark = null;
  if (state.attachmentMode && id !== state.selected) {
    exitAttachmentMode(true);
  }
  if (!entry) {
    if (state.isolated === null) state.selected = null;
    if (state.spotlight && !state.selected) applyGeometry();
    else updateSelection();
    updateCatalogSelection();
    return;
  }
  state.selected = id;
  if (fromCatalog && fadeOnSearch()) state.spotlight = true;
  // Selecting explicitly from search/catalog un-hides a hidden structure so the user can study it.
  if (fromCatalog && isHiddenEntry(entry)) {
    for (const pid of physicalIds(entry)) state.hidden.delete(pid);
  }
  if (state.isolated !== null && isVisible(entry)) {
    updateSelection();
    updateCatalogSelection();
  } else if (state.isolated !== null) {
    state.isolated = id;
    applyGeometry();
    renderCatalog(false);
  } else if (!isVisible(entry)) {
    reveal(entry);
    applyGeometry();
    renderCatalog(false);
  } else {
    // the faded context is rebuilt around the new selection
    if (state.spotlight) applyGeometry();
    else updateSelection();
    updateCatalogSelection();
  }
  if (fromCatalog) viewer.focus(id, { isolated: state.isolated !== null });
}

function reveal(entry) {
  const rows = entry.count === 0 ? entry.members.map((id) => rowById.get(id)).filter(Boolean) : [entry];
  for (const row of rows) {
    state.hidden.delete(row.id);
    if (systemShows(row, state.systems)) continue;
    const keys = [row.system, ...(row.alsoIn || [])].filter((key) => state.systems[key]);
    const key = keys.find((candidate) => state.systems[candidate].on) || keys[0];
    if (!key) continue;
    const system = state.systems[key];
    system.level = system.on ? Math.max(system.level, row.level) : row.level;
    system.on = true;
    announceLevel(key);
  }
  if (state.region !== 'all' && !rows.some((row) => row.regions?.includes(state.region))) {
    state.region = 'all';
    $('regionSelect').value = 'all';
  }
}

function updateCatalogSelection() {
  for (const button of $('resultList').querySelectorAll('button[data-id]')) {
    if (button.dataset.id === state.selected) button.setAttribute('aria-current', 'true');
    else button.removeAttribute('aria-current');
  }
}

function describe(entry) {
  return descriptions.items?.[entry.descriptionId || entry.id] || descriptions.byEnglish?.[entry.english] || null;
}

const muscleAttachmentCache = new Map();
const boneLandmarkCache = new Map();
let indexedMuscles = null;

function cachedMuscleAttachments(entry, info) {
  if (!entry || entry.category !== 'muscle') return null;
  if (muscleAttachmentCache.has(entry.id)) return muscleAttachmentCache.get(entry.id);
  const res = computeMuscleAttachments(positionsArray, catalog.structures, entry, info);
  muscleAttachmentCache.set(entry.id, res);
  return res;
}

function getMuscleTextIndex() {
  if (indexedMuscles) return indexedMuscles;
  indexedMuscles = [];
  for (const m of catalog.structures) {
    if (m.category !== 'muscle' || m.count <= 0) continue;
    const mInfo = describe(m);
    if (!mInfo?.details) continue;
    const oText = normalize(mInfo.details.origine || '');
    const iText = normalize(mInfo.details.insertie || '');
    if (oText || iText) indexedMuscles.push({ m, mInfo, oText, iText });
  }
  return indexedMuscles;
}

function restrictPatchRadius(coords, maxRadius = 0.020) {
  const triCount = Math.floor(coords.length / 9);
  if (triCount === 0) return { array: new Float32Array(0), voxels: new Set() };
  const cx = new Float32Array(triCount);
  const cy = new Float32Array(triCount);
  const cz = new Float32Array(triCount);
  for (let t = 0; t < triCount; t++) {
    const b = t * 9;
    cx[t] = (coords[b] + coords[b + 3] + coords[b + 6]) / 3;
    cy[t] = (coords[b + 1] + coords[b + 4] + coords[b + 7]) / 3;
    cz[t] = (coords[b + 2] + coords[b + 5] + coords[b + 8]) / 3;
  }
  // Find densest cluster center (medoid within maxRadius) so multi-site attachments focus on the core landmark
  const r2 = maxRadius * maxRadius;
  const stride = Math.max(1, Math.floor(triCount / 80));
  let bestIdx = 0, bestHits = -1;
  for (let i = 0; i < triCount; i += stride) {
    let hits = 0;
    for (let j = 0; j < triCount; j += stride) {
      const dx = cx[i] - cx[j], dy = cy[i] - cy[j], dz = cz[i] - cz[j];
      if (dx * dx + dy * dy + dz * dz <= r2) hits++;
    }
    if (hits > bestHits) { bestHits = hits; bestIdx = i; }
  }
  const mx = cx[bestIdx], my = cy[bestIdx], mz = cz[bestIdx];
  const kept = [];
  const voxels = new Set();
  const VCELL = 0.005;
  for (let t = 0; t < triCount; t++) {
    const dx = cx[t] - mx, dy = cy[t] - my, dz = cz[t] - mz;
    if (dx * dx + dy * dy + dz * dz > r2) continue;
    const b = t * 9;
    for (let k = 0; k < 9; k++) kept.push(coords[b + k]);
    voxels.add(`${Math.floor(cx[t] / VCELL)},${Math.floor(cy[t] / VCELL)},${Math.floor(cz[t] / VCELL)}`);
  }
  return { array: new Float32Array(kept), voxels };
}

function splitTopLevel(textVal) {
  const out = [];
  let buf = '';
  let depth = 0;
  for (const ch of String(textVal || '')) {
    if (ch === '(') { depth++; buf += ch; }
    else if (ch === ')') { depth = Math.max(0, depth - 1); buf += ch; }
    else if ((ch === ',' || ch === ';') && depth === 0) {
      const s = buf.trim();
      if (s) out.push(s);
      buf = '';
    } else {
      buf += ch;
    }
  }
  const tail = buf.trim();
  if (tail) out.push(tail);
  return out;
}

function landmarkKey(rawItem) {
  return normalize(String(rawItem || '').replace(/\([^)]*\)/g, ' ').split(/[—–]/)[0]).replace(/\s+/g, ' ').trim();
}

function buildPatchFromSpheres(boneEntry, spheres, isForamen = false) {
  if (!Array.isArray(spheres) || !spheres.length) return null;
  const pIds = physicalIds(boneEntry);
  if (!pIds.length) return null;
  const coords = [];
  let dx = 0, dy = 0, dz = 0, dn = 0;
  for (const sp of spheres) {
    const [cx, cy, cz, rad, nx = 0, ny = 0, nz = 0] = sp;
    const hasN = (nx * nx + ny * ny + nz * nz) > 0.04;
    let rCur = rad || 0.012;
    let picked = [];
    for (let pass = 0; pass < 2 && picked.length < 27; pass++) {
      picked = [];
      const r2 = rCur * rCur;
      for (const pid of pIds) {
        const bRow = rowById.get(pid);
        if (!bRow || bRow.count <= 0) continue;
        const end = (bRow.start + bRow.count) * 3;
        for (let i = bRow.start * 3; i < end; i += 9) {
          const ax = positionsArray[i], ay = positionsArray[i + 1], az = positionsArray[i + 2];
          const bx = positionsArray[i + 3], by = positionsArray[i + 4], bz = positionsArray[i + 5];
          const gx = positionsArray[i + 6], gy = positionsArray[i + 7], gz = positionsArray[i + 8];
          const mx = (ax + bx + gx) / 3 - cx;
          const my = (ay + by + gy) / 3 - cy;
          const mz = (az + bz + gz) / 3 - cz;
          if (mx * mx + my * my + mz * mz > r2) continue;
          const ux = bx - ax, uy = by - ay, uz = bz - az;
          const vx = gx - ax, vy = gy - ay, vz = gz - az;
          let fnx = uy * vz - uz * vy;
          let fny = uz * vx - ux * vz;
          let fnz = ux * vy - uy * vx;
          const fl = Math.hypot(fnx, fny, fnz);
          if (fl < 1e-12) continue;
          fnx /= fl; fny /= fl; fnz /= fl;
          if (hasN && (fnx * nx + fny * ny + fnz * nz) < (pass === 0 ? -0.05 : -0.35)) continue;
          const off = 0.00018;
          picked.push(
            ax + fnx * off, ay + fny * off, az + fnz * off,
            bx + fnx * off, by + fny * off, bz + fnz * off,
            gx + fnx * off, gy + fny * off, gz + fnz * off,
          );
          dx += fnx; dy += fny; dz += fnz; dn++;
        }
      }
      rCur *= 1.55;
    }
    for (let k = 0; k < picked.length; k++) coords.push(picked[k]);
  }
  if (!coords.length) return null;
  const arr = new Float32Array(coords);
  const dir = dn > 0 ? new THREE.Vector3(dx / dn, dy / dn, dz / dn) : null;
  if (dir && dir.lengthSq() > 1e-4) dir.normalize();
  return {
    patch: isForamen
      ? { origin: arr, insertion: new Float32Array(0) }
      : { origin: new Float32Array(0), insertion: arr },
    dir,
  };
}

function frameBoneLandmark(boneEntry, patchObj) {
  if (!viewer || !patchObj?.patch) return;
  const arr = patchObj.patch.origin?.length ? patchObj.patch.origin : patchObj.patch.insertion;
  if (!arr?.length) return;
  const box = new THREE.Box3();
  for (let i = 0; i < arr.length; i += 3) {
    box.expandByPoint(new THREE.Vector3(arr[i], arr[i + 1], arr[i + 2]));
  }
  // Expand slightly with bone context so the landmark is clearly situated on its bone
  const bBox = new THREE.Box3();
  for (const pid of physicalIds(boneEntry)) {
    const b = viewer.boundsFor(pid);
    if (b) bBox.union(new THREE.Box3(new THREE.Vector3(...b.min), new THREE.Vector3(...b.max)));
  }
  if (!bBox.isEmpty()) {
    const bSize = bBox.getSize(new THREE.Vector3()).length();
    box.expandByScalar(Math.max(0.018, bSize * 0.22));
    box.intersect(bBox.clone().expandByScalar(0.025));
  }
  let dir = patchObj.dir ? patchObj.dir.clone() : viewer.getDirection().clone();
  if (Math.abs(dir.y) > 0.94) {
    dir.z += dir.z >= 0 ? 0.30 : -0.30;
    dir.normalize();
  }
  if (!box.isEmpty()) void viewer.frame(box, { direction: dir, duration: 440, padding: 0.35 });
}

// Compute & cache localized 3D bone landmarks (uses bone-landmarks.json + muscle fallback).
function getBoneLandmarks(boneEntry, textVal, fieldKey = 'repere') {
  const cacheKey = boneEntry.id + ':' + fieldKey;
  if (boneLandmarkCache.has(cacheKey)) return boneLandmarkCache.get(cacheKey);
  const items = splitTopLevel(textVal);
  const isForamen = fieldKey === 'orificii';
  const precomp = boneLandmarks?.[BODY]?.[boneEntry.id] || null;
  const stopWords = new Set(['fata', 'marginea', 'marginile', 'procesul', 'procesele', 'partea', 'portiunea', 'unghiul']);
  const muscles = getMuscleTextIndex();
  const pairCache = new Map();

  const resolved = items.map((item) => {
    const nkey = landmarkKey(item);
    if (precomp && precomp[nkey]) {
      const built = buildPatchFromSpheres(boneEntry, precomp[nkey], isForamen);
      if (built) return { item, direct: null, patch: built.patch, dir: built.dir };
    }

    const direct = matchTerms?.(item, boneEntry.side, ['bone', 'cartilage', 'joint'])
      .find((s) => s.id !== boneEntry.id) || null;
    if (direct) return { item, direct, patch: null, dir: null };

    const normPhrase = normalize(nkey).replace(/\b(al|a|ai|ale|si|cu|de|pe|la|sau|cel|cea)\b/g, ' ').trim();
    const rawTokens = normPhrase.split(/\s+/).filter((w) => w.length >= 4);
    const specific = rawTokens.filter((w) => !stopWords.has(w));
    if (!specific.length) return { item, direct: null, patch: null, dir: null };

    const origCoords = [], insCoords = [];
    for (const { m, mInfo, oText, iText } of muscles) {
      if (boneEntry.side && m.side && m.side !== boneEntry.side) continue;
      if (!m.bounds || !boneEntry.bounds) continue;
      if (m.bounds.max[0] + 0.025 < boneEntry.bounds.min[0] || m.bounds.min[0] - 0.025 > boneEntry.bounds.max[0] ||
          m.bounds.max[1] + 0.025 < boneEntry.bounds.min[1] || m.bounds.min[1] - 0.025 > boneEntry.bounds.max[1] ||
          m.bounds.max[2] + 0.025 < boneEntry.bounds.min[2] || m.bounds.min[2] - 0.025 > boneEntry.bounds.max[2]) continue;
      const hitO = rawTokens.every((t) => oText.includes(t.slice(0, Math.max(4, t.length - 2))));
      const hitI = rawTokens.every((t) => iText.includes(t.slice(0, Math.max(4, t.length - 2))));
      if (!hitO && !hitI) continue;
      let att = pairCache.get(m.id);
      if (att === undefined) {
        att = computeMuscleAttachments(positionsArray, [boneEntry, m], m, mInfo);
        pairCache.set(m.id, att);
      }
      if (hitO && att?.origin?.length) for (let k = 0; k < att.origin.length; k++) origCoords.push(att.origin[k]);
      if (hitI && att?.insertion?.length) for (let k = 0; k < att.insertion.length; k++) insCoords.push(att.insertion[k]);
    }
    if (!origCoords.length && !insCoords.length) return { item, direct: null, patch: null, dir: null };
    const combined = origCoords.concat(insCoords);
    const restricted = restrictPatchRadius(combined, 0.020);
    if (!restricted.array.length || restricted.voxels.size === 0) return { item, direct: null, patch: null, dir: null };
    return {
      item,
      direct: null,
      patch: isForamen
        ? { origin: restricted.array, insertion: new Float32Array(0) }
        : { origin: new Float32Array(0), insertion: restricted.array },
      dir: null,
    };
  });

  boneLandmarkCache.set(cacheKey, resolved);
  return resolved;
}

function frameMuscleAttachments(entry, attachments) {
  const box = new THREE.Box3();
  for (const pid of physicalIds(entry)) {
    const b = viewer.boundsFor(pid);
    if (b) box.union(new THREE.Box3(new THREE.Vector3(...b.min), new THREE.Vector3(...b.max)));
  }
  let px = 0, py = 0, pz = 0, pn = 0;
  for (const arr of [attachments.origin, attachments.insertion]) {
    for (let i = 0; i < arr.length; i += 3) {
      const x = arr[i], y = arr[i + 1], z = arr[i + 2];
      box.expandByPoint(new THREE.Vector3(x, y, z));
      px += x; py += y; pz += z; pn++;
    }
  }
  let bx = 0, by = 0, bz = 0, bn = 0;
  for (const bid of attachments.boneIds) {
    const b = viewer.boundsFor(bid);
    if (b) {
      bx += (b.min[0] + b.max[0]) * 0.5;
      by += (b.min[1] + b.max[1]) * 0.5;
      bz += (b.min[2] + b.max[2]) * 0.5;
      bn++;
    }
  }
  let dir = viewer.getDirection().clone();
  if (pn > 0 && bn > 0) {
    const ox = px / pn - bx / bn;
    const oy = py / pn - by / bn;
    const oz = pz / pn - bz / bn;
    const cand = new THREE.Vector3(
      ox * 0.85,
      THREE.MathUtils.clamp(oy * 0.25, -0.22, 0.22),
      Math.abs(oz) < 0.008 ? (dir.z >= 0 ? 0.55 : -0.55) : oz,
    );
    if (cand.lengthSq() > 1e-5) dir = cand.normalize();
  }
  if (!box.isEmpty()) void viewer.frame(box, { direction: dir, duration: 480, padding: 0.28 });
}

function toggleAttachmentMode(entry, attachments) {
  if (!entry || !attachments) return;
  if (state.attachmentMode) {
    pushUndo();
    exitAttachmentMode(true);
    applyGeometry();
    renderCatalog(false);
    showToast('Vizualizare normală restabilită');
    return;
  }
  pushUndo();
  state.preAttachment = snapshotState();
  state.attachmentMode = true;
  state.attachmentBones = new Set(attachments.boneIds);
  if (state.isolated === null && catalog.systems.skeletal?.levels) {
    state.systems.skeletal.on = true;
    state.systems.skeletal.level = catalog.systems.skeletal.levels;
  }
  applyGeometry();
  renderCatalog(false);
  frameMuscleAttachments(entry, attachments);
  showToast(`${structureName(entry)} · origine (roșu) și inserție (albastru) pe os`);
}

function renderInfo(entry, branches = [], attachments = null) {
  const panel = $('infoPanel');
  panel.hidden = !entry;
  if (!entry) return;
  const info = describe(entry);
  const head = element('div', 'info-head');
  const kind = element('div', 'info-kind');
  const dot = span('', 'category-dot');
  dot.style.setProperty('--category', colorFor(entry));
  kind.append(dot, document.createTextNode([categoryTitle(entry), entry.side, systems[entry.system]?.label].filter(Boolean).join(' · ')));
  const title = element('h2', '', structureName(entry));
  title.id = 'infoName';
  const close = element('button', 'icon-only');
  close.type = 'button';
  close.title = 'Închide fișa';
  close.setAttribute('aria-label', 'Închide fișa');
  close.append(icon('close'));
  close.addEventListener('click', () => $('clearButton').click());
  head.append(kind, close, title);
  const latin = entry.latin && entry.latin !== structureName(entry) ? entry.latin : entry.english;
  if (latin) head.append(element('p', 'info-latin', latin));
  panel.replaceChildren(head);

  // Contextual anatomical study actions (Etapa 2)
  const tools = element('div', 'info-tools');
  const focusBtn = element('button', 'info-chip');
  focusBtn.type = 'button';
  focusBtn.title = 'Încadrează structura (F)';
  focusBtn.append(icon('fit'), span('Încadrează'));
  focusBtn.addEventListener('click', () => viewer.focus(entry.id, { isolated: state.isolated !== null }));
  const stageJumpBtn = element('button', 'info-chip jump-stage-btn');
  stageJumpBtn.type = 'button';
  stageJumpBtn.append(icon('up'), span('Scenă 3D'));
  stageJumpBtn.addEventListener('click', () => $('stage').scrollIntoView({ behavior: 'smooth', block: 'start' }));
  tools.append(focusBtn, stageJumpBtn);

  if (entry.category === 'muscle' && attachments) {
    const attBtn = element('button', 'info-chip');
    attBtn.type = 'button';
    attBtn.setAttribute('aria-pressed', String(state.attachmentMode));
    attBtn.title = state.attachmentMode
      ? 'Revino la scena anterioară'
      : 'Estompează mușchiul și evidențiază pe os zonele de origine și inserție';
    attBtn.append(
      span('', 'att-swatch att-orig'),
      span('', 'att-swatch att-ins'),
      span('Origine / inserție pe os'),
    );
    attBtn.addEventListener('click', () => toggleAttachmentMode(entry, attachments));
    const legend = element('span', 'att-legend');
    legend.append(
      span('', 'att-swatch att-orig'),
      document.createTextNode('origine · '),
      span('', 'att-swatch att-ins'),
      document.createTextNode('inserție'),
    );
    tools.append(attBtn, legend);
  }

  if (branches.length > 0) {
    const hiddenBranches = branches.filter((id) => !visible.has(id));
    const brBtn = element('button', 'info-chip');
    brBtn.type = 'button';
    brBtn.setAttribute('aria-pressed', String(hiddenBranches.length === 0));
    brBtn.append(span(`Ramuri (${branches.length})`));
    brBtn.title = hiddenBranches.length ? 'Afișează și evidențiază toate ramurile în scena 3D' : 'Ramurile sunt evidențiate în scena 3D';
    brBtn.addEventListener('click', () => {
      if (hiddenBranches.length) {
        pushUndo();
        for (const id of hiddenBranches) {
          const bRow = rowById.get(id);
          if (bRow) reveal(bRow);
        }
        applyGeometry();
        renderCatalog(false);
      }
      showToast(`${branches.length} ramuri evidențiate pentru ${structureName(entry)}`);
    });
    tools.append(brBtn);
  }
  panel.append(tools);

  if (!info) {
    panel.append(element('p', 'info-empty', 'Fișa acestei structuri nu este încă redactată. Caută-o în indexul atlasului Netter după denumirea latină.'));
    return;
  }
  if (info.text) panel.append(element('p', 'info-text', info.text));

  const LINKABLE_CATS = {
    inervatie: ['nerve', 'brain'],
    vascularizatie: ['vessel'],
    ramuri: ['vessel', 'nerve'],
    articulatii: ['bone', 'joint', 'ligament'],
    origine: ['bone', 'cartilage'],
    insertie: ['bone', 'cartilage', 'ligament'],
  };

  const rows = Object.entries(info.details || {}).filter(([, value]) => value);
  if (rows.length) {
    const list = element('dl', 'info-details');
    for (const [key, value] of rows) {
      const textVal = Array.isArray(value) ? value.join(', ') : String(value);
      list.append(element('dt', '', DETAIL_LABELS[key] || key.charAt(0).toUpperCase() + key.slice(1)));
      const dd = element('dd', '');

      if ((key === 'repere' || key === 'orificii') && entry.category === 'bone') {
        const resolved = getBoneLandmarks(entry, textVal, key);
        const wrap = element('div', 'detail-links');
        for (const resolvedItem of resolved) {
          const { item, direct, patch } = resolvedItem;
          if (direct || patch) {
            const chip = element('button', 'landmark-chip is-interactive', item);
            chip.type = 'button';
            if (state.activeLandmark === item) chip.classList.add('is-active');
            chip.title = direct ? 'Selectează structura în atlas' : 'Evidențiază și încadrează zona pe osul 3D';
            chip.addEventListener('click', () => {
              if (direct) {
                select(direct.id, true);
              } else if (patch) {
                state.activeLandmark = state.activeLandmark === item ? null : item;
                viewer.setAttachments(state.activeLandmark ? patch : null);
                for (const b of list.querySelectorAll('.landmark-chip')) {
                  b.classList.toggle('is-active', b === chip && state.activeLandmark !== null);
                }
                if (state.activeLandmark) {
                  frameBoneLandmark(entry, resolvedItem);
                  showToast(item.split('(')[0].trim() + ' · evidențiat pe os');
                }
              }
            });
            wrap.append(chip);
          } else {
            wrap.append(element('span', 'landmark-tag', item));
          }
        }
        dd.append(wrap);
      } else {
        dd.append(document.createTextNode(textVal));
        const allowed = LINKABLE_CATS[key];
        if (allowed && matchTerms) {
          let linked = matchTerms(textVal, entry.side, allowed).filter((s) => s.id !== entry.id);
          if (key === 'ramuri' && branches.length) {
            const branchRows = branches.map((id) => rowById.get(id)).filter(Boolean);
            for (const br of branchRows) if (!linked.some((l) => l.id === br.id)) linked.push(br);
            linked = linked.slice(0, 10);
          }
          if (linked.length) {
            const linksWrap = element('div', 'detail-links');
            for (const target of linked) {
              const btn = element('button', 'detail-link', '→ ' + structureTitle(target));
              btn.type = 'button';
              btn.addEventListener('click', () => select(target.id, true));
              linksWrap.append(btn);
            }
            dd.append(linksWrap);
          }
        }
      }
      list.append(dd);
    }
    panel.append(list);
  }
  if (info.plates?.length) {
    const plates = element('div', 'info-plates');
    plates.append(element('span', 'info-plates-label', 'Netter, planșele'));
    for (const plate of info.plates) plates.append(element('span', 'plate', String(plate)));
    panel.append(plates);
  }
  panel.append(element('p', 'info-source', 'Text original, redactat după V. Papilian (Anatomia omului, vol. I) și F. H. Netter (Atlas de anatomie a omului, ed. a 3-a).'));
  panel.scrollTop = 0;
}

function updateReadout() {
  const lines = [
    ['Corp', BODY === 'f' ? 'feminin' : 'masculin'],
    ['Regiune', state.region === 'all' ? 'corp întreg' : regions[state.region].toLowerCase()],
    ['Plan', state.section === 'off' ? '—' : sectionModes[state.section].label + ' ' + percentLabel.format(state.positions.get(state.section)) + '%'],
  ];
  $('readout').replaceChildren(...lines.map(([key, value]) => {
    const line = element('div');
    line.append(document.createTextNode(key + ' '), element('b', '', value));
    return line;
  }));
}

function updateSelection() {
  const entry = rowById.get(state.selected);
  const info = entry ? describe(entry) : null;
  const branches = entry ? findBranches(positionsArray, catalog.structures, entry, info) : [];
  const attachments = entry?.category === 'muscle'
    ? cachedMuscleAttachments(entry, info)
    : null;

  renderInfo(entry, branches, attachments);
  const selBar = $('selectionBar');
  selBar.hidden = !entry;
  $('gestureHint').hidden = Boolean(entry);
  if (entry) {
    $('selectionName').textContent = structureTitle(entry);
    $('selectionDetail').textContent =
      [categoryTitle(entry), entry.latin !== structureName(entry) ? entry.latin : null].filter(Boolean).join(' · ');
    $('selectionDot').style.setProperty('--category', colorFor(entry));
    $('isolateButton').textContent = state.isolated === null ? 'Izolează' : 'Ansamblu';
    $('isolateButton').title = state.isolated === null ? 'Izolează structura selectată (I)' : 'Reafișează ansamblul (I)';
    const hiddenNow = isHiddenEntry(entry);
    $('hideButtonLabel').textContent = hiddenNow ? 'Reafișează' : 'Ascunde';
    $('hideButton').querySelector('use').setAttribute('href', hiddenNow ? '#icon-eye' : '#icon-eye-off');
    $('ghostButton').setAttribute('aria-pressed', String(effectiveGhosted.has(entry.id) || isGhostedEntry(entry)));
    $('spotlightButton').setAttribute('aria-pressed', String(spotlightActive));
    $('spotlightButton').disabled = state.isolated !== null;
    $('stage').style.setProperty('--selection-bar-h', (selBar.offsetHeight || 60) + 'px');
  }
  viewer.setSelection(state.selected, state.isolated !== null, branches);
  if (!state.activeLandmark) {
    viewer.setAttachments(entry?.category === 'muscle' && (state.attachmentMode || effectiveGhosted.has(entry.id)) ? attachments : null);
  }
}

function updateSection() {
  for (const button of sectionButtons) button.setAttribute('aria-pressed', String(button.dataset.section === state.section));
  const mode = sectionModes[state.section];
  $('sectionActions').hidden = !mode;
  $('sectionRangeRow').hidden = !mode;
  $('sectionRange').disabled = !mode;
  $('alignButton').disabled = !mode;
  $('flipButton').disabled = !mode;
  $('sliceButton').disabled = !mode;
  if (!mode) state.slice = false;
  $('sliceButton').setAttribute('aria-pressed', String(state.slice));
  $('sliceBadge').hidden = !state.slice;
  $('orientation').hidden = state.slice;
  $('stage').classList.toggle('slice-active', state.slice);
  viewer.setSlice(state.slice);
  $('gestureHint').firstElementChild.textContent = state.slice || state.panning
    ? 'Un deget: deplasează'
    : 'Un deget: rotește';
  if (!mode) {
    $('sectionPosition').textContent = '—';
    $('sectionStart').textContent = '';
    $('sectionEnd').textContent = '';
    $('sectionRange').style.setProperty('--range-percent', '0%');
    viewer.setSection(-1, 0, 1);
    return;
  }
  const percent = state.positions.get(state.section);
  const range = $('sectionRange');
  range.value = percent;
  range.style.setProperty('--range-percent', percent + '%');
  const kept = (state.sign > 0 ? mode.negative : mode.positive).toLowerCase();
  const reading = percentLabel.format(percent) + '% · păstrează ' + kept;
  $('sectionPosition').textContent = reading;
  range.setAttribute('aria-valuetext', reading);
  $('sectionStart').textContent = mode.negative;
  $('sectionEnd').textContent = mode.positive;
  const bounds = isolatedBounds || catalog.regions[state.region]?.bounds || catalog.bounds;
  viewer.setSection(mode.axis, sectionPosition(bounds, mode.axis, percent), state.sign, bounds);
  updateReadout();
  if (state.slice) $('sliceBadge').textContent = 'Felie 2D · ' + mode.label;
}

function setPan(enabled) {
  state.panning = enabled;
  $('panButton').setAttribute('aria-pressed', String(enabled));
  $('gestureHint').firstElementChild.textContent = enabled ? 'Un deget: deplasează' : 'Un deget: rotește';
  viewer.panMode(enabled);
}

function resetAtlas() {
  undoStack.length = 0;
  state.systems = initialSystems();
  state.region = 'all';
  $('regionSelect').value = 'all';
  state.selected = null;
  state.isolated = null;
  state.hidden.clear();
  state.ghosted.clear();
  state.peekingHidden = false;
  exitAttachmentMode(false);
  state.activeLandmark = null;
  state.section = 'off';
  state.slice = false;
  state.sign = 1;
  state.query = '';
  state.limit = PAGE_SIZE;
  for (const mode of Object.keys(sectionModes)) state.positions.set(mode, 50);
  $('structureSearch').value = '';
  clearTimeout(toastTimer);
  $('levelToast').classList.remove('is-shown');
  setDrawMode(false);
  clearSketch(true);
  setPan(false);
  updateSection();
  applyGeometry();
  renderCatalog();
  requestAnimationFrame(() => { viewer.resize(); frameBody(VIEWS.front); });
}

function showNotice(message, reload = false, loading = false) {
  const notice = $('sceneNotice');
  notice.hidden = !message;
  notice.replaceChildren();
  if (loading) notice.append(span('', 'loading-mark'));
  if (message) notice.append(span(message, 'notice-text'));
  if (reload) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'quiet reset-button';
    button.textContent = 'Reîncarcă';
    button.addEventListener('click', () => location.reload());
    notice.append(button);
  }
}

function updateOrientation(camera) {
  const inverse = camera.matrixWorldInverse.elements;
  const projected = [
    [inverse[0], inverse[1], inverse[2]],
    [inverse[4], inverse[5], inverse[6]],
    [inverse[8], inverse[9], inverse[10]],
  ];
  for (const [index, axis] of ['X', 'Y', 'Z'].entries()) {
    const [x, y, z] = projected[index];
    const group = $('axis' + axis);
    const line = group.querySelector('line');
    const text = group.querySelector('text');
    const factor = 23;
    line.setAttribute('x2', 42 + x * factor);
    line.setAttribute('y2', 42 - y * factor);
    text.setAttribute('x', 42 + x * 33);
    text.setAttribute('y', 42 - y * 33);
    group.style.opacity = z < -0.5 ? '.52' : '1';
    group.style.display = x * x + y * y < .016 ? 'none' : '';
  }
  const direction = viewer.getDirection();
  const alignment = { front: direction.z, back: -direction.z, left: direction.x, right: -direction.x };
  for (const button of viewButtons) button.setAttribute('aria-pressed', String(alignment[button.dataset.view] > .999));
}

function addControls() {
  const live = [
    'resetButton', 'drawButton', 'exportButton', 'panButton', 'zoomInButton', 'zoomOutButton', 'fitButton',
    'structureSearch', 'regionSelect', 'presetSelect', 'regionPresetButton',
  ];
  for (const id of live) $(id).disabled = false;
  setupSketchEvents();
  $('drawButton').addEventListener('click', () => setDrawMode(!sketch.active));
  $('exportButton').addEventListener('click', exportStudyPng);
  $('sketchDone').addEventListener('click', () => setDrawMode(false));
  $('sketchEraser').addEventListener('click', () => {
    sketch.eraser = !sketch.eraser;
    $('sketchEraser').setAttribute('aria-pressed', String(sketch.eraser));
  });
  $('sketchUndo').addEventListener('click', () => {
    sketch.strokes.pop();
    redrawSketch();
  });
  $('sketchClear').addEventListener('click', () => clearSketch());
  $('clearSketchQuick').addEventListener('click', () => clearSketch());
  for (const sw of document.querySelectorAll('.ink-swatch')) {
    sw.addEventListener('click', () => {
      sketch.color = sw.dataset.ink;
      sketch.eraser = false;
      $('sketchEraser').setAttribute('aria-pressed', 'false');
      for (const b of document.querySelectorAll('.ink-swatch')) b.setAttribute('aria-pressed', String(b === sw));
    });
  }
  $('jumpInfoButton').addEventListener('click', () => {
    $('infoPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
  for (const button of viewButtons) {
    button.disabled = false;
    button.addEventListener('click', () => state.region === 'all'
      ? frameBody(VIEWS[button.dataset.view])
      : viewer.fit(regionBox(state.region), VIEWS[button.dataset.view]));
  }
  for (const button of sectionButtons) button.addEventListener('click', () => {
    state.section = button.dataset.section;
    state.sign = 1;
    updateSection();
  });
  $('sectionRange').addEventListener('input', (event) => {
    state.positions.set(state.section, Number(event.target.value));
    updateSection();
  });
  $('flipButton').addEventListener('click', () => {
    state.sign *= -1;
    updateSection();
    const direction = viewer.getDirection().getComponent(sectionModes[state.section].axis);
    if (!state.slice && Math.abs(direction) > .999) viewer.align();
  });
  $('alignButton').addEventListener('click', () => {
    state.slice = false;
    updateSection();
    viewer.align();
  });
  $('sliceButton').addEventListener('click', () => {
    state.slice = !state.slice;
    updateSection();
  });
  $('resetButton').addEventListener('click', resetAtlas);
  $('panButton').addEventListener('click', () => setPan(!state.panning));
  $('zoomInButton').addEventListener('click', () => viewer.zoom(1.28));
  $('zoomOutButton').addEventListener('click', () => viewer.zoom(1 / 1.28));
  $('fitButton').addEventListener('click', () => {
    if (state.slice) viewer.slice.fit();
    else if (state.selected) viewer.focus(state.selected, { isolated: state.isolated !== null });
    else frameRegion();
  });
  $('hideButton').addEventListener('click', toggleHideSelected);
  $('ghostButton').addEventListener('click', toggleGhostSelected);
  $('spotlightButton').addEventListener('click', toggleSpotlight);
  $('fadeOthers').checked = fadeOnSearch();
  $('fadeOthers').addEventListener('change', (event) => {
    try { localStorage.setItem(FADE_KEY, event.target.checked ? '1' : '0'); } catch { /* private mode */ }
    if (!event.target.checked && state.spotlight) toggleSpotlight();
    else if (event.target.checked && state.selected && !state.spotlight) toggleSpotlight();
  });
  $('undoButton').addEventListener('click', undo);
  $('peekHiddenButton').addEventListener('click', togglePeekHidden);
  $('showAllButton').addEventListener('click', showAllStructures);
  $('regionPresetButton').addEventListener('click', () => {
    const targetPreset = regionDefaultPreset[state.region] || 'skeleton';
    applyPreset(targetPreset);
  });
  $('isolateButton').addEventListener('click', () => {
    pushUndo();
    const restore = state.isolated !== null;
    state.isolated = restore ? null : state.selected;
    state.limit = PAGE_SIZE;
    applyGeometry();
    renderCatalog();
    if (restore) frameRegion();
    else viewer.focus(state.isolated, { isolated: true });
  });
  $('clearButton').addEventListener('click', () => {
    const restore = state.isolated !== null;
    if (restore) pushUndo();
    state.isolated = null;
    state.selected = null;
    state.activeLandmark = null;
    applyGeometry();
    if (restore) { renderCatalog(); frameRegion(); }
    else updateCatalogSelection();
  });
  $('structureSearch').addEventListener('input', (event) => {
    state.query = event.target.value;
    state.limit = PAGE_SIZE;
    renderCatalog();
  });
  $('searchForm').addEventListener('submit', (event) => {
    event.preventDefault();
    if (matches[0]) select(matches[0].id, true);
    $('structureSearch').blur();
  });
  $('moreButton').addEventListener('click', () => {
    const previousCount = renderedCount;
    state.limit += PAGE_SIZE;
    appendResults();
    $('resultList').children[previousCount]?.firstElementChild?.focus();
  });
  window.addEventListener('keydown', (event) => {
    const active = document.activeElement;
    const inField = active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.tagName === 'SELECT');
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      $('structureSearch').focus();
      $('structureSearch').select();
      return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'z' && !event.shiftKey) {
      if (inField) return;
      if (sketch.active && sketch.strokes.length > 0) {
        event.preventDefault();
        sketch.strokes.pop();
        redrawSketch();
        return;
      }
      if (undoStack.length > 0) {
        event.preventDefault();
        undo();
      }
      return;
    }
    if (event.key === 'Escape' && !$('helpDialog').open) {
      if (inField) { active.blur(); return; }
      if (sketch.active) { setDrawMode(false); return; }
      if (state.selected) $('clearButton').click();
      return;
    }
    if (inField || event.metaKey || event.ctrlKey || event.altKey || $('helpDialog').open) return;
    const key = event.key.toLowerCase();
    if (event.key === '/') {
      event.preventDefault();
      $('structureSearch').focus();
      $('structureSearch').select();
    } else if (key === 'h' && state.selected) {
      toggleHideSelected();
    } else if (key === 'g' && state.selected) {
      toggleGhostSelected();
    } else if (key === 'e' && state.selected) {
      toggleSpotlight();
    } else if (key === 'i' && state.selected) {
      $('isolateButton').click();
    } else if (key === 'f') {
      $('fitButton').click();
    } else if (key === 'd') {
      setDrawMode(!sketch.active);
    } else if (key >= '1' && key <= '4') {
      const targetBtn = viewButtons[Number(key) - 1];
      targetBtn?.click();
    }
  });
}

function waitFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

async function getAsset(path, binary = false, optional = false) {
  const femaleGeometry = BODY === 'f' && ['catalog.json', 'positions.bin', 'normals.bin'].includes(path);
  const location = femaleGeometry ? 'female/' + path + '?v=' + FEMALE_ASSET_VERSION : path + '?v=' + ASSET_VERSION;
  const response = await fetch('./assets/' + location);
  if (!response.ok) {
    if (optional) return null;
    throw new Error('Fișierul ' + path + ' nu este disponibil.');
  }
  return binary ? response.arrayBuffer() : response.json();
}

async function start() {
  try {
    if (!window.WebGL2RenderingContext) {
      showNotice('Vizualizarea are nevoie de WebGL 2. Deschide atlasul într-o versiune recentă de Safari.', false);
      return;
    }
    const [metadata, data, normalData] = await Promise.all([
      getAsset('catalog.json'),
      getAsset('positions.bin', true),
      getAsset('normals.bin', true, true).catch(() => null),
      getAsset('descriptions.json', false, true).catch(() => null),
      getAsset('bone-landmarks.json', false, true).catch(() => null),
    ]).then(([meta, pos, norm, text, lm]) => {
      if (text) descriptions = text;
      if (lm) boneLandmarks = lm;
      return [meta, pos, norm];
    });
    validateCatalog(metadata, data);
    prepareCatalog(metadata);
    showNotice('Se pregătește scena 3D…', false, true);
    await waitFrame();
    catalog = metadata;
    const unsorted = catalog.structures;
    rowById = new Map(unsorted.map((entry) => [entry.id, entry]));
    searchIndexes = new Map(unsorted.map((entry) => [entry.id, searchIndex(entry, describe(entry))]));
    sortedRows = [...unsorted].sort((a, b) => romSort.compare(structureTitle(a), structureTitle(b)));
    positionsArray = new Float32Array(data);
    const normals = normalData?.byteLength === positionsArray.length ? new Int8Array(normalData) : null;
    viewer = new Viewer($('scene'), catalog, positionsArray, normals, (id) => select(id), updateOrientation, (available) => {
      showNotice(available ? '' : 'Safari a întrerupt randarea 3D.', !available);
    });
    prepareRegions(catalog);
    matchTerms = buildTermLinker(unsorted);
    $('orientation').hidden = false;
    buildSystemBar();
    buildRegions();
    const bar = document.querySelector('.systems-panel');
    const edge = () => bar.classList.toggle('at-end', bar.scrollLeft + bar.clientWidth >= bar.scrollWidth - 4);
    bar.addEventListener('scroll', edge, { passive: true });
    new ResizeObserver(edge).observe(bar);
    const selBar = $('selectionBar');
    new ResizeObserver(() => {
      if (!selBar.hidden) $('stage').style.setProperty('--selection-bar-h', selBar.offsetHeight + 'px');
    }).observe(selBar);
    addControls();
    resetAtlas();
  } catch (error) {
    console.error(error);
    const message = location.protocol === 'file:'
      ? 'Deschide atlasul dintr-o adresă HTTP pentru a încărca datele 3D.'
      : 'Modelul anatomic nu a putut fi încărcat. Verifică fișierele atlasului și reîncearcă.';
    showNotice(message, true);
    $('catalogCount').textContent = 'Indisponibil';
    $('visibleCount').textContent = 'Model indisponibil';
  }
}

for (const button of document.querySelectorAll('[data-body]')) {
  button.setAttribute('aria-pressed', String(button.dataset.body === BODY));
  button.addEventListener('click', () => {
    if (button.dataset.body === BODY) return;
    const url = new URL(location.href);
    if (button.dataset.body === 'f') url.searchParams.set('corp', 'femeie');
    else url.searchParams.delete('corp');
    location.assign(url);
  });
}
if (BODY === 'f') {
  document.title = 'Atlas anatomic 3D · corp feminin';
  $('modelSource').textContent = 'Corpul feminin folosește Human Reference Atlas, segmentări din Visible Human Female, oase BoneHub, structuri adaptate din Z-Anatomy și organe pelvine modelate procedural.';
  for (const link of document.querySelectorAll('[data-model-credits]')) {
    link.href = './assets/female/CREDITE-HRA.txt';
  }
}

$('helpButton').addEventListener('click', () => $('helpDialog').showModal());
$('helpClose').addEventListener('click', () => $('helpDialog').close());
void start();
