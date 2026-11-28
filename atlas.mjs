import * as THREE from './vendor/three.module.min.js';
import {
  categories, catalogSearch, normalize, prepareCatalog, prepareRegions, regions, searchIndex, sectionModes,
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

const state = {
  // key → { on, level }: a structure shows when its system is on and its level ≤ the system's level.
  systems: {},
  region: 'all',
  selected: null,
  isolated: null,
  section: 'off',
  positions: new Map(Object.keys(sectionModes).map((mode) => [mode, 50])),
  sign: 1,
  slice: false,
  panning: false,
  query: '',
  limit: PAGE_SIZE,
};
const BODY = new URLSearchParams(location.search).get('corp') === 'femeie' ? 'f' : 'm';
const FEMALE_ASSET_VERSION = 'vhf-1';
const DETAIL_LABELS = {
  origine: 'Origine', insertie: 'Inserție', inervatie: 'Inervație', vascularizatie: 'Vascularizație',
  actiune: 'Acțiune', localizare: 'Localizare', repere: 'Repere', articulatii: 'Articulații',
  raporturi: 'Raporturi', teritoriu: 'Teritoriu', ramuri: 'Ramuri', functie: 'Funcție',
  clinic: 'Aplicație clinică', traiect: 'Traiect', rol: 'Rol', tip: 'Tip', atasamente: 'Atașamente',
  structura: 'Structură', drenaj: 'Drenaj', continut: 'Conținut', fixare: 'Mijloace de fixare', 'drenaj limfatic': 'Drenaj limfatic',
};
let descriptions = { items: {}, byEnglish: {} };
let catalog, viewer, sortedRows, rowById, searchIndexes;
let visible = new Set();
let matches = [];
let renderedCount = 0;
let isolatedBounds = null;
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
  const element = document.createElement('span');
  element.className = className;
  element.textContent = text;
  return element;
}

// Start like an atlas plate: the whole skeleton, every other system off.
function initialSystems() {
  return Object.fromEntries(Object.entries(catalog.systems).map(([key, meta]) =>
    [key, { on: key === 'skeletal' && meta.levels > 0, level: meta.levels }]));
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
}

function regionBox(key) {
  if (key === 'all') return null;
  // Frame what is actually drawn in the region; fall back to the region's own box.
  const box = new THREE.Box3();
  for (const entry of viewer.visible) if (entry.bounds) box.union(new THREE.Box3(new THREE.Vector3(...entry.bounds.min), new THREE.Vector3(...entry.bounds.max)));
  const { min, max } = catalog.regions[key].bounds;
  const area = new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
  const framed = box.isEmpty() || box.clone().intersect(area).isEmpty() ? area : box.intersect(area);
  // A margin around the region keeps its edges readable instead of touching the frame.
  return framed.expandByVector(framed.getSize(new THREE.Vector3()).multiplyScalar(.2));
}

const VIEWS = {
  front: new THREE.Vector3(0, 0, 1), back: new THREE.Vector3(0, 0, -1),
  left: new THREE.Vector3(1, 0, 0), right: new THREE.Vector3(-1, 0, 0),
};

// Whole body, with headroom on short or narrow screens where the view buttons overlay the top.
function frameBody(direction) {
  const { min, max } = catalog.bounds;
  const box = new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
  const stage = $('stage');
  if (stage.clientWidth < 600) box.max.y += (max[1] - min[1]) * .16;
  viewer.fit(box, direction);
}

// Frame what is actually shown, so a small system (e.g. urogenital alone) fills the view.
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
  // Whole-body content keeps the usual body framing (with its headroom rules).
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
  state.region = key;
  state.isolated = null;
  state.limit = PAGE_SIZE;
  $('regionSelect').value = key;
  applyGeometry();
  renderCatalog();
  if (frame) frameRegion();
}

function resultRow(entry) {
  const li = document.createElement('li');
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'result-row';
  button.dataset.id = entry.id;
  button.dataset.visible = String(visible.has(entry.id));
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
    : sortedRows.filter(isVisible);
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
  const phrase = words.filter((word) => !sides.has(word)).join(' ');
  if (!phrase) return;
  const weighted = matches.map((entry) => {
    const alternatives = [structureName(entry), entry.english, entry.latin].map(normalize);
    const score = alternatives.includes(phrase) ? 0 : alternatives.some((name) => name.startsWith(phrase)) ? 1 : 2;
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

function applyGeometry() {
  const rows = visibleStructures(catalog.structures, state.systems, state.region, state.isolated);
  visible = new Set(rows.map((row) => row.id));
  if (state.isolated === null && !isVisible(rowById.get(state.selected))) state.selected = null;
  viewer.setVisible(rows);
  isolatedBounds = state.isolated === null ? null : viewer.boundsFor(state.isolated);
  if (state.section !== 'off') updateSection();
  updateSystemBar();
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
  if (!entry) {
    if (state.isolated === null) state.selected = null;
    updateSelection();
    updateCatalogSelection();
    return;
  }
  state.selected = id;
  if (state.isolated !== null && isVisible(entry)) {
    // Keep the context of an isolated joint while examining one of its members.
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
    updateSelection();
    updateCatalogSelection();
  }
  if (fromCatalog) viewer.focus(id);
}

// Turn on the system of a hidden structure and raise its level just enough to show it.
function reveal(entry) {
  const rows = entry.count === 0 ? entry.members.map((id) => rowById.get(id)).filter(Boolean) : [entry];
  for (const row of rows) {
    if (systemShows(row, state.systems)) continue;
    const keys = [row.system, ...(row.alsoIn || [])].filter((key) => state.systems[key]);
    const key = keys.find((candidate) => state.systems[candidate].on) || keys[0];
    if (!key) continue;
    const system = state.systems[key];
    // A system that was off opens exactly at the structure's level, so nothing more superficial hides it.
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

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderInfo(entry) {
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
  if (!info) {
    panel.append(element('p', 'info-empty', 'Fișa acestei structuri nu este încă redactată. Caută-o în indexul atlasului Netter după denumirea latină.'));
    return;
  }
  if (info.text) panel.append(element('p', 'info-text', info.text));
  const rows = Object.entries(info.details || {}).filter(([, value]) => value);
  if (rows.length) {
    const list = element('dl', 'info-details');
    for (const [key, value] of rows) {
      list.append(element('dt', '', DETAIL_LABELS[key] || key.charAt(0).toUpperCase() + key.slice(1)));
      list.append(element('dd', '', Array.isArray(value) ? value.join(', ') : String(value)));
    }
    panel.append(list);
  }
  if (info.plates?.length) {
    const plates = element('div', 'info-plates');
    plates.append(element('span', 'info-plates-label', 'Netter, planșele'));
    for (const plate of info.plates) plates.append(element('span', 'plate', String(plate)));
    panel.append(plates);
  }
  panel.append(element('p', 'info-source', 'Text original, redactat după Netter, Atlas de anatomie a omului, ed. a 3-a.'));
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
  renderInfo(entry);
  $('selectionBar').hidden = !entry;
  $('gestureHint').hidden = Boolean(entry);
  if (entry) {
    $('selectionName').textContent = structureTitle(entry);
    $('selectionDetail').textContent =
      [categoryTitle(entry), entry.latin !== structureName(entry) ? entry.latin : null].filter(Boolean).join(' · ');
    $('selectionDot').style.setProperty('--category', colorFor(entry));
    $('isolateButton').textContent = state.isolated === null ? 'Izolează' : 'Ansamblu';
    $('isolateButton').title = state.isolated === null ? 'Izolează structura selectată' : 'Reafișează ansamblul';
  }
  viewer.setSelection(state.selected, state.isolated !== null);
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
  state.systems = initialSystems();
  state.region = 'all';
  $('regionSelect').value = 'all';
  state.selected = null;
  state.isolated = null;
  state.section = 'off';
  state.slice = false;
  state.sign = 1;
  state.query = '';
  state.limit = PAGE_SIZE;
  for (const mode of Object.keys(sectionModes)) state.positions.set(mode, 50);
  $('structureSearch').value = '';
  clearTimeout(toastTimer);
  $('levelToast').classList.remove('is-shown');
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
    'resetButton', 'panButton', 'zoomInButton', 'zoomOutButton', 'fitButton', 'structureSearch', 'regionSelect',
  ];
  for (const id of live) $(id).disabled = false;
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
    // Keep a perpendicular section view facing its newly opened side.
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
    else if (state.selected) viewer.focus(state.selected);
    else frameRegion();
  });
  $('isolateButton').addEventListener('click', () => {
    const restore = state.isolated !== null;
    state.isolated = restore ? null : state.selected;
    state.limit = PAGE_SIZE;
    applyGeometry();
    renderCatalog();
    if (restore) frameRegion();
    else viewer.focus(state.isolated);
  });
  $('clearButton').addEventListener('click', () => {
    const restore = state.isolated !== null;
    state.isolated = null;
    state.selected = null;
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
}

function waitFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

async function getAsset(path, binary = false, optional = false) {
  const femaleGeometry = BODY === 'f' && ['catalog.json', 'positions.bin', 'normals.bin'].includes(path);
  const location = femaleGeometry ? 'female/' + path + '?v=' + FEMALE_ASSET_VERSION : path;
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
    ]).then(([meta, pos, norm, text]) => {
      if (text) descriptions = text;
      return [meta, pos, norm];
    });
    validateCatalog(metadata, data);
    prepareCatalog(metadata);
    showNotice('Se pregătește scena 3D…', false, true);
    await waitFrame();
    catalog = metadata;
    const unsorted = catalog.structures;
    rowById = new Map(unsorted.map((entry) => [entry.id, entry]));
    searchIndexes = new Map(unsorted.map((entry) => [entry.id, searchIndex(entry)]));
    sortedRows = [...unsorted].sort((a, b) => romSort.compare(structureTitle(a), structureTitle(b)));
    const positions = new Float32Array(data);
    const normals = normalData?.byteLength === positions.length ? new Int8Array(normalData) : null;
    viewer = new Viewer($('scene'), catalog, positions, normals, (id) => select(id), updateOrientation, (available) => {
      showNotice(available ? '' : 'Safari a întrerupt randarea 3D.', !available);
    });
    prepareRegions(catalog);
    $('orientation').hidden = false;
    buildSystemBar();
    buildRegions();
    const bar = document.querySelector('.systems-panel');
    const edge = () => bar.classList.toggle('at-end', bar.scrollLeft + bar.clientWidth >= bar.scrollWidth - 4);
    bar.addEventListener('scroll', edge, { passive: true });
    new ResizeObserver(edge).observe(bar);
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
  $('modelSource').textContent = 'Corpul feminin folosește Human Reference Atlas și segmentări din Visible Human Female.';
  for (const link of document.querySelectorAll('[data-model-credits]')) {
    link.href = './assets/female/CREDITE-HRA.txt';
  }
}

$('helpButton').addEventListener('click', () => $('helpDialog').showModal());
$('helpClose').addEventListener('click', () => $('helpDialog').close());
void start();
