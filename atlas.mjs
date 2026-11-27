import { categories, catalogSearch, normalize, searchIndex, sectionModes, sectionPosition, structureName, validateCatalog, visibleStructures } from './atlas-data.mjs';
import { colorFor, Viewer } from './viewer.mjs';

const $ = (id) => document.getElementById(id);
const viewButtons = [...document.querySelectorAll('[data-view]')];
const sectionButtons = [...document.querySelectorAll('[data-section]')];
const tabs = [$('depthTab'), $('sectionTab')];
const categoryButtons = new Map();
const labels = new Intl.NumberFormat('ro-RO');
const percentLabel = new Intl.NumberFormat('ro-RO', { maximumFractionDigits: 1 });
const romSort = new Intl.Collator('ro', { sensitivity: 'base', numeric: true });
const PAGE_SIZE = 65;

const state = {
  categories: new Set(),
  depth: 0,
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
const BODY_BASE = BODY === 'f' ? 'female/' : '';
const DETAIL_LABELS = {
  origine: 'Origine', insertie: 'Inserție', inervatie: 'Inervație', vascularizatie: 'Vascularizație',
  actiune: 'Acțiune', localizare: 'Localizare', repere: 'Repere', articulatii: 'Articulații',
  raporturi: 'Raporturi', teritoriu: 'Teritoriu', ramuri: 'Ramuri', functie: 'Funcție',
  clinic: 'Aplicație clinică', traiect: 'Traiect', rol: 'Rol', tip: 'Tip', atasamente: 'Atașamente',
  structura: 'Structură', drenaj: 'Drenaj', continut: 'Conținut', fixare: 'Mijloace de fixare', 'drenaj limfatic': 'Drenaj limfatic',
};
let descriptions = { items: {}, byEnglish: {} };
let catalog, viewer, sortedRows, rowById, searchIndexes, availableCategories, initialDepth;
let visible = new Set();
let matches = [];
let renderedCount = 0;
let isolatedBounds = null;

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

function getInitialCategories() {
  return new Set(availableCategories);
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

function buildFilters() {
  for (const category of availableCategories) {
    const meta = categories[category];
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'system-chip';
    button.dataset.category = category;
    button.style.setProperty('--category', meta.color);
    button.append(span('', 'category-dot'), span(meta.label, 'system-name'));
    button.addEventListener('click', () => {
      state.isolated = null;
      const active = state.categories.has(category) && (category !== 'skin' || state.depth === 0);
      if (active) state.categories.delete(category);
      else {
        state.categories.add(category);
        if (category === 'skin') state.depth = 0;
      }
      state.limit = PAGE_SIZE;
      applyGeometry();
      renderCatalog();
    });
    categoryButtons.set(category, button);
    $('systemGrid').append(button);
  }
}

function updateFilterUI() {
  for (const [category, button] of categoryButtons) {
    const active = state.isolated === null
      ? state.categories.has(category) && (category !== 'skin' || state.depth === 0)
      : catalog.structures.some((entry) => entry.category === category && visible.has(entry.id));
    button.setAttribute('aria-pressed', String(active));
  }
  $('allCategories').textContent =
    state.isolated === null && state.categories.size === availableCategories.length && state.depth === 0
      ? 'Ascunde toate'
      : 'Arată toate';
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
    : sortedRows.filter((entry) => visible.has(entry.id));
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
  const rows = visibleStructures(catalog.structures, state.categories, state.depth, state.isolated);
  visible = new Set(rows.map((row) => row.id));
  if (!visible.has(state.selected) && state.isolated === null) state.selected = null;
  viewer.setVisible(rows);
  isolatedBounds = state.isolated === null ? null : viewer.boundsFor(state.isolated);
  if (state.section !== 'off') updateSection();
  updateFilterUI();
  updateDepth();
  updateReadout();
  updateSelection();
  $('visibleCount').textContent = rows.length === 1
    ? '1 structură vizibilă'
    : labels.format(rows.length) + ' structuri vizibile';
  showNotice(rows.length ? '' : 'Activează un sistem sau alege o structură din catalog.');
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
  if (state.isolated !== null && visible.has(id)) {
    // Keep the context of an isolated joint while examining one of its members.
    updateSelection();
    updateCatalogSelection();
  } else if (state.isolated !== null && !visible.has(id)) {
    state.isolated = id;
    applyGeometry();
    renderCatalog(false);
  } else if (!visible.has(id)) {
    state.categories.add(entry.category);
    state.depth = Math.min(state.depth, entry.depth);
    applyGeometry();
    renderCatalog(false);
  } else {
    updateSelection();
    updateCatalogSelection();
  }
  if (fromCatalog) viewer.focus(id);
}

function updateCatalogSelection() {
  for (const button of $('resultList').querySelectorAll('button[data-id]')) {
    if (button.dataset.id === state.selected) button.setAttribute('aria-current', 'true');
    else button.removeAttribute('aria-current');
  }
}

function describe(entry) {
  return descriptions.items?.[entry.id] || descriptions.byEnglish?.[entry.english] || null;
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
  kind.append(dot, document.createTextNode(categoryTitle(entry) + (entry.side ? ' · ' + entry.side : '')));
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
    ['Strat', catalog.layers[state.depth]],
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

function updateDepth() {
  const range = $('depthRange');
  range.value = state.depth;
  range.style.setProperty('--range-percent', 100 * state.depth / Math.max(1, catalog.layers.length - 1) + '%');
  $('depthValue').textContent = catalog.layers[state.depth];
  range.setAttribute('aria-valuetext', catalog.layers[state.depth]);
}

function updateSection() {
  for (const button of sectionButtons) button.setAttribute('aria-pressed', String(button.dataset.section === state.section));
  const mode = sectionModes[state.section];
  $('sectionIndicator').hidden = !mode;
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
  const bounds = isolatedBounds || catalog.bounds;
  viewer.setSection(mode.axis, sectionPosition(bounds, mode.axis, percent), state.sign, bounds);
  updateReadout();
  if (state.slice) $('sliceBadge').textContent = 'Felie 2D · ' + mode.label;
}

function setTab(tab, focus = false) {
  for (const item of tabs) {
    const active = item === tab;
    item.setAttribute('aria-selected', String(active));
    item.tabIndex = active ? 0 : -1;
    $(item.getAttribute('aria-controls')).hidden = !active;
  }
  if (focus) tab.focus();
}

function setPan(enabled) {
  state.panning = enabled;
  $('panButton').setAttribute('aria-pressed', String(enabled));
  $('gestureHint').firstElementChild.textContent = enabled ? 'Un deget: deplasează' : 'Un deget: rotește';
  viewer.panMode(enabled);
}

function resetAtlas() {
  state.categories = getInitialCategories();
  state.depth = initialDepth;
  state.selected = null;
  state.isolated = null;
  state.section = 'off';
  state.slice = false;
  state.sign = 1;
  state.query = '';
  state.limit = PAGE_SIZE;
  for (const mode of Object.keys(sectionModes)) state.positions.set(mode, 50);
  $('structureSearch').value = '';
  setTab($('depthTab'));
  setPan(false);
  updateSection();
  applyGeometry();
  renderCatalog();
  requestAnimationFrame(() => { viewer.resize(); viewer.look('front'); });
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
    'resetButton', 'panButton', 'zoomInButton', 'zoomOutButton', 'fitButton', 'depthTab', 'sectionTab',
    'depthRange', 'structureSearch', 'allCategories',
  ];
  for (const id of live) $(id).disabled = false;
  for (const button of viewButtons) {
    button.disabled = false;
    button.addEventListener('click', () => viewer.look(button.dataset.view));
  }
  for (const button of sectionButtons) button.addEventListener('click', () => {
    state.section = button.dataset.section;
    state.sign = 1;
    updateSection();
  });
  for (const tab of tabs) {
    tab.addEventListener('click', () => setTab(tab));
    tab.addEventListener('keydown', (event) => {
      const move = ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key);
      if (!move) return;
      event.preventDefault();
      if (event.key === 'Home') setTab(tabs[0], true);
      else if (event.key === 'End') setTab(tabs[1], true);
      else setTab(tabs.find((item) => item !== tab), true);
    });
  }
  $('allCategories').addEventListener('click', () => {
    const hideAll = state.isolated === null && state.categories.size === availableCategories.length && state.depth === 0;
    state.categories = hideAll ? new Set() : new Set(availableCategories);
    state.depth = 0;
    state.isolated = null;
    state.limit = PAGE_SIZE;
    applyGeometry();
    renderCatalog();
  });
  $('depthRange').addEventListener('input', (event) => {
    state.depth = Number(event.target.value);
    state.isolated = null;
    state.limit = PAGE_SIZE;
    applyGeometry();
    renderCatalog();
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
    else viewer.fit();
  });
  $('isolateButton').addEventListener('click', () => {
    const restore = state.isolated !== null;
    state.isolated = restore ? null : state.selected;
    state.limit = PAGE_SIZE;
    applyGeometry();
    renderCatalog();
    if (restore) viewer.fit();
    else viewer.focus(state.isolated);
  });
  $('clearButton').addEventListener('click', () => {
    const restore = state.isolated !== null;
    state.isolated = null;
    state.selected = null;
    applyGeometry();
    if (restore) { renderCatalog(); viewer.fit(); }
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
  const response = await fetch('./assets/' + (['catalog.json', 'positions.bin', 'normals.bin'].includes(path) ? BODY_BASE : '') + path);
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
    showNotice('Se pregătește scena 3D…', false, true);
    await waitFrame();
    catalog = metadata;
    const unsorted = catalog.structures;
    const present = new Set(unsorted.map((entry) => entry.category));
    availableCategories = Object.keys(categories).filter((category) => present.has(category));
    rowById = new Map(unsorted.map((entry) => [entry.id, entry]));
    searchIndexes = new Map(unsorted.map((entry) => [entry.id, searchIndex(entry)]));
    sortedRows = [...unsorted].sort((a, b) => romSort.compare(structureTitle(a), structureTitle(b)));
    initialDepth = present.has('skin') && catalog.layers.length > 1 ? 1 : 0;
    const positions = new Float32Array(data);
    const normals = normalData?.byteLength === positions.length ? new Int8Array(normalData) : null;
    viewer = new Viewer($('scene'), catalog, positions, normals, (id) => select(id), updateOrientation, (available) => {
      showNotice(available ? '' : 'Safari a întrerupt randarea 3D.', !available);
    });
    $('depthRange').max = catalog.layers.length - 1;
    $('orientation').hidden = false;
    buildFilters();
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
if (BODY === 'f') document.title = 'Atlas anatomic 3D · corp feminin';

$('helpButton').addEventListener('click', () => $('helpDialog').showModal());
$('helpClose').addEventListener('click', () => $('helpDialog').close());
void start();
