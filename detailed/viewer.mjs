// Shared viewer for the detailed (microscopic) models.
// A model module exports build(THREE) → { group, parts, views?, cutaway?, update?, labels?, scale? }.
import * as THREE from '../vendor/three.module.min.js';
import { OrbitControls } from '../vendor/orbit-controls.js';
import { MODELS } from './models/registry.mjs';

const params = new URLSearchParams(location.search);
const meta = MODELS.find((m) => m.id === params.get('m')) || MODELS[0];
const THUMB = params.has('thumb');
const $ = (id) => document.getElementById(id);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const ACCENT = new THREE.Color(0xf4b03c);

if (THUMB) document.body.classList.add('thumb');
document.title = `${meta.title} · Modele detaliate`;
$('modelTitle').textContent = meta.title;
$('modelLatin').textContent = meta.latin;
$('modelBlurb').textContent = meta.blurb;

/* ── Renderer, scene, camera ─────────────────────────────── */
const host = $('scene');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance', preserveDrawingBuffer: THUMB });
const maxDpr = Math.min(window.devicePixelRatio || 1, 2);
let dpr = maxDpr;
renderer.setPixelRatio(dpr);
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.localClippingEnabled = true;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 1000);
scene.add(camera);
scene.environment = studioEnvironment(renderer);
scene.environmentIntensity = 0.55;

// Lights travel with the camera so the specimen is always lit like on a viewing stage.
scene.add(new THREE.HemisphereLight(0xe6eef5, 0x1c1612, 0.55));
const key = new THREE.DirectionalLight(0xfff1de, 2.1);
key.position.set(-0.6, 0.9, 0.8);
const fill = new THREE.DirectionalLight(0xbcd6ff, 0.5);
fill.position.set(0.9, -0.2, 0.6);
const rim = new THREE.DirectionalLight(0xd8f4ff, 1.3);
rim.position.set(0.3, 0.5, -1);
for (const l of [key, fill, rim]) { camera.add(l); camera.add(l.target); l.target.position.set(0, 0, -1); }

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.09;
controls.rotateSpeed = 0.8;
controls.zoomSpeed = 0.9;
controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

/** Procedural studio: a dim room with soft area panels, prefiltered for image-based lighting. */
function studioEnvironment(r) {
  const env = new THREE.Scene();
  const room = new THREE.Mesh(new THREE.BoxGeometry(12, 8, 12), new THREE.MeshBasicMaterial({ color: 0x20262c, side: THREE.BackSide }));
  env.add(room);
  const panel = (w, h, color, k, pos, look) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(k), side: THREE.DoubleSide }));
    m.position.set(...pos); m.lookAt(...look); env.add(m);
  };
  panel(6, 3, 0xfff4e6, 5.5, [0, 3.9, 0.5], [0, 0, 0]);   // overhead softbox
  panel(2.5, 5, 0xffe4c4, 3.2, [-5.9, 0.6, 2], [0, 0, 0]); // warm key side
  panel(2, 4, 0xc8e2ff, 2.2, [5.9, 0.4, -1], [0, 0, 0]);   // cool fill
  panel(5, 1.2, 0xe8f6ff, 2.6, [0, 1.5, -5.9], [0, 0, 0]); // rim strip
  panel(8, 8, 0x0f0b08, 1, [0, -3.95, 0], [0, 0, 0]);      // dark floor
  const pm = new THREE.PMREMGenerator(r);
  const tex = pm.fromScene(env, 0.035).texture;
  pm.dispose();
  return tex;
}

/* ── State ───────────────────────────────────────────────── */
let model = null;
let parts = [];
const partByObject = new Map();
let selected = null;
let isolated = null;
let playing = !reduceMotion;
let views = [];
let currentView = 0;
let needsRender = true;
let fly = null;
const labels = [];
const partUndo = [];

/* ── Build ───────────────────────────────────────────────── */
try {
  const mod = await import(`./models/${meta.file}`);
  model = await mod.build(THREE);
} catch (err) {
  console.error(err);
  $('notice').innerHTML = '<span>Modelul nu a putut fi construit în acest browser.</span>';
  throw err;
}
scene.add(model.group);
parts = model.parts;
registerParts();
buildViews();
buildPartList();
buildLabels();
setupTools();
resize();
goToView(0, true);
if (THUMB && model.thumbView) flyTo(new THREE.Vector3(...model.thumbView.position), new THREE.Vector3(...model.thumbView.target), true);
$('notice').hidden = true;

function registerParts() {
  const owner = new Map(); // material → part id, to split materials shared between parts
  for (const p of parts) {
    p.objects = [];
    for (const root of p.meshes) {
      root.traverse((o) => {
        if (!o.isMesh && !o.isLine && !o.isPoints) return;
        partByObject.set(o, p);
        p.objects.push(o);
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        const fixed = mats.map((m) => {
          if (owner.has(m) && owner.get(m) !== p.id) {
            const c = m.clone();
            c.onBeforeCompile = m.onBeforeCompile;
            c.customProgramCacheKey = m.customProgramCacheKey;
            c.userData = { ...m.userData };
            return c;
          }
          owner.set(m, p.id);
          return m;
        });
        o.material = Array.isArray(o.material) ? fixed : fixed[0];
      });
    }
    p.materials = [...new Set(p.objects.flatMap((o) => (Array.isArray(o.material) ? o.material : [o.material])))];
    for (const m of p.materials) {
      if (m.emissive) m.userData.baseEmissive ??= { color: m.emissive.clone(), intensity: m.emissiveIntensity };
      m.userData.baseAlpha ??= { transparent: m.transparent, opacity: m.opacity ?? 1, depthWrite: m.depthWrite ?? true };
    }
    p.ghosted = false;
    p.visible = p.hidden ? false : true;
    if (p.hidden) setPartVisible(p, false, true);
    if (!p.color) {
      const m = p.materials[0];
      p.color = m?.color ? `#${m.color.getHexString()}` : '#888';
    } else if (typeof p.color === 'number') p.color = `#${new THREE.Color(p.color).getHexString()}`;
  }
}

/* ── Views (camera stations) ─────────────────────────────── */
function buildViews() {
  const box = new THREE.Box3().setFromObject(model.group);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const r = Math.max(sphere.radius, 1e-3);
  camera.near = r / 200;
  camera.far = r * 40;
  controls.maxDistance = r * 6;
  controls.minDistance = model.minDistance ?? r / 30;
  views = (model.views?.length ? model.views : [{ label: 'Ansamblu', position: sphere.center.clone().add(new THREE.Vector3(0.5, 0.35, 1).normalize().multiplyScalar(r * 2.6)).toArray(), target: sphere.center.toArray() }])
    .map((v) => ({ ...v, position: new THREE.Vector3(...v.position), target: new THREE.Vector3(...v.target) }));
  const wrap = $('views');
  if (views.length > 1) {
    wrap.hidden = false;
    views.forEach((v, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = v.label;
      b.setAttribute('aria-pressed', i === 0 ? 'true' : 'false');
      b.addEventListener('click', () => goToView(i));
      wrap.appendChild(b);
    });
  } else {
    document.body.classList.add('no-views');
  }
  updateReadout();
}

function goToView(i, instant = false) {
  currentView = i;
  const v = views[i];
  [...$('views').children].forEach((b, k) => b.setAttribute('aria-pressed', k === i ? 'true' : 'false'));
  if (v.onEnter) v.onEnter();
  flyTo(v.position, v.target, instant);
  updateReadout();
}

function flyTo(pos, target, instant = false) {
  if (instant || reduceMotion) {
    camera.position.copy(pos);
    controls.target.copy(target);
    controls.update();
    fly = null;
  } else {
    fly = { t0: performance.now(), dur: 750, p0: camera.position.clone(), q0: controls.target.clone(), p1: pos.clone(), q1: target.clone() };
  }
  needsRender = true;
}

function updateReadout() {
  const v = views[currentView];
  const scale = v?.scale || model.scale || meta.scale;
  const shown = parts.filter((p) => p.visible).length;
  $('readout').innerHTML = `<span class="scale-bar"></span><span class="plane">${scale}</span><br><b>${shown}</b>/${parts.length} părți vizibile`;
}

/* ── Part list ───────────────────────────────────────────── */
function buildPartList() {
  const list = $('partList');
  list.innerHTML = '';
  $('partCount').textContent = parts.length;
  let group = null;
  for (const p of parts) {
    if (p.group && p.group !== group) {
      group = p.group;
      const h = document.createElement('li');
      h.className = 'part-group';
      h.textContent = group;
      list.appendChild(h);
    }
    const li = document.createElement('li');
    li.dataset.part = p.id;
    li.dataset.hidden = String(!p.visible);
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'part-row';
    row.innerHTML = `<span class="dot" style="background:${p.color}"></span><span><b></b><i></i></span>`;
    row.querySelector('b').textContent = p.name;
    row.querySelector('i').textContent = p.latin;
    row.addEventListener('click', () => select(p, { focus: false, fromList: true }));
    const eye = document.createElement('button');
    eye.type = 'button';
    eye.className = 'eye';
    eye.innerHTML = `<svg class="icon" aria-hidden="true"><use href="#i-eye"/></svg>`;
    eye.setAttribute('aria-label', `Arată sau ascunde: ${p.name}`);
    eye.setAttribute('aria-pressed', String(p.visible));
    eye.addEventListener('click', () => { pushPartUndo(); exitIsolate(); setPartVisible(p, !p.visible); });
    li.append(row, eye);
    p.li = li; p.row = row; p.eye = eye;
    list.appendChild(li);
  }
  $('showAll').addEventListener('click', () => {
    pushPartUndo();
    exitIsolate();
    parts.forEach((p) => { setPartGhosted(p, false); setPartVisible(p, true); });
  });
}

function pushPartUndo() {
  partUndo.push({
    isolated: isolated?.id || null,
    selected: selected?.id || null,
    states: parts.map((p) => ({ id: p.id, visible: p.visible, ghosted: p.ghosted })),
  });
  if (partUndo.length > 24) partUndo.shift();
  const u = $('undoPart');
  if (u) u.hidden = false;
}

function undoPartChange() {
  const prev = partUndo.pop();
  if (!prev) return;
  isolated = prev.isolated ? parts.find((p) => p.id === prev.isolated) || null : null;
  for (const st of prev.states) {
    const p = parts.find((q) => q.id === st.id);
    if (!p) continue;
    setPartGhosted(p, st.ghosted);
    setPartVisible(p, st.visible);
  }
  const sel = prev.selected ? parts.find((p) => p.id === prev.selected) || null : null;
  select(sel);
  const u = $('undoPart');
  if (u) u.hidden = partUndo.length === 0;
}

function setPartGhosted(p, on) {
  p.ghosted = Boolean(on);
  for (const m of p.materials) {
    const base = m.userData.baseAlpha;
    if (!base) continue;
    if (p.ghosted) {
      m.transparent = true;
      m.opacity = Math.min(base.opacity, 0.22);
      m.depthWrite = false;
    } else {
      m.transparent = base.transparent;
      m.opacity = base.opacity;
      m.depthWrite = base.depthWrite;
    }
    m.needsUpdate = true;
  }
  if (p.li) p.li.dataset.ghosted = String(p.ghosted);
  if (selected === p && $('sheetGhost')) $('sheetGhost').setAttribute('aria-pressed', String(p.ghosted));
  needsRender = true;
}

function setPartVisible(p, on, silent = false) {
  p.visible = on;
  for (const root of p.meshes) root.visible = on;
  if (!silent && p.li) {
    p.li.dataset.hidden = String(!on);
    p.eye.setAttribute('aria-pressed', String(on));
    p.eye.querySelector('use').setAttribute('href', on ? '#i-eye' : '#i-eye-off');
  }
  if (!on && selected === p) select(null);
  updateReadout();
  needsRender = true;
}

/* ── Labels (HTML tags pinned to 3D points) ──────────────── */
function buildLabels() {
  const wrap = $('labels');
  for (const l of model.labels || []) {
    const el = document.createElement('div');
    el.className = 'tag';
    el.innerHTML = `${l.text}${l.sub ? `<small>${l.sub}</small>` : ''}`;
    wrap.appendChild(el);
    labels.push({ el, pos: l.position.isVector3 ? l.position : new THREE.Vector3(...l.position), views: l.views });
  }
}
const _p = new THREE.Vector3();
function placeLabels() {
  const w = host.clientWidth, h = host.clientHeight;
  for (const l of labels) {
    _p.copy(l.pos).project(camera);
    const vis = _p.z < 1 && Math.abs(_p.x) < 1.1 && Math.abs(_p.y) < 1.1 && (!l.views || l.views.includes(currentView));
    l.el.style.opacity = vis ? '1' : '0';
    if (vis) l.el.style.transform = `translate(${((_p.x + 1) / 2) * w}px, ${((1 - _p.y) / 2) * h}px) translate(-50%, -100%)`;
  }
}

/* ── Selection ───────────────────────────────────────────── */
function select(p, { focus = false, fromList = false } = {}) {
  if (selected) highlight(selected, false);
  selected = p;
  for (const q of parts) q.row?.setAttribute('aria-current', String(q === p));
  if (!p) { $('sheet').hidden = true; $('hint').hidden = false; needsRender = true; return; }
  if (!p.visible) setPartVisible(p, true);
  highlight(p, true);
  $('sheetName').textContent = p.name;
  $('sheetLatin').textContent = p.latin;
  $('sheetText').textContent = p.description;
  $('sheetSwatch').style.background = p.color;
  $('sheetIsolate').setAttribute('aria-pressed', String(isolated === p));
  if ($('sheetGhost')) $('sheetGhost').setAttribute('aria-pressed', String(Boolean(p.ghosted)));
  $('sheet').hidden = false;
  $('hint').hidden = true;
  if (fromList) p.row.scrollIntoView({ block: 'nearest' });
  else p.li?.scrollIntoView({ block: 'nearest' });
  if (focus) focusPart(p);
  needsRender = true;
}

function highlight(p, on) {
  for (const m of p.materials) {
    if (!m.emissive) continue;
    const base = m.userData.baseEmissive;
    if (on) { m.emissive.copy(ACCENT); m.emissiveIntensity = m.userData.highlight ?? 0.32; }
    else { m.emissive.copy(base.color); m.emissiveIntensity = base.intensity; }
  }
}

function focusPart(p) {
  const box = new THREE.Box3();
  for (const o of p.objects) if (o.visible !== false) box.expandByObject(o);
  if (box.isEmpty()) return;
  const s = box.getBoundingSphere(new THREE.Sphere());
  const dir = camera.position.clone().sub(controls.target).normalize();
  const dist = Math.max(s.radius * 2.8, controls.minDistance * 1.5);
  flyTo(s.center.clone().addScaledVector(dir, dist), s.center, false);
}

function isolate(p) {
  if (isolated === p) { exitIsolate(); return; }
  if (!isolated) for (const q of parts) q.preIsolate = q.visible;
  isolated = p;
  for (const q of parts) setPartVisible(q, q === p || (p.isolateWith || []).includes(q.id));
  select(p);
  $('sheetIsolate').setAttribute('aria-pressed', 'true');
}
function exitIsolate() {
  if (!isolated) return;
  const keep = selected;
  isolated = null;
  for (const q of parts) setPartVisible(q, q.preIsolate ?? true);
  $('sheetIsolate').setAttribute('aria-pressed', 'false');
  if (keep && keep.visible) select(keep);
}

/* ── Picking ─────────────────────────────────────────────── */
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
function effectivelyVisible(o) { for (let x = o; x; x = x.parent) if (!x.visible) return false; return true; }
function clipped(hit) {
  const mats = Array.isArray(hit.object.material) ? [hit.object.material[hit.face?.materialIndex ?? 0]] : [hit.object.material];
  const m = mats[0];
  if (!m) return false;
  if (m.visible === false || (m.opacity !== undefined && m.opacity < 0.02)) return true;
  const planes = m.clippingPlanes;
  if (!planes || !planes.length) return false;
  const d = planes.map((pl) => pl.distanceToPoint(hit.point));
  return m.clipIntersection ? d.every((x) => x < 0) : d.some((x) => x < 0);
}
function pick(clientX, clientY) {
  const rect = renderer.domElement.getBoundingClientRect();
  ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const objs = [...partByObject.keys()].filter(effectivelyVisible);
  const hits = ray.intersectObjects(objs, false).filter((h) => !clipped(h));
  const solid = hits.find((h) => {
    const owner = partByObject.get(h.object);
    return !owner.envelope && !owner.ghosted;
  });
  const hit = solid || hits[0];
  return hit ? partByObject.get(hit.object) : null;
}
let down = null;
renderer.domElement.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now(), id: e.pointerId, multi: !e.isPrimary }; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!down || !e.isPrimary || down.multi) { down = null; return; }
  const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
  if (moved < 7 && performance.now() - down.t < 450) {
    const p = pick(e.clientX, e.clientY);
    select(p && p === selected ? null : p);
  }
  down = null;
});
renderer.domElement.addEventListener('pointercancel', () => { down = null; });

/* ── Tools ───────────────────────────────────────────────── */
function setupTools() {
  if (model.cutaway) {
    const b = $('cutButton');
    b.hidden = false;
    $('cutLabel').textContent = model.cutaway.label || 'Secțiune';
    let on = model.cutaway.initial !== false;
    b.setAttribute('aria-pressed', String(on));
    model.cutaway.set(on);
    b.addEventListener('click', () => { on = !on; model.cutaway.set(on); b.setAttribute('aria-pressed', String(on)); needsRender = true; });
  }
  if (model.update && model.animated) {
    const b = $('playButton');
    b.hidden = false;
    const sync = () => {
      b.setAttribute('aria-pressed', String(playing));
      b.querySelector('use').setAttribute('href', playing ? '#i-pause' : '#i-play');
      b.querySelector('span').textContent = playing ? 'Mișcare' : 'Oprit';
      b.setAttribute('aria-label', playing ? 'Oprește mișcarea' : 'Pornește mișcarea');
    };
    sync();
    b.addEventListener('click', () => { playing = !playing; sync(); });
  }
  $('zoomIn').addEventListener('click', () => dolly(0.75));
  $('zoomOut').addEventListener('click', () => dolly(1.33));
  $('fitButton').addEventListener('click', () => { exitIsolate(); goToView(currentView); });
  $('sheetClose').addEventListener('click', () => select(null));
  $('sheetFocus').addEventListener('click', () => selected && focusPart(selected));
  if ($('sheetGhost')) $('sheetGhost').addEventListener('click', () => {
    if (!selected) return;
    pushPartUndo();
    setPartGhosted(selected, !selected.ghosted);
  });
  $('sheetHide').addEventListener('click', () => {
    if (!selected) return;
    pushPartUndo();
    setPartVisible(selected, false);
  });
  $('sheetIsolate').addEventListener('click', () => {
    if (!selected) return;
    pushPartUndo();
    isolate(selected);
  });
  if ($('undoPart')) $('undoPart').addEventListener('click', undoPartChange);
  if ($('exportPng')) $('exportPng').addEventListener('click', exportHistologyPng);
  $('partsButton').addEventListener('click', () => $('catalog').scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' }));
  addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
      if (partUndo.length) { e.preventDefault(); undoPartChange(); }
      return;
    }
    if (e.key === 'Escape') { select(null); return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'f') { if (selected) focusPart(selected); else goToView(currentView); }
    else if (k === 'g' && selected) { pushPartUndo(); setPartGhosted(selected, !selected.ghosted); }
    else if (k === 'h' && selected) { pushPartUndo(); setPartVisible(selected, false); }
    else if (k === 'i' && selected) { pushPartUndo(); isolate(selected); }
    else if (k >= '1' && k <= '9' && Number(k) <= views.length) goToView(Number(k) - 1);
  });
  controls.addEventListener('change', () => { needsRender = true; });
  controls.addEventListener('start', () => { fly = null; $('hint').style.opacity = '0'; });
}

function exportHistologyPng() {
  const w = host.clientWidth || 1280;
  const h = host.clientHeight || 800;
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
  renderer.render(scene, camera);
  ctx.drawImage(renderer.domElement, 0, 0, w, h);
  ctx.font = '500 12px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillStyle = 'rgba(147, 161, 171, 0.85)';
  ctx.fillText(`Histologie 3D · ${meta.title}${selected ? ' · ' + selected.name : ''}`, 20, h - 16);
  const a = document.createElement('a');
  a.download = `histologie-3d-${meta.id}.png`;
  a.href = out.toDataURL('image/png');
  a.click();
}

function dolly(k) {
  const off = camera.position.clone().sub(controls.target);
  const d = THREE.MathUtils.clamp(off.length() * k, controls.minDistance, controls.maxDistance);
  flyTo(controls.target.clone().add(off.setLength(d)), controls.target.clone());
}

/* ── Loop ────────────────────────────────────────────────── */
function resize() {
  const w = host.clientWidth || 1, h = host.clientHeight || 1;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  needsRender = true;
}
new ResizeObserver(resize).observe(host);

let last = performance.now();
let simTime = 0;
let slowFrames = 0, sampled = 0;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (fly) {
    const k = Math.min(1, (now - fly.t0) / fly.dur);
    const e = 1 - Math.pow(1 - k, 3);
    camera.position.lerpVectors(fly.p0, fly.p1, e);
    controls.target.lerpVectors(fly.q0, fly.q1, e);
    if (k >= 1) fly = null;
    needsRender = true;
  }
  controls.update();
  if (model.update && model.animated && playing) {
    simTime += dt;
    model.update(simTime, dt, camera);
    needsRender = true;
  }
  if (needsRender) renderOnce();
  // Adaptive resolution: keep iPads near 60 fps by trading pixel density.
  if (!THUMB) {
    sampled++;
    if (dt > 0.024) slowFrames++;
    if (sampled >= 90) {
      if (slowFrames > 45 && dpr > 1) { dpr = Math.max(1, dpr - 0.25); renderer.setPixelRatio(dpr); resize(); }
      sampled = 0; slowFrames = 0;
    }
  }
}
function renderOnce() {
  renderer.render(scene, camera);
  placeLabels();
  needsRender = false;
}
function loop(now) {
  frame(now);
  requestAnimationFrame(loop);
}
document.addEventListener('visibilitychange', () => { last = performance.now(); });

// Test / thumbnail hooks
window.__dk = {
  select: (id) => select(parts.find((p) => p.id === id) || null, { focus: false }),
  focus: (id) => { const p = parts.find((q) => q.id === id); if (p) { select(p); focusPart(p); } },
  view: (i) => goToView(i, true),
  cut: (on) => { if (model.cutaway) { model.cutaway.set(on); $('cutButton').setAttribute('aria-pressed', String(on)); needsRender = true; } },
  parts: () => parts.map((p) => p.id),
  render: () => renderOnce(),
  renderer,
};

/* ── Start ───────────────────────────────────────────────── */
if (THUMB) {
  for (let i = 0; i < 3; i++) frame(performance.now());
  requestAnimationFrame(() => requestAnimationFrame(() => { renderOnce(); document.body.dataset.ready = '1'; }));
} else {
  requestAnimationFrame(loop);
}
