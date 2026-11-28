// Shared procedural toolkit for the detailed (tissue-level) models.
// Everything here is generated in code: geometry, noise, small canvas textures.
import * as THREE from '../../vendor/three.module.min.js';

export { THREE };
export const TAU = Math.PI * 2;

/* ── Randomness ─────────────────────────────────────────── */
export function rng(seed = 1) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  next.range = (lo, hi) => lo + (hi - lo) * next();
  next.int = (lo, hi) => Math.floor(lo + (hi - lo + 1) * next());
  next.pick = (list) => list[Math.floor(next() * list.length)];
  next.gauss = () => {
    let u = 0, v = 0;
    while (u === 0) u = next();
    while (v === 0) v = next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
  };
  next.unit = (target = new THREE.Vector3()) => {
    const z = next() * 2 - 1, t = next() * TAU, r = Math.sqrt(1 - z * z);
    return target.set(r * Math.cos(t), r * Math.sin(t), z);
  };
  return next;
}

/* ── Value noise (JS side, for displacing geometry) ─────── */
function hash3(x, y, z, s) {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 1274126177) ^ Math.imul(s, 2246822519);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
export function noise3(x, y, z, seed = 0) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = x - xi, yf = y - yi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
  const l = (a, b, t) => a + (b - a) * t;
  const c = (dx, dy, dz) => hash3(xi + dx, yi + dy, zi + dz, seed);
  return l(
    l(l(c(0, 0, 0), c(1, 0, 0), u), l(c(0, 1, 0), c(1, 1, 0), u), v),
    l(l(c(0, 0, 1), c(1, 0, 1), u), l(c(0, 1, 1), c(1, 1, 1), u), v),
    w,
  );
}
export function fbm3(x, y, z, seed = 0, octaves = 3) {
  let a = 0.5, s = 0, n = 0;
  for (let i = 0; i < octaves; i++) {
    s += a * noise3(x, y, z, seed + i * 31);
    n += a;
    x = x * 2.03 + 1.7; y = y * 2.03 + 9.2; z = z * 2.03 + 3.1;
    a *= 0.5;
  }
  return s / n;
}

/* ── Materials ──────────────────────────────────────────── */
const NOISE_GLSL = /* glsl */ `
  varying vec3 vDkP;
  uniform float uDkFreq, uDkColorVar, uDkRoughVar, uDkCavity, uDkBump, uDkBumpFreq, uDkFresPow;
  uniform vec2 uDkFres;
  uniform vec3 uDkTint;
  uniform vec3 uDkCapN;
  float dkHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float dkNoise(vec3 x) {
    vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dkHash(i), dkHash(i + vec3(1, 0, 0)), f.x), mix(dkHash(i + vec3(0, 1, 0)), dkHash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dkHash(i + vec3(0, 0, 1)), dkHash(i + vec3(1, 0, 1)), f.x), mix(dkHash(i + vec3(0, 1, 1)), dkHash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
  }
  float dkFbm(vec3 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 3; i++) { s += a * dkNoise(p); p = p * 2.03 + vec3(1.7, 9.2, 3.1); a *= 0.5; } return s / 0.875; }
`;

/**
 * Physically based tissue material with procedural surface detail.
 * opts: color, roughness, metalness, physical (MeshPhysicalMaterial), sheen, sheenColor, clearcoat,
 *   freq (noise frequency in local units), colorVar, roughVar, cavity (0..1 crevice darkening),
 *   bump (height amplitude in local units), bumpFreq, fresnel [minAlpha, maxAlpha] for membranes,
 *   any other MeshStandard/Physical parameter (map, transparent, opacity, side, emissive, ...).
 */
export function tissue(opts = {}) {
  const {
    color = 0xcccccc, freq = 1, colorVar = 0.12, roughVar = 0.25, cavity = 0.25, bump = 0, bumpFreq,
    fresnel = null, fresnelPower = 2.2, physical = false, tint = null, cap = null, ...rest
  } = opts;
  const params = { color, roughness: 0.55, metalness: 0, ...rest };
  if (fresnel) {
    params.transparent = true;
    if (params.depthWrite === undefined) params.depthWrite = false;
  }
  const mat = physical || params.sheen || params.clearcoat || params.transmission
    ? new THREE.MeshPhysicalMaterial(params)
    : new THREE.MeshStandardMaterial(params);
  const u = {
    uDkFreq: { value: freq }, uDkColorVar: { value: colorVar }, uDkRoughVar: { value: roughVar },
    uDkCavity: { value: cavity }, uDkBump: { value: bump }, uDkBumpFreq: { value: bumpFreq ?? freq * 2.2 },
    uDkFres: { value: new THREE.Vector2(...(fresnel || [1, 1])) }, uDkFresPow: { value: fresnelPower },
    uDkTint: { value: new THREE.Color(tint ?? 0xffffff) },
    uDkCapN: { value: new THREE.Vector3(...(cap || [0, 1, 0])).normalize() },
  };
  if (cap) mat.side = THREE.DoubleSide;
  mat.userData.dk = u;
  const key = `dk${fresnel ? 'f' : ''}${bump > 0 ? 'b' : ''}${cap ? 'c' : ''}`;
  mat.customProgramCacheKey = () => key;
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, u);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vDkP;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vDkP = position;
        #ifdef USE_INSTANCING
          vDkP += instanceMatrix[3].xyz * 0.61 + vec3(instanceMatrix[0].x, instanceMatrix[1].y, instanceMatrix[2].z) * 3.1;
        #endif`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\n${NOISE_GLSL}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        float dkN = dkFbm(vDkP * uDkFreq);
        diffuseColor.rgb *= uDkTint * (1.0 + uDkColorVar * (dkN - 0.5) * 2.0);
        diffuseColor.rgb *= mix(1.0, 0.45 + 0.55 * smoothstep(0.18, 0.62, dkN), uDkCavity);`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor * (1.0 + uDkRoughVar * (dkN - 0.5) * 2.0), 0.04, 1.0);`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        ${bump > 0 ? `{
          vec3 dkPos = -vViewPosition;
          vec3 dpdx = dFdx(dkPos), dpdy = dFdy(dkPos);
          float dkH = uDkBump * dkFbm(vDkP * uDkBumpFreq + 7.31);
          float dhx = dFdx(dkH), dhy = dFdy(dkH);
          vec3 r1 = cross(dpdy, normal), r2 = cross(normal, dpdx);
          float det = dot(dpdx, r1) * faceDirection;
          vec3 grad = sign(det) * (dhx * r1 + dhy * r2);
          normal = normalize(abs(det) * normal - grad);
        }` : ''}
        ${cap ? `if (!gl_FrontFacing) { normal = normalize((viewMatrix * vec4(uDkCapN, 0.0)).xyz); diffuseColor.rgb *= 0.93; }` : ''}
        ${fresnel ? `{
          float dkF = pow(1.0 - clamp(abs(dot(normal, normalize(vViewPosition))), 0.0, 1.0), uDkFresPow);
          diffuseColor.a *= mix(uDkFres.x, uDkFres.y, dkF);
        }` : ''}`);
  };
  return mat;
}

/* ── Canvas textures ────────────────────────────────────── */
export function canvasTexture(w, h, draw, { repeat = [1, 1], srgb = true, wrap = true, anisotropy = 4 } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  draw(ctx, w, h);
  const tex = new THREE.CanvasTexture(canvas);
  if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
  if (wrap) tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(...repeat);
  tex.anisotropy = anisotropy;
  return tex;
}

/** Tileable Voronoi cell pattern (cell borders dark, cells light), optionally stretched. */
export function voronoiCanvas(ctx, w, h, { cells = 40, seed = 3, border = 0.08, light = '#ddd', dark = '#555', nuclei = null } = {}) {
  const r = rng(seed);
  const pts = [];
  for (let i = 0; i < cells; i++) pts.push([r() * w, r() * h]);
  const img = ctx.createImageData(w, h);
  const parse = (c) => { const v = new THREE.Color(c); return [v.r * 255, v.g * 255, v.b * 255]; };
  const L = parse(light), D = parse(dark);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let d1 = 1e9, d2 = 1e9;
      for (const [px, py] of pts) {
        for (let ox = -1; ox <= 1; ox++) for (let oy = -1; oy <= 1; oy++) {
          const dx = x - (px + ox * w), dy = y - (py + oy * h);
          const d = dx * dx + dy * dy;
          if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
        }
      }
      const edge = (Math.sqrt(d2) - Math.sqrt(d1)) / Math.sqrt(w * h / cells);
      const t = Math.min(1, edge / border);
      const k = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) img.data[k + c] = D[c] + (L[c] - D[c]) * t;
      img.data[k + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  if (nuclei) {
    for (const [px, py] of pts) {
      ctx.fillStyle = nuclei.color;
      ctx.beginPath();
      ctx.ellipse(px, py, nuclei.rx, nuclei.ry, nuclei.angle ?? 0, 0, TAU);
      ctx.fill();
    }
  }
  return pts;
}

/* ── Geometry helpers ───────────────────────────────────── */

/** Parametric grid surface. fn(u, v, target) writes a point. Returns indexed geometry with normals. */
export function gridSurface(nu, nv, fn, { flip = false, uv = null } = {}) {
  const pos = new Float32Array((nu + 1) * (nv + 1) * 3);
  const uvs = new Float32Array((nu + 1) * (nv + 1) * 2);
  const p = new THREE.Vector3();
  let k = 0, q = 0;
  for (let j = 0; j <= nv; j++) {
    for (let i = 0; i <= nu; i++) {
      const u = i / nu, v = j / nv;
      fn(u, v, p);
      pos[k++] = p.x; pos[k++] = p.y; pos[k++] = p.z;
      const t = uv ? uv(u, v, p) : [u, v];
      uvs[q++] = t[0]; uvs[q++] = t[1];
    }
  }
  const idx = [];
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i, b = a + 1, c = a + nu + 1, d = c + 1;
      if (flip) idx.push(a, c, b, b, c, d); else idx.push(a, b, c, b, d, c);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Merge geometries (position, normal, uv, optional color). groups: material index per input or null. */
export function merge(geoms, groups = null) {
  let vCount = 0, iCount = 0;
  const parts = geoms.map((g) => (g.index ? g : indexify(g)));
  for (const g of parts) { vCount += g.attributes.position.count; iCount += g.index.count; }
  const hasColor = parts.some((g) => g.attributes.color);
  const pos = new Float32Array(vCount * 3), nor = new Float32Array(vCount * 3), uv = new Float32Array(vCount * 2);
  const col = hasColor ? new Float32Array(vCount * 3).fill(1) : null;
  const index = new (vCount > 65535 ? Uint32Array : Uint16Array)(iCount);
  const out = new THREE.BufferGeometry();
  let vo = 0, io = 0;
  parts.forEach((g, n) => {
    const c = g.attributes.position.count;
    pos.set(g.attributes.position.array, vo * 3);
    if (g.attributes.normal) nor.set(g.attributes.normal.array, vo * 3);
    if (g.attributes.uv) uv.set(g.attributes.uv.array, vo * 2);
    if (col && g.attributes.color) col.set(g.attributes.color.array, vo * 3);
    const src = g.index.array;
    for (let i = 0; i < src.length; i++) index[io + i] = src[i] + vo;
    if (groups) out.addGroup(io, src.length, groups[n]);
    vo += c; io += src.length;
  });
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  if (col) out.setAttribute('color', new THREE.BufferAttribute(col, 3));
  out.setIndex(new THREE.BufferAttribute(index, 1));
  if (groups) {
    // coalesce consecutive groups with the same material
    const merged = [];
    for (const gr of out.groups) {
      const last = merged[merged.length - 1];
      if (last && last.materialIndex === gr.materialIndex && last.start + last.count === gr.start) last.count += gr.count;
      else merged.push({ ...gr });
    }
    out.clearGroups();
    merged.forEach((gr) => out.addGroup(gr.start, gr.count, gr.materialIndex));
  }
  return out;
}

function indexify(g) {
  const c = g.attributes.position.count;
  const ng = g.clone();
  ng.setIndex([...Array(c).keys()]);
  if (!ng.attributes.normal) ng.computeVertexNormals();
  return ng;
}

/** Apply a Matrix4 (or position/rotation/scale) to a cloned geometry. */
export function placed(geom, { position = [0, 0, 0], rotation = [0, 0, 0], scale = [1, 1, 1], quaternion = null } = {}) {
  const m = new THREE.Matrix4();
  const q = quaternion || new THREE.Quaternion().setFromEuler(new THREE.Euler(...rotation));
  m.compose(new THREE.Vector3(...position), q, new THREE.Vector3(...(Array.isArray(scale) ? scale : [scale, scale, scale])));
  const g = geom.clone();
  g.applyMatrix4(m);
  return g;
}

/** Indexed icosphere (no seams), radius 1 by default. */
export function icosphere(detail = 3, radius = 1) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    .map((v) => new THREE.Vector3(...v).normalize());
  let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let d = 0; d < detail; d++) {
    const cache = new Map();
    const mid = (a, b) => {
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (cache.has(key)) return cache.get(key);
      verts.push(verts[a].clone().add(verts[b]).normalize());
      cache.set(key, verts.length - 1);
      return verts.length - 1;
    };
    const nf = [];
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nf;
  }
  const pos = new Float32Array(verts.length * 3);
  const uv = new Float32Array(verts.length * 2);
  verts.forEach((v, i) => {
    pos.set([v.x * radius, v.y * radius, v.z * radius], i * 3);
    uv.set([0.5 + Math.atan2(v.z, v.x) / TAU, 0.5 + Math.asin(v.y) / Math.PI], i * 2);
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(faces.flat());
  g.computeVertexNormals();
  return g;
}

/** Deform every vertex: fn(p: Vector3 (mutable), n: Vector3 normal, i) then recompute normals. */
export function deform(geom, fn) {
  const p = new THREE.Vector3(), n = new THREE.Vector3();
  const pos = geom.attributes.position, nor = geom.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i);
    if (nor) n.fromBufferAttribute(nor, i); else n.copy(p).normalize();
    fn(p, n, i);
    pos.setXYZ(i, p.x, p.y, p.z);
  }
  pos.needsUpdate = true;
  geom.computeVertexNormals();
  geom.computeBoundingSphere();
  geom.computeBoundingBox();
  return geom;
}

/** Organic blob: icosphere scaled to [sx,sy,sz] and displaced along normals by fbm noise. */
export function blob({ radius = 1, scale = [1, 1, 1], detail = 3, amp = 0.08, freq = 2, seed = 1 } = {}) {
  const g = icosphere(detail, 1);
  return deform(g, (p) => {
    const d = 1 + amp * (fbm3(p.x * freq, p.y * freq, p.z * freq, seed) - 0.5) * 2;
    p.multiplyScalar(d * radius);
    p.x *= scale[0]; p.y *= scale[1]; p.z *= scale[2];
  });
}

/**
 * Thick cylindrical shell sector around the X axis: the basic "tissue layer" of a vessel, nerve, bone…
 * rIn/rOut: number or fn(theta, x) → radius. theta measured in the YZ plane (y = r cos θ, z = r sin θ).
 * Groups: 0 outer surface, 1 inner surface, 2 end caps (transverse cut), 3 wedge faces (longitudinal cut).
 */
export function shellSector({ rIn, rOut, x0, x1, t0 = 0, tl = TAU, segT = 96, segX = 24, segR = 2, ends = [true, true] }) {
  const fin = typeof rIn === 'function' ? rIn : () => rIn;
  const fout = typeof rOut === 'function' ? rOut : () => rOut;
  const full = tl >= TAU - 1e-6;
  const P = (x, r, th, out) => out.set(x, r * Math.cos(th), r * Math.sin(th));
  const len = x1 - x0;
  const geoms = [], groups = [];
  const meanR = (fin(t0, x0) + fout(t0, x0)) / 2;
  geoms.push(gridSurface(segT, segX, (u, v, p) => { const th = t0 + u * tl, x = x0 + v * len; P(x, fout(th, x), th, p); },
    { uv: (u, v) => [u * tl * meanR, v * len] }));
  groups.push(0);
  geoms.push(gridSurface(segT, segX, (u, v, p) => { const th = t0 + u * tl, x = x0 + v * len; P(x, fin(th, x), th, p); },
    { flip: true, uv: (u, v) => [u * tl * meanR, v * len] }));
  groups.push(1);
  const cap = (x, flip) => gridSurface(segT, segR, (u, v, p) => {
    const th = t0 + u * tl; const a = fin(th, x), b = fout(th, x); P(x, a + (b - a) * v, th, p);
  }, { flip, uv: (u, v) => [u * tl / TAU, v] });
  if (ends[0]) { geoms.push(cap(x0, false)); groups.push(2); }
  if (ends[1]) { geoms.push(cap(x1, true)); groups.push(2); }
  if (!full) {
    const wedge = (th, flip) => gridSurface(segX, segR, (u, v, p) => {
      const x = x0 + u * len; const a = fin(th, x), b = fout(th, x); P(x, a + (b - a) * v, th, p);
    }, { flip, uv: (u, v) => [u * len, v] });
    geoms.push(wedge(t0, true)); groups.push(3);
    geoms.push(wedge(t0 + tl, false)); groups.push(3);
  }
  return merge(geoms, groups);
}

/**
 * Tube with variable radius along a curve. radius: number or fn(t) → r. Rounded or flat caps.
 * twist/profile: optional fn(t, angle) → radius multiplier for non-circular sections.
 */
export function taperTube(curve, { segments = 64, radial = 12, radius = 0.1, caps = true, profile = null, closed = false } = {}) {
  const fr = typeof radius === 'function' ? radius : () => radius;
  const frames = curve.computeFrenetFrames(segments, closed);
  const pos = [], uv = [], idx = [];
  const P = new THREE.Vector3();
  const ring = radial + 1;
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    curve.getPointAt(t, P);
    const N = frames.normals[i], B = frames.binormals[i];
    const r = fr(t);
    for (let j = 0; j <= radial; j++) {
      const a = (j / radial) * TAU;
      const m = profile ? profile(t, a) : 1;
      const c = Math.cos(a) * r * m, s = Math.sin(a) * r * m;
      pos.push(P.x + c * N.x + s * B.x, P.y + c * N.y + s * B.y, P.z + c * N.z + s * B.z);
      uv.push(t, j / radial);
    }
  }
  for (let i = 0; i < segments; i++) {
    for (let j = 0; j < radial; j++) {
      const a = i * ring + j, b = a + ring, c = a + 1, d = b + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  if (caps && !closed) {
    for (const [i, sign] of [[0, -1], [segments, 1]]) {
      const t = i / segments;
      curve.getPointAt(t, P);
      const center = pos.length / 3;
      pos.push(P.x, P.y, P.z); uv.push(t, 0.5);
      for (let j = 0; j < radial; j++) {
        const a = i * ring + j, b = a + 1;
        if (sign > 0) idx.push(center, a, b); else idx.push(center, b, a);
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Smooth curve through points (arrays or Vector3). */
export function curve(points, tension = 0.5, closed = false) {
  return new THREE.CatmullRomCurve3(points.map((p) => (p.isVector3 ? p : new THREE.Vector3(...p))), closed, 'catmullrom', tension);
}

/** Random wandering path (for vessels, fibers). */
export function wander(start, dir, { steps = 8, step = 1, jitter = 0.4, seed = 1 } = {}) {
  const r = rng(seed);
  const pts = [new THREE.Vector3(...start)];
  const d = new THREE.Vector3(...dir).normalize();
  const tmp = new THREE.Vector3();
  for (let i = 0; i < steps; i++) {
    d.add(r.unit(tmp).multiplyScalar(jitter)).normalize();
    pts.push(pts[pts.length - 1].clone().addScaledVector(d, step));
  }
  return pts;
}

/** Biconcave erythrocyte profile (Evans–Fung), radius R, lying in XZ plane (axis Y). */
export function erythrocyteGeometry(R = 3.91, radial = 28, rings = 12) {
  const C0 = 0.207161, C2 = 2.002558, C4 = -1.122762;
  const half = (x) => 0.5 * R * Math.sqrt(Math.max(0, 1 - x * x)) * (C0 + C2 * x * x + C4 * x ** 4);
  const pts = [];
  // bottom centre → rim → top centre (so lathe normals face outward)
  for (let i = 0; i <= rings; i++) { const x = Math.sin((i / rings) * Math.PI / 2); pts.push(new THREE.Vector2(Math.max(1e-4, x * R), -half(Math.min(x, 0.9995)))); }
  for (let i = rings - 1; i >= 0; i--) { const x = Math.sin((i / rings) * Math.PI / 2); pts.push(new THREE.Vector2(Math.max(1e-4, x * R), half(Math.min(x, 0.9995)))); }
  const g = new THREE.LatheGeometry(pts, radial);
  g.computeVertexNormals();
  return g;
}

/** Instanced mesh from a list of {position, quaternion, scale, color?}. */
export function instanced(geom, material, items, { color = false } = {}) {
  const mesh = new THREE.InstancedMesh(geom, material, items.length);
  const m = new THREE.Matrix4(), s = new THREE.Vector3();
  items.forEach((it, i) => {
    const sc = it.scale ?? 1;
    s.set(...(Array.isArray(sc) ? sc : [sc, sc, sc]));
    m.compose(it.position, it.quaternion || new THREE.Quaternion(), s);
    mesh.setMatrixAt(i, m);
    if (color && it.color) mesh.setColorAt(i, it.color);
  });
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  mesh.computeBoundingBox();
  return mesh;
}

export function randomQuat(r, target = new THREE.Quaternion()) {
  const u1 = r(), u2 = r(), u3 = r();
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
  return target.set(a * Math.sin(TAU * u2), a * Math.cos(TAU * u2), b * Math.sin(TAU * u3), b * Math.cos(TAU * u3));
}

/** Quaternion rotating +Y onto dir. */
export function alignY(dir) {
  return new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
}

/** Convenience to make a part entry. */
export function part(id, name, latin, description, meshes, extra = {}) {
  return { id, name, latin, description, meshes: Array.isArray(meshes) ? meshes : [meshes], ...extra };
}

export function v3(x, y, z) { return new THREE.Vector3(x, y, z); }
