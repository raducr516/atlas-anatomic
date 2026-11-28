// Sânge într-un vas: a small muscular artery, opened along its length, with the blood
// it carries. Units: 1 = 1 µm. Vessel axis = X. θ is measured in the YZ plane (y = r cos θ).
import {
  TAU, rng, tissue, canvasTexture, voronoiCanvas, shellSector, taperTube, curve, icosphere, blob, deform, fbm3,
  erythrocyteGeometry, instanced, randomQuat, part, merge, placed,
} from './lib.mjs';

const X0 = -75, X1 = 75;
const THETA_C = 1.12;            // centre of the opened wedge (faces the default camera)
const R_LUMEN = 30;
const R_ENDO = 31.1;
const R_SUB = 32.6;
const IEL_AMP = 0.55, IEL_WAVES = 44;
const R_MEDIA_OUT = 47.6;
const R_EEL = 48.7;
const R_ADV = 58;

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(11);
  const Q = new THREE.Quaternion();
  const layers = [];

  /* ── Textures ─────────────────────────────────────────── */
  const endoMeanR = (R_LUMEN + R_ENDO) / 2;
  const endoTu = (TAU * endoMeanR) / 5, endoTv = 75;
  let endoCells = [];
  const endoMap = canvasTexture(256, 256, (ctx, w, h) => {
    endoCells = voronoiCanvas(ctx, w, h, { cells: 8, seed: 4, border: 0.07, light: '#e8c6c3', dark: '#b88a90' });
    for (const [px, py] of endoCells) {
      const g = ctx.createRadialGradient(px, py, 1, px, py, 16);
      g.addColorStop(0, '#8d6a9a'); g.addColorStop(1, 'rgba(160,120,160,0)');
      ctx.fillStyle = g;
      for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) { ctx.beginPath(); ctx.ellipse(px + ox, py + oy, 13, 18, 0, 0, TAU); ctx.fill(); }
    }
  }, { repeat: [1 / endoTu, 1 / endoTv] });

  const spindle = (ctx, x, y, len, thick, fillA, fillB, ang = 0) => {
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    const g = ctx.createLinearGradient(0, -thick / 2, 0, thick / 2);
    g.addColorStop(0, fillB); g.addColorStop(0.5, fillA); g.addColorStop(1, fillB);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(-len / 2, 0);
    ctx.quadraticCurveTo(0, -thick, len / 2, 0);
    ctx.quadraticCurveTo(0, thick, -len / 2, 0);
    ctx.fill();
    ctx.restore();
  };
  const wrapDraw = (w, h, fn) => { for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) fn(ox, oy); };

  // media outer surface: circumferential smooth-muscle cells (long axis along u = circumference)
  const mediaMeanR = (R_SUB + R_MEDIA_OUT) / 2;
  const medTu = (TAU * R_MEDIA_OUT) / 6, medTv = 30;
  const medSurf = canvasTexture(512, 256, (ctx, w, h) => {
    ctx.fillStyle = '#c98a8a'; ctx.fillRect(0, 0, w, h);
    const rr = rng(21);
    const rows = 7;
    for (let row = 0; row < rows; row++) {
      for (let k = 0; k < 3; k++) {
        const x = (k / 3 + rr() * 0.12 + (row % 2) * 0.16) * w, y = ((row + 0.5) / rows) * h + rr.range(-6, 6);
        const len = rr.range(0.55, 0.8) * w, th = rr.range(34, 44);
        wrapDraw(w, h, (ox, oy) => {
          spindle(ctx, x + ox, y + oy, len, th, '#b4545c', '#8e3a44', rr.range(-0.03, 0.03));
          if (rr() < 0.8) { ctx.fillStyle = '#5b3456'; ctx.beginPath(); ctx.ellipse(x + ox, y + oy, len * 0.09, 3.2, 0, 0, TAU); ctx.fill(); }
        });
      }
    }
  }, { repeat: [1 / medTu, 1 / medTv] });

  // media transverse cut face: layered spindles + elongated nuclei (u = θ/2π, v = radial)
  const medCap = canvasTexture(512, 160, (ctx, w, h) => {
    ctx.fillStyle = '#dcaaa9'; ctx.fillRect(0, 0, w, h);
    const rr = rng(31);
    const layersN = 5;
    for (let L = 0; L < layersN; L++) {
      for (let k = 0; k < 4; k++) {
        const x = ((k + rr() * 0.4 + (L % 2) * 0.5) / 4) * w, y = ((L + 0.5) / layersN) * h + rr.range(-3, 3);
        const len = rr.range(0.35, 0.5) * w, th = rr.range(22, 28);
        for (const ox of [-w, 0, w]) {
          spindle(ctx, x + ox, y, len, th, '#b44b57', '#93384a', rr.range(-0.06, 0.06));
          if (rr() < 0.55) { ctx.fillStyle = '#4c2a5c'; ctx.beginPath(); ctx.ellipse(x + ox + rr.range(-10, 10), y, len * 0.13, 3, 0, 0, TAU); ctx.fill(); }
        }
      }
      ctx.strokeStyle = 'rgba(250,225,190,0.55)'; ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 8) ctx.lineTo(x, ((L + 1) / layersN) * h + Math.sin(x * 0.09 + L) * 2);
      ctx.stroke();
    }
  }, { repeat: [10, 1] });
  medCap.wrapT = THREE.ClampToEdgeWrapping;

  // media longitudinal cut face: muscle cells cut across → polygonal profiles, round nuclei
  const medWedge = canvasTexture(256, 128, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 60, seed: 8, border: 0.18, light: '#b5545e', dark: '#d9a4a6' });
    const rr = rng(9);
    for (const [px, py] of pts) if (rr() < 0.4) { ctx.fillStyle = '#4e2c5e'; ctx.beginPath(); ctx.arc(px, py, rr.range(3.5, 5), 0, TAU); ctx.fill(); }
  }, { repeat: [1 / 30, 1] });
  medWedge.wrapT = THREE.ClampToEdgeWrapping;

  // adventitia: wavy longitudinal collagen with fibroblast nuclei (v = along the vessel)
  const advTu = (TAU * R_ADV) / 8, advTv = 40;
  const advSurf = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#c9a08f'; ctx.fillRect(0, 0, w, h);
    const rr = rng(41);
    for (let i = 0; i < 70; i++) {
      const x0 = rr() * w, amp = rr.range(2, 6), ph = rr() * TAU, f = rr.range(0.04, 0.07);
      ctx.strokeStyle = rr() < 0.5 ? 'rgba(240,214,196,0.8)' : 'rgba(150,104,96,0.55)';
      ctx.lineWidth = rr.range(2, 5);
      for (const ox of [-w, 0, w]) {
        ctx.beginPath();
        for (let y = 0; y <= h; y += 4) ctx.lineTo(x0 + ox + Math.sin(y * f * TAU / 2 + ph) * amp, y);
        ctx.stroke();
      }
    }
    for (let i = 0; i < 6; i++) {
      const x = rr() * w, y = rr() * h;
      wrapDraw(w, h, (ox, oy) => { ctx.fillStyle = '#5d3a5a'; ctx.beginPath(); ctx.ellipse(x + ox, y + oy, 3, 16, 0, 0, TAU); ctx.fill(); });
    }
  }, { repeat: [1 / advTu, 1 / advTv] });
  const advCut = canvasTexture(256, 128, (ctx, w, h) => {
    ctx.fillStyle = '#dcbcae'; ctx.fillRect(0, 0, w, h);
    const rr = rng(43);
    for (let i = 0; i < 60; i++) {
      ctx.strokeStyle = rr() < 0.6 ? 'rgba(196,140,128,0.75)' : 'rgba(246,228,214,0.9)';
      ctx.lineWidth = rr.range(3, 7);
      const x = rr() * w, y = rr() * h, l = rr.range(20, 60), a = rr.range(-0.5, 0.5);
      for (const ox of [-w, 0, w]) { ctx.beginPath(); ctx.moveTo(x + ox, y); ctx.bezierCurveTo(x + ox + l * 0.3, y + 8 * Math.sin(a * 5), x + ox + l * 0.6, y - 8, x + ox + l * Math.cos(a), y + l * Math.sin(a)); ctx.stroke(); }
    }
    for (let i = 0; i < 7; i++) { ctx.fillStyle = '#5b3a5c'; ctx.beginPath(); ctx.ellipse(rr() * w, rr() * h, 9, 3, rr.range(-0.4, 0.4), 0, TAU); ctx.fill(); }
  }, { repeat: [1 / 30, 1] });
  advCut.wrapT = THREE.ClampToEdgeWrapping;

  /* ── Wall layers ──────────────────────────────────────── */
  // Each layer: a cut sector (onion-like stepped wedge) and a closed version; the cutaway toggle swaps them.
  function layer({ rIn, rOut, half, x1, mats, segT = 160 }) {
    const g = new THREE.Group();
    const t0 = THETA_C + half;
    const cut = new THREE.Mesh(shellSector({ rIn, rOut, x0: X0, x1, t0, tl: TAU - 2 * half, segT, segX: 6, segR: 1 }), mats);
    const full = new THREE.Mesh(shellSector({ rIn, rOut, x0: X0, x1, t0, tl: TAU, segT: Math.round(segT * 1.25), segX: 6, segR: 1 }), mats);
    full.visible = false;
    g.add(cut, full);
    layers.push({ cut, full });
    group.add(g);
    return g;
  }
  const ielIn = (th) => R_SUB + IEL_AMP * Math.sin(th * IEL_WAVES);
  const ielOut = (th) => R_SUB + 1.25 + IEL_AMP * Math.sin(th * IEL_WAVES);

  const endoSurf = tissue({ color: 0xead2cf, map: endoMap, bumpMap: endoMap, bumpScale: 0.35, roughness: 0.38, physical: true, clearcoat: 0.45, clearcoatRoughness: 0.35, freq: 0.6, colorVar: 0.05, cavity: 0.05 });
  const endoCut = tissue({ color: 0xd59ba2, roughness: 0.7, freq: 1.5, colorVar: 0.1 });
  const endo = layer({ rIn: R_LUMEN, rOut: R_ENDO, half: 0.84, x1: X1, mats: [endoCut, endoSurf, endoCut, endoCut] });

  const subMat = tissue({ color: 0xe2c0b6, roughness: 0.75, freq: 0.9, colorVar: 0.12, bump: 0.25, bumpFreq: 1.4 });
  const sub = layer({ rIn: R_ENDO, rOut: ielIn, half: 0.87, x1: X1 - 2.5, mats: [subMat, subMat, subMat, subMat], segT: 360 });

  const ielMat = tissue({ color: 0xf1e1b8, roughness: 0.26, physical: true, clearcoat: 0.6, clearcoatRoughness: 0.2, freq: 0.7, colorVar: 0.06, cavity: 0.05 });
  const iel = layer({ rIn: ielIn, rOut: ielOut, half: 0.93, x1: X1 - 8, mats: [ielMat, ielMat, ielMat, ielMat], segT: 380 });

  const medOuter = tissue({ color: 0xffffff, map: medSurf, bumpMap: medSurf, bumpScale: 1.2, roughness: 0.55, freq: 0.5, colorVar: 0.06, cavity: 0.1 });
  const medCapMat = tissue({ color: 0xffffff, map: medCap, bumpMap: medCap, bumpScale: 0.6, roughness: 0.72, freq: 0.7, colorVar: 0.05, cavity: 0 });
  const medWedgeMat = tissue({ color: 0xffffff, map: medWedge, bumpMap: medWedge, bumpScale: 0.6, roughness: 0.72, freq: 0.7, colorVar: 0.05, cavity: 0 });
  const media = layer({ rIn: ielOut, rOut: R_MEDIA_OUT, half: 1.02, x1: X1 - 16, mats: [medOuter, medOuter, medCapMat, medWedgeMat], segT: 380 });

  const eelMat = tissue({ color: 0xeedcb4, roughness: 0.3, physical: true, clearcoat: 0.5, clearcoatRoughness: 0.25, freq: 0.6, colorVar: 0.08 });
  const eel = layer({ rIn: R_MEDIA_OUT, rOut: R_EEL, half: 1.13, x1: X1 - 27, mats: [eelMat, eelMat, eelMat, eelMat] });

  const advOuter = tissue({ color: 0xffffff, map: advSurf, bumpMap: advSurf, bumpScale: 1.6, roughness: 0.78, freq: 0.25, colorVar: 0.08, cavity: 0.15 });
  const advCutMat = tissue({ color: 0xffffff, map: advCut, bumpMap: advCut, bumpScale: 0.9, roughness: 0.82, freq: 0.5, colorVar: 0.05, cavity: 0 });
  const adv = layer({ rIn: R_EEL, rOut: R_ADV, half: 1.26, x1: X1 - 34, mats: [advOuter, advCutMat, advCutMat, advCutMat] });

  // endothelial nuclei bulging into the lumen, at the centres of the painted cells
  const nucGeo = icosphere(2, 1);
  const nucMat = tissue({ color: 0xc9a2b8, roughness: 0.4, physical: true, clearcoat: 0.4, freq: 1.2, colorVar: 0.06 });
  const nucItems = [];
  const endoT0 = THETA_C + 0.84;
  for (let i = 0; i < 5; i++) {
    for (let j = 0; j < 2; j++) {
      for (const [px, py] of endoCells) {
        const arc = (px / 256 + i) * endoTu;
        const th = endoT0 + arc / endoMeanR;
        const x = X0 + (j + 1 - py / 256) * endoTv;
        if (x < X0 + 4 || x > X1 - 4) continue;
        const radial = new THREE.Vector3(0, -Math.cos(th), -Math.sin(th)); // pointing into the lumen
        const tangent = new THREE.Vector3(0, -Math.sin(th), Math.cos(th));
        const m = new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), radial, tangent);
        nucItems.push({ position: new THREE.Vector3(x, R_LUMEN * Math.cos(th), R_LUMEN * Math.sin(th)), quaternion: new THREE.Quaternion().setFromRotationMatrix(m), scale: [5.2, 0.75, 2.1], th });
      }
    }
  }
  const nuclei = instanced(nucGeo, nucMat, nucItems);
  endo.add(nuclei);
  const inWedge = (th, half) => { let d = ((th - THETA_C) % TAU + TAU) % TAU; if (d > Math.PI) d -= TAU; return Math.abs(d) < half; };
  const placeNuclei = (open) => {
    const mtx = new THREE.Matrix4();
    nucItems.forEach((it, i) => {
      const s = open && inWedge(it.th, 0.86) ? [0, 0, 0] : it.scale;
      mtx.compose(it.position, it.quaternion, new THREE.Vector3(...s));
      nuclei.setMatrixAt(i, mtx);
    });
    nuclei.instanceMatrix.needsUpdate = true;
  };

  /* ── Vasa vasorum and nervi vasorum on the adventitia ─── */
  const onAdv = (x, th, lift) => new THREE.Vector3(x, (R_ADV + lift) * Math.cos(th), (R_ADV + lift) * Math.sin(th));
  const vesselPath = (th0, xa, xb, wobble, seed, lift) => {
    const rr = rng(seed), pts = [];
    const n = 9;
    for (let i = 0; i <= n; i++) {
      const x = xa + (xb - xa) * (i / n);
      pts.push(onAdv(x, th0 + wobble * Math.sin(i * 0.9 + rr() * 0.6), lift));
    }
    return curve(pts);
  };
  const vasaGeoms = [], venGeoms = [], nerveGeoms = [];
  const vasaSpecs = [[THETA_C - 1.55, 1], [THETA_C + 1.5, 2], [THETA_C + 2.6, 3], [THETA_C - 2.5, 4]];
  for (const [th, seed] of vasaSpecs) {
    vasaGeoms.push(taperTube(vesselPath(th, X0 - 0.5, X1 - 36, 0.06, seed, 0.6), { segments: 80, radial: 10, radius: 1.25 }));
    venGeoms.push(taperTube(vesselPath(th + 0.07, X0 - 0.5, X1 - 36, 0.05, seed + 10, 0.8), { segments: 80, radial: 10, radius: 1.7 }));
    // a small branch dipping toward the media
    const rr = rng(seed * 7);
    const xb = rr.range(-40, 10);
    const pts = [onAdv(xb, th, 0.6), onAdv(xb + 6, th + 0.08, 0.2), onAdv(xb + 12, th + 0.16, -0.3), onAdv(xb + 17, th + 0.2, -0.6)];
    vasaGeoms.push(taperTube(curve(pts), { segments: 24, radial: 8, radius: (t) => 0.9 - 0.4 * t }));
    nerveGeoms.push(taperTube(vesselPath(th - 0.12, X0 - 0.5, X1 - 36, 0.08, seed + 20, 0.4), { segments: 80, radial: 8, radius: 0.7 }));
  }
  const vasaMat = tissue({ color: 0xb8323a, roughness: 0.35, physical: true, clearcoat: 0.5, freq: 0.8, colorVar: 0.1 });
  const venMat = tissue({ color: 0x6e3348, roughness: 0.4, physical: true, clearcoat: 0.4, freq: 0.8, colorVar: 0.1 });
  const vasa = new THREE.Group();
  vasa.add(new THREE.Mesh(merge(vasaGeoms), vasaMat), new THREE.Mesh(merge(venGeoms), venMat));
  const nerveMat = tissue({ color: 0xe8d7a2, roughness: 0.5, freq: 1.5, colorVar: 0.1, bump: 0.15 });
  const nerves = new THREE.Mesh(merge(nerveGeoms), nerveMat);
  group.add(vasa, nerves);

  /* ── Blood ─────────────────────────────────────────────── */
  const plasmaMat = tissue({ color: 0xf2d68a, roughness: 0.15, fresnel: [0.04, 0.2], fresnelPower: 1.6, side: THREE.FrontSide, freq: 0.2, colorVar: 0.05, cavity: 0 });
  const plasma = new THREE.Mesh(new THREE.CylinderGeometry(R_LUMEN - 0.35, R_LUMEN - 0.35, X1 - X0 - 0.4, 96, 1, false), plasmaMat);
  plasma.rotation.z = Math.PI / 2;
  plasma.renderOrder = 2;
  group.add(plasma);

  // flowing cells: state arrays for drift (Poiseuille profile) and shear-driven tumbling
  const flowing = [];
  const VMAX = 9; // µm/s, deliberately slow
  const R_FLOW = R_LUMEN - 0.6;
  const occupied = [];
  const free = (p, rad) => occupied.every(([q, rq]) => q.distanceToSquared(p) > (rad + rq) * (rad + rq) * 0.8);
  function sampleLumen(rad, rMin = 0, rMax = R_FLOW - rad, tries = 60) {
    for (let k = 0; k < tries; k++) {
      const rr = Math.sqrt(r.range((rMin / rMax) ** 2, 1)) * rMax, th = r() * TAU;
      const p = new THREE.Vector3(r.range(X0 + 2, X1 - 2), rr * Math.cos(th), rr * Math.sin(th));
      if (free(p, rad)) { occupied.push([p, rad]); return p; }
    }
    return null;
  }

  // leukocytes first (larger, placed where they can be seen through the opening)
  const wbcParts = [];
  const leukocyte = (kind, center, seed) => {
    const g = new THREE.Group();
    const rr = rng(seed);
    const spec = {
      neutrofil: { R: 6, cyto: 0xe8dce6 },
      eozinofil: { R: 6.4, cyto: 0xf0d8cf },
      bazofil: { R: 5.6, cyto: 0xdcd2e8 },
      limfocit: { R: 3.9, cyto: 0xb9d0ec },
      monocit: { R: 8.4, cyto: 0xc8d0db },
    }[kind];
    const R = spec.R;
    const memGeo = deform(icosphere(4, R), (p) => {
      const n = p.clone().normalize();
      const big = fbm3(n.x * 1.6, n.y * 1.6, n.z * 1.6, seed) - 0.5;
      const villi = Math.pow(Math.max(0, fbm3(n.x * 9, n.y * 9, n.z * 9, seed + 5) - 0.52), 1.5);
      p.copy(n.multiplyScalar(R * (1 + big * 0.12 + villi * 0.22)));
      p.y *= 0.92;
    });
    const mem = new THREE.Mesh(memGeo, tissue({ color: spec.cyto, roughness: 0.55, physical: true, sheen: 0.6, sheenColor: 0xffffff, fresnel: [0.22, 0.82], fresnelPower: 1.8, freq: 0.9 / R * 6, colorVar: 0.06, cavity: 0 }));
    mem.renderOrder = 3;
    const nucMatK = tissue({ color: kind === 'monocit' ? 0x6c5aa6 : kind === 'limfocit' ? 0x3e2f7a : 0x4a3a8e, roughness: 0.62, freq: 1.4, colorVar: 0.16, cavity: 0.35, bump: 0.12, bumpFreq: 2.5 });
    const nucGeoms = [];
    if (kind === 'neutrofil') {
      const lobes = 4;
      const lobePts = [];
      for (let i = 0; i < lobes; i++) {
        const a = -1.6 + (3.2 * i) / (lobes - 1);
        lobePts.push(new THREE.Vector3(Math.cos(a) * 2.9, rr.range(-0.6, 0.6), Math.sin(a) * 2.9));
      }
      lobePts.forEach((c, i) => nucGeoms.push(placed(blob({ radius: 1.55, scale: [1.15, 0.85, 1], amp: 0.12, freq: 2.2, seed: seed + i, detail: 3 }), { position: c.toArray(), rotation: [0, rr() * 3, 0] })));
      for (let i = 0; i < lobes - 1; i++) nucGeoms.push(taperTube(curve([lobePts[i], lobePts[i].clone().lerp(lobePts[i + 1], 0.5).multiplyScalar(1.08), lobePts[i + 1]]), { segments: 10, radial: 6, radius: 0.38 }));
    } else if (kind === 'eozinofil' || kind === 'bazofil') {
      const a = new THREE.Vector3(-2.1, 0.2, 0.8), b = new THREE.Vector3(2.0, -0.2, 0.6);
      nucGeoms.push(placed(blob({ radius: 2.0, scale: [1.1, 0.85, 1], amp: 0.1, freq: 2, seed, detail: 3 }), { position: a.toArray() }));
      nucGeoms.push(placed(blob({ radius: 1.9, scale: [1.1, 0.85, 1], amp: 0.1, freq: 2, seed: seed + 1, detail: 3 }), { position: b.toArray() }));
      nucGeoms.push(taperTube(curve([a, new THREE.Vector3(0, 0, -0.4), b]), { segments: 12, radial: 8, radius: 0.55 }));
    } else if (kind === 'limfocit') {
      nucGeoms.push(deform(icosphere(3, 3.15), (p) => { const n = p.clone().normalize(); p.multiplyScalar(1 + 0.05 * (fbm3(n.x * 2, n.y * 2, n.z * 2, seed) - 0.5)); if (n.x > 0.7) p.x -= (n.x - 0.7) * 1.2; }));
    } else if (kind === 'monocit') {
      const tor = new THREE.TorusGeometry(3.3, 2.15, 18, 48, Math.PI * 1.25);
      tor.rotateX(Math.PI / 2);
      tor.rotateY(Math.PI * 0.62);
      nucGeoms.push(deform(tor, (p) => { p.y *= 0.8; p.multiplyScalar(1 + 0.08 * (fbm3(p.x * 0.5, p.y * 0.5, p.z * 0.5, seed) - 0.5)); }));
    }
    const nuc = new THREE.Mesh(merge(nucGeoms), nucMatK);
    g.add(nuc);
    // granules
    const gran = { neutrofil: [140, 0.17, 0xc9a4cc, 0.4], eozinofil: [130, 0.46, 0xe9603a, 0.2], bazofil: [70, 0.55, 0x34245e, 0.3], monocit: [40, 0.16, 0xb48ac0, 0.4], limfocit: [6, 0.18, 0xa47fc0, 0.4] }[kind];
    const gItems = [];
    for (let i = 0; i < gran[0]; i++) {
      for (let k = 0; k < 30; k++) {
        const p = rr.unit().multiplyScalar(R * Math.cbrt(rr.range(0.05, 0.72)));
        p.y *= 0.9;
        let ok = true;
        const pos = nucGeoms[0].attributes.position; // cheap rejection: keep granules out of the first lobe's core
        if (kind === 'limfocit' && p.length() < 3.3) ok = false;
        if (ok || pos.count === 0) { gItems.push({ position: p, scale: gran[1] * rr.range(0.75, 1.2) }); break; }
      }
    }
    const granMesh = instanced(icosphere(1, 1), tissue({ color: gran[2], roughness: gran[3], physical: true, clearcoat: 0.5, freq: 3, colorVar: 0.1, cavity: 0 }), gItems);
    g.add(granMesh, mem);
    g.position.copy(center);
    g.quaternion.copy(randomQuat(rr));
    group.add(g);
    occupied.push([center.clone(), R]);
    const rad = Math.hypot(center.y, center.z);
    const marginal = rad > R_LUMEN - R - 1.5;
    flowing.push({ obj: g, x: center.x, rad, th: Math.atan2(center.z, center.y), v: VMAX * (1 - (rad / R_LUMEN) ** 2) * (marginal ? 0.25 : 0.8), spin: marginal ? 0.06 : 0.02, axis: new THREE.Vector3(0, -Math.sin(Math.atan2(center.z, center.y)), Math.cos(Math.atan2(center.z, center.y))), size: R, kind: 'wbc' });
    return g;
  };
  const atLumen = (x, rad, th) => new THREE.Vector3(x, rad * Math.cos(th), rad * Math.sin(th));
  const back = THETA_C + Math.PI; // the wall facing the viewer through the opening
  const neut1 = leukocyte('neutrofil', atLumen(-30, R_LUMEN - 6.4, back + 0.35), 101);
  const neut2 = leukocyte('neutrofil', atLumen(34, 18, THETA_C + 0.3), 102);
  const eos = leukocyte('eozinofil', atLumen(8, 18, THETA_C - 0.1), 103);
  const baso = leukocyte('bazofil', atLumen(-52, 18, THETA_C + 0.5), 104);
  const lym1 = leukocyte('limfocit', atLumen(-12, 22, THETA_C + 0.25), 105);
  const lym2 = leukocyte('limfocit', atLumen(56, 8, back - 0.6), 106);
  const mono = leukocyte('monocit', atLumen(-34, 14, THETA_C - 0.35), 107);

  // erythrocytes
  const rbcGeo = erythrocyteGeometry(3.91, 26, 10);
  const rbcMat = tissue({ color: 0xb3141d, roughness: 0.42, physical: true, sheen: 0.5, sheenColor: 0xff7a6e, clearcoat: 0.3, clearcoatRoughness: 0.45, freq: 0.35, colorVar: 0.07, cavity: 0.06 });
  const rbcItems = [];
  for (let i = 0; i < 560; i++) {
    const p = sampleLumen(3.7);
    if (!p) continue;
    const c = new THREE.Color(0xffffff).multiplyScalar(r.range(0.9, 1.08));
    rbcItems.push({ position: p, quaternion: randomQuat(r), color: c });
  }
  const rbc = instanced(rbcGeo, rbcMat, rbcItems, { color: true });
  rbc.frustumCulled = false;
  group.add(rbc);

  // platelets, concentrated near the wall (margination)
  const pltGeo = blob({ radius: 1.3, scale: [1, 0.42, 0.85], amp: 0.12, freq: 1.6, seed: 5, detail: 2 });
  const pltMat = tissue({ color: 0xcdb0d8, roughness: 0.45, physical: true, clearcoat: 0.35, freq: 2.2, colorVar: 0.1, cavity: 0.1 });
  const pltItems = [];
  for (let i = 0; i < 160; i++) {
    const p = sampleLumen(1.4, 17, R_FLOW - 1.4);
    if (p) pltItems.push({ position: p, quaternion: randomQuat(r) });
  }
  const plt = instanced(pltGeo, pltMat, pltItems);
  plt.frustumCulled = false;
  group.add(plt);

  const addInstanced = (mesh, items, size) => items.forEach((it, i) => {
    const rad = Math.hypot(it.position.y, it.position.z), th = Math.atan2(it.position.z, it.position.y);
    flowing.push({ mesh, i, x: it.position.x, rad, th, q: it.quaternion.clone(), v: VMAX * (1 - (rad / R_LUMEN) ** 2), spin: (VMAX * rad) / (R_LUMEN * R_LUMEN) * 0.6, axis: new THREE.Vector3(0, -Math.sin(th), Math.cos(th)), size, kind: 'inst' });
  });
  addInstanced(rbc, rbcItems, 3.9);
  addInstanced(plt, pltItems, 1.3);

  const mtx = new THREE.Matrix4(), sc = new THREE.Vector3(), pos = new THREE.Vector3(), dq = new THREE.Quaternion();
  const LEN = X1 - X0;
  function update(t, dt) {
    for (const c of flowing) {
      c.x += c.v * dt;
      if (c.x > X1 - 1) c.x -= LEN - 2;
      const fade = Math.min(1, (c.x - X0) / (c.size * 1.2), (X1 - c.x) / (c.size * 1.2));
      const s = Math.max(0.001, Math.min(1, fade));
      pos.set(c.x, c.rad * Math.cos(c.th), c.rad * Math.sin(c.th));
      dq.setFromAxisAngle(c.axis, c.spin * dt);
      if (c.kind === 'inst') {
        c.q.premultiply(dq);
        sc.setScalar(s);
        mtx.compose(pos, c.q, sc);
        c.mesh.setMatrixAt(c.i, mtx);
      } else {
        c.obj.position.copy(pos);
        c.obj.quaternion.premultiply(dq);
        c.obj.scale.setScalar(s);
      }
    }
    rbc.instanceMatrix.needsUpdate = true;
    plt.instanceMatrix.needsUpdate = true;
  }
  update(0, 0);

  const cutaway = {
    label: 'Secțiune',
    set(open) {
      for (const L of layers) { L.cut.visible = open; L.full.visible = !open; }
      placeNuclei(open);
    },
  };

  /* ── Parts ─────────────────────────────────────────────── */
  const W = 'Peretele arterial', B = 'Sângele';
  const parts = [
    part('endoteliu', 'Endoteliu', 'Endothelium', 'Un singur strat de celule turtite, alungite în direcția fluxului, care căptușește lumenul; nucleii lor bombează ușor în lumen. Endoteliul controlează schimburile dintre sânge și țesuturi, împiedică coagularea și eliberează substanțe vasoactive, precum oxidul nitric.', endo, { group: W, color: '#e6c4c2' }),
    part('subendoteliu', 'Strat subendotelial', 'Stratum subendotheliale', 'Țesut conjunctiv lax, subțire, cu fibre fine de colagen și elastină, aflat imediat sub endoteliu. Împreună cu endoteliul și limitanta elastică internă alcătuiește tunica intimă.', sub, { group: W }),
    part('lei', 'Limitanta elastică internă', 'Membrana elastica interna', 'Lamă fenestrată de elastină care separă intima de medie. În secțiune apare ondulată, deoarece musculatura netedă contractată o pliază; ferestrele ei permit difuziunea substanțelor spre medie.', iel, { group: W }),
    part('media', 'Tunica medie', 'Tunica media', 'Cel mai gros strat al unei artere musculare: straturi concentrice de celule musculare netede, orientate circular, cu fibre elastice și colagen între ele. Contracția lor modifică diametrul lumenului și reglează astfel rezistența și debitul local.', media, { group: W, color: '#b4545c' }),
    part('lee', 'Limitanta elastică externă', 'Membrana elastica externa', 'Strat elastic mai subțire și mai discontinuu decât cel intern, la granița dintre medie și adventice. Este evident în arterele musculare și se pierde treptat în vasele mai mici.', eel, { group: W }),
    part('adventice', 'Tunica adventice', 'Tunica adventitia (externa)', 'Țesut conjunctiv cu fibre de colagen orientate mai ales longitudinal, fibre elastice și fibroblaste. Ancorează vasul în țesutul din jur și conduce vasele și nervii proprii ai peretelui.', adv, { group: W, color: '#c9a08f' }),
    part('vasa-vasorum', 'Vasa vasorum', 'Vasa vasorum', 'Arteriole și venule mici care hrănesc partea externă a peretelui. Straturile interne primesc nutrienți prin difuziune direct din lumen, de aceea vasa vasorum rămân în adventice și, la vasele mari, în media externă.', vasa, { group: W }),
    part('nervi-vasorum', 'Nervi ai vasului', 'Nervi vasorum', 'Fibre vegetative, în principal simpatice, care se ramifică în adventice. Mediatorul eliberat difuzează spre celulele musculare netede din medie și produce vasoconstricție.', nerves, { group: W }),
    part('plasma', 'Plasmă', 'Plasma sanguinis', 'Partea lichidă a sângelui, circa 55% din volum: apă cu proteine (albumine, globuline, fibrinogen), electroliți, nutrienți și hormoni. Transportă elementele figurate și menține presiunea oncotică. În model, celulele sunt mai rare decât în realitate, ca să se vadă printre ele.', plasma, { group: B, envelope: true, color: '#f2d68a' }),
    part('eritrocite', 'Eritrocite', 'Erythrocyti', 'Discuri biconcave fără nucleu, de aproximativ 7,5 µm diametru și 2 µm grosime, pline cu hemoglobină. Forma oferă o suprafață mare pentru schimbul de gaze și flexibilitatea necesară trecerii prin capilare. Trăiesc în jur de 120 de zile.', rbc, { group: B }),
    part('neutrofil', 'Neutrofil', 'Granulocytus neutrophilus', 'Cel mai numeros leucocit (50–70%), de 10–12 µm, cu nucleul segmentat în 3–5 lobi legați prin punți fine de cromatină și granule fine cu enzime antibacteriene. Unul dintre ei rulează pe endoteliu: este primul pas înainte de a traversa peretele spre un focar de infecție.', [neut1, neut2], { group: B, color: '#e8dce6' }),
    part('eozinofil', 'Eozinofil', 'Granulocytus eosinophilus', 'Leucocit de 12–14 µm (1–4%), cu nucleu de obicei bilobat și granule mari, acidofile, portocaliu-roșii. Participă la apărarea antiparazitară și la reacțiile alergice.', eos, { group: B, color: '#e9603a' }),
    part('bazofil', 'Bazofil', 'Granulocytus basophilus', 'Cel mai rar leucocit (sub 1%), cu granule mari violet-închis care acoperă parțial nucleul bilobat. Granulele conțin histamină și heparină, eliberate în reacțiile de hipersensibilitate.', baso, { group: B, color: '#34245e' }),
    part('limfocit', 'Limfocit', 'Lymphocytus', 'Celulă rotundă de 7–10 µm în forma mică, cu nucleu mare și dens și doar o bandă îngustă de citoplasmă bazofilă. Reprezintă 20–40% din leucocite; limfocitele T și B asigură imunitatea specifică.', [lym1, lym2], { group: B, color: '#b9d0ec' }),
    part('monocit', 'Monocit', 'Monocytus', 'Cel mai mare leucocit (15–20 µm), cu nucleu reniform sau în potcoavă și citoplasmă cenușiu-albăstruie. După una–trei zile în sânge trece în țesuturi și se transformă în macrofag.', mono, { group: B, color: '#6c5aa6' }),
    part('trombocite', 'Trombocite', 'Thrombocyti', 'Fragmente celulare fără nucleu, de 2–4 µm, desprinse din megacariocitele măduvei. Circulă aproape de perete și, când endoteliul este lezat, aderă și se agregă, pornind hemostaza.', plt, { group: B, color: '#cdb0d8' }),
  ];

  return {
    group,
    parts,
    cutaway,
    update,
    animated: true,
    scale: 'câmp ≈ 150 µm · lumen ≈ 60 µm',
    minDistance: 12,
    views: [
      { label: 'Ansamblu', position: [105, 128, 300], target: [0, -4, 0] },
      { label: 'Lumen', position: [-4, 44, 118], target: [-10, -3, 0] },
      { label: 'Perete', position: [205, 92, 150], target: [48, 2, 0] },
      { label: 'Transversal', position: [-255, 55, 85], target: [-75, 0, 0] },
    ],
    labels: [
      { text: 'Tunica intimă', position: [73, R_SUB + 1, -4], views: [0, 2] },
      { text: 'Tunica medie', position: [55, R_MEDIA_OUT + 1, -6], views: [0, 2] },
      { text: 'Tunica adventice', position: [32, R_ADV + 1, -8], views: [0, 2] },
    ],
  };
}
