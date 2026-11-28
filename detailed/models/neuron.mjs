// Neuron multipolar și secțiune telescopată prin nerv periferic.
// Stânga-centru: neuron multipolar cu pericarion deschis (nucleu, nucleol, corpi Nissl, Golgi, mitocondrii),
// dendrite cu spini, con axonal, axon mielinizat (celule Schwann, noduri Ranvier) și butoni sinaptici.
// Dreapta: trunchi de nerv periferic cu epinerv (vasa nervorum, adipocite), perinerv telescopat, endonerv,
// fibre mielinice și fascicule amielinice Remak.
import {
  TAU, rng, fbm3, tissue, canvasTexture, voronoiCanvas, gridSurface, merge, placed,
  icosphere, deform, blob, shellSector, taperTube, curve, instanced, alignY, part,
} from './lib.mjs';

const SOMA_X = -104, SOMA_Y = 8, SOMA_Z = 4;
const R_SOMA = 18.2;
const AXON_Y = 8, AXON_Z = 4;

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(73);
  const swapPairs = [];

  /* ── Texturi procedurale ───────────────────────────────────── */
  // Fața de secțiune a citoplasmei pericarionului (neuroplasmă fin granulară)
  const cytoSecMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#ead0cb';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(15);
    for (let i = 0; i < 220; i++) {
      ctx.fillStyle = rr() < 0.5 ? 'rgba(130,96,156,0.16)' : 'rgba(255,242,235,0.28)';
      ctx.beginPath();
      ctx.arc(rr() * w, rr() * h, rr.range(1.5, 4.5), 0, TAU);
      ctx.fill();
    }
  }, { repeat: [1, 1] });

  // Eucromatină dispersată pe secțiunea nucleului neuronal
  const nucSecMap = canvasTexture(256, 256, (ctx, w, h) => {
    const g = ctx.createRadialGradient(w * 0.5, h * 0.5, w * 0.06, w * 0.5, h * 0.5, w * 0.5);
    g.addColorStop(0, '#ebe3f4');
    g.addColorStop(0.82, '#d5c6e8');
    g.addColorStop(1, '#7e63a2');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    const rr = rng(19);
    for (let i = 0; i < 150; i++) {
      const a = rr() * TAU, rad = Math.sqrt(rr()) * w * 0.44;
      ctx.fillStyle = rr() < 0.35 ? 'rgba(104,76,148,0.26)' : 'rgba(250,246,255,0.35)';
      ctx.beginPath();
      ctx.arc(w * 0.5 + Math.cos(a) * rad, h * 0.5 + Math.sin(a) * rad, rr.range(1.2, 3.6), 0, TAU);
      ctx.fill();
    }
  }, { repeat: [1, 1], wrap: false });

  // Lamele spiralate concentrice de mielină pe fețele tăiate ale internodurilor Schwann
  const myelinLamMap = canvasTexture(256, 128, (ctx, w, h) => {
    ctx.fillStyle = '#f6eed8';
    ctx.fillRect(0, 0, w, h);
    const lines = 11;
    for (let i = 1; i < lines; i++) {
      const y = (i / lines) * h;
      ctx.strokeStyle = i % 2 ? 'rgba(176,148,104,0.62)' : 'rgba(255,252,242,0.85)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
  }, { repeat: [1 / 18, 1] });
  myelinLamMap.wrapT = THREE.ClampToEdgeWrapping;

  // Epinerv: fascicule ondulate de colagen dens
  const epiSurfMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#d6b6a2';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(61);
    for (let i = 0; i < 75; i++) {
      const x0 = rr() * w, amp = rr.range(2.2, 5.5), ph = rr() * TAU;
      ctx.strokeStyle = rr() < 0.54 ? 'rgba(248,232,216,0.75)' : 'rgba(162,118,102,0.46)';
      ctx.lineWidth = rr.range(2, 4.5);
      for (const ox of [-w, 0, w]) {
        ctx.beginPath();
        for (let y = 0; y <= h; y += 5) ctx.lineTo(x0 + ox + Math.sin(y * 0.055 + ph) * amp, y);
        ctx.stroke();
      }
    }
  }, { repeat: [1 / 32, 1 / 32] });

  // Perinerv: striații fine concentrice de celule epitelioide aplatizate
  const periMap = canvasTexture(256, 256, (ctx, w, h) => {
    voronoiCanvas(ctx, w, h, { cells: 24, seed: 33, border: 0.06, light: '#e8d8cc', dark: '#bfa294' });
  }, { repeat: [1 / 18, 1 / 18] });

  /* ══════════════════════════════════════════════════════════════
     1. PERICARIONUL STELAT ȘI ORGANITELE SALE
     ══════════════════════════════════════════════════════════════ */
  // Direcțiile conurilor somatice: [dirUnit, amp, power] — toate au z <= 0.20, deci fereastra frontală (+Z) nu taie nicio prelungire
  const dendSpecs = [
    { dir: new THREE.Vector3(-0.66, 0.72, -0.20).normalize(), amp: 10.5, pow: 7.5 },
    { dir: new THREE.Vector3(-0.92, 0.34, 0.18).normalize(), amp: 11.2, pow: 7.5 },
    { dir: new THREE.Vector3(-0.87, -0.46, -0.16).normalize(), amp: 10.8, pow: 7.5 },
    { dir: new THREE.Vector3(-0.46, -0.86, 0.20).normalize(), amp: 10.4, pow: 7.5 },
    { dir: new THREE.Vector3(0.32, 0.92, -0.22).normalize(), amp: 10.2, pow: 7.5 },
    { dir: new THREE.Vector3(0.28, -0.93, -0.22).normalize(), amp: 10.0, pow: 7.5 },
  ];
  const hillockDir = new THREE.Vector3(1, 0, 0);
  const allCones = [{ dir: hillockDir, amp: 11.5, pow: 7.0 }, ...dendSpecs];

  const somaRadius = (n) => {
    let rVal = R_SOMA * (1 + 0.045 * (fbm3(n.x * 2.2, n.y * 2.2, n.z * 2.2, 5) - 0.5) * 2);
    for (const c of allCones) {
      const d = Math.max(0, n.dot(c.dir));
      if (d > 0) rVal += c.amp * Math.pow(d, c.pow);
    }
    return rVal;
  };

  // Pericarion întreg (când secțiunea este închisă)
  const somaFullGeo = deform(icosphere(4, 1), (p) => {
    const n = p.clone().normalize();
    p.copy(n).multiplyScalar(somaRadius(n));
    p.x += SOMA_X; p.y += SOMA_Y; p.z += SOMA_Z;
  });

  // Pericarion deschis frontal (+Z): cupă groasă cu margine de membrană și plan citoplasmatic la z_local = +5.4
  const PHI_CUT = 1.05; // ~60° în jurul axei +Z
  const Z_FLOOR = 5.4;
  const dirSph = (phi, th, out) => out.set(Math.sin(phi) * Math.cos(th), Math.sin(phi) * Math.sin(th), Math.cos(phi));
  const tmpN = new THREE.Vector3();

  const somaOuterCut = gridSurface(96, 48, (u, v, p) => {
    const th = u * TAU, phi = PHI_CUT + v * (Math.PI - PHI_CUT);
    dirSph(phi, th, tmpN);
    const rad = somaRadius(tmpN);
    p.copy(tmpN).multiplyScalar(rad).add(new THREE.Vector3(SOMA_X, SOMA_Y, SOMA_Z));
  }, { flip: true });

  const somaInnerCut = gridSurface(96, 36, (u, v, p) => {
    const th = u * TAU, phi = PHI_CUT + v * (Math.PI - PHI_CUT);
    dirSph(phi, th, tmpN);
    const rad = somaRadius(tmpN) * 0.87;
    p.copy(tmpN).multiplyScalar(rad).add(new THREE.Vector3(SOMA_X, SOMA_Y, SOMA_Z));
  }, { flip: false });

  const somaRimCut = gridSurface(96, 2, (u, v, p) => {
    const th = u * TAU;
    dirSph(PHI_CUT, th, tmpN);
    const rOut = somaRadius(tmpN), rIn = rOut * 0.87;
    const rad = rIn + (rOut - rIn) * v;
    p.copy(tmpN).multiplyScalar(rad).add(new THREE.Vector3(SOMA_X, SOMA_Y, SOMA_Z));
  }, { flip: true });

  // Planul de neuroplasmă din interiorul cupei (ușor retras față de buză pentru relief histologic clar)
  const PHI_FLOOR = Math.acos(Z_FLOOR / (R_SOMA * 0.87));
  const somaFloorCut = gridSurface(96, 16, (u, v, p) => {
    const th = u * TAU;
    dirSph(PHI_FLOOR, th, tmpN);
    const rEdge = somaRadius(tmpN) * 0.872 * Math.sin(PHI_FLOOR);
    const rad = rEdge * v;
    p.set(SOMA_X + rad * Math.cos(th), SOMA_Y + rad * Math.sin(th), SOMA_Z + Z_FLOOR);
  }, { flip: true, uv: (u, v) => [0.5 + 0.5 * v * Math.cos(u * TAU), 0.5 + 0.5 * v * Math.sin(u * TAU)] });

  const somaMemMat = tissue({
    color: 0xe6aba4, roughness: 0.42, physical: true, sheen: 0.5, sheenColor: 0xffe8e2,
    clearcoat: 0.32, clearcoatRoughness: 0.35, freq: 0.38, colorVar: 0.07, cavity: 0.14, bump: 0.12, bumpFreq: 1.1,
  });
  const somaRimMat = tissue({ color: 0xd48e8a, roughness: 0.58, freq: 0.9, colorVar: 0.08 });
  const somaFloorMat = tissue({ color: 0xffffff, map: cytoSecMap, bumpMap: cytoSecMap, bumpScale: 0.25, roughness: 0.68, freq: 0.6, colorVar: 0.05, cavity: 0.05 });

  const somaCutMesh = new THREE.Mesh(merge([somaOuterCut, somaInnerCut, somaRimCut, somaFloorCut], [0, 1, 1, 2]), [somaMemMat, somaRimMat, somaFloorMat]);
  const somaFullMesh = new THREE.Mesh(somaFullGeo, somaMemMat);
  somaFullMesh.visible = false;
  const somaGroup = new THREE.Group();
  somaGroup.add(somaCutMesh, somaFullMesh);
  swapPairs.push({ cut: somaCutMesh, full: somaFullMesh });
  group.add(somaGroup);

  // Nucleu neuronal mare, eucromatic, secționat frontal + Nucleol proeminent („ochi de bufniță”)
  const NX = SOMA_X - 1.6, NY = SOMA_Y + 0.6, NZ = SOMA_Z + 1.4;
  const R_NUC = 8.2;
  const PHI_NUC = 0.72;
  const nucEnvGeo = gridSurface(64, 32, (u, v, p) => {
    const th = u * TAU, phi = PHI_NUC + v * (Math.PI - PHI_NUC);
    dirSph(phi, th, tmpN);
    const poreWobble = 1 + 0.018 * Math.sin(phi * 18) * Math.cos(th * 18);
    p.copy(tmpN).multiplyScalar(R_NUC * poreWobble).add(new THREE.Vector3(NX, NY, NZ));
  }, { flip: true });
  const zNucFace = NZ + R_NUC * Math.cos(PHI_NUC);
  const rNucFace = R_NUC * Math.sin(PHI_NUC);
  const nucFaceGeo = gridSurface(64, 10, (u, v, p) => {
    const th = u * TAU, rad = rNucFace * v;
    p.set(NX + rad * Math.cos(th), NY + rad * Math.sin(th), zNucFace);
  }, { flip: true, uv: (u, v) => [0.5 + 0.5 * v * Math.cos(u * TAU), 0.5 + 0.5 * v * Math.sin(u * TAU)] });

  const nucEnvMat = tissue({ color: 0x9b82c4, roughness: 0.45, physical: true, clearcoat: 0.35, freq: 1.6, colorVar: 0.08, bump: 0.18, bumpFreq: 4.5 });
  const nucFaceMat = tissue({ color: 0xffffff, map: nucSecMap, roughness: 0.62, freq: 1.2, colorVar: 0.04, cavity: 0 });
  const nucleolusMat = tissue({ color: 0x3b2266, roughness: 0.36, physical: true, clearcoat: 0.45, freq: 2.0, colorVar: 0.09, bump: 0.1 });
  const nucleolusGeo = placed(blob({ radius: 2.45, scale: [1, 1, 0.72], amp: 0.06, freq: 2.2, seed: 8, detail: 3 }), {
    position: [NX + 0.6, NY + 0.4, zNucFace + 0.15],
  });
  const nucleusGroup = new THREE.Group();
  nucleusGroup.add(new THREE.Mesh(merge([nucEnvGeo, nucFaceGeo], [0, 1]), [nucEnvMat, nucFaceMat]), new THREE.Mesh(nucleolusGeo, nucleolusMat));
  group.add(nucleusGroup);

  // Corpi Nissl (substanță tigroidă): aglomerări angulare bazofile în somă și baza dendritelor, ABSENTE din conul axonal!
  const nisslGeoms = [];
  const nisslAngles = [0.62, 1.05, 1.48, 1.92, 2.38, 2.82, 3.25, 3.68, 4.12, 4.56, 5.02, 5.52];
  nisslAngles.forEach((ang, idx) => {
    // Evităm conul axonal (ang ≈ 0 ± 0.48, adică +X)
    for (const ring of [0, 1]) {
      const rad = ring === 0 ? r.range(9.2, 10.8) : r.range(11.4, 12.9);
      const px = SOMA_X + Math.cos(ang) * rad;
      const py = SOMA_Y + Math.sin(ang) * rad;
      if (px > SOMA_X + 9.2) continue;
      const pz = SOMA_Z + Z_FLOOR + r.range(0.12, 0.36);
      const g = placed(blob({ radius: 1, scale: [r.range(0.85, 1.15), r.range(1.7, 2.35), 0.48], amp: 0.18, freq: 2.4, seed: 40 + idx * 3 + ring, detail: 2 }), {
        position: [px, py, pz],
        rotation: [0, 0, ang + r.range(-0.18, 0.18)],
      });
      nisslGeoms.push(g);
    }
  });
  // Câte un corp Nissl alungit în baza conurilor dendritice vizibile în secțiune
  for (let d = 0; d < 4; d++) {
    const dv = dendSpecs[d].dir;
    const posN = new THREE.Vector3(SOMA_X, SOMA_Y, SOMA_Z).addScaledVector(dv, 15.6);
    posN.z = Math.max(posN.z, SOMA_Z + Z_FLOOR - 1.2);
    const q = alignY(dv);
    nisslGeoms.push(placed(blob({ radius: 1, scale: [0.85, 2.4, 0.65], amp: 0.15, freq: 2.2, seed: 90 + d, detail: 2 }), {
      position: posN.toArray(),
      quaternion: q,
    }));
  }
  const nisslMat = tissue({ color: 0x4d3488, roughness: 0.52, physical: true, sheen: 0.35, sheenColor: 0x9b82d6, freq: 1.8, colorVar: 0.12, cavity: 0.22, bump: 0.12 });
  const nisslMesh = new THREE.Mesh(merge(nisslGeoms), nisslMat);
  group.add(nisslMesh);

  // Aparat Golgi perinuclear (arcuri cisternale aurii) și mitocondrii (în somă, axoplasmă și butoni)
  const golgiGeoms = [];
  for (const [aStart, aSpan] of [[1.55, 1.35], [3.35, 1.25], [-0.95, 0.85]]) {
    for (let stack = 0; stack < 3; stack++) {
      const rad = 9.3 + stack * 0.78;
      const pts = [];
      for (let k = 0; k <= 10; k++) {
        const a = aStart + (k / 10) * aSpan;
        pts.push(new THREE.Vector3(NX + Math.cos(a) * rad, NY + Math.sin(a) * rad, SOMA_Z + Z_FLOOR + 0.32 + stack * 0.08));
      }
      golgiGeoms.push(taperTube(curve(pts), {
        segments: 28,
        radial: 8,
        radius: (t) => (0.28 + 0.16 * Math.sin(t * Math.PI * 5) ** 2) * (0.75 + 0.5 * Math.sin(t * Math.PI)),
      }));
    }
  }
  const golgiMat = tissue({ color: 0xe3a43e, roughness: 0.38, physical: true, clearcoat: 0.42, freq: 1.6, colorVar: 0.09 });
  const mitoMat = tissue({ color: 0xd46246, roughness: 0.42, physical: true, clearcoat: 0.38, freq: 2.2, colorVar: 0.1 });
  const mitoGeo = blob({ radius: 1, scale: [1.45, 0.52, 0.52], amp: 0.08, freq: 2.0, seed: 12, detail: 2 });
  const mitoItems = [];
  // Mitocondrii în pericarion și conul axonal
  const somaMitoAngles = [0.15, 0.82, 1.32, 2.15, 2.68, 3.05, 3.92, 4.82, 5.32, 5.95];
  somaMitoAngles.forEach((a, i) => {
    const rad = i === 0 || i === 9 ? r.range(12.2, 15.8) : r.range(9.4, 12.8);
    mitoItems.push({
      position: new THREE.Vector3(SOMA_X + Math.cos(a) * rad, SOMA_Y + Math.sin(a) * rad, SOMA_Z + Z_FLOOR + 0.28),
      quaternion: new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, a + 1.2)),
      scale: r.range(0.85, 1.12),
    });
  });
  // Mitocondrii în axoplasmă (vizibile în segmentele mielinizate deschise)
  for (const xm of [-68, -47, -39, -26, -18, 2]) {
    mitoItems.push({
      position: new THREE.Vector3(xm, AXON_Y + r.range(-0.45, 0.45), AXON_Z + 0.55),
      quaternion: new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, r.range(-0.12, 0.12))),
      scale: [0.95, 0.65, 0.65],
    });
  }
  const golgiMitoGroup = new THREE.Group();
  golgiMitoGroup.add(new THREE.Mesh(merge(golgiGeoms), golgiMat), instanced(mitoGeo, mitoMat, mitoItems));
  group.add(golgiMitoGroup);

  /* ══════════════════════════════════════════════════════════════
     2. DENDRITELE ȘI SPINII DENDRITICI
     ══════════════════════════════════════════════════════════════ */
  const dendGeoms = [];
  const spineItems = [];
  const tmpP = new THREE.Vector3(), tmpT = new THREE.Vector3(), tmpUp = new THREE.Vector3(0, 0, 1);

  function addSpinesAlong(crv, rFn, count, seedOff) {
    const rr = rng(seedOff);
    for (let i = 0; i < count; i++) {
      const t = rr.range(0.18, 0.92);
      crv.getPointAt(t, tmpP);
      crv.getTangentAt(t, tmpT);
      const sideA = new THREE.Vector3().crossVectors(tmpT, tmpUp);
      if (sideA.lengthSq() < 1e-4) sideA.set(1, 0, 0);
      sideA.normalize();
      const sideB = new THREE.Vector3().crossVectors(tmpT, sideA).normalize();
      const ang = rr() * TAU;
      const outDir = sideA.clone().multiplyScalar(Math.cos(ang)).addScaledVector(sideB, Math.sin(ang)).normalize();
      const surfPos = tmpP.clone().addScaledVector(outDir, rFn(t) * 0.92);
      spineItems.push({
        position: surfPos,
        quaternion: alignY(outDir),
        scale: rr.range(0.82, 1.18),
      });
    }
  }

  dendSpecs.forEach((spec, idx) => {
    const rr = rng(200 + idx * 17);
    const origin = new THREE.Vector3(SOMA_X, SOMA_Y, SOMA_Z).addScaledVector(spec.dir, 17.5);
    const d0 = spec.dir.clone();
    const p1 = origin.clone().addScaledVector(d0, 9).add(new THREE.Vector3(0, rr.range(-1.5, 1.5), rr.range(-1.2, 1.2)));
    const p2 = p1.clone().addScaledVector(d0, 8.5).add(new THREE.Vector3(rr.range(-1.5, 1.5), rr.range(-2, 2), rr.range(-1.5, 1.5)));
    const cTrunk = curve([origin, p1, p2]);
    const rTrunk = (t) => 4.2 * (1 - 0.54 * t);
    dendGeoms.push(taperTube(cTrunk, { segments: 24, radial: 12, radius: rTrunk }));

    // Bifurcație secundară
    const perp = new THREE.Vector3(-d0.y, d0.x, 0.25).normalize();
    for (const s1 of [-1, 1]) {
      const dSec = d0.clone().addScaledVector(perp, s1 * 0.44).add(new THREE.Vector3(0, 0, s1 * 0.12)).normalize();
      const sMid = p2.clone().addScaledVector(dSec, 8.5);
      const sEnd = sMid.clone().addScaledVector(dSec, 9.0).add(new THREE.Vector3(0, s1 * 1.6, rr.range(-2, 2)));
      const cSec = curve([p2, sMid, sEnd]);
      const rSec = (t) => 1.95 * (1 - 0.52 * t);
      dendGeoms.push(taperTube(cSec, { segments: 22, radial: 10, radius: rSec }));
      addSpinesAlong(cSec, rSec, 13, 300 + idx * 10 + (s1 > 0 ? 1 : 0));

      // Ramuri terțiare fine
      for (const s2 of [-1, 1]) {
        const dTer = dSec.clone().addScaledVector(perp, s2 * 0.34).add(new THREE.Vector3(0, s2 * 0.16, -s1 * s2 * 0.2)).normalize();
        const tMid = sEnd.clone().addScaledVector(dTer, 6.5);
        const tEnd = tMid.clone().addScaledVector(dTer, 7.2);
        const cTer = curve([sEnd, tMid, tEnd]);
        const rTer = (t) => 0.96 * (1 - 0.64 * t);
        dendGeoms.push(taperTube(cTer, { segments: 18, radial: 8, radius: rTer }));
        addSpinesAlong(cTer, rTer, 10, 400 + idx * 20 + (s1 > 0 ? 2 : 0) + (s2 > 0 ? 1 : 0));
      }
    }
  });

  // Geometrie spin dendritic în formă de ciupercă (gât subțire + cap bulbos)
  const spineNeck = new THREE.CylinderGeometry(0.11, 0.16, 0.85, 6, 1);
  spineNeck.translate(0, 0.42, 0);
  const spineHead = icosphere(1, 0.34);
  spineHead.scale(1, 0.85, 1);
  spineHead.translate(0, 0.95, 0);
  const spineGeo = merge([spineNeck, spineHead]);

  const dendMat = tissue({
    color: 0xe3a7a0, roughness: 0.45, physical: true, sheen: 0.45, sheenColor: 0xffebe6,
    clearcoat: 0.28, freq: 0.5, colorVar: 0.07, cavity: 0.12,
  });
  const spineMat = tissue({ color: 0xefbeba, roughness: 0.38, physical: true, clearcoat: 0.35, freq: 1.5, colorVar: 0.08 });
  const dendriteGroup = new THREE.Group();
  dendriteGroup.add(new THREE.Mesh(merge(dendGeoms), dendMat), instanced(spineGeo, spineMat, spineItems));
  group.add(dendriteGroup);

  /* ══════════════════════════════════════════════════════════════
     3. CONUL AXONAL, AXONUL, MIELINA SCHWANN, NODURILE RANVIER ȘI SINAPSA
     ══════════════════════════════════════════════════════════════ */
  // Con axonal + segment inițial (neted, fără corpi Nissl)
  const hillockCurve = curve([
    [SOMA_X + 16.5, AXON_Y, AXON_Z],
    [SOMA_X + 22.5, AXON_Y, AXON_Z],
    [-75.2, AXON_Y, AXON_Z],
  ]);
  const hillockGeo = taperTube(hillockCurve, {
    segments: 28,
    radial: 16,
    radius: (t) => 1.75 + 4.35 * Math.pow(1 - t, 1.85),
  });
  const hillockMat = tissue({ color: 0xe8b5a8, roughness: 0.38, physical: true, clearcoat: 0.38, sheen: 0.4, sheenColor: 0xfff0ea, freq: 0.7, colorVar: 0.06 });
  const hillockMesh = new THREE.Mesh(hillockGeo, hillockMat);
  group.add(hillockMesh);

  // Cilindraxul (Axonul) continuu de la segmentul inițial până la arborizația terminală
  const axonCurve = curve([[-75.5, AXON_Y, AXON_Z], [-32, AXON_Y, AXON_Z], [12.2, AXON_Y, AXON_Z]]);
  const axonMat = tissue({ color: 0xdfa694, roughness: 0.36, physical: true, clearcoat: 0.42, freq: 0.8, colorVar: 0.06 });
  const axonMesh = new THREE.Mesh(taperTube(axonCurve, { segments: 64, radial: 16, radius: 1.72 }), axonMat);
  group.add(axonMesh);

  // 4 segmente internodale de mielină (celule Schwann) separate prin noduri Ranvier
  const internodes = [
    { x0: -74.0, x1: -55.0, openable: false, half: 0, nucTh: 0.55 },
    { x0: -53.0, x1: -34.0, openable: true, half: 0.82, nucTh: -0.35 },
    { x0: -32.0, x1: -13.0, openable: true, half: 0.96, nucTh: -0.45 },
    { x0: -11.0, x1: 8.0, openable: false, half: 0, nucTh: 0.65 },
  ];
  const R_AX = 1.76, R_MY = 4.85;
  const myelinOuterMat = tissue({
    color: 0xf5ebd2, roughness: 0.28, physical: true, sheen: 0.6, sheenColor: 0xfffff6,
    clearcoat: 0.52, clearcoatRoughness: 0.22, freq: 0.55, colorVar: 0.06, cavity: 0.08,
  });
  const myelinInnerMat = tissue({ color: 0xeadbc0, roughness: 0.4, freq: 0.8, colorVar: 0.05 });
  const myelinCutMat = tissue({ color: 0xffffff, map: myelinLamMap, bumpMap: myelinLamMap, bumpScale: 0.35, roughness: 0.45, freq: 0.8, colorVar: 0.04, cavity: 0 });
  const schwannNucMat = tissue({ color: 0x7b589e, roughness: 0.4, physical: true, clearcoat: 0.38, freq: 1.4, colorVar: 0.08 });

  const myelinGroup = new THREE.Group();
  const schwannNucGeoms = [];

  internodes.forEach((seg) => {
    const len = seg.x1 - seg.x0;
    const rOutFn = (_th, x) => {
      const u = Math.max(0, Math.min(1, (x - seg.x0) / len));
      const shoulder = Math.min(1, u / 0.11, (1 - u) / 0.11);
      const smooth = shoulder * shoulder * (3 - 2 * shoulder);
      return R_AX + 0.12 + (R_MY - R_AX - 0.12) * smooth;
    };
    const mats = [myelinOuterMat, myelinInnerMat, myelinOuterMat, myelinCutMat];
    // În shellSector: y = r cos(th), z = r sin(th), deci th = π/2 privește direct spre +Z!
    const tCenter = 1.48;
    const fullG = shellSector({ rIn: R_AX, rOut: rOutFn, x0: seg.x0, x1: seg.x1, t0: 0, tl: TAU, segT: 72, segX: 22, segR: 2 });
    fullG.translate(0, AXON_Y, AXON_Z);

    if (seg.openable) {
      const cutG = shellSector({
        rIn: R_AX, rOut: rOutFn, x0: seg.x0, x1: seg.x1,
        t0: tCenter + seg.half, tl: TAU - 2 * seg.half, segT: 64, segX: 22, segR: 2,
      });
      cutG.translate(0, AXON_Y, AXON_Z);
      const cutM = new THREE.Mesh(cutG, mats);
      const fullM = new THREE.Mesh(fullG, mats);
      fullM.visible = false;
      myelinGroup.add(cutM, fullM);
      swapPairs.push({ cut: cutM, full: fullM });
    } else {
      myelinGroup.add(new THREE.Mesh(fullG, mats));
    }

    // Nucleul turtit al celulei Schwann în neurolema periferică
    const xm = (seg.x0 + seg.x1) * 0.5;
    const thN = seg.nucTh;
    const ny = AXON_Y + (R_MY + 0.25) * Math.cos(thN);
    const nz = AXON_Z + (R_MY + 0.25) * Math.sin(thN);
    schwannNucGeoms.push(placed(blob({ radius: 1, scale: [3.2, 0.72, 1.45], amp: 0.06, freq: 1.8, seed: 55, detail: 2 }), {
      position: [xm, ny, nz],
      rotation: [thN, 0, 0],
    }));
  });
  myelinGroup.add(new THREE.Mesh(merge(schwannNucGeoms), schwannNucMat));
  group.add(myelinGroup);

  // Noduri Ranvier (inele axolemale bogate în canale de Na⁺ + impuls saltatoriu animat)
  const nodeXs = [-75.2, -54.0, -33.0, -12.0, 9.2];
  const ranvierGroup = new THREE.Group();
  const nodeBaseGeoms = [];
  const pulseRings = [];
  const nodeBaseMat = tissue({ color: 0xc97b63, roughness: 0.34, physical: true, clearcoat: 0.48, freq: 1.8, colorVar: 0.08 });

  nodeXs.forEach((nx, i) => {
    const cyl = new THREE.CylinderGeometry(1.92, 1.92, i === 0 || i === 4 ? 1.8 : 2.1, 24, 1);
    cyl.rotateZ(Math.PI / 2);
    cyl.translate(nx, AXON_Y, AXON_Z);
    nodeBaseGeoms.push(cyl);

    const glowMat = new THREE.MeshStandardMaterial({
      color: 0x7ef4ff,
      emissive: new THREE.Color(0x38bdf8),
      emissiveIntensity: 0.0,
      roughness: 0.2,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    });
    const glowGeo = new THREE.CylinderGeometry(2.55, 2.55, 2.8, 24, 1);
    glowGeo.rotateZ(Math.PI / 2);
    glowGeo.translate(nx, AXON_Y, AXON_Z);
    const glowMesh = new THREE.Mesh(glowGeo, glowMat);
    glowMesh.renderOrder = 4;
    ranvierGroup.add(glowMesh);
    pulseRings.push({ mesh: glowMesh, mat: glowMat, idx: i });
  });
  ranvierGroup.add(new THREE.Mesh(merge(nodeBaseGeoms), nodeBaseMat));
  group.add(ranvierGroup);

  // Ramificații terminale (telodendrii), butoni sinaptici și segment dendritic postsinaptic țintă
  const termGeoms = [];
  const boutonGlowItems = [];
  const targetEndpoints = [
    [41.5, 22, 6],
    [42.2, 14, 1.5],
    [42.8, 9, 8.5],
    [43.0, 3, 2.5],
    [42.6, -3, 7.0],
    [41.8, -9, 1.8],
    [40.8, -15, 5.5],
  ];
  const branchOrigin = new THREE.Vector3(11.8, AXON_Y, AXON_Z);
  targetEndpoints.forEach(([bx, by, bz], idx) => {
    const endP = new THREE.Vector3(bx, by, bz);
    const mid1 = new THREE.Vector3(21, AXON_Y + (by - AXON_Y) * 0.35, AXON_Z + (bz - AXON_Z) * 0.4);
    const mid2 = new THREE.Vector3(32, AXON_Y + (by - AXON_Y) * 0.78, bz + (idx % 2 ? 1.2 : -1.2));
    const crv = curve([branchOrigin, mid1, mid2, endP]);
    termGeoms.push(taperTube(crv, {
      segments: 28,
      radial: 10,
      radius: (t) => (t < 0.84 ? 1.35 * (1 - 0.52 * t) : 0.65 + 1.55 * Math.sin(((t - 0.84) / 0.16) * Math.PI * 0.65)),
    }));
    // Buton terminal umflat (bulb sinaptic)
    termGeoms.push(placed(blob({ radius: 1, scale: [2.25, 1.75, 1.75], amp: 0.08, freq: 2.0, seed: 80 + idx, detail: 2 }), {
      position: [bx + 0.55, by, bz],
    }));
    boutonGlowItems.push({ position: new THREE.Vector3(bx + 1.85, by, bz), scale: [0.45, 1.55, 1.55] });
  });

  // Segment postsinaptic receptor (discret, palid-violaceu, pentru contextul fantei sinaptice)
  const postCurve = curve([[45.8, -21, 3.5], [46.4, 2, 4.8], [44.8, 26, 5.2]]);
  const postGeo = taperTube(postCurve, { segments: 36, radial: 14, radius: (t) => 3.4 - 0.8 * t });
  const termMat = tissue({ color: 0xe6ad98, roughness: 0.38, physical: true, clearcoat: 0.4, sheen: 0.45, sheenColor: 0xfff2ec, freq: 0.9, colorVar: 0.08 });
  const postMat = tissue({ color: 0xb9b4c9, roughness: 0.52, physical: true, fresnel: [0.38, 0.82], fresnelPower: 1.8, freq: 0.7, colorVar: 0.06, cavity: 0.08 });
  const cleftGlowMat = new THREE.MeshStandardMaterial({
    color: 0xfde68a,
    emissive: new THREE.Color(0xf59e0b),
    emissiveIntensity: 0.0,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const cleftGlowMesh = instanced(icosphere(1, 1), cleftGlowMat, boutonGlowItems);
  cleftGlowMesh.renderOrder = 4;

  const terminalGroup = new THREE.Group();
  terminalGroup.add(new THREE.Mesh(merge(termGeoms), termMat), new THREE.Mesh(postGeo, postMat), cleftGlowMesh);
  group.add(terminalGroup);

  /* ══════════════════════════════════════════════════════════════
     4. SECȚIUNEA TELESCOPATĂ PRIN NERVUL PERIFERIC (dreapta)
     ══════════════════════════════════════════════════════════════ */
  const nerveGroup = new THREE.Group();
  nerveGroup.position.set(116, -1, -6);
  nerveGroup.rotation.set(0.15, -1.78, 0); // axa locală +X (telescoparea) privește oblic spre privitor
  group.add(nerveGroup);

  const NX0 = -34, NX1 = 22;
  const R_EPI_IN = 30.2, R_EPI_OUT = 36.8;

  // Cele 5 fascicule nervoase în planul local YZ al nervului (fără suprapuneri; F0 este extras telescopic!)
  const fascicles = [
    { y: 8.5, z: -1.5, R: 10.8, tele: true },
    { y: -14.2, z: -11.2, R: 8.8, tele: false },
    { y: -13.2, z: 11.8, R: 9.0, tele: false },
    { y: 8.2, z: 19.2, R: 7.4, tele: false },
    { y: 3.8, z: -21.6, R: 7.2, tele: false },
  ];

  // 4a. Epinerv (manșon extern + țesut interfascicular + adipocite + vasa nervorum)
  const epiOuterBack = shellSector({ rIn: R_EPI_IN, rOut: R_EPI_OUT, x0: NX0, x1: 2, t0: 0, tl: TAU, segT: 96, segX: 6, segR: 2, ends: [true, false] });
  // În față (x = 2 .. 22), decupăm o fereastră pe versantul superior-frontal ca să se vadă vasa nervorum și adipocitele interfasciculare
  const epiOuterFront = shellSector({ rIn: R_EPI_IN, rOut: R_EPI_OUT, x0: 2, x1: NX1, t0: 0.42, tl: TAU - 1.58, segT: 80, segX: 6, segR: 2, ends: [false, true] });
  const epiWindowCap = shellSector({ rIn: R_EPI_IN, rOut: R_EPI_OUT, x0: 1.8, x1: 2.05, t0: -1.16, tl: 1.58, segT: 28, segX: 1, segR: 2, ends: [false, true] });
  const epiInter = new THREE.CylinderGeometry(R_EPI_IN + 0.1, R_EPI_IN + 0.1, NX1 - NX0 - 0.2, 72, 1);
  epiInter.rotateZ(Math.PI / 2);
  epiInter.translate((NX0 + NX1) * 0.5, 0, 0);

  const epiOuterMat = tissue({ color: 0xffffff, map: epiSurfMap, bumpMap: epiSurfMap, bumpScale: 1.2, roughness: 0.74, freq: 0.3, colorVar: 0.08, cavity: 0.14 });
  const epiCutMat = tissue({ color: 0xd9bcac, roughness: 0.78, freq: 0.55, colorVar: 0.09, cavity: 0.12, bump: 0.18 });

  // Adipocite epineurale (amortizor mecanic între fascicule și în fereastra epinervului)
  const fatItems = [];
  for (let k = 0; k < 900 && fatItems.length < 95; k++) {
    const rad = r.range(4, R_EPI_IN - 1.8), th = r() * TAU;
    const fy = rad * Math.cos(th), fz = rad * Math.sin(th);
    if (fascicles.some((f) => Math.hypot(fy - f.y, fz - f.z) < f.R + 2.1)) continue;
    const inWin = th > -1.12 && th < 0.38 && rad > 22;
    const fx = inWin ? r.range(4, NX1 - 0.8) : NX1 - r.range(0.1, 0.9);
    fatItems.push({
      position: new THREE.Vector3(fx, fy, fz),
      scale: [r.range(1.2, 1.8), r.range(1.5, 2.2), r.range(1.5, 2.2)],
    });
  }
  const fatMat = tissue({ color: 0xf2d77e, roughness: 0.36, physical: true, clearcoat: 0.25, freq: 0.9, colorVar: 0.07 });
  const fatMesh = instanced(icosphere(2, 1), fatMat, fatItems);

  // Vasa nervorum: arteriolă și venulă longitudinale în epinerv + ramuri interfasciculare
  const vnArtGeoms = [], vnVenGeoms = [];
  for (const [th0, rBase, seed] of [[-0.45, R_EPI_IN + 1.6, 1], [-2.15, R_EPI_OUT + 0.65, 2]]) {
    const pA = [], pV = [];
    for (let i = 0; i <= 8; i++) {
      const x = NX0 + 1 + (NX1 - NX0 - 2) * (i / 8);
      const w = 0.05 * Math.sin(i * 1.1 + seed);
      pA.push(new THREE.Vector3(x, (rBase) * Math.cos(th0 + w), (rBase) * Math.sin(th0 + w)));
      pV.push(new THREE.Vector3(x, (rBase + 0.3) * Math.cos(th0 + 0.09 + w), (rBase + 0.3) * Math.sin(th0 + 0.09 + w)));
    }
    vnArtGeoms.push(taperTube(curve(pA), { segments: 44, radial: 8, radius: 1.05 }));
    vnVenGeoms.push(taperTube(curve(pV), { segments: 44, radial: 8, radius: 1.4 }));
  }
  // Vase longitudinale în țesutul interfascicular central, vizibile pe fața de secțiune x = NX1
  vnArtGeoms.push(taperTube(curve([[NX0 + 2, -2.5, 5.2], [0, -2.2, 4.8], [NX1 + 0.35, -2.4, 5.0]]), { segments: 20, radial: 10, radius: 1.15 }));
  vnVenGeoms.push(taperTube(curve([[NX0 + 2, -4.8, 2.2], [0, -4.5, 2.5], [NX1 + 0.35, -4.6, 2.3]]), { segments: 20, radial: 10, radius: 1.55 }));

  const vnArtMat = tissue({ color: 0xbd2e38, roughness: 0.34, physical: true, clearcoat: 0.5, freq: 1.0, colorVar: 0.1 });
  const vnVenMat = tissue({ color: 0x4f4688, roughness: 0.38, physical: true, clearcoat: 0.42, freq: 1.0, colorVar: 0.1 });

  const epinervGroup = new THREE.Group();
  epinervGroup.add(
    new THREE.Mesh(merge([epiOuterBack, epiOuterFront, epiWindowCap]), [epiOuterMat, epiCutMat, epiCutMat, epiCutMat]),
    new THREE.Mesh(epiInter, epiCutMat),
    fatMesh,
    new THREE.Mesh(merge(vnArtGeoms), vnArtMat),
    new THREE.Mesh(merge(vnVenGeoms), vnVenMat),
  );
  nerveGroup.add(epinervGroup);

  // 4b. Perinerv (manșoane concentrice în jurul celor 5 fascicule; F0 este extras telescopic în 2 trepte!)
  const perinervGeoms = [];
  fascicles.forEach((f) => {
    if (f.tele) {
      const gOuter = shellSector({ rIn: f.R - 0.65, rOut: f.R, x0: NX0 + 2, x1: 36.5, t0: 0, tl: TAU, segT: 64, segX: 8, segR: 1 });
      const gInner = shellSector({ rIn: f.R - 1.3, rOut: f.R - 0.65, x0: NX0 + 2, x1: 41.5, t0: 0, tl: TAU, segT: 64, segX: 8, segR: 1 });
      gOuter.translate(0, f.y, f.z);
      gInner.translate(0, f.y, f.z);
      perinervGeoms.push(gOuter, gInner);
    } else {
      const gSleeve = shellSector({ rIn: f.R - 1.15, rOut: f.R, x0: NX1 - 2, x1: NX1 + 1.8, t0: 0, tl: TAU, segT: 52, segX: 2, segR: 1 });
      gSleeve.translate(0, f.y, f.z);
      perinervGeoms.push(gSleeve);
    }
  });
  const perinervMat = tissue({
    color: 0xe6d3c6, map: periMap, bumpMap: periMap, bumpScale: 0.45,
    roughness: 0.42, physical: true, sheen: 0.45, sheenColor: 0xfff6ee, clearcoat: 0.35, freq: 0.7, colorVar: 0.06, cavity: 0.08,
  });
  const perinervMesh = new THREE.Mesh(merge(perinervGeoms), perinervMat);
  nerveGroup.add(perinervMesh);

  // 4c. Endonerv (matrice conjunctivă laxă intrafasciculară + cilindru telescopat în F0 + capilar endoneural)
  const endonervGeoms = [];
  const endoCapGeoms = [];
  fascicles.forEach((f) => {
    const rEndo = f.tele ? f.R - 1.35 : f.R - 1.18;
    const xEnd = f.tele ? 49.5 : NX1 + 1.45;
    const xStart = f.tele ? 20 : NX1 - 1;
    const cyl = new THREE.CylinderGeometry(rEndo, rEndo, xEnd - xStart, 48, 1);
    cyl.rotateZ(Math.PI / 2);
    cyl.translate((xStart + xEnd) * 0.5, f.y, f.z);
    endonervGeoms.push(cyl);
    // Câte un capilar endoneural fin în fiecare fascicul
    const capCyl = new THREE.CylinderGeometry(0.55, 0.55, (xEnd - xStart) + 0.3, 12, 1);
    capCyl.rotateZ(Math.PI / 2);
    capCyl.translate((xStart + xEnd) * 0.5 + 0.15, f.y + rEndo * 0.42, f.z - rEndo * 0.25);
    endoCapGeoms.push(capCyl);
  });
  const endonervMat = tissue({ color: 0xeddcd8, roughness: 0.68, freq: 1.2, colorVar: 0.08, cavity: 0.12, bump: 0.12 });
  const endonervGroup = new THREE.Group();
  endonervGroup.add(new THREE.Mesh(merge(endonervGeoms), endonervMat), new THREE.Mesh(merge(endoCapGeoms), vnArtMat));
  nerveGroup.add(endonervGroup);

  // 4d & 4e. Împachetare intrafasciculară: Fibre nervoase mielinice + Fascicule amielinice Remak
  const mySheathItems = [];
  const myAxonItems = [];
  const remakSchwannItems = [];
  const remakAxonItems = [];

  fascicles.forEach((f, fIdx) => {
    const rr = rng(500 + fIdx * 37);
    const maxR = (f.tele ? f.R - 1.55 : f.R - 1.35);
    const placedCircles = [
      // Rezervăm capilarul endoneural și, în F0, fibra centrală telescopată!
      { dy: maxR * 0.44, dz: -maxR * 0.26, rad: 0.85 },
    ];
    if (f.tele) placedCircles.push({ dy: 0, dz: 0, rad: 1.95 });

    // Întâi plasăm 9–12 fascicule amielinice Remak
    const targetRemak = f.tele ? 12 : 9;
    for (let tries = 0; tries < 500 && placedCircles.length < targetRemak + (f.tele ? 2 : 1); tries++) {
      const rad = rr.range(0.95, 1.18);
      const rho = Math.sqrt(rr()) * (maxR - rad - 0.15);
      const ang = rr() * TAU;
      const dy = rho * Math.cos(ang), dz = rho * Math.sin(ang);
      if (placedCircles.some((c) => Math.hypot(c.dy - dy, c.dz - dz) < c.rad + rad + 0.16)) continue;
      placedCircles.push({ dy, dz, rad, kind: 'remak' });

      const extraPull = f.tele && rho < 5.2 ? 3.2 : 0;
      const xTip = (f.tele ? 50.2 : NX1 + 1.95) + extraPull;
      const xBase = f.tele ? 40 : NX1 + 0.8;
      const len = xTip - xBase;
      remakSchwannItems.push({
        position: new THREE.Vector3((xBase + xTip) * 0.5, f.y + dy, f.z + dz),
        scale: [len, rad, rad],
      });
      // 5 axoni C subțiri cuibăriți în periferia celulei Schwann Remak
      for (let c = 0; c < 5; c++) {
        const ca = (c / 5) * TAU + ang;
        const cr = rad * 0.58;
        remakAxonItems.push({
          position: new THREE.Vector3((xBase + xTip) * 0.5 + 0.08, f.y + dy + Math.cos(ca) * cr, f.z + dz + Math.sin(ca) * cr),
          scale: [len + 0.16, 0.22, 0.22],
        });
      }
    }

    // Apoi umplem fasciculul cu fibre mielinice de calibru bimodal (Aα/Aβ mari și Aδ medii)
    for (let tries = 0; tries < 1800; tries++) {
      const rad = rr() < 0.45 ? rr.range(1.05, 1.38) : rr.range(0.68, 0.96);
      const rho = Math.sqrt(rr()) * (maxR - rad - 0.12);
      const ang = rr() * TAU;
      const dy = rho * Math.cos(ang), dz = rho * Math.sin(ang);
      if (placedCircles.some((c) => Math.hypot(c.dy - dy, c.dz - dz) < c.rad + rad + 0.14)) continue;
      placedCircles.push({ dy, dz, rad, kind: 'myelin' });

      const stepOut = f.tele && rho < 4.6 ? 4.4 : 0;
      const xTip = (f.tele ? 50.5 : NX1 + 2.05) + stepOut + rr.range(-0.2, 0.25);
      const xBase = f.tele ? 40 : NX1 + 0.8;
      const len = xTip - xBase;
      mySheathItems.push({
        position: new THREE.Vector3((xBase + xTip) * 0.5, f.y + dy, f.z + dz),
        scale: [len, rad, rad],
      });
      myAxonItems.push({
        position: new THREE.Vector3((xBase + xTip) * 0.5 + 0.12, f.y + dy, f.z + dz),
        scale: [len + 0.24, rad * 0.46, rad * 0.46],
      });
    }
  });

  const unitCylX = new THREE.CylinderGeometry(1, 1, 1, 14, 1);
  unitCylX.rotateZ(Math.PI / 2);
  const unitCylFine = new THREE.CylinderGeometry(1, 1, 1, 8, 1);
  unitCylFine.rotateZ(Math.PI / 2);

  const fiberMyelinMat = tissue({ color: 0xf7efd8, roughness: 0.28, physical: true, clearcoat: 0.45, freq: 1.2, colorVar: 0.06 });
  const fiberAxonMat = tissue({ color: 0xd47d74, roughness: 0.42, physical: true, clearcoat: 0.3, freq: 1.5, colorVar: 0.08 });
  const remakSchwannMat = tissue({ color: 0xcab4d8, roughness: 0.48, physical: true, sheen: 0.35, sheenColor: 0xf2e8fa, freq: 1.4, colorVar: 0.08 });
  const remakAxonMat = tissue({ color: 0x9e5a68, roughness: 0.45, freq: 2.0, colorVar: 0.08 });

  // Fibră mielinică individuală extrasă telescopic din centrul fasciculului F0 (până la x = +64.5)
  const f0 = fascicles[0];
  const heroSeg1 = shellSector({
    rIn: 0.68,
    rOut: (_th, x) => 0.76 + 0.86 * Math.sin(Math.max(0, Math.min(1, Math.min((x - 49.5) / 1.4, (57.2 - x) / 1.4))) * Math.PI * 0.5),
    x0: 49.5, x1: 57.2, t0: 0, tl: TAU, segT: 32, segX: 12, segR: 1,
  });
  heroSeg1.translate(0, f0.y, f0.z);
  const heroSeg2 = shellSector({
    rIn: 0.68,
    rOut: (_th, x) => 0.76 + 0.86 * Math.sin(Math.max(0, Math.min(1, Math.min((x - 58.2) / 1.2, (62.8 - x) / 1.2))) * Math.PI * 0.5),
    x0: 58.2, x1: 62.8, t0: 0, tl: TAU, segT: 32, segX: 10, segR: 1,
  });
  heroSeg2.translate(0, f0.y, f0.z);
  const heroAxon = new THREE.CylinderGeometry(0.66, 0.66, 16.5, 16, 1);
  heroAxon.rotateZ(Math.PI / 2);
  heroAxon.translate(57.2, f0.y, f0.z);

  const myelinatedFibersGroup = new THREE.Group();
  myelinatedFibersGroup.add(
    instanced(unitCylX, fiberMyelinMat, mySheathItems),
    instanced(unitCylFine, fiberAxonMat, myAxonItems),
    new THREE.Mesh(merge([heroSeg1, heroSeg2]), fiberMyelinMat),
    new THREE.Mesh(heroAxon, fiberAxonMat),
  );
  nerveGroup.add(myelinatedFibersGroup);

  const remakGroup = new THREE.Group();
  remakGroup.add(
    instanced(unitCylX, remakSchwannMat, remakSchwannItems),
    instanced(unitCylFine, remakAxonMat, remakAxonItems),
  );
  nerveGroup.add(remakGroup);

  /* ── Comutator secțiune pericarion & internoduri + conducere saltatorie ── */
  const cutaway = {
    label: 'Secțiune pericarion',
    initial: true,
    set(open) {
      for (const pair of swapPairs) {
        pair.cut.visible = open;
        pair.full.visible = !open;
      }
      nucleusGroup.visible = open;
      nisslMesh.visible = open;
    },
  };
  cutaway.set(true);

  const CYCLE = 3.1;
  function update(t) {
    const phase = (t % CYCLE) / CYCLE; // 0 .. 1
    const hopPos = phase * 6.4; // 0..4.2 sare prin cele 5 noduri, 4.2..5.4 aprinde sinapsa, apoi pauză refractară
    for (const pr of pulseRings) {
      const dist = Math.abs(hopPos - pr.idx);
      const k = Math.max(0, 1 - dist * 1.25);
      const s = k * k * (3 - 2 * k);
      pr.mat.opacity = 0.55 * s;
      pr.mat.emissiveIntensity = 1.35 * s;
      pr.mesh.scale.set(1, 1 + 0.16 * s, 1 + 0.16 * s);
    }
    const synDist = Math.abs(hopPos - 4.75);
    const sk = Math.max(0, 1 - synDist * 1.15);
    const ss = sk * sk * (3 - 2 * sk);
    cleftGlowMat.opacity = 0.52 * ss;
    cleftGlowMat.emissiveIntensity = 1.2 * ss;
  }
  update(0.45); // la încărcare statică/thumb, nodul 1 este discret luminat

  /* ── Catalog de părți (15 structuri grupate anatomic) ──────── */
  const GN = 'Neuronul multipolar';
  const GM = 'Teaca de mielină și conducerea';
  const GP = 'Nervul periferic';

  const parts = [
    part(
      'pericarion',
      'Corp neuronal (pericarion)',
      'Perikaryon (Soma)',
      'Centrul metabolic și trofic al neuronului multipolar, cu formă stelată determinată de emergența mai multor dendrite și a axonului unic. Neuroplasma conține o rețea densă de neurofilamente și microtubuli care susține arhitectura prelungirilor și transportul vezicular.',
      somaGroup,
      { group: GN, color: '#e6aba4' },
    ),
    part(
      'nucleu-neuronal',
      'Nucleu și nucleol neuronal',
      'Nucleus et nucleolus',
      'Nucleu mare, sferic, situat central și dominat de eucromatină fin dispersată (palid cromatic), semn al transcripției intense de ARN într-o celulă postmitotică cu metabolism proteic ridicat. Nucleolul unic, voluminos și intens bazofil dă pe secțiune aspectul clasic de „ochi de bufniță”.',
      nucleusGroup,
      { group: GN, color: '#9b82c4' },
    ),
    part(
      'corpi-nissl',
      'Corpi Nissl (substanță tigroidă)',
      'Substantia chromatophilica',
      'Grămezi citoplasmatice bazofile alcătuite din cisterne paralele de reticul endoplasmatic rugos și poliribozomi liberi, responsabile de sinteza continuă de neurotransmițători peptidici și proteine citoscheletale. Se găsesc în pericarion și în trunchiul dendritelor, dar lipsesc din conul axonal și axon.',
      nisslMesh,
      { group: GN, color: '#4d3488' },
    ),
    part(
      'golgi-mitocondrii',
      'Aparat Golgi și mitocondrii',
      'Complexus golgiensis et mitochondria',
      'Aparatul Golgi formează arcuri cisternale perinucleare bine dezvoltate care sortează și împachetează proteinele membranare și veziculele sinaptice. Mitocondriile numeroase, răspândite în somă, axoplasmă și butoni, furnizează ATP-ul necesar pompei Na⁺/K⁺ pentru refacerea potențialului de repaus.',
      golgiMitoGroup,
      { group: GN, color: '#e3a43e' },
    ),
    part(
      'dendrite',
      'Dendrite și spini dendritici',
      'Dendriti et spinae dendriticae',
      'Prelungiri multiple, conice și ramificate dihotomic, care constituie polul receptor al neuronului și conduc potențialele postsinaptice celulipet (spre pericarion). Spinii dendritici măresc considerabil suprafața sinaptică și compartimentează semnalele biochimice ale sinapselor excitatorii.',
      dendriteGroup,
      { group: GN, color: '#e3a7a0' },
    ),
    part(
      'con-axonal',
      'Con axonal și segment inițial',
      'Colliculus axonis et segmentum initiale',
      'Zonă conică de emergență a axonului din pericarion, recunoscută histologic prin absența completă a corpilor Nissl și a aparatului Golgi. Segmentul inițial concentrează canale de Na⁺ dependente de voltaj și funcționează ca zonă declanșatoare („trigger”) a potențialului de acțiune.',
      hillockMesh,
      { group: GN, color: '#e8b5a8' },
    ),
    part(
      'axon',
      'Axon (cilindrax)',
      'Axon',
      'Prelungire unică, cilindrică, de diametru constant până la arborizația terminală, mărginită de axolemă și lipsită de ribozomi, fiind dependentă de transportul axonal rapid și lent dinspre pericarion. Conduce impulsul nervos celulifug (eferent) către celulele țintă.',
      axonMesh,
      { group: GN, color: '#dfa694' },
    ),
    part(
      'butoni-terminali',
      'Ramificații și butoni terminali (sinapsă)',
      'Terminationes axonis et synapsis',
      'La capătul distal, axonul pierde teaca de mielină și se împarte în telodendrii terminate prin dilatații numite butoni sinaptici, separate de membrana postsinaptică prin fanta sinaptică (20–30 nm). Depolarizarea butonului determină influx de Ca²⁺ și exocitoza neurotransmițătorului.',
      terminalGroup,
      { group: GN, color: '#e6ad98' },
    ),
    part(
      'teaca-mielina',
      'Teacă de mielină (celule Schwann)',
      'Stratum myelini et neurolemmocyti',
      'În nervii periferici, fiecare celulă Schwann înfășoară un singur segment internodal de axon în zeci de lamele concentrice bogate în lipide (mielină), păstrându-și citoplasma și nucleul aplatizat la exterior (teaca Schwann). Crește rezistența transmembranară și scade capacitanța fibrei.',
      myelinGroup,
      { group: GM, color: '#f5ebd2' },
    ),
    part(
      'noduri-ranvier',
      'Noduri Ranvier',
      'Nodi neurofibrae',
      'Discontinuități periodice ale tecii de mielină între două celule Schwann vecine, unde axolema expusă posedă o densitate foarte mare de canale de Na⁺ dependente de voltaj. Depolarizarea sare de la un nod la altul (conducere saltatorie), crescând viteza impulsului până la 120 m/s cu consum energetic redus.',
      ranvierGroup,
      { group: GM, color: '#58d5eb' },
    ),
    part(
      'epinerv',
      'Epinerv și vasa nervorum',
      'Epineurium et vasa nervorum',
      'Învelișul extern de țesut conjunctiv dens neordonat al nervului periferic, care trimite septuri interfasciculare bogate în colagen longitudinal, lobuli adipoși amortizori și vase nutritive (vasa nervorum). Asigură rezistența trunchiului nervos la întindere și compresiune.',
      epinervGroup,
      { group: GP, color: '#d6b6a2' },
    ),
    part(
      'perinerv',
      'Perinerv',
      'Perineurium',
      'Teacă lamelară concentrică din jurul fiecărui fascicul nervos (un fascicul este extras telescopic pentru evidențiere), alcătuită din straturi de celule epitelioide contractile unite prin joncțiuni strânse. Formează bariera sânge–nerv, protejând fibrele de fluctuații ionice și toxine.',
      perinervMesh,
      { group: GP, color: '#e6d3c6' },
    ),
    part(
      'endonerv',
      'Endonerv',
      'Endoneurium',
      'Țesut conjunctiv lax intrafascicular delicat, compus din fibre reticulare fine (colagen III), fibroblaste rare, macrofage rezidente și capilare continue cu joncțiuni strânse. Înconjoară individual fiecare celulă Schwann și menține microclimatul lichidului endoneural.',
      endonervGroup,
      { group: GP, color: '#eddcd8' },
    ),
    part(
      'fibre-mielinice',
      'Fibre nervoase mielinice',
      'Neurofibrae myelinatae',
      'Axoni somatosenzitivi și somatomotori de calibru mare și mediu, vizibili pe secțiune transversală ca un cilindrax central înconjurat de inelul clar al mielinei; o fibră unică este extrasă telescopic în prim-plan. Asigură conducerea rapidă, saltatorie, a motricității voluntare și a propriocepției.',
      myelinatedFibersGroup,
      { group: GP, color: '#f7efd8' },
    ),
    part(
      'fibre-amielinice',
      'Fibre amielinice (fascicule Remak)',
      'Neurofibrae non myelinatae',
      'Axoni subțiri (fibre C nociceptive lente și postganglionare vegetative) găzduiți câte 5–15 în invaginații longitudinale ale unei singure celule Schwann, fără formare de lamele compacte de mielină. Conduc potențialul de acțiune continuu, din aproape în aproape, cu viteză de 0,5–2 m/s.',
      remakGroup,
      { group: GP, color: '#cab4d8' },
    ),
  ];

  return {
    group,
    parts,
    cutaway,
    update,
    animated: true,
    scale: 'scări diferite, schematic · soma ≈ 40 µm, nerv ≈ 2 mm',
    minDistance: 14,
    views: [
      { label: 'Ansamblu', position: [8, 112, 412], target: [4, 2, 0] },
      { label: 'Pericarion și nucleu', position: [-96, 26, 128], target: [-104, 8, 4] },
      { label: 'Axon și nod Ranvier', position: [-24, 34, 112], target: [-30, 8, 4] },
      { label: 'Secțiune nerv periferic', position: [74, 42, 146], target: [108, 2, 12] },
    ],
    labels: [
      { text: 'Pericarion și dendrite', sub: 'soma ≈ 40 µm', position: [-76, 78, 4], views: [0] },
      { text: 'Axon mielinizat', sub: 'conducere saltatorie', position: [-32, 22, 4], views: [0] },
      { text: 'Sinapsă terminală', position: [42, 32, 5], views: [0] },
      { text: 'Nerv periferic', sub: '≈ 2 mm (telescopat)', position: [118, 44, -6], views: [0] },
    ],
  };
}
