// Secțiune transversală de os lung: a curved block of diaphyseal cortex with periosteum,
// osteons, Volkmann canals, endosteum, a band of trabeculae and yellow marrow.
// Units: 1 = 10 µm. Bone axis = Y. Position = (r sin θ, y, r cos θ); θ = 0 faces +Z.
import {
  TAU, rng, tissue, canvasTexture, voronoiCanvas, shellSector, taperTube, curve, icosphere, blob, merge, part, instanced, gridSurface,
} from './lib.mjs';

const H = 60;                    // block height (600 µm)
const TA = -0.25, TB = 0.25;     // sector limits
const R_MED = 106, R_PERI_OUT = 266, R_PERI_IN = 260, R_OCL = 248, R_OST_IN = 196, R_ICL = 188, R_ENDO = 186.6;

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(7);
  // shellSector is built around X; this cyclic permutation turns it to the Y axis (keeps winding).
  const toY = new THREE.Matrix4().set(0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1);
  const ySector = (o) => shellSector(o).applyMatrix4(toY);
  const P = (rad, th, y) => new THREE.Vector3(rad * Math.sin(th), y, rad * Math.cos(th));
  const sectorFace = (rIn, rOut, y0, y1, ta = TA, tb = TB, segT = 60, ends = [true, true]) => ySector({ rIn, rOut, x0: y0, x1: y1, t0: ta, tl: tb - ta, segT, segX: 2, segR: 2, ends });

  /* ── Textures ─────────────────────────────────────────── */
  const stripes = (sign) => canvasTexture(128, 128, (ctx, w, h) => {
    ctx.fillStyle = '#eadcc0'; ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(170,140,100,0.55)'; ctx.lineWidth = 3;
    for (let k = -2; k < 10; k++) { ctx.beginPath(); ctx.moveTo(k * 16, sign > 0 ? 0 : h); ctx.lineTo(k * 16 + w, sign > 0 ? h : 0); ctx.stroke(); }
  }, { repeat: [1 / 3, 1 / 3] });
  const stripeA = stripes(1), stripeB = stripes(-1);
  const fibrous = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#ddc8bc'; ctx.fillRect(0, 0, w, h);
    const rr = rng(3);
    for (let i = 0; i < 70; i++) {
      const x = rr() * w; ctx.strokeStyle = rr() < 0.5 ? 'rgba(248,238,230,0.6)' : 'rgba(176,140,128,0.3)'; ctx.lineWidth = rr.range(1.5, 4);
      for (const o of [-w, 0, w]) { ctx.beginPath(); for (let y = 0; y <= h; y += 6) ctx.lineTo(x + o + Math.sin(y * 0.05 + i) * 3, y); ctx.stroke(); }
    }
    for (let i = 0; i < 10; i++) { ctx.fillStyle = '#6b4a64'; ctx.beginPath(); ctx.ellipse(rr() * w, rr() * h, 2.5, 10, 0, 0, TAU); ctx.fill(); }
  }, { repeat: [1 / 25, 1 / 25] });

  /* ── Materials ────────────────────────────────────────── */
  const boneLight = tissue({ color: 0xeee3ca, roughness: 0.6, freq: 0.45, colorVar: 0.08, cavity: 0.12, bump: 0.12, bumpFreq: 1.2 });
  const boneDark = tissue({ color: 0xd9c7a6, roughness: 0.68, freq: 0.45, colorVar: 0.08, cavity: 0.12, bump: 0.12, bumpFreq: 1.2 });
  const matrixMat = tissue({ color: 0xe4d6b8, roughness: 0.7, freq: 0.3, colorVar: 0.1, cavity: 0.2, bump: 0.15, bumpFreq: 0.9 });
  const cementMat = tissue({ color: 0x8c7fa6, roughness: 0.6, freq: 1, colorVar: 0.1 });
  const transparentable = [boneLight, boneDark, matrixMat, cementMat];

  /* ── Osteon builder ───────────────────────────────────── */
  const osteonsLight = [], osteonsDark = [], cementGeoms = [], canalVessels = { a: [], v: [], n: [] };
  const osteocyteItems = [], canaliculusItems = [];
  const centers = [];
  function osteon(cx, cz, R, { t0 = 0, tl = TAU, top = H + 0.12, telescope = false, cutNormal = null } = {}) {
    const rc = 2.3;
    const n = 6;
    const step = (R - rc) / n;
    for (let i = 0; i < n; i++) {
      const ri = rc + i * step, ro = ri + step;
      const lift = (i % 2 ? 0.0 : 0.18);
      const yTop = telescope ? top + (n - i) * 2.6 : top + lift;
      const g = ySector({ rIn: ri, rOut: ro, x0: 0.1, x1: yTop, t0, tl, segT: tl < TAU ? 28 : 56, segX: 1, segR: 1, ends: [false, true] });
      g.translate(cx, 0, cz);
      if (telescope) telescoped.push({ g, i });
      else (i % 2 ? osteonsDark : osteonsLight).push(g);
      // osteocytes on the transverse face, between lamellae
      if (!telescope && i < n - 1) {
        const count = Math.round((tl / TAU) * (5 + i * 2.2));
        for (let k = 0; k < count; k++) {
          const a = t0 + (k + r() * 0.6) / count * tl;
          const rad = ro;
          const pos = new THREE.Vector3(cx + rad * Math.sin(a), yTop + 0.05, cz + rad * Math.cos(a));
          const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, a + Math.PI / 2, 0));
          osteocyteItems.push({ position: pos, quaternion: q, scale: [0.5, 0.16, 0.2] });
          for (let c = 0; c < 2; c++) {
            const sgn = c % 2 ? 1 : -1;
            const off = r.range(-0.2, 0.2);
            const dir = new THREE.Vector3(Math.sin(a), 0, Math.cos(a)).multiplyScalar(sgn);
            const tang = new THREE.Vector3(Math.cos(a), 0, -Math.sin(a));
            const base = pos.clone().addScaledVector(tang, off).addScaledVector(dir, 0.12);
            const len = r.range(0.6, 1.1);
            const mid = base.clone().addScaledVector(dir, len / 2);
            mid.y = yTop + 0.02;
            canaliculusItems.push({ position: mid, quaternion: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().addScaledVector(tang, r.range(-0.3, 0.3)).normalize()), scale: [0.03, len, 0.03] });
          }
        }
      }
    }
    if (!telescope) {
      const cg = ySector({ rIn: R, rOut: R + 0.35, x0: 0.1, x1: top + 0.08, t0, tl, segT: tl < TAU ? 28 : 56, segX: 1, segR: 1, ends: [false, true] });
      cg.translate(cx, 0, cz);
      cementGeoms.push(cg);
    }
    // canal contents: arteriole, venule, nerve running along the canal
    const yTopC = telescope ? top + n * 2.6 + 4 : top + 0.4;
    const off = cutNormal ? cutNormal.clone().multiplyScalar(-0.2) : new THREE.Vector3();
    const tube = (dx, dz, rad, list) => list.push(taperTube(curve([[cx + dx + off.x, 0.2, cz + dz + off.z], [cx + dx * 1.2 + off.x, H * 0.5, cz + dz * 0.8 + off.z], [cx + dx + off.x, yTopC, cz + dz + off.z]]), { segments: 16, radial: 10, radius: rad }));
    tube(-0.7, 0.3, 0.75, canalVessels.a);
    tube(0.75, -0.2, 1.0, canalVessels.v);
    tube(0.1, -0.95, 0.4, canalVessels.n);
    centers.push({ x: cx, z: cz, R });
  }
  const telescoped = [];

  // the telescoped osteon (pulled up out of the block, lamellae stepped)
  const telePos = P(222, -0.03, 0);
  osteon(telePos.x, telePos.z, 10, { telescope: true, top: H + 1 });

  // half osteons opened by the radial cut face θ = TB (longitudinal section)
  const nB = new THREE.Vector3(Math.cos(TB), 0, -Math.sin(TB)); // outward normal of that face
  const thN = Math.atan2(nB.x, nB.z);
  for (const rad of [207, 234]) {
    const c = P(rad, TB, 0).addScaledVector(nB, 0.06);
    osteon(c.x, c.z, 10, { t0: thN + Math.PI / 2, tl: Math.PI, cutNormal: nB });
  }

  // Poisson-ish placement for the rest
  for (let k = 0; k < 4000 && centers.length < 18; k++) {
    const R = r.range(8.6, 11);
    const rad = r.range(R_OST_IN + R + 0.5, R_OCL - R - 0.5);
    const th = r.range(TA, TB);
    const c = P(rad, th, 0);
    const dA = rad * Math.sin(th - TA), dB = rad * Math.sin(TB - th);
    if (dA < R + 0.8 || dB < R + 0.8) continue;
    if (centers.some((o) => Math.hypot(o.x - c.x, o.z - c.z) < o.R + R + 1.2)) continue;
    osteon(c.x, c.z, R);
  }

  // interstitial lamellae: arc fragments of old osteons in the gaps
  const interGeoms = [];
  for (let k = 0; k < 220; k++) {
    const rad = r.range(R_OST_IN + 2, R_OCL - 2), th = r.range(TA + 0.01, TB - 0.01);
    const c = P(rad, th, 0);
    if (centers.some((o) => Math.hypot(o.x - c.x, o.z - c.z) < o.R + 1)) continue;
    for (const rho of [3.5, 5.2, 6.9, 8.6]) {
      let run = [];
      const flush = () => {
        if (run.length >= 5) {
          const a0 = run[0], a1 = run[run.length - 1];
          const g = ySector({ rIn: rho - 0.75, rOut: rho + 0.75, x0: 0.1, x1: H + 0.06 + (rho % 2 > 1 ? 0.12 : 0), t0: a0, tl: a1 - a0, segT: 10, segX: 1, segR: 1, ends: [false, true] });
          g.translate(c.x, 0, c.z);
          interGeoms.push(g);
        }
        run = [];
      };
      for (let s = 0; s <= 40; s++) {
        const a = (s / 40) * TAU;
        const px = c.x + rho * Math.sin(a), pz = c.z + rho * Math.cos(a);
        const pr = Math.hypot(px, pz), pth = Math.atan2(px, pz);
        const ok = pr > R_OST_IN + 1 && pr < R_OCL - 1 && pth > TA + 0.004 && pth < TB - 0.004 && centers.every((o) => Math.hypot(o.x - px, o.z - pz) > o.R + 1.3);
        if (ok) run.push(a); else flush();
      }
      flush();
    }
    if (interGeoms.length > 70) break;
  }

  /* ── Cortex block and circumferential lamellae ────────── */
  const matrix = new THREE.Mesh(sectorFace(R_OST_IN, R_OCL, 0, H), matrixMat);
  const oclGeoms = [], iclGeoms = [];
  for (let i = 0; i < 3; i++) {
    const a = R_OCL + i * 4, b = a + 4;
    const g = sectorFace(a, b, 0, H + (i % 2 ? 0.05 : 0.22));
    oclGeoms.push(g);
  }
  for (let i = 0; i < 2; i++) {
    const a = R_ICL + i * 4, b = a + 4;
    iclGeoms.push(sectorFace(a, b, 0, H + (i % 2 ? 0.22 : 0.05)));
  }
  const ocl = new THREE.Mesh(merge(oclGeoms, [0, 1, 0]), [boneLight, boneDark]);
  const icl = new THREE.Mesh(merge(iclGeoms, [0, 1]), [boneLight, boneDark]);
  const osteonMesh = new THREE.Mesh(merge([...osteonsLight, ...osteonsDark], [...osteonsLight.map(() => 0), ...osteonsDark.map(() => 1)]), [boneLight, boneDark]);
  const teleMats = [stripeA, stripeB].map((map) => tissue({ color: 0xffffff, map, roughness: 0.6, freq: 0.5, colorVar: 0.05, cavity: 0.08 }));
  const teleMesh = new THREE.Mesh(merge(telescoped.map((t) => t.g), telescoped.map((t) => t.i % 2)), teleMats);
  const osteons = new THREE.Group();
  osteons.add(osteonMesh, teleMesh);
  const cement = new THREE.Mesh(merge(cementGeoms), cementMat);
  const inter = new THREE.Mesh(merge(interGeoms), boneDark);

  const ocyMat = tissue({ color: 0x6a4a5e, roughness: 0.5, freq: 3, colorVar: 0.15 });
  const ocytes = new THREE.Group();
  ocytes.add(instanced(icosphere(2, 1), ocyMat, osteocyteItems), instanced(new THREE.CylinderGeometry(1, 1, 1, 5, 1, true), ocyMat, canaliculusItems));

  /* ── Vessels: Haversian canal contents and Volkmann canals ── */
  const artMat = tissue({ color: 0xb8303a, roughness: 0.35, physical: true, clearcoat: 0.5, freq: 1.2, colorVar: 0.1 });
  const veinMat = tissue({ color: 0x4f5c9c, roughness: 0.4, physical: true, clearcoat: 0.4, freq: 1.2, colorVar: 0.1 });
  const nerveMat = tissue({ color: 0xead79a, roughness: 0.5, freq: 2, colorVar: 0.1 });
  const canal = new THREE.Group();
  canal.add(new THREE.Mesh(merge(canalVessels.a), artMat), new THREE.Mesh(merge(canalVessels.v), veinMat), new THREE.Mesh(merge(canalVessels.n), nerveMat));

  // Volkmann canals: transverse channels. Two run in the cut face θ = TB (seen as open grooves).
  const volkA = [], volkV = [], grooves = [];
  const inFace = (rad, y, d = 0) => P(rad, TB, y).addScaledVector(nB, d);
  const volkPaths = [
    [[R_PERI_IN + 1, 24], [234, 26], [221, 23], [207, 20], [R_ICL - 1, 17]],
    [[234, 46], [244, 47], [R_PERI_IN + 1, 49]],
  ];
  for (const path of volkPaths) {
    const pts = path.map(([rad, y]) => inFace(rad, y, -0.15));
    volkA.push(taperTube(curve(pts.map((p) => p.clone().add(new THREE.Vector3(0, 0.6, 0)))), { segments: 40, radial: 8, radius: 0.6 }));
    volkV.push(taperTube(curve(pts.map((p) => p.clone().add(new THREE.Vector3(0, -0.7, 0)))), { segments: 40, radial: 8, radius: 0.8 }));
    // canal lining drawn as a ribbon on the cut face, behind the vessels
    const c = curve(path.map(([rad, y]) => inFace(rad, y, 0.05)));
    const tmpP = new THREE.Vector3(), tmpT = new THREE.Vector3();
    grooves.push(gridSurface(40, 1, (u, v, out) => {
      c.getPointAt(u, tmpP); c.getTangentAt(u, tmpT);
      const side = new THREE.Vector3().crossVectors(nB, tmpT).normalize();
      out.copy(tmpP).addScaledVector(side, (v - 0.5) * 3.6);
    }));
    grooves.push(gridSurface(40, 1, (u, v, out) => {
      c.getPointAt(u, tmpP); c.getTangentAt(u, tmpT);
      const side = new THREE.Vector3().crossVectors(nB, tmpT).normalize();
      out.copy(tmpP).addScaledVector(side, (v - 0.5) * 3.6);
    }, { flip: true }));
  }
  // hidden Volkmann canals linking osteons inside the block (seen with "Os transparent")
  const linkPairs = [];
  for (let i = 0; i < centers.length; i++) {
    let best = null, bd = 1e9;
    for (let j = 0; j < centers.length; j++) {
      if (i === j) continue;
      const d = Math.hypot(centers[i].x - centers[j].x, centers[i].z - centers[j].z);
      if (d < bd) { bd = d; best = j; }
    }
    if (best !== null && i < best) linkPairs.push([i, best]);
  }
  for (const [i, j] of linkPairs) {
    const a = centers[i], b = centers[j];
    const y = r.range(10, H - 10);
    volkA.push(taperTube(curve([[a.x, y, a.z], [(a.x + b.x) / 2, y + r.range(-3, 3), (a.z + b.z) / 2], [b.x, y, b.z]]), { segments: 16, radial: 8, radius: 0.55 }));
  }
  const grooveMat = tissue({ color: 0xb98a7c, roughness: 0.85, freq: 1, colorVar: 0.15, cavity: 0.4, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const volk = new THREE.Group();
  volk.add(new THREE.Mesh(merge(volkA), artMat), new THREE.Mesh(merge(volkV), veinMat), new THREE.Mesh(merge(grooves), grooveMat));

  /* ── Periosteum: intact below, a lifted flap at the top with Sharpey fibres ── */
  const FLAP_Y = H - 13;
  const fibMat = tissue({ color: 0xffffff, map: fibrous, bumpMap: fibrous, bumpScale: 0.6, roughness: 0.7, freq: 0.3, colorVar: 0.06, cavity: 0.1 });
  const camMat = tissue({ color: 0xd99a92, roughness: 0.75, freq: 0.9, colorVar: 0.15, cavity: 0.3, bump: 0.5, bumpFreq: 1.1 });
  const R_CAMB = 262.6;
  const flapM = new THREE.Matrix4().makeTranslation(0, FLAP_Y, R_PERI_IN).multiply(new THREE.Matrix4().makeRotationX(0.8)).multiply(new THREE.Matrix4().makeTranslation(0, -FLAP_Y, -R_PERI_IN));
  const periTB = TB - 0.035;
  const fibGeo = [sectorFace(R_CAMB, R_PERI_OUT, 0, FLAP_Y, TA, periTB), sectorFace(R_CAMB, R_PERI_OUT, FLAP_Y, H - 1, TA, periTB).applyMatrix4(flapM)];
  const camGeo = [sectorFace(R_PERI_IN, R_CAMB, 0, FLAP_Y, TA, periTB), sectorFace(R_PERI_IN, R_CAMB, FLAP_Y, H - 1, TA, periTB).applyMatrix4(flapM)];
  const periFib = new THREE.Mesh(merge(fibGeo), fibMat);
  const periCam = new THREE.Mesh(merge(camGeo), camMat);
  // Sharpey fibres bridging the gap between the flap and the bone
  const sharpeyG = [];
  for (let k = 0; k < 44; k++) {
    const th = r.range(TA + 0.02, periTB - 0.02), y = r.range(FLAP_Y + 2, H - 2.5);
    const inBone = P(R_OCL + 6, th, y - 1.2);
    const onFlap = P(R_PERI_IN + 0.8, th, y).applyMatrix4(flapM);
    const mid = inBone.clone().lerp(onFlap, 0.5).add(new THREE.Vector3(0, r.range(-0.6, 0.6), 0));
    sharpeyG.push(taperTube(curve([inBone, mid, onFlap]), { segments: 10, radial: 6, radius: (t) => 0.32 - 0.1 * t }));
  }
  const sharpey = new THREE.Mesh(merge(sharpeyG), tissue({ color: 0xf6eee2, roughness: 0.45, physical: true, sheen: 0.6, sheenColor: 0xffffff, freq: 2, colorVar: 0.06 }));

  // periosteal vessels on the outer surface, with branches diving into Volkmann canals
  const pvA = [], pvV = [];
  for (const [th0, seed] of [[-0.17, 1], [0.02, 2], [0.15, 3]]) {
    const rr = rng(seed);
    const ptsA = [], ptsV = [];
    for (let i = 0; i <= 8; i++) {
      const y = 1 + (i / 8) * (FLAP_Y - 3);
      const th = th0 + 0.007 * Math.sin(i * 0.9 + seed);
      ptsA.push(P(R_PERI_OUT + 0.8, th, y));
      ptsV.push(P(R_PERI_OUT + 0.8, th + 0.008, y + rr.range(-0.3, 0.3)));
    }
    pvA.push(taperTube(curve(ptsA), { segments: 50, radial: 8, radius: 0.55 }));
    pvV.push(taperTube(curve(ptsV), { segments: 50, radial: 8, radius: 0.75 }));
    const yb = rr.range(10, 35);
    pvA.push(taperTube(curve([P(R_PERI_OUT + 0.8, th0 + 0.002, yb), P(R_PERI_OUT + 0.6, th0 + 0.02, yb + 1), P(R_PERI_OUT, th0 + 0.035, yb + 1.5), P(R_PERI_OUT - 1, th0 + 0.04, yb + 1.6)]), { segments: 12, radial: 6, radius: 0.4 }));
  }
  const periVessels = new THREE.Group();
  periVessels.add(new THREE.Mesh(merge(pvA), artMat), new THREE.Mesh(merge(pvV), veinMat));

  /* ── Endosteum, trabeculae, marrow, nutrient vessels ──── */
  const endoMat = tissue({ color: 0xd9a39c, roughness: 0.7, freq: 1, colorVar: 0.12, cavity: 0.3, bump: 0.3, bumpFreq: 1.4 });
  const endost = new THREE.Mesh(sectorFace(R_ENDO, R_ICL, 0, H + 0.1), endoMat);

  const nodes = [];
  const STEP = 13;
  for (let rad = 132; rad <= 180; rad += STEP) {
    for (let y = 7; y <= H + 1; y += STEP) {
      const dth = STEP / rad;
      for (let th = TA + 0.01; th <= TB - 0.01; th += dth) {
        const p = P(rad + r.range(-4, 4), th + r.range(-0.3, 0.3) * dth, y + r.range(-4, 4));
        nodes.push({ p, rad, y, th, r: r.range(2.4, 3.3) });
      }
    }
  }
  const trabG = [];
  const rods = [];
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      const d = nodes[i].p.distanceTo(nodes[j].p);
      if (d < STEP * 1.45 && r() < 0.62) {
        const a = nodes[i].p, b = nodes[j].p;
        const mid = a.clone().lerp(b, 0.5).add(r.unit().multiplyScalar(1.4));
        const ra = nodes[i].r * 0.85, rb = nodes[j].r * 0.85;
        trabG.push(taperTube(curve([a, mid, b]), { segments: 10, radial: 10, radius: (t) => (ra + (rb - ra) * t) * (0.72 + 0.28 * Math.cos((t - 0.5) * Math.PI * 2) ** 2), caps: false }));
        rods.push([a, b, Math.max(ra, rb)]);
      }
    }
    if (nodes[i].rad > 170) {
      const a = nodes[i].p, b = P(R_ENDO + 0.5, nodes[i].th, nodes[i].y);
      trabG.push(taperTube(curve([a, a.clone().lerp(b, 0.5), b]), { segments: 8, radial: 10, radius: (t) => nodes[i].r * (0.7 + 0.5 * t * t), caps: false }));
      rods.push([a, b, nodes[i].r]);
    }
    trabG.push(blob({ radius: nodes[i].r * 0.95, amp: 0.12, freq: 1.4, seed: i, detail: 2 }).translate(nodes[i].p.x, nodes[i].p.y, nodes[i].p.z));
  }
  const trabMat = tissue({ color: 0xe8d6bc, roughness: 0.6, freq: 0.5, colorVar: 0.1, cavity: 0.25, bump: 0.25, bumpFreq: 1.2, tint: 0xfff0ea, cap: [0, 1, 0] });
  const trab = new THREE.Mesh(merge(trabG), trabMat);

  // yellow marrow: packed adipocytes between the trabeculae
  const segDist = (p, a, b) => { const ab = b.clone().sub(a); const t = Math.max(0, Math.min(1, p.clone().sub(a).dot(ab) / ab.lengthSq())); return p.distanceTo(a.clone().addScaledVector(ab, t)); };
  const fat = [];
  const hash = new Map();
  const cell = 10;
  const keyOf = (p) => `${Math.floor(p.x / cell)},${Math.floor(p.y / cell)},${Math.floor(p.z / cell)}`;
  const near = (p) => { const out = []; const [i, j, k] = [Math.floor(p.x / cell), Math.floor(p.y / cell), Math.floor(p.z / cell)]; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) { const l = hash.get(`${i + a},${j + b},${k + c}`); if (l) out.push(...l); } return out; };
  for (let k = 0; k < 16000 && fat.length < 1500; k++) {
    const rad = r.range(R_MED + 2, R_ENDO - 1), rf = r.range(2.6, 4.0);
    const th = r.range(TA - 0.01, TB + 0.01);
    const y = r.range(-1, H + 1);
    const p = P(rad, th, y);
    if (near(p).some(([q, rq]) => q.distanceTo(p) < (rq + rf) * 0.8)) continue;
    if (rods.some(([a, b, rr]) => segDist(p, a, b) < rr + rf * 0.7)) continue;
    const it = [p, rf];
    fat.push(it);
    const kk = keyOf(p);
    if (!hash.has(kk)) hash.set(kk, []);
    hash.get(kk).push(it);
  }
  const fatGeo = blob({ radius: 1, amp: 0.06, freq: 1.5, seed: 9, detail: 3 });
  const fatMat = tissue({ color: 0xf0d685, roughness: 0.38, freq: 0.6, colorVar: 0.06, cavity: 0, cap: [0, 1, 0] });
  const marrowCells = instanced(fatGeo, fatMat, fat.map(([p, rf]) => ({ position: p, quaternion: new THREE.Quaternion().setFromEuler(new THREE.Euler(r() * 3, r() * 3, 0)), scale: [rf * r.range(0.9, 1.1), rf * r.range(0.85, 1.05), rf] })));

  // connective septa visible between the cut adipocytes on the section planes
  // Section planes through the marrow: a shared Voronoi "adipocytes in section" base, plus
  // trabecular profiles painted exactly where the 3D trabeculae cross each plane.
  const base = document.createElement('canvas');
  base.width = base.height = 384;
  const bctx = base.getContext('2d');
  const fatPts = voronoiCanvas(bctx, 384, 384, { cells: 95, seed: 12, border: 0.06, light: '#f4e4aa', dark: '#dcb79c' });
  const rv = rng(13);
  for (const [px, py] of fatPts) if (rv() < 0.12) { bctx.fillStyle = '#a8434c'; bctx.beginPath(); bctx.arc(px + rv.range(-10, 10), py + rv.range(-10, 10), 2.2, 0, TAU); bctx.fill(); }
  const SEP = 0.45;
  const sectionTex = (toPlane, toUV, scaleUV) => canvasTexture(512, 512, (ctx, w, h) => {
    ctx.drawImage(base, 0, 0, w / 2, h / 2); ctx.drawImage(base, w / 2, 0, w / 2, h / 2);
    ctx.drawImage(base, 0, h / 2, w / 2, h / 2); ctx.drawImage(base, w / 2, h / 2, w / 2, h / 2);
    const blobsAt = [];
    for (const [a, b, rr] of rods) {
      const da = toPlane(a), db = toPlane(b);
      if (da * db > 0) continue;
      const t = da / (da - db);
      blobsAt.push([a.clone().lerp(b, t), rr * 0.95]);
    }
    for (const nd of nodes) { const d = toPlane(nd.p); if (Math.abs(d) < nd.r) blobsAt.push([nd.p.clone().addScaledVector(new THREE.Vector3(), 0), Math.sqrt(nd.r * nd.r - d * d)]); }
    for (const [p, rad] of blobsAt) {
      const [u, v] = toUV(p);
      if (u < -0.05 || u > 1.05 || v < -0.05 || v > 1.05) continue;
      const [sx, sy] = scaleUV(p);
      ctx.fillStyle = '#d6a197';
      ctx.beginPath(); ctx.ellipse(u * w, (1 - v) * h, rad * sx * w * 1.12, rad * sy * h * 1.12, 0, 0, TAU); ctx.fill();
      ctx.fillStyle = '#efe3c8';
      ctx.beginPath(); ctx.ellipse(u * w, (1 - v) * h, rad * sx * w, rad * sy * h, 0, 0, TAU); ctx.fill();
    }
  }, { repeat: [1, 1], wrap: false });
  const nA_s = new THREE.Vector3(-Math.cos(TA), 0, Math.sin(TA));
  const radOf = (p) => Math.hypot(p.x, p.z);
  const topTex = sectionTex((p) => p.y - (H - SEP), (p) => [(Math.atan2(p.x, p.z) - TA) / (TB - TA), (radOf(p) - R_MED) / (R_ENDO - R_MED)], (p) => [1 / ((TB - TA) * radOf(p)), 1 / (R_ENDO - R_MED)]);
  const sideTex = (n) => sectionTex((p) => p.dot(n) + SEP, (p) => [(radOf(p) - R_MED) / (R_ENDO - R_MED), p.y / (H - 0.35)], () => [1 / (R_ENDO - R_MED), 1 / (H - 0.35)]);
  const sectionMat = (map) => tissue({ color: 0xffffff, map, roughness: 0.5, freq: 0.8, colorVar: 0.04, cavity: 0 });
  // top cap UVs run u = θ-fraction × (tl/τ); undo that so one texture spans the sector
  topTex.repeat.set(TAU / (TB - TA), 1);
  const septaTop = new THREE.Mesh(sectorFace(R_MED, R_ENDO, H - 0.7, H - SEP, TA, TB, 40, [false, true]), sectionMat(topTex));
  const septaSides = [];
  for (const [th, n] of [[TB, nB], [TA, nA_s]]) {
    const g = [];
    for (const flip of [false, true]) g.push(gridSurface(1, 1, (u, v, out) => out.copy(P(R_MED + u * (R_ENDO - R_MED), th, v * (H - 0.35))).addScaledVector(n, -SEP), { flip }));
    septaSides.push(new THREE.Mesh(merge(g), sectionMat(sideTex(n))));
  }

  // nutrient artery & vein: through the cortex obliquely, then branching in the marrow
  const nA = [P(278, -0.115, 6), P(R_PERI_OUT, -0.11, 9), P(R_OCL, -0.1, 16), P(R_OST_IN, -0.09, 24), P(R_ENDO, -0.08, 29), P(160, -0.07, 32)];
  const nV = nA.map((p) => p.clone().add(new THREE.Vector3(-3.2, 0.8, 0)));
  const nutA = [taperTube(curve(nA), { segments: 60, radial: 14, radius: 2.1 })];
  const nutV = [taperTube(curve(nV), { segments: 60, radial: 14, radius: 2.6 })];
  const branch = (from, dirY, seed, list, rad) => {
    const rr = rng(seed);
    const pts = [from];
    let p = from.clone();
    for (let i = 0; i < 5; i++) { p = p.clone().add(new THREE.Vector3(rr.range(-3, 3), dirY * 6, rr.range(-3, 3))); p.y = Math.max(2, Math.min(H - 2, p.y)); pts.push(p); }
    list.push(taperTube(curve(pts), { segments: 40, radial: 10, radius: (t) => rad * (1 - 0.45 * t) }));
  };
  branch(nA[5], 1, 1, nutA, 1.5); branch(nA[5], -1, 2, nutA, 1.5);
  branch(nV[5], 1, 3, nutV, 1.9); branch(nV[5], -1, 4, nutV, 1.9);
  const marrow = new THREE.Group();
  marrow.add(marrowCells, septaTop, ...septaSides);
  const nutrient = new THREE.Group();
  nutrient.add(new THREE.Mesh(merge(nutA), artMat.clone()), new THREE.Mesh(merge(nutV), veinMat.clone()));

  group.add(matrix, ocl, icl, osteons, cement, inter, ocytes, canal, volk, periFib, periCam, sharpey, periVessels, endost, trab, marrow, nutrient);
  // centre the model around the origin for orbiting
  group.position.set(0, -H / 2, -222);
  group.updateMatrixWorld(true);
  const nA_ = new THREE.Vector3(-Math.cos(TA), 0, Math.sin(TA));
  const clipAt = (d) => [
    new THREE.Plane(new THREE.Vector3(0, -1, 0), H - d), new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),
    new THREE.Plane(nB.clone().negate(), -d), new THREE.Plane(nA_.clone().negate(), -d),
  ].map((pl) => pl.applyMatrix4(group.matrixWorld));
  fatMat.clippingPlanes = clipAt(1.0);
  trabMat.clippingPlanes = clipAt(0.9);

  const cutaway = {
    label: 'Os transparent',
    initial: false,
    set(on) {
      for (const m of [...transparentable, ...teleMats, fibMat, camMat, endoMat]) {
        m.transparent = on; m.opacity = on ? 0.22 : 1; m.depthWrite = !on; m.needsUpdate = true;
      }
      for (const m of [ocyMat]) { m.transparent = on; m.opacity = on ? 0.4 : 1; m.needsUpdate = true; }
    },
  };

  const C = 'Os compact', PER = 'Periost', IN = 'Spre cavitatea medulară';
  const parts = [
    part('corticala', 'Os compact (corticală)', 'Substantia compacta', 'Stratul dens al diafizei, format din osteoni strâns alipiți, lamele interstițiale și lamele circumferențiale. Matricea conține colagen de tip I mineralizat cu hidroxiapatită: colagenul dă elasticitate, mineralul dă duritate.', matrix, { group: C }),
    part('osteon', 'Osteon (sistem Havers)', 'Osteonum', 'Unitatea structurală a osului compact: 4–20 de lamele concentrice în jurul unui canal central, orientate paralel cu axul osului, cu diametrul total de aproximativ 200 µm. Fibrele de colagen își schimbă direcția de la o lamelă la alta (vezi osteonul scos în relief), ceea ce crește rezistența la torsiune.', osteons, { group: C, color: '#eee3ca' }),
    part('canal-havers', 'Canal Havers și conținutul său', 'Canalis centralis', 'Canalul central al osteonului, de circa 50 µm, cu un vas mic arterial, unul venos și fibre nervoase, căptușit de endost. De aici nutrienții ajung la osteocite prin canalicule.', canal, { group: C, color: '#b8303a' }),
    part('volkmann', 'Canale Volkmann', 'Canales perforantes', 'Canale transversale sau oblice care leagă canalele Havers între ele și cu periostul și cavitatea medulară. Nu sunt înconjurate de lamele concentrice. Pe fața de secțiune se văd ca șanțuri deschise; restul rețelei apare cu „Os transparent”.', volk, { group: C, color: '#9c6a62' }),
    part('osteocite', 'Osteocite în lacune', 'Osteocyti in lacunis', 'Celule osoase mature închise în lacune mici, între lamele. Prelungirile lor străbat canaliculele și se leagă prin joncțiuni gap de celulele vecine, formând o rețea care sesizează solicitările mecanice și întreține matricea.', ocytes, { group: C, color: '#5b3f6e' }),
    part('cement', 'Linie de cement', 'Linea cementalis', 'Limită subțire, săracă în colagen, în jurul fiecărui osteon. Marchează locul în care resorbția osteoclastică s-a oprit înainte de construirea osteonului nou.', cement, { group: C }),
    part('interstitiale', 'Lamele interstițiale', 'Lamellae interstitiales', 'Fragmente din osteoni mai vechi, rămase între osteonii actuali în urma remodelării. Nu au canal central propriu.', inter, { group: C, color: '#d9c7a6' }),
    part('circ-ext', 'Lamele circumferențiale externe', 'Lamellae circumferentiales externae', 'Câteva lamele care înconjoară diafiza imediat sub periost, paralele cu suprafața. În ele se ancorează fibrele Sharpey.', ocl, { group: C, color: '#eee3ca' }),
    part('circ-int', 'Lamele circumferențiale interne', 'Lamellae circumferentiales internae', 'Lamele concentrice la fața internă a corticalei, spre cavitatea medulară, de obicei mai puțin regulate decât cele externe.', icl, { group: C, color: '#eee3ca' }),
    part('periost-fibros', 'Periost: stratul fibros', 'Periosteum, stratum fibrosum', 'Teaca externă de țesut conjunctiv dens care acoperă osul, cu excepția suprafețelor articulare. Este bogat vascularizat și inervat și primește inserția tendoanelor și ligamentelor. Sus, periostul este ridicat ca un lambou.', periFib, { group: PER, color: '#d9c2b6' }),
    part('periost-osteogen', 'Periost: stratul osteogen', 'Periosteum, stratum osteogenicum', 'Stratul intern, celular, cu celule osteoprogenitoare și osteoblaste. Asigură creșterea în grosime a osului și formarea calusului după fractură.', periCam, { group: PER }),
    part('sharpey', 'Fibre Sharpey', 'Fibrae perforantes', 'Fascicule de colagen care pornesc din periost și pătrund în lamelele circumferențiale externe, ancorând ferm periostul de os. Se văd sub lamboul de periost ridicat.', sharpey, { group: PER, color: '#f6eee2' }),
    part('vase-periost', 'Vase periostale', 'Vasa periostea', 'Arteriole și venule de pe suprafața osului; ramurile lor intră prin canalele Volkmann și irigă treimea externă a corticalei.', periVessels, { group: PER, color: '#b8303a' }),
    part('endost', 'Endost', 'Endosteum', 'Strat subțire de celule osteoprogenitoare, osteoblaste și osteoclaste care tapetează cavitatea medulară, trabeculele și canalele osului. Participă la remodelarea continuă a osului.', endost, { group: IN }),
    part('trabecule', 'Os spongios (trabecule)', 'Substantia spongiosa', 'Rețea de trabecule osoase orientate după liniile de solicitare, fără osteoni tipici, hrănite prin difuziune din măduvă. Este abundent în epifize; în diafiză apare doar ca o bandă îngustă spre cavitatea medulară. Grosimea trabeculelor este redusă aici, schematic; ascunde măduva galbenă ca să vezi rețeaua în trei dimensiuni.', trab, { group: IN, color: '#e8d6bc' }),
    part('maduva', 'Măduvă galbenă', 'Medulla ossium flava', 'Țesut adipos care umple cavitatea medulară a diafizelor la adult. Adipocitele au 50–100 µm. Poate redeveni măduvă roșie hematopoietică dacă organismul are nevoie de mai multe celule sanguine.', marrow, { group: IN, color: '#f2cf62' }),
    part('nutritive', 'Artera și vena nutritivă', 'Arteria et vena nutricia', 'Pătrund oblic prin gaura și canalul nutritiv și se împart în cavitatea medulară în ramuri ascendente și descendente. Irigă măduva și cele două treimi interne ale corticalei.', nutrient, { group: IN, color: '#b8303a' }),
  ];

  return {
    group,
    parts,
    cutaway,
    scale: 'bloc ≈ 1,6 × 1,1 × 0,6 mm · osteon ≈ 200 µm',
    minDistance: 6,
    views: [
      { label: 'Ansamblu', position: [205, 120, 150], target: [-4, -6, -10] },
      { label: 'Osteon', position: [22, 52, 40], target: [-6, 32, -4] },
      { label: 'Periost', position: [55, 40, 105], target: [2, 16, 42] },
      { label: 'Măduvă', position: [-70, 70, -175], target: [0, -4, -60] },
    ],
    labels: [
      { text: 'Periost', position: [-52, 31, 37], views: [0] },
      { text: 'Os compact', position: [-44, 31, -4], views: [0] },
      { text: 'Os spongios', position: [-34, 31, -52], views: [0] },
      { text: 'Măduvă galbenă', position: [-26, 31, -95], views: [0] },
    ],
  };
}
