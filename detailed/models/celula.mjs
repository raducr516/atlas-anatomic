// Celula eucariotă animală: model tridimensional arhitectural cu secțiune în octant (plasmalemă cu dublu strat
// lipidic, microvili apicali, nucleu cu înveliș dublu, pori nucleari, cromatină și nucleol, RER cu ribozomi,
// REN tubular, aparat Golgi polarizat cu vezicule, mitocondrii secționate cu criste, lizozomi, peroxizomi,
// centrozom cu centrioli în triplete și citoschelet). Unități: 1 = 1 µm (diametru celular ≈ 20 µm).
import {
  TAU, rng, tissue, canvasTexture, gridSurface, taperTube, curve,
  icosphere, blob, fbm3, instanced, part, merge, placed, alignY,
} from './lib.mjs';

const R_CELL = 10.0;
const CELL_SCALE = [1.03, 0.98, 1.02];
const MEM_THICK = 0.28;
const NUC_C = [-1.15, -0.35, -1.15];
const R_NUC = 3.46;

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(73);

  /* ── Funcții de formă organică a celulei și nucleului ──── */
  function sphDir(phi, th, out = new THREE.Vector3()) {
    const cp = Math.cos(phi);
    return out.set(cp * Math.sin(th), Math.sin(phi), cp * Math.cos(th));
  }

  function cellROut(phi, th) {
    const cp = Math.cos(phi);
    const nx = cp * Math.sin(th), ny = Math.sin(phi), nz = cp * Math.cos(th);
    const n = fbm3(nx * 2.1 + 3.1, ny * 2.1 + 1.7, nz * 2.1 + 5.3, 12) - 0.5;
    return R_CELL * (1 + 0.055 * n);
  }

  function cellPoint(phi, th, radDelta, out) {
    const rr = Math.max(0.01, cellROut(phi, th) + radDelta);
    const cp = Math.cos(phi);
    out.set(
      rr * cp * Math.sin(th) * CELL_SCALE[0],
      rr * Math.sin(phi) * CELL_SCALE[1],
      rr * cp * Math.cos(th) * CELL_SCALE[2],
    );
    return out;
  }

  function nucROut(phi, th) {
    const cp = Math.cos(phi);
    const nx = cp * Math.sin(th), ny = Math.sin(phi), nz = cp * Math.cos(th);
    const n = fbm3(nx * 2.4, ny * 2.4, nz * 2.4, 31) - 0.5;
    return R_NUC * (1 + 0.035 * n);
  }

  function nucPoint(phi, th, radDelta, out) {
    const rr = Math.max(0.01, nucROut(phi, th) + radDelta);
    const cp = Math.cos(phi);
    out.set(
      NUC_C[0] + rr * cp * Math.sin(th),
      NUC_C[1] + rr * Math.sin(phi),
      NUC_C[2] + rr * cp * Math.cos(th),
    );
    return out;
  }

  /**
   * Construiește o coajă sferică/ovoidă de 7/8 (eliminând octantul +X, +Y, +Z: phi ∈ [0, π/2], th ∈ [0, π/2])
   * cu 3 muchii de secțiune solide între deltaIn și deltaOut.
   * Grupuri de materiale: 0 = fața externă, 1 = fața internă, 2 = muchiile de secțiune (dublu strat lipidic).
   */
  function buildOctantShell(pointFn, deltaIn, deltaOut, { segTh = 72, segPhi = 36, segRim = 3 } = {}) {
    const HPI = Math.PI / 2;
    const geoms = [];
    const groups = [];

    // Emisfera inferioară completă: phi ∈ [-π/2, 0], th ∈ [0, 2π]
    geoms.push(gridSurface(segTh, Math.round(segPhi * 0.5), (u, v, p) => {
      pointFn(-HPI + v * HPI, u * TAU, deltaOut, p);
    }, { uv: (u, v) => [u * 4, v * 2] }));
    groups.push(0);

    geoms.push(gridSurface(segTh, Math.round(segPhi * 0.5), (u, v, p) => {
      pointFn(-HPI + v * HPI, u * TAU, deltaIn, p);
    }, { flip: true, uv: (u, v) => [u * 4, v * 2] }));
    groups.push(1);

    // Cele 3 sferturi intacte ale emisferei superioare: phi ∈ [0, π/2], th ∈ [π/2, 2π]
    const segTh3 = Math.round(segTh * 0.75);
    const spanTh = TAU - HPI;
    geoms.push(gridSurface(segTh3, Math.round(segPhi * 0.5), (u, v, p) => {
      pointFn(v * HPI, HPI + u * spanTh, deltaOut, p);
    }, { uv: (u, v) => [u * 3, 2 + v * 2] }));
    groups.push(0);

    geoms.push(gridSurface(segTh3, Math.round(segPhi * 0.5), (u, v, p) => {
      pointFn(v * HPI, HPI + u * spanTh, deltaIn, p);
    }, { flip: true, uv: (u, v) => [u * 3, 2 + v * 2] }));
    groups.push(1);

    const segQ = Math.round(segTh * 0.25);
    // 1. Muchia orizontală de secțiune la phi = 0, th ∈ [0, π/2] (normala +Y)
    geoms.push(gridSurface(segQ, segRim, (u, v, p) => {
      pointFn(0, u * HPI, deltaIn + (deltaOut - deltaIn) * v, p);
    }, { flip: true, uv: (u, v) => [u * 4, v] }));
    groups.push(2);

    // 2. Muchia verticală la th = 0 (x = 0, z > 0, y > 0), phi ∈ [0, π/2] (normala +X)
    geoms.push(gridSurface(segQ, segRim, (u, v, p) => {
      pointFn(u * HPI, 0, deltaIn + (deltaOut - deltaIn) * v, p);
    }, { flip: false, uv: (u, v) => [u * 4, v] }));
    groups.push(2);

    // 3. Muchia verticală la th = π/2 (z = 0, x > 0, y > 0), phi ∈ [0, π/2] (normala +Z)
    geoms.push(gridSurface(segQ, segRim, (u, v, p) => {
      pointFn(u * HPI, HPI, deltaIn + (deltaOut - deltaIn) * v, p);
    }, { flip: true, uv: (u, v) => [u * 4, v] }));
    groups.push(2);

    return merge(geoms, groups);
  }

  /**
   * Construiește un volum solid de 7/8 (de la centru la deltaOut), cu 3 fețe plane de secțiune în octantul deschis.
   * Grupuri: 0 = suprafața curbă externă, 1 = cele 3 fețe plane interioare de secțiune.
   */
  function buildOctantVolume(pointFn, centerArr, deltaOut, { segTh = 64, segPhi = 32 } = {}) {
    const HPI = Math.PI / 2;
    const geoms = [];
    const groups = [];
    const C = new THREE.Vector3(...centerArr);
    const rimP = new THREE.Vector3();

    geoms.push(gridSurface(segTh, Math.round(segPhi * 0.5), (u, v, p) => {
      pointFn(-HPI + v * HPI, u * TAU, deltaOut, p);
    }));
    groups.push(0);

    geoms.push(gridSurface(Math.round(segTh * 0.75), Math.round(segPhi * 0.5), (u, v, p) => {
      pointFn(v * HPI, HPI + u * (TAU - HPI), deltaOut, p);
    }));
    groups.push(0);

    const segQ = Math.round(segTh * 0.25);
    // Planul orizontal phi = 0 (normala +Y)
    geoms.push(gridSurface(segQ, 12, (u, v, p) => {
      pointFn(0, u * HPI, deltaOut, rimP);
      p.lerpVectors(C, rimP, v);
    }, { flip: true, uv: (u, v) => [0.5 + 0.48 * v * Math.sin(u * HPI), 0.5 + 0.48 * v * Math.cos(u * HPI)] }));
    groups.push(1);

    // Planul vertical th = 0 (normala +X)
    geoms.push(gridSurface(segQ, 12, (u, v, p) => {
      pointFn(u * HPI, 0, deltaOut, rimP);
      p.lerpVectors(C, rimP, v);
    }, { flip: false, uv: (u, v) => [0.5 + 0.48 * v * Math.cos(u * HPI), 0.5 + 0.48 * v * Math.sin(u * HPI)] }));
    groups.push(1);

    // Planul vertical th = π/2 (normala +Z)
    geoms.push(gridSurface(segQ, 12, (u, v, p) => {
      pointFn(u * HPI, HPI, deltaOut, rimP);
      p.lerpVectors(C, rimP, v);
    }, { flip: true, uv: (u, v) => [0.5 + 0.48 * v * Math.cos(u * HPI), 0.5 + 0.48 * v * Math.sin(u * HPI)] }));
    groups.push(1);

    return merge(geoms, groups);
  }

  /* ── Texturi procedurale ───────────────────────────────── */
  // Dublu strat fosfolipidic văzut pe muchia tăiată a plasmalemei (v ∈ [0,1]: foița internă -> miez hidrofob -> foița externă)
  const bilayerRimMap = canvasTexture(128, 64, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0.00, '#9c4e56');
    g.addColorStop(0.22, '#c86c6e');
    g.addColorStop(0.36, '#f6e2be');
    g.addColorStop(0.50, '#fbf0d8');
    g.addColorStop(0.64, '#f6e2be');
    g.addColorStop(0.78, '#c86c6e');
    g.addColorStop(1.00, '#9c4e56');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    // fine striații transversale ale cozilor de acizi grași
    ctx.strokeStyle = 'rgba(170,115,85,0.22)';
    ctx.lineWidth = 1.2;
    for (let x = 2; x < w; x += 4) {
      ctx.beginPath();
      ctx.moveTo(x, h * 0.2);
      ctx.lineTo(x, h * 0.8);
      ctx.stroke();
    }
  }, { repeat: [1, 1] });
  bilayerRimMap.wrapT = THREE.ClampToEdgeWrapping;

  // Textură de cromatină pe fețele de secțiune ale nucleului (eucromatină deschisă + heterocromatină periferică și cariosomi)
  const chromatinSecMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#c8b4dc';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(88);
    // nori fini de eucromatină
    for (let i = 0; i < 90; i++) {
      const x = rr() * w, y = rr() * h, rad = rr.range(10, 28);
      const gr = ctx.createRadialGradient(x, y, 1, x, y, rad);
      gr.addColorStop(0, rr() < 0.5 ? 'rgba(238,228,248,0.55)' : 'rgba(142,108,182,0.42)');
      gr.addColorStop(1, 'rgba(200,180,220,0)');
      ctx.fillStyle = gr;
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, TAU);
      ctx.fill();
    }
    // grămezi de heterocromatină condensată (cariosomi + inel periferic lângă lamina nucleară)
    for (let i = 0; i < 55; i++) {
      const a = rr() * TAU;
      const dist = rr() < 0.68 ? rr.range(0.39, 0.47) * w : rr.range(0.08, 0.34) * w;
      const x = w * 0.5 + Math.cos(a) * dist;
      const y = h * 0.5 + Math.sin(a) * dist;
      ctx.fillStyle = 'rgba(72,44,116,0.68)';
      ctx.beginPath();
      ctx.ellipse(x, y, rr.range(5, 13), rr.range(4, 9), a + Math.PI / 2, 0, TAU);
      ctx.fill();
    }
  }, { repeat: [1, 1], wrap: false });

  /* ── 1. MEMBRANĂ CELULARĂ (PLASMALEMĂ) ȘI MICROVILI ────── */
  const plasmaOuterMat = tissue({
    color: 0xe8a598, roughness: 0.38, physical: true, sheen: 0.55, sheenColor: 0xffe8e0,
    clearcoat: 0.35, clearcoatRoughness: 0.32, freq: 0.55, colorVar: 0.08, cavity: 0.14, bump: 0.08, bumpFreq: 1.8,
  });
  const plasmaInnerMat = tissue({
    color: 0xd99288, roughness: 0.52, physical: true, sheen: 0.35, sheenColor: 0xffdcd2,
    freq: 0.7, colorVar: 0.08, cavity: 0.16,
  });
  const plasmaRimMat = tissue({
    color: 0xffffff, map: bilayerRimMap, roughness: 0.42, freq: 1.2, colorVar: 0.04, cavity: 0.04,
  });
  const plasmaClosedMat = tissue({
    color: 0xebb0a4, roughness: 0.28, physical: true, sheen: 0.65, sheenColor: 0xfff0ea,
    clearcoat: 0.45, fresnel: [0.15, 0.72], fresnelPower: 1.9, freq: 0.5, colorVar: 0.06, cavity: 0.04,
  });

  const plasmaCutGeo = buildOctantShell(cellPoint, -MEM_THICK, 0, { segTh: 80, segPhi: 40, segRim: 4 });
  const plasmaFullGeo = gridSurface(80, 40, (u, v, p) => {
    cellPoint(-Math.PI / 2 + v * Math.PI, u * TAU, 0, p);
  });

  const plasmaCutMesh = new THREE.Mesh(plasmaCutGeo, [plasmaOuterMat, plasmaInnerMat, plasmaRimMat]);
  const plasmaFullMesh = new THREE.Mesh(plasmaFullGeo, plasmaClosedMat);
  plasmaFullMesh.visible = false;
  plasmaFullMesh.renderOrder = 5;
  const plasmalemaGroup = new THREE.Group();
  plasmalemaGroup.add(plasmaCutMesh, plasmaFullMesh);
  group.add(plasmalemaGroup);

  // MICROVILI APICALI (platou striat la polul superior phi ∈ [0.92, 1.48])
  const villusUnit = merge([
    placed(new THREE.CylinderGeometry(0.135, 0.15, 1.0, 9, 1, true), { position: [0, 0.5, 0] }),
    placed(icosphere(1, 0.135), { position: [0, 1.0, 0] }),
  ]);
  const villiOpenItems = [];
  const villiClosedExtraItems = [];
  const tmpP = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  for (let ring = 0; ring < 5; ring++) {
    const phi = 0.94 + ring * 0.125;
    const count = Math.max(8, Math.round(34 * Math.cos(phi)));
    for (let k = 0; k < count; k++) {
      const th = (k / count) * TAU + ring * 0.27 + r.range(-0.04, 0.04);
      const thNorm = ((th % TAU) + TAU) % TAU;
      cellPoint(phi, thNorm, -0.04, tmpP);
      sphDir(phi, thNorm, tmpN).add(new THREE.Vector3(r.range(-0.08, 0.08), 0.25, r.range(-0.08, 0.08))).normalize();
      const item = {
        position: tmpP.clone(),
        quaternion: alignY(tmpN),
        scale: [1, r.range(1.38, 1.85), 1],
      };
      if (thNorm > 0.06 && thNorm < Math.PI / 2 - 0.06) villiClosedExtraItems.push(item);
      else villiOpenItems.push(item);
    }
  }
  const villiMat = tissue({
    color: 0xecb2a4, roughness: 0.4, physical: true, sheen: 0.55, sheenColor: 0xfff0e8,
    clearcoat: 0.3, freq: 1.8, colorVar: 0.08, cavity: 0.12,
  });
  const villiOpenMesh = instanced(villusUnit, villiMat, villiOpenItems);
  const villiExtraMesh = instanced(villusUnit, villiMat, villiClosedExtraItems);
  villiExtraMesh.visible = false;
  const microviliGroup = new THREE.Group();
  microviliGroup.add(villiOpenMesh, villiExtraMesh);
  group.add(microviliGroup);

  /* ── 2. CITOPLASMĂ / CITOSOL (volum translucid cu envelope: true) ── */
  const cytoMat = tissue({
    color: 0xf4dec4, roughness: 0.22, fresnel: [0.03, 0.14], fresnelPower: 1.7,
    freq: 0.4, colorVar: 0.04, cavity: 0,
  });
  const cytoPlaneMat = tissue({
    color: 0xf5e2cc, roughness: 0.35, transparent: true, opacity: 0.09, depthWrite: false,
    freq: 0.5, colorVar: 0.04, cavity: 0,
  });
  const cytoCutMesh = new THREE.Mesh(
    buildOctantVolume(cellPoint, [0, 0, 0], -MEM_THICK - 0.03, { segTh: 60, segPhi: 30 }),
    [cytoMat, cytoPlaneMat],
  );
  const cytoFullMesh = new THREE.Mesh(gridSurface(60, 30, (u, v, p) => {
    cellPoint(-Math.PI / 2 + v * Math.PI, u * TAU, -MEM_THICK - 0.03, p);
  }), cytoMat);
  cytoFullMesh.visible = false;
  cytoCutMesh.renderOrder = 4;
  cytoFullMesh.renderOrder = 4;
  const citoplasmaGroup = new THREE.Group();
  citoplasmaGroup.add(cytoCutMesh, cytoFullMesh);
  group.add(citoplasmaGroup);

  /* ── 3. NUCLEU: ÎNVELIȘ NUCLEAR DUBLU, PORI, CROMATINĂ ȘI NUCLEOL ── */
  const nucOuterMemMat = tissue({
    color: 0x6f5ba8, roughness: 0.44, physical: true, sheen: 0.45, sheenColor: 0xdcd2ff,
    clearcoat: 0.3, freq: 1.1, colorVar: 0.1, cavity: 0.18, bump: 0.05, bumpFreq: 2.5,
  });
  const nucInnerMemMat = tissue({
    color: 0x8976be, roughness: 0.5, freq: 1.3, colorVar: 0.09, cavity: 0.16,
  });
  const nucRimMat = tissue({
    color: 0xcabce8, roughness: 0.45, freq: 2.0, colorVar: 0.08, cavity: 0.1,
  });

  // Membrana nucleară externă (0 .. -0.11) + spațiu perinuclear + membrana nucleară internă și lamina (-0.19 .. -0.30)
  const nucOuterShell = buildOctantShell(nucPoint, -0.11, 0, { segTh: 64, segPhi: 32, segRim: 2 });
  const nucInnerShell = buildOctantShell(nucPoint, -0.30, -0.19, { segTh: 60, segPhi: 30, segRim: 2 });
  const nucleuGroup = new THREE.Group();
  nucleuGroup.add(
    new THREE.Mesh(nucOuterShell, [nucOuterMemMat, nucInnerMemMat, nucRimMat]),
    new THREE.Mesh(nucInnerShell, [nucInnerMemMat, nucInnerMemMat, nucRimMat]),
  );
  group.add(nucleuGroup);

  // PORI NUCLEARI: rozete octogonale distribuite Fibonacci pe suprafața 7/8 a anvelopei nucleare
  const poreRing = new THREE.TorusGeometry(0.145, 0.048, 7, 8);
  poreRing.rotateX(Math.PI / 2);
  const poreUnit = merge([
    poreRing,
    placed(icosphere(1, 0.058), { position: [0, -0.02, 0] }),
  ]);
  const poreItems = [];
  const nCandPores = 105;
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < nCandPores; i++) {
    const y = 1 - (i / (nCandPores - 1)) * 2;
    const phi = Math.asin(THREE.MathUtils.clamp(y, -0.98, 0.98));
    const th = ((i * golden) % TAU + TAU) % TAU;
    if (phi > -0.08 && th < Math.PI / 2 + 0.08) continue;
    if (phi > -0.08 && th > TAU - 0.08) continue;
    nucPoint(phi, th, 0.01, tmpP);
    sphDir(phi, th, tmpN);
    poreItems.push({
      position: tmpP.clone(),
      quaternion: alignY(tmpN),
      scale: 1,
    });
  }
  const poreMat = tissue({
    color: 0xd8c6f0, roughness: 0.36, physical: true, clearcoat: 0.4,
    freq: 3.0, colorVar: 0.08, cavity: 0.2,
  });
  const poriMesh = instanced(poreUnit, poreMat, poreItems);
  group.add(poriMesh);

  // CROMATINĂ ȘI NUCLEOPLASMĂ (volum 7/8 + bucle 3D de heterocromatină/eucromatină în octantul nuclear deschis)
  const chromOuterMat = tissue({ color: 0x7b63ad, roughness: 0.62, freq: 1.8, colorVar: 0.14, cavity: 0.22 });
  const chromCutMat = tissue({
    color: 0xffffff, map: chromatinSecMap, bumpMap: chromatinSecMap, bumpScale: 0.18,
    roughness: 0.58, freq: 1.5, colorVar: 0.06, cavity: 0.08,
  });
  const chromVolMesh = new THREE.Mesh(
    buildOctantVolume(nucPoint, NUC_C, -0.32, { segTh: 56, segPhi: 28 }),
    [chromOuterMat, chromCutMat],
  );
  // Cordoane fine de cromatină condensată în jurul nucleolului și pe fețele deschise
  const chromFiberGeoms = [];
  for (let k = 0; k < 12; k++) {
    const pts = [];
    const a0 = (k / 12) * Math.PI * 0.5;
    const p0 = (k % 3) * 0.35 + 0.08;
    for (let s = 0; s <= 5; s++) {
      const t = s / 5;
      const rad = 0.55 + t * 2.15;
      const th = a0 + 0.22 * Math.sin(s * 1.7 + k);
      const phi = p0 + 0.18 * Math.cos(s * 1.5 + k);
      const cp = Math.cos(phi);
      pts.push([
        NUC_C[0] + rad * cp * Math.sin(th),
        NUC_C[1] + rad * Math.sin(phi),
        NUC_C[2] + rad * cp * Math.cos(th),
      ]);
    }
    chromFiberGeoms.push(taperTube(curve(pts), { segments: 18, radial: 6, radius: 0.065 }));
  }
  const chromFiberMat = tissue({ color: 0x56398c, roughness: 0.52, freq: 3.0, colorVar: 0.15, cavity: 0.25 });
  const cromatinaGroup = new THREE.Group();
  cromatinaGroup.add(chromVolMesh, new THREE.Mesh(merge(chromFiberGeoms), chromFiberMat));
  group.add(cromatinaGroup);

  // NUCLEOL (corp sferic dens în octantul nuclear deschis: pars fibrosa + pars granulosa)
  const nucleolPos = [NUC_C[0] + 0.72, NUC_C[1] + 0.68, NUC_C[2] + 0.72];
  const nucleolGeo = placed(blob({ radius: 0.98, amp: 0.09, freq: 2.6, seed: 91, detail: 3 }), {
    position: nucleolPos,
  });
  const nucleolMat = tissue({
    color: 0x3b1f6b, roughness: 0.42, physical: true, sheen: 0.45, sheenColor: 0xb896ff,
    clearcoat: 0.35, freq: 2.8, colorVar: 0.16, cavity: 0.32, bump: 0.14, bumpFreq: 4.0,
  });
  const nucleolMesh = new THREE.Mesh(nucleolGeo, nucleolMat);
  group.add(nucleolMesh);

  /* ── 4. RETICUL ENDOPLASMATIC RUGOS (RER) ȘI RIBOZOMI ──── */
  // Cisterne curbe concentrice aplatizate în jurul nucleului, cu margini rotunjite și punți intercisternale
  function buildCurvedCisterna(rMid, halfThick, th0, th1, phi0, phi1, seedC) {
    const segU = 34, segV = 18;
    const gs = [];
    const warp = (th, phi) => 0.12 * (fbm3(Math.cos(th) * 2, phi * 2, Math.sin(th) * 2, seedC) - 0.5);
    const pt = (th, phi, dr, out) => {
      const rr = rMid + dr + warp(th, phi);
      const cp = Math.cos(phi);
      out.set(NUC_C[0] + rr * cp * Math.sin(th), NUC_C[1] + rr * Math.sin(phi), NUC_C[2] + rr * cp * Math.cos(th));
    };
    // Fața externă (citolică) și fața internă (spre nucleu)
    gs.push(gridSurface(segU, segV, (u, v, p) => pt(th0 + u * (th1 - th0), phi0 + v * (phi1 - phi0), halfThick, p)));
    gs.push(gridSurface(segU, segV, (u, v, p) => pt(th0 + u * (th1 - th0), phi0 + v * (phi1 - phi0), -halfThick, p), { flip: true }));
    // Bordură rotunjită închisă de jur împrejurul cisternei (ca lumenul îngust să fie sigilat curat)
    const rim = (fnThPhi, steps, flip) => gridSurface(steps, 4, (u, v, p) => {
      const [th, phi] = fnThPhi(u);
      const a = v * Math.PI;
      const bulge = Math.sin(a) * 0.04;
      pt(th, phi + bulge * 0.15, -halfThick * Math.cos(a), p);
    }, { flip });
    gs.push(rim((u) => [th0 + u * (th1 - th0), phi0], segU, true));
    gs.push(rim((u) => [th0 + u * (th1 - th0), phi1], segU, false));
    gs.push(rim((u) => [th0, phi0 + u * (phi1 - phi0)], segV, false));
    gs.push(rim((u) => [th1, phi0 + u * (phi1 - phi0)], segV, true));
    return merge(gs);
  }

  const rerGeoms = [];
  const riboItems = [];
  const rerRadii = [3.95, 4.52, 5.08, 5.64];
  // Două mari pachete concentrice de cisterne RER în jurul nucleului (stânga-față și spate-dreapta-jos)
  const rerSectors = [
    { th0: 1.72, th1: 3.62, phi0: -0.52, phi1: 0.46 },
    { th0: 3.92, th1: 5.98, phi0: -0.56, phi1: 0.42 },
  ];

  rerRadii.forEach((rad, idx) => {
    const shrink = idx * 0.06;
    rerSectors.forEach((sec, sIdx) => {
      const thA = sec.th0 + shrink, thB = sec.th1 - shrink;
      const phA = sec.phi0 + shrink * 0.5, phB = sec.phi1 - shrink * 0.5;
      rerGeoms.push(buildCurvedCisterna(rad, 0.115, thA, thB, phA, phB, 100 + idx * 7 + sIdx));

      // Presărăm ribozomi pe ambele fețe citosolice ale cisternei
      const nRibo = 56 - idx * 5;
      for (let k = 0; k < nRibo; k++) {
        const th = r.range(thA + 0.06, thB - 0.06);
        const phi = r.range(phA + 0.05, phB - 0.05);
        const side = k % 2 === 0 ? 0.145 : -0.145;
        const rr = rad + side;
        const cp = Math.cos(phi);
        const pos = new THREE.Vector3(
          NUC_C[0] + rr * cp * Math.sin(th),
          NUC_C[1] + rr * Math.sin(phi),
          NUC_C[2] + rr * cp * Math.cos(th),
        );
        if (pos.x > -0.1 && pos.y > -0.1 && pos.z > -0.1) continue;
        riboItems.push({ position: pos, scale: r.range(0.062, 0.078) });
      }
    });
  });

  // Punți tubulare de continuitate între membrana nucleară externă și cisternele RER
  for (const [th, phi] of [[2.2, 0.05], [3.1, -0.2], [4.5, 0.08], [5.4, -0.18]]) {
    const cp = Math.cos(phi);
    const dir = new THREE.Vector3(cp * Math.sin(th), Math.sin(phi), cp * Math.cos(th));
    const pStart = new THREE.Vector3(...NUC_C).addScaledVector(dir, R_NUC - 0.05);
    const pEnd = new THREE.Vector3(...NUC_C).addScaledVector(dir, rerRadii[3] + 0.05);
    rerGeoms.push(taperTube(curve([pStart, pStart.clone().lerp(pEnd, 0.5), pEnd]), { segments: 12, radial: 7, radius: 0.13 }));
  }

  // Poliribozomi liberi în citosol (mici rozete / spirale de 7–9 ribozomi pe un fir de ARNm)
  const polyCenters = [
    [-2.8, -3.2, 2.8], [1.8, -3.6, 2.2], [-5.4, 0.8, 1.8], [3.2, 2.4, -3.4],
    [-1.6, 4.6, -2.8], [4.6, -2.8, -1.6], [-4.2, -2.6, -3.6], [0.8, -5.2, -1.8],
    [-6.2, -0.8, -0.8], [2.4, -1.4, -5.2], [-2.2, 1.8, -5.6], [5.8, -0.8, 1.2],
  ];
  for (let pIdx = 0; pIdx < polyCenters.length; pIdx++) {
    const [cx, cy, cz] = polyCenters[pIdx];
    for (let k = 0; k < 8; k++) {
      const a = k * 0.85 + pIdx;
      const rad = 0.14 + k * 0.035;
      riboItems.push({
        position: new THREE.Vector3(cx + Math.cos(a) * rad, cy + (k - 3.5) * 0.055, cz + Math.sin(a) * rad),
        scale: 0.068,
      });
    }
  }

  const rerMat = tissue({
    color: 0x3a6c8e, roughness: 0.42, physical: true, sheen: 0.45, sheenColor: 0xb8e2ff,
    clearcoat: 0.35, freq: 1.2, colorVar: 0.1, cavity: 0.22, bump: 0.06, bumpFreq: 2.6,
  });
  const riboMat = tissue({
    color: 0xf0b294, roughness: 0.45, physical: true, clearcoat: 0.3,
    freq: 4.0, colorVar: 0.1, cavity: 0.1,
  });
  const rerMesh = new THREE.Mesh(merge(rerGeoms), rerMat);
  const ribozomiMesh = instanced(icosphere(1, 1), riboMat, riboItems);
  group.add(rerMesh, ribozomiMesh);

  /* ── 5. RETICUL ENDOPLASMATIC NETED (REN — rețea tubulară anastomozată) ── */
  const renNodes = [
    [-4.8, -1.1, 2.2], [-5.8, -1.6, 3.1], [-4.4, -2.2, 3.6], [-6.4, -0.8, 4.1],
    [-5.3, -2.8, 4.6], [-3.8, -1.5, 4.8], [-6.8, -2.1, 2.4], [-5.9, -0.4, 2.6],
    [-4.6, -3.4, 3.1], [-3.4, -2.7, 3.9], [-5.4, -1.4, 5.4], [-4.2, -0.7, 3.6],
    [-6.2, -3.0, 3.5], [-3.2, -1.8, 2.8],
  ].map((p) => new THREE.Vector3(...p));

  const renGeoms = [];
  for (let i = 0; i < renNodes.length; i++) {
    renGeoms.push(placed(icosphere(2, 0.21), { position: renNodes[i].toArray() }));
    for (let j = i + 1; j < renNodes.length; j++) {
      const d = renNodes[i].distanceTo(renNodes[j]);
      if (d < 1.85) {
        const mid = renNodes[i].clone().lerp(renNodes[j], 0.5).add(new THREE.Vector3(
          r.range(-0.18, 0.18), r.range(-0.18, 0.18), r.range(-0.18, 0.18),
        ));
        renGeoms.push(taperTube(curve([renNodes[i], mid, renNodes[j]]), {
          segments: 12, radial: 8, radius: (t) => 0.175 * (0.88 + 0.22 * Math.sin(t * Math.PI)),
        }));
      }
    }
  }
  const renMat = tissue({
    color: 0x5aa6b0, roughness: 0.36, physical: true, sheen: 0.45, sheenColor: 0xdaf8fc,
    clearcoat: 0.42, freq: 1.8, colorVar: 0.09, cavity: 0.18,
  });
  const renMesh = new THREE.Mesh(merge(renGeoms), renMat);
  group.add(renMesh);

  /* ── 6. APARAT GOLGI ȘI VEZICULE SECRETORII / DE TRANSPORT ── */
  // Stivă polarizată de 6 cisterne curbe (dictiozom) în cadranul drept-inferior-frontal (y < 0, complet în 7/8!)
  const golgiCenter = new THREE.Vector3(3.9, -1.65, 3.0);
  const golgiAxis = new THREE.Vector3(0.68, 0.22, 0.70).normalize();
  const golgiQuat = alignY(golgiAxis);

  function buildGolgiCisterna(rad, cupDepth, rimR, seedG) {
    const gs = [];
    const halfT = 0.068;
    const dome = (rr) => -cupDepth * (rr / rad) * (rr / rad);
    const profR = (u) => rad * (1 + 0.07 * Math.sin(u * TAU * 5 + seedG) + 0.04 * Math.cos(u * TAU * 3 - seedG));
    // Fața trans (+Y local) și fața cis (-Y local)
    gs.push(gridSurface(40, 10, (u, v, p) => {
      const rr = profR(u) * v;
      const a = u * TAU;
      p.set(rr * Math.cos(a), dome(rr) + halfT, rr * Math.sin(a));
    }, { flip: true }));
    gs.push(gridSurface(40, 10, (u, v, p) => {
      const rr = profR(u) * v;
      const a = u * TAU;
      p.set(rr * Math.cos(a), dome(rr) - halfT, rr * Math.sin(a));
    }, { flip: false }));
    // Bordură periferică dilatată (ampulă Golgiană) de jur împrejur
    const rimPts = [];
    for (let k = 0; k <= 40; k++) {
      const u = k / 40;
      const rr = profR(u);
      const a = u * TAU;
      rimPts.push([rr * Math.cos(a), dome(rr), rr * Math.sin(a)]);
    }
    gs.push(taperTube(curve(rimPts, 0.5, true), {
      segments: 44, radial: 8, closed: true,
      radius: (t) => rimR * (1 + 0.25 * Math.sin(t * TAU * 6 + seedG)),
    }));
    return merge(gs);
  }

  const golgiGeoms = [];
  const nGolgi = 6;
  for (let i = 0; i < nGolgi; i++) {
    const t = i / (nGolgi - 1); // 0 = fața cis (spre RER), 1 = fața trans (spre plasmalemă)
    const rad = 1.95 - 0.35 * Math.abs(t - 0.42);
    const cup = 0.32 + 0.24 * t;
    const offset = (i - 2.5) * 0.31;
    const pos = golgiCenter.clone().addScaledVector(golgiAxis, offset);
    const cg = buildGolgiCisterna(rad, cup, 0.115 + 0.025 * t, 200 + i * 11);
    golgiGeoms.push(placed(cg, { position: pos.toArray(), quaternion: golgiQuat }));
  }

  const golgiMat = tissue({
    color: 0xe09238, roughness: 0.36, physical: true, sheen: 0.5, sheenColor: 0xffe2b0,
    clearcoat: 0.42, freq: 1.5, colorVar: 0.1, cavity: 0.2,
  });
  const golgiMesh = new THREE.Mesh(merge(golgiGeoms), golgiMat);
  group.add(golgiMesh);

  // VEZICULE DE TRANSPORT (RER -> cis-Golgi) ȘI VEZICULE SECRETORII (trans-Golgi -> plasmalemă)
  const vesItems = [];
  // Vezicule mici COP între RER și fața cis a aparatului Golgi
  for (let k = 0; k < 14; k++) {
    const t = k / 13;
    const base = new THREE.Vector3(1.5, -1.9, 1.3).lerp(golgiCenter.clone().addScaledVector(golgiAxis, -1.0), t);
    base.add(new THREE.Vector3(r.range(-0.55, 0.55), r.range(-0.45, 0.45), r.range(-0.55, 0.55)));
    if (base.y > -0.18) base.y = -0.22;
    vesItems.push({ position: base, scale: r.range(0.16, 0.23) });
  }
  // Vezicule secretorii desprinse din rețeaua trans-Golgi spre membrana celulară laterală/inferioară
  for (let k = 0; k < 20; k++) {
    const t = k / 19;
    const transStart = golgiCenter.clone().addScaledVector(golgiAxis, 0.95);
    const targetMem = new THREE.Vector3(6.8, -1.4, 5.4);
    const base = transStart.clone().lerp(targetMem, t);
    base.add(new THREE.Vector3(r.range(-0.75, 0.75), r.range(-0.65, 0.55), r.range(-0.75, 0.75)));
    if (base.y > -0.22) base.y = -0.25;
    vesItems.push({ position: base, scale: r.range(0.24, 0.36) });
  }
  // Granule secretorii mature sub platoul apical de microvili (în cadranele intacte x < 0 sau z < 0)
  for (const gp of [[-1.8, 7.2, 2.4], [-3.2, 6.8, -1.2], [2.4, 7.1, -2.6], [-0.8, 7.6, -2.2], [-2.5, 7.5, 0.8]]) {
    vesItems.push({ position: new THREE.Vector3(...gp), scale: r.range(0.32, 0.42) });
  }
  const vesMat = tissue({
    color: 0xefb45c, roughness: 0.32, physical: true, clearcoat: 0.5, sheen: 0.45, sheenColor: 0xfff2d2,
    freq: 2.8, colorVar: 0.1, cavity: 0.12,
  });
  const veziculeMesh = instanced(blob({ radius: 1, amp: 0.05, freq: 2.0, seed: 52, detail: 2 }), vesMat, vesItems);
  group.add(veziculeMesh);

  /* ── 7. MITOCONDRII (3 secționate longitudinal cu criste vizibile + 4 intacte) ── */
  function buildSectionedMito(len = 2.45, rad = 0.52) {
    // Semicapsulă deschisă spre +Y local: membrana externă, membrana internă, matricea și cristele transversale
    const outerGs = [];
    const innerGs = [];
    const cristaGs = [];
    const halfBody = (len - 2 * rad) * 0.5;

    // Coaja externă (jumătatea inferioară y <= 0 a unei capsule de-a lungul axei X)
    const capsPoint = (u, v, R, out) => {
      // u ∈ [0,1] de-a lungul axei X, v ∈ [0,1] unghiul transversal th ∈ [π, 2π] (y = R sin th <= 0)
      const th = Math.PI + v * Math.PI;
      const s = u * len - len * 0.5;
      let x, rr;
      if (s < -halfBody) {
        const a = Math.min(1, (-halfBody - s) / rad) * (Math.PI / 2);
        x = -halfBody - Math.sin(a) * rad * (R / rad);
        rr = Math.cos(a) * R;
      } else if (s > halfBody) {
        const a = Math.min(1, (s - halfBody) / rad) * (Math.PI / 2);
        x = halfBody + Math.sin(a) * rad * (R / rad);
        rr = Math.cos(a) * R;
      } else {
        x = s;
        rr = R;
      }
      // ușoară curbură în formă de bob de fasole în planul XZ
      const bend = 0.14 * (1 - (s / (len * 0.5)) ** 2);
      out.set(x, rr * Math.sin(th), rr * Math.cos(th) + bend);
    };

    outerGs.push(gridSurface(36, 18, (u, v, p) => capsPoint(u, v, rad, p), { flip: true }));
    outerGs.push(gridSurface(36, 16, (u, v, p) => capsPoint(u, v, rad - 0.055, p), { flip: false }));
    // Bordura tăiată a membranei externe la y = 0 (v = 0 și v = 1)
    for (const [vFix, fl] of [[0, false], [1, true]]) {
      outerGs.push(gridSurface(36, 2, (u, w, p) => capsPoint(u, vFix, rad - 0.055 + w * 0.055, p), { flip: fl }));
    }

    // Planul matricei mitocondriale pe secțiune (ușor adâncit la y = -0.05 ca pliurile cristelor să iasă în relief 3D!)
    const pA = new THREE.Vector3(), pB = new THREE.Vector3();
    innerGs.push(gridSurface(34, 8, (u, w, p) => {
      capsPoint(u, 0, rad - 0.09, pA);
      capsPoint(u, 1, rad - 0.09, pB);
      p.lerpVectors(pA, pB, w);
      p.y = -0.06 - 0.08 * Math.sin(w * Math.PI);
    }, { flip: true }));

    // Membrana internă + 8 criste mitocondriale lamelare sinuoase proeminând din pereții opuși spre matrice
    for (const [vFix, fl] of [[0, false], [1, true]]) {
      cristaGs.push(gridSurface(34, 2, (u, w, p) => capsPoint(u, vFix, rad - 0.095 + w * 0.035, p), { flip: fl }));
    }
    const nCristae = 8;
    for (let c = 0; c < nCristae; c++) {
      const x = -halfBody * 0.86 + (c / (nCristae - 1)) * (halfBody * 1.72);
      const fromPlusZ = c % 2 === 0;
      const bend = 0.14 * (1 - (x / (len * 0.5)) ** 2);
      const zWall = (fromPlusZ ? 1 : -1) * (rad - 0.085) + bend;
      const zTip = (fromPlusZ ? -1 : 1) * (rad * 0.32) + bend;
      const zMid = (zWall + zTip) * 0.5;
      // Fiecare cristă este o cută îngustă în U a membranei interne
      const cristaCurve = curve([
        [x - 0.055, -0.03, zWall],
        [x - 0.045, -0.025, zMid],
        [x, -0.02, zTip],
        [x + 0.045, -0.025, zMid],
        [x + 0.055, -0.03, zWall],
      ]);
      const rib = taperTube(cristaCurve, { segments: 16, radial: 6, radius: 0.032 });
      cristaGs.push(rib);
      // Peretele vertical al cristei coborând în cavitatea mitocondriei
      const shelf = new THREE.BoxGeometry(0.075, rad * 0.55, Math.abs(zWall - zTip));
      shelf.translate(x, -rad * 0.30, zMid);
      cristaGs.push(shelf);
    }

    return {
      outer: merge(outerGs),
      matrix: merge(innerGs),
      cristae: merge(cristaGs),
    };
  }

  function buildIntactMito(len = 2.35, rad = 0.48, seedM = 1) {
    const rr = rng(seedM);
    const pts = [
      [-len * 0.5, 0, 0],
      [-len * 0.18, rr.range(-0.14, 0.14), 0.18],
      [len * 0.18, rr.range(-0.14, 0.14), 0.14],
      [len * 0.5, 0, -0.05],
    ];
    return taperTube(curve(pts), {
      segments: 28,
      radial: 14,
      radius: (t) => {
        const end = Math.min(t / 0.18, (1 - t) / 0.18, 1);
        return rad * Math.sqrt(Math.max(0.02, end * (2 - end)));
      },
    });
  }

  const mitoOuterMat = tissue({
    color: 0xc84b31, roughness: 0.36, physical: true, sheen: 0.4, sheenColor: 0xffbfa8,
    clearcoat: 0.42, freq: 1.8, colorVar: 0.1, cavity: 0.18,
  });
  const mitoMatrixMat = tissue({
    color: 0x9e3824, roughness: 0.65, freq: 3.5, colorVar: 0.12, cavity: 0.28,
  });
  const mitoCristaeMat = tissue({
    color: 0xf4c77e, roughness: 0.38, physical: true, clearcoat: 0.35,
    freq: 3.0, colorVar: 0.08, cavity: 0.15,
  });

  const secMitoTemplate = buildSectionedMito(2.5, 0.54);
  const mitoOuterAll = [];
  const mitoMatrixAll = [];
  const mitoCristaeAll = [];

  // 3 mitocondrii secționate strategic orientate spre camera implicită
  const secMitoPlacements = [
    { pos: [2.8, -0.62, 5.3], up: [0.12, 1.0, 0.25], yaw: -0.45, scale: 1.04 },
    { pos: [-5.1, 2.35, 3.6], up: [0.85, 0.32, 0.52], yaw: 0.95, scale: 1.0 },
    { pos: [5.1, 2.15, -2.6], up: [0.32, 0.38, 0.92], yaw: -0.35, scale: 0.98 },
  ];
  for (const mp of secMitoPlacements) {
    const q = alignY(new THREE.Vector3(...mp.up)).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), mp.yaw));
    mitoOuterAll.push(placed(secMitoTemplate.outer, { position: mp.pos, quaternion: q, scale: mp.scale }));
    mitoMatrixAll.push(placed(secMitoTemplate.matrix, { position: mp.pos, quaternion: q, scale: mp.scale }));
    mitoCristaeAll.push(placed(secMitoTemplate.cristae, { position: mp.pos, quaternion: q, scale: mp.scale }));
  }

  // 4 mitocondrii intacte distribuite în restul citoplasmei
  const intactMitoPlacements = [
    { pos: [-2.1, -5.1, 3.8], rot: [0.4, 0.8, 0.2], len: 2.5 },
    { pos: [4.6, -4.4, -1.9], rot: [-0.3, 1.4, 0.5], len: 2.3 },
    { pos: [-5.8, -2.3, -3.1], rot: [0.7, -0.5, 0.9], len: 2.4 },
    { pos: [1.5, 5.3, -4.2], rot: [0.2, 0.6, -0.4], len: 2.2 },
  ];
  intactMitoPlacements.forEach((im, idx) => {
    mitoOuterAll.push(placed(buildIntactMito(im.len, 0.48, 300 + idx), { position: im.pos, rotation: im.rot }));
  });

  const mitocondriiGroup = new THREE.Group();
  mitocondriiGroup.add(
    new THREE.Mesh(merge(mitoOuterAll), mitoOuterMat),
    new THREE.Mesh(merge(mitoMatrixAll), mitoMatrixMat),
    new THREE.Mesh(merge(mitoCristaeAll), mitoCristaeMat),
  );
  group.add(mitocondriiGroup);

  /* ── 8. LIZOZOMI ȘI PEROXIZOMI (cu câte un exemplar secționat!) ── */
  function buildHemisphereCup(rad, thick) {
    const gs = [];
    const HPI = Math.PI / 2;
    gs.push(gridSurface(32, 12, (u, v, p) => {
      const phi = -HPI + v * HPI, th = u * TAU;
      p.set(rad * Math.cos(phi) * Math.sin(th), rad * Math.sin(phi), rad * Math.cos(phi) * Math.cos(th));
    }));
    const rIn = rad - thick;
    gs.push(gridSurface(32, 10, (u, v, p) => {
      const rr = rIn * v, th = u * TAU;
      p.set(rr * Math.sin(th), -0.02, rr * Math.cos(th));
    }, { flip: true }));
    gs.push(gridSurface(32, 2, (u, v, p) => {
      const rr = rIn + v * thick, th = u * TAU;
      p.set(rr * Math.sin(th), 0, rr * Math.cos(th));
    }, { flip: true }));
    return merge(gs);
  }

  // LIZOZOMI (vezicule sferice dense cu hidrolaze acide; unul secționat în prim-plan la y < 0)
  const lysoMemMat = tissue({
    color: 0x92315c, roughness: 0.36, physical: true, clearcoat: 0.45, sheen: 0.4, sheenColor: 0xffb8d8,
    freq: 2.2, colorVar: 0.1, cavity: 0.18,
  });
  const lysoCoreMat = tissue({
    color: 0x541838, roughness: 0.58, freq: 5.0, colorVar: 0.2, cavity: 0.35, bump: 0.08, bumpFreq: 8.0,
  });
  const lysoSecPos = [0.85, -0.68, 6.25];
  const lysoSecQuat = alignY(new THREE.Vector3(0.15, 1.0, 0.35));
  const lysoCup = placed(buildHemisphereCup(0.66, 0.075), { position: lysoSecPos, quaternion: lysoSecQuat });
  const lysoInterior = placed(blob({ radius: 0.52, scale: [1, 0.42, 1], amp: 0.1, freq: 3.5, seed: 77, detail: 2 }), {
    position: [lysoSecPos[0], lysoSecPos[1] - 0.06, lysoSecPos[2]], quaternion: lysoSecQuat,
  });
  const lysoIntactGeoms = [
    [-3.2, -4.4, 1.4, 0.62],
    [5.8, -1.9, -0.4, 0.58],
    [-1.4, 3.8, 4.9, 0.60],
    [2.6, -5.4, 2.2, 0.56],
  ].map(([x, y, z, rad], i) => placed(blob({ radius: rad, amp: 0.05, freq: 2.2, seed: 80 + i, detail: 2 }), { position: [x, y, z] }));

  const lizozomiGroup = new THREE.Group();
  lizozomiGroup.add(new THREE.Mesh(merge([lysoCup, ...lysoIntactGeoms]), lysoMemMat), new THREE.Mesh(lysoInterior, lysoCoreMat));
  group.add(lizozomiGroup);

  // PEROXIZOMI (vezicule oxidative mai mici; unul secționat afișând miezul cristaloid dens de urat-oxidază!)
  const peroxMemMat = tissue({
    color: 0x4b8e6b, roughness: 0.38, physical: true, clearcoat: 0.42, sheen: 0.4, sheenColor: 0xc6f6dc,
    freq: 2.5, colorVar: 0.1, cavity: 0.16,
  });
  const peroxCrystalMat = tissue({
    color: 0x1f5239, roughness: 0.28, physical: true, clearcoat: 0.6,
    freq: 4.0, colorVar: 0.08, cavity: 0.25,
  });
  const peroxSecPos = [-1.45, -0.62, 6.35];
  const peroxSecQuat = alignY(new THREE.Vector3(0.2, 1.0, 0.32));
  const peroxCup = placed(buildHemisphereCup(0.52, 0.065), { position: peroxSecPos, quaternion: peroxSecQuat });
  // Miez cristaloid poliedric caracteristic în centrul peroxizomului secționat
  const crystalGeo = placed(new THREE.BoxGeometry(0.34, 0.24, 0.34), {
    position: [peroxSecPos[0], peroxSecPos[1] - 0.04, peroxSecPos[2]],
    rotation: [0.35, 0.78, 0.22],
  });
  const peroxIntactGeoms = [
    [-6.3, 0.9, 1.9, 0.46],
    [3.8, -3.2, -4.1, 0.48],
    [-2.9, -2.2, 5.9, 0.45],
    [0.6, 5.8, -1.9, 0.47],
  ].map(([x, y, z, rad], i) => placed(blob({ radius: rad, amp: 0.04, freq: 2.4, seed: 90 + i, detail: 2 }), { position: [x, y, z] }));

  const peroxizomiGroup = new THREE.Group();
  peroxizomiGroup.add(new THREE.Mesh(merge([peroxCup, ...peroxIntactGeoms]), peroxMemMat), new THREE.Mesh(crystalGeo, peroxCrystalMat));
  group.add(peroxizomiGroup);

  /* ── 9. CENTROZOM (PERECHE ORTOGONALĂ DE CENTRIOLI 9×3) ȘI CITOSCHELET ── */
  const centroPos = new THREE.Vector3(2.25, 1.05, -1.35); // în z < 0, chiar lângă nucleu și Golgi!

  function buildCentrioleBarrel() {
    // 9 lame înclinate a câte 3 microtubuli fuzionați (triplete A, B, C) + punte centrală „cartwheel”
    const gs = [];
    const len = 0.88;
    const barrelR = 0.21;
    const tubGeo = new THREE.CylinderGeometry(0.024, 0.024, len, 6, 1, false);
    for (let k = 0; k < 9; k++) {
      const a = (k / 9) * TAU;
      const bladeAngle = a + 0.48; // înclinarea caracteristică în turbină a fiecărui triplet
      for (let t = 0; t < 3; t++) {
        const off = (t - 1) * 0.044;
        const px = barrelR * Math.cos(a) + off * Math.cos(bladeAngle);
        const pz = barrelR * Math.sin(a) + off * Math.sin(bladeAngle);
        gs.push(placed(tubGeo, { position: [px, 0, pz] }));
      }
      // Spiță radială internă (structura în roată de car la capătul proximal)
      const spoke = new THREE.CylinderGeometry(0.012, 0.012, barrelR, 5, 1, false);
      spoke.rotateZ(Math.PI / 2);
      spoke.rotateY(-a);
      spoke.translate((barrelR * 0.5) * Math.cos(a), -len * 0.32, (barrelR * 0.5) * Math.sin(a));
      gs.push(spoke);
    }
    const hub = new THREE.CylinderGeometry(0.04, 0.04, len * 0.85, 8);
    gs.push(hub);
    return merge(gs);
  }

  const centrioleUnit = buildCentrioleBarrel();
  const centrioleMat = tissue({
    color: 0x52b89a, roughness: 0.34, physical: true, clearcoat: 0.45, sheen: 0.4, sheenColor: 0xd8fff2,
    freq: 3.5, colorVar: 0.08, cavity: 0.2,
  });
  const pcmMat = tissue({
    color: 0xa8e6cf, roughness: 0.35, fresnel: [0.08, 0.38], fresnelPower: 1.8,
    freq: 2.0, colorVar: 0.06, cavity: 0,
  });
  // Centriolul-mamă și centriolul-fiică dispuși în unghi drept (90°)
  const motherGeo = placed(centrioleUnit, {
    position: centroPos.clone().add(new THREE.Vector3(-0.22, 0.12, 0.08)).toArray(),
    rotation: [0.35, 0.4, 0.22],
  });
  const daughterGeo = placed(centrioleUnit, {
    position: centroPos.clone().add(new THREE.Vector3(0.32, -0.18, -0.12)).toArray(),
    rotation: [0.35 + Math.PI / 2, 0.4, -0.3],
  });
  const pcmHalo = new THREE.Mesh(
    placed(blob({ radius: 0.82, amp: 0.08, freq: 2.0, seed: 64, detail: 2 }), { position: centroPos.toArray() }),
    pcmMat,
  );
  pcmHalo.renderOrder = 3;
  const centrozomGroup = new THREE.Group();
  centrozomGroup.add(new THREE.Mesh(merge([motherGeo, daughterGeo]), centrioleMat), pcmHalo);
  group.add(centrozomGroup);

  // CITOSCHELET: microtubuli radiind din centrozom + filamente corticale fine de actină
  const mtTargets = [
    [6.8, 3.2, -3.6], [7.2, -1.8, -2.8], [5.8, -3.8, 2.4], [2.4, -5.8, 4.8],
    [-1.8, -6.2, 4.2], [-5.2, -4.6, 2.6], [-6.8, -1.2, 3.8], [-6.4, 3.6, 2.4],
    [-3.6, 6.6, 2.2], [-1.4, 7.2, -2.8], [3.4, 6.4, -3.4], [4.8, -0.6, 5.4],
    [-3.8, 2.4, -6.2], [1.8, -3.8, -6.4], [-5.8, -2.8, -4.8], [6.2, 0.8, -5.2],
  ];
  const cytoSkelGeoms = [];
  for (let i = 0; i < mtTargets.length; i++) {
    const end = new THREE.Vector3(...mtTargets[i]);
    const mid1 = centroPos.clone().lerp(end, 0.36).add(new THREE.Vector3(0, r.range(-0.45, 0.45), r.range(-0.55, -0.05)));
    const mid2 = centroPos.clone().lerp(end, 0.72).add(new THREE.Vector3(r.range(-0.4, 0.4), r.range(-0.4, 0.4), r.range(-0.4, 0.2)));
    // Evităm octantul deschis (+X, +Y, +Z) și interiorul nucleului
    for (const mp of [mid1, mid2]) {
      if (mp.x > -0.15 && mp.y > -0.15 && mp.z > -0.15) mp.z = -0.35;
      const toNuc = mp.clone().sub(new THREE.Vector3(...NUC_C));
      if (toNuc.length() < R_NUC + 0.35) mp.copy(new THREE.Vector3(...NUC_C).add(toNuc.setLength(R_NUC + 0.45)));
    }
    cytoSkelGeoms.push(taperTube(curve([centroPos, mid1, mid2, end]), {
      segments: 22, radial: 5, radius: 0.032,
    }));
  }

  // Rețea subplasmalemală delicată de microfilamente de actină (inclusiv rețeaua terminală sub microvili)
  for (let k = 0; k < 20; k++) {
    const phiA = k < 8 ? r.range(0.85, 1.32) : r.range(-1.25, 0.75);
    const thA = k < 8 ? r.range(Math.PI / 2 + 0.15, TAU - 0.15) : r.range(Math.PI / 2 + 0.12, TAU + Math.PI * 0.4);
    const dPhi = r.range(-0.28, 0.28);
    const dTh = r.range(0.32, 0.58);
    const arcPts = [];
    let valid = true;
    for (let s = 0; s <= 5; s++) {
      const t = s / 5;
      const ph = THREE.MathUtils.clamp(phiA + dPhi * t, -1.42, 1.42);
      const th = ((thA + dTh * t) % TAU + TAU) % TAU;
      if (ph > -0.05 && th < Math.PI / 2 + 0.05) { valid = false; break; }
      const p = new THREE.Vector3();
      cellPoint(ph, th, -MEM_THICK - 0.18, p);
      arcPts.push(p);
    }
    if (valid) cytoSkelGeoms.push(taperTube(curve(arcPts), { segments: 12, radial: 5, radius: 0.024 }));
  }

  const cytoSkelMat = tissue({
    color: 0x8bc6b8, roughness: 0.42, physical: true, clearcoat: 0.35,
    freq: 3.0, colorVar: 0.08, cavity: 0.12,
  });
  const citoscheletMesh = new THREE.Mesh(merge(cytoSkelGeoms), cytoSkelMat);
  group.add(citoscheletMesh);

  /* ── Comutator de secțiune (Celulă deschisă / închisă) ─── */
  const cutaway = {
    label: 'Celulă deschisă',
    initial: true,
    set(open) {
      plasmaCutMesh.visible = open;
      plasmaFullMesh.visible = !open;
      cytoCutMesh.visible = open;
      cytoFullMesh.visible = !open;
      villiExtraMesh.visible = !open;
    },
  };

  /* ── Părți și descrieri histologice în limba română ────── */
  const G_MEM = 'Membrană și citosol';
  const G_NUC = 'Nucleu interfazic';
  const G_ENDO = 'Sistem endomembranar';
  const G_ORG = 'Organite energetice, veziculare și citoschelet';

  const parts = [
    part('plasmalema', 'Membrană celulară (plasmalemă)', 'Membrana cellularis (Plasmalemma)',
      'Bistrat fosfolipidic fluid de ~7,5–10 nm grosime (reprezentat schematic mărit pe muchia de secțiune), în care sunt inserate colesterol, proteine integrale și periferice și lanțuri glucidice externe (glicocalix). Asigură permeabilitatea selectivă, potențialul de membrană și recepția semnalelor extracelulare.',
      plasmalemaGroup, { group: G_MEM, color: '#e8a598' }),
    part('microvili', 'Microvili (platou striat)', 'Microvilli',
      'Expansiuni digitale stabile ale plasmalemei apicale (~1–2 µm lungime și 0,1 µm diametru), susținute de un fascicul axial de 20–30 de filamente de actină ancorate în rețeaua terminală. Amplifică de zeci de ori suprafața de absorbție la enterocite și nefocitele tubului contort proximal.',
      microviliGroup, { group: G_MEM, color: '#ecb2a4' }),
    part('citoplasma', 'Citoplasmă (citosol)', 'Cytosolum (Hyaloplasma)',
      'Matricea apoasă coloidală dintre plasmalemă și învelișul nuclear, bogată în enzime ale glicolizei, ioni, metaboliți, ARN și incluziuni. Oferă mediul de difuziune și compartimentare funcțională pentru toate organitele celulare.',
      citoplasmaGroup, { group: G_MEM, envelope: true, color: '#f4dec4' }),

    part('nucleu', 'Înveliș nuclear', 'Involucrum nucleare',
      'Barieră dublă formată din membrana nucleară externă (continuă cu reticulul endoplasmatic rugos și tapetată cu ribozomi) și membrana internă, căptușită de lamina nucleară fibroasă (lamine A/C și B). Cele două foițe delimitează cisterna perinucleară de 20–40 nm.',
      nucleuGroup, { group: G_NUC, color: '#6f5ba8' }),
    part('pori-nucleari', 'Pori nucleari', 'Pori nucleares',
      'Complexe macromoleculare cu simetrie octogonală (alcătuite din ~30 de tipuri de nucleoporine) la locurile de fuziune dintre membrana nucleară externă și cea internă. Reglează transportul bidirecțional selectiv dependent de Ran-GTP al ARNm, subunităților ribozomale și proteinelor nucleare.',
      poriMesh, { group: G_NUC, color: '#d8c6f0' }),
    part('cromatina', 'Cromatină și nucleoplasmă', 'Chromatinum et nucleoplasma',
      'Complex de ADN dublu catenar înfășurat pe octameri de histone: eucromatina dispersată, slab colorată, este activă transcripțional, iar heterocromatina condensată (marginală, lângă lamina nucleară, și cariosomală) corespunde regiunilor inactivate genetic.',
      cromatinaGroup, { group: G_NUC, color: '#8e73bd' }),
    part('nucleol', 'Nucleol', 'Nucleolus',
      'Subcompartiment nuclear dens, lipsit de membrană proprie, organizat în jurul regiunilor organizatoare nucleolare (NOR) de pe cromozomii acrocentrici. Este sediul transcripției ARNr (în centrele fibrilare) și al asamblării preribozomilor 40S și 60S (în pars granulosa).',
      nucleolMesh, { group: G_NUC, color: '#3b1f6b' }),

    part('rer', 'Reticul endoplasmatic rugos', 'Reticulum endoplasmicum granulosum',
      'Sistem de cisterne aplatizate, interconectate, în continuitate cu cisterna perinucleară, intens bazofil la microscopul optic (ergastoplasmă). Sintetizează, pliază și N-glicozilează cotranslațional proteinele destinate secreției, lizozomilor sau inserției în membrane.',
      rerMesh, { group: G_ENDO, color: '#3a6c8e' }),
    part('ribozomi', 'Ribozomi și poliribozomi', 'Ribosomata et polyribosomata',
      'Particule ribonucleoproteice 80S (~25–30 nm, formate din subunitățile 60S și 40S) care traduc codul ARNm în lanțuri polipeptidice. Ribozomii atașați de transloconii RER sintetizează proteine de export, iar poliribozomii liberi din citosol produc proteine citosolice, nucleare și mitocondriale.',
      ribozomiMesh, { group: G_ENDO, color: '#f0b294' }),
    part('ren', 'Reticul endoplasmatic neted', 'Reticulum endoplasmicum agranulosum',
      'Rețea labirintică de tubuli membranoși anastomozanți, lipsiți de ribozomi. Sintetizează fosfolipide, colesterol și hormoni steroizi, detoxifică xenobioticele prin citocromul P450 (în hepatocite) și sechestrează ionii de Ca²⁺.',
      renMesh, { group: G_ENDO, color: '#5aa6b0' }),
    part('golgi', 'Aparat Golgi', 'Complexus golgiensis',
      'Stivă polarizată (dictiozom) de 4–8 cisterne curbe, fenestrate, cu marginile dilatate: fața convexă cis primește vezicule din RER, iar rețeaua trans-Golgi sortează proteinele maturate. Realizează O-glicozilarea, sulfatarea și marcarea cu manoză-6-fosfat a enzimelor lizozomale.',
      golgiMesh, { group: G_ENDO, color: '#e09238' }),
    part('vezicule', 'Vezicule secretorii și de transport', 'Vesiculae secretoriae et transportatrices',
      'Microcompartimente învelite în proteine de cușcă: veziculele COPII transportă încărcătura anterograd de la RER la Golgi, COPI asigură traficul retrograd, iar veziculele secretorii desprinse din fața trans fuzionează cu plasmalema prin exocitoză constitutivă sau reglată.',
      veziculeMesh, { group: G_ENDO, color: '#efb45c' }),

    part('mitocondrii', 'Mitocondrii și criste', 'Mitochondria et cristae mitochondriales',
      'Organite semiautonome cu membrană dublă, ADN circular propriu și ribozomi 55S: membrana externă conține porine, iar membrana internă (bogată în cardiolipină) se pliază în criste care poartă lanțul respirator și ATP-sintaza. În matrice se desfășoară ciclul Krebs și β-oxidarea acizilor grași.',
      mitocondriiGroup, { group: G_ORG, color: '#c84b31' }),
    part('lizozomi', 'Lizozomi', 'Lysosomata',
      'Organite sferice delimitate de o singură membrană bogată în proteine LAMP glicozilate, cu lumen acid (pH ~4,5–5 menținut de pompele H⁺-ATP-ază) și peste 50 de hidrolaze acide. Degradează macromolecule endocitate, bacterii fagocitate și organite uzate (autofagie).',
      lizozomiGroup, { group: G_ORG, color: '#92315c' }),
    part('peroxizomi', 'Peroxizomi', 'Peroxisomata',
      'Vezicule oxidative cu membrană simplă, fără ADN, care efectuează β-oxidarea acizilor grași cu lanț foarte lung și sinteza plasmalogenelor. Produc peroxid de hidrogen (H₂O₂) pe care îl descompun imediat prin catalază; la multe specii prezintă un miez cristaloid dens de urat-oxidază.',
      peroxizomiGroup, { group: G_ORG, color: '#4b8e6b' }),
    part('centrozom', 'Centrozom (centrioli)', 'Centrosoma et centrioli',
      'Centrul principal organizator al microtubulilor (MTOC), situat juxtanuclear: conține doi centrioli cilindrici perpendiculari (formulă 9 × 3: nouă triplete de microtubuli) înconjurați de matrice pericentriolară cu inele de γ-tubulină. În diviziune organizează polii fusului mitotic.',
      centrozomGroup, { group: G_ORG, color: '#52b89a' }),
    part('citoschelet', 'Citoschelet (microtubuli și filamente)', 'Cytoskeleton',
      'Armătură dinamică alcătuită din microtubuli (25 nm, tubuline α/β radiind din centrozom pentru traficul vezicular cu kinezină și dineină), microfilamente de actină (7 nm, cortex subplasmalemal și motilitate) și filamente intermediare (10 nm, rezistență mecanică la tracțiune).',
      citoscheletMesh, { group: G_ORG, color: '#8bc6b8' }),
  ];

  return {
    group,
    parts,
    cutaway,
    scale: 'celulă ≈ 20 µm · nucleu ≈ 7 µm',
    minDistance: 4.0,
    thumbView: { position: [22, 16, 28], target: [-0.2, 0.2, -0.2] },
    views: [
      { label: 'Ansamblu', position: [23, 17, 30], target: [-0.2, 0.2, -0.2] },
      { label: 'Nucleu și reticul endoplasmatic', position: [9.5, 8.2, 13.5], target: [-1.4, -0.2, -0.9] },
      { label: 'Aparat Golgi și vezicule', position: [13.5, 4.2, 13.2], target: [3.6, -1.3, 2.8] },
      { label: 'Mitocondrii și centrozom', position: [11.8, 6.8, 12.6], target: [1.8, -0.2, 1.8] },
    ],
    labels: [
      { text: 'Nucleu și nucleol', position: [-0.4, 3.8, -0.4], views: [0] },
      { text: 'Reticul endoplasmatic', position: [-6.4, -0.8, 2.2], views: [0] },
      { text: 'Aparat Golgi', position: [4.8, -2.6, 3.4], views: [0] },
      { text: 'Mitocondrie', position: [6.4, 2.2, 0.2], views: [0] },
    ],
  };
}
