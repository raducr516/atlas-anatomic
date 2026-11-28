// Mușchi striat scheletic: model ierarhic telescopat în patru trepte de scară
// (mușchi întreg cu tendon → fascicul muscular → fibră musculară striată cu SR și triade → miofibrilă și sarcomer).
// Axa telescopării = X (de la -76 la +72). Unități schematice multiscară (mm → µm → nm).
import {
  TAU, rng, tissue, canvasTexture, voronoiCanvas, shellSector, gridSurface, taperTube, curve,
  icosphere, blob, deform, fbm3, instanced, part, merge, placed, alignY,
} from './lib.mjs';

const X_TEND_0 = -76;
const X_TEND_1 = -48;
const X_MUSC_0 = -50;
const X_MUSC_1 = -16;
const X_FASC_1 = 12;
const X_FIB_1 = 46;
const L_SARC = 8.5;          // lungimea unui sarcomer la repaus în fibră și miofibrilă
const N_SARC_EXP = 3;        // 3 sarcomere expuse la capătul telescopat (+46 .. +71.5)
const X_MYO_1 = X_FIB_1 + N_SARC_EXP * L_SARC;

const MUSC_CY = -1.6;
const MUSC_CZ = -1.1;
const R_MUSC = 21.6;
const R_FASC = 7.7;
const R_FIB = 3.92;
const R_MYO = 1.34;
const THETA_OPEN = 0.82;     // unghiul ferestrei deschise spre camera implicită (+Y, +Z)

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(29);
  const togglePairs = [];

  /* ── Texturi procedurale pe pânză ──────────────────────── */
  // Textură fibroasă de colagen ondulat pentru tendon și epimisium
  const collagenMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#ece5da';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(14);
    for (let i = 0; i < 95; i++) {
      const y0 = rr() * h;
      const amp = rr.range(1.6, 4.2);
      const ph = rr() * TAU;
      ctx.strokeStyle = rr() < 0.55 ? 'rgba(255,252,246,0.72)' : 'rgba(186,170,152,0.48)';
      ctx.lineWidth = rr.range(1.4, 3.6);
      for (const oy of [-h, 0, h]) {
        ctx.beginPath();
        for (let x = 0; x <= w; x += 6) {
          ctx.lineTo(x, y0 + oy + Math.sin((x / w) * TAU * 2 + ph) * amp);
        }
        ctx.stroke();
      }
    }
  }, { repeat: [1 / 18, 1 / 22] });

  // Secțiune transversală printr-un fascicul: fibre poligonale eozinofile + nuclei subsarcolemali periferici
  const fascSectionMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, {
      cells: 26, seed: 19, border: 0.13, light: '#b8434c', dark: '#ead8ce',
    });
    const rr = rng(23);
    // punctație fină miofibrilară (câmpuri Cohnheim) în interiorul fiecărei fibre
    for (let i = 0; i < 420; i++) {
      ctx.fillStyle = rr() < 0.5 ? 'rgba(145,38,48,0.28)' : 'rgba(232,148,148,0.22)';
      ctx.beginPath();
      ctx.arc(rr() * w, rr() * h, rr.range(0.9, 2.0), 0, TAU);
      ctx.fill();
    }
    // nuclei subsarcolemali turtiți la periferia fibrelor + capilare endomisiale
    for (const [px, py] of pts) {
      for (let k = 0; k < 2; k++) {
        const a = rr() * TAU;
        const nx = px + Math.cos(a) * 16;
        const ny = py + Math.sin(a) * 16;
        ctx.fillStyle = '#4e3568';
        ctx.beginPath();
        ctx.ellipse(nx, ny, 4.5, 2.1, a + Math.PI / 2, 0, TAU);
        ctx.fill();
      }
      if (rr() < 0.45) {
        const a = rr() * TAU;
        ctx.fillStyle = '#c92a38';
        ctx.beginPath();
        ctx.arc(px + Math.cos(a) * 21, py + Math.sin(a) * 21, 2.3, 0, TAU);
        ctx.fill();
      }
    }
  }, { repeat: [1, 1] });

  // Textură longitudinală striată (benzi A întunecate, zonă H clară, linie M, benzi I clare, disc Z)
  // u = de-a lungul circumferinței, v = de-a lungul axei X (1 ciclu = L_SARC)
  const striationMap = canvasTexture(64, 256, (ctx, w, h) => {
    // v=0 și v=1 corespund discului Z; centrul sarcomerului (linia M) este la v=0.5
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    // Discul Z (0.00 - 0.035)
    grad.addColorStop(0.00, '#4a3656');
    grad.addColorStop(0.03, '#5c4266');
    // Jumătate de bandă I (0.035 - 0.19)
    grad.addColorStop(0.045, '#efd0ca');
    grad.addColorStop(0.18, '#ecc8c2');
    // Banda A - zona de suprapunere (0.19 - 0.41)
    grad.addColorStop(0.20, '#9e2e3b');
    grad.addColorStop(0.40, '#a63340');
    // Zona H mai palidă (0.41 - 0.59) cu linia M la 0.50
    grad.addColorStop(0.42, '#cc6a72');
    grad.addColorStop(0.485, '#cf6e76');
    grad.addColorStop(0.50, '#7a2838');
    grad.addColorStop(0.515, '#cf6e76');
    grad.addColorStop(0.58, '#cc6a72');
    // Banda A - a doua zonă de suprapunere (0.59 - 0.81)
    grad.addColorStop(0.60, '#a63340');
    grad.addColorStop(0.80, '#9e2e3b');
    // Jumătate de bandă I (0.81 - 0.965)
    grad.addColorStop(0.82, '#ecc8c2');
    grad.addColorStop(0.955, '#efd0ca');
    // Discul Z (0.965 - 1.00)
    grad.addColorStop(0.97, '#5c4266');
    grad.addColorStop(1.00, '#4a3656');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // fine striații longitudinale de miofilamente
    const rr = rng(37);
    for (let i = 0; i < 28; i++) {
      const x = (i / 28) * w;
      ctx.strokeStyle = rr() < 0.5 ? 'rgba(255,235,230,0.14)' : 'rgba(80,18,26,0.14)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
  }, { repeat: [1, 1] });

  // Textură fină reticulară pentru endomisium
  const endoReticMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#eadfd6';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(51);
    ctx.strokeStyle = 'rgba(255,252,248,0.65)';
    for (let i = 0; i < 110; i++) {
      ctx.lineWidth = rr.range(0.8, 2.0);
      const x = rr() * w, y = rr() * h, a = rr() * TAU, l = rr.range(18, 52);
      for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) {
        ctx.beginPath();
        ctx.moveTo(x + ox, y + oy);
        ctx.quadraticCurveTo(
          x + ox + Math.cos(a + 0.3) * l * 0.5,
          y + oy + Math.sin(a + 0.3) * l * 0.5,
          x + ox + Math.cos(a) * l,
          y + oy + Math.sin(a) * l,
        );
        ctx.stroke();
      }
    }
  }, { repeat: [1 / 8, 1 / 8] });

  /* ── Helper pentru cilindri longitudinali cu profil poligonal rotunjit ── */
  function muscProfile(th) {
    return 1 + 0.045 * Math.cos(3 * th + 0.4) + 0.025 * Math.sin(5 * th - 0.3);
  }

  function polyCylinder({ cy, cz, x0, x1, radius, lobes = 5, lobeAmp = 0.06, phase = 0, segT = 36, segX = 10, caps = [true, true], uvStriated = false }) {
    const geoms = [];
    const groups = [];
    const prof = (th) => radius * (1 + lobeAmp * Math.cos(lobes * th + phase) + lobeAmp * 0.45 * Math.sin((lobes + 2) * th - phase * 1.7));
    const len = x1 - x0;
    geoms.push(gridSurface(segT, segX, (u, v, p) => {
      const th = u * TAU;
      const rr = prof(th);
      p.set(x0 + v * len, cy + rr * Math.cos(th), cz + rr * Math.sin(th));
    }, {
      uv: uvStriated
        ? (u, v) => [u * 2, (x0 + v * len - 12) / L_SARC]
        : (u, v) => [u * radius * TAU * 0.12, v * len * 0.12],
    }));
    groups.push(0);
    const makeCap = (x, flip) => gridSurface(segT, 3, (u, v, p) => {
      const th = u * TAU;
      const rr = prof(th) * v;
      p.set(x, cy + rr * Math.cos(th), cz + rr * Math.sin(th));
    }, {
      flip,
      uv: (u, v) => [0.5 + 0.48 * v * Math.cos(u * TAU), 0.5 + 0.48 * v * Math.sin(u * TAU)],
    });
    if (caps[0]) { geoms.push(makeCap(x0, false)); groups.push(1); }
    if (caps[1]) { geoms.push(makeCap(x1, true)); groups.push(1); }
    return merge(geoms, groups);
  }

  /* ── 1. TENDON ȘI JONCȚIUNEA MIOTENDINOASĂ ─────────────── */
  const tendonGeoms = [];
  const tendonBundleOffsets = [
    [0, 0, 3.6],
    [3.8, 1.2, 2.9], [-3.6, 1.6, 2.8], [1.4, -3.9, 2.9],
    [-2.4, -3.4, 2.7], [3.5, -2.2, 2.5], [-0.4, 4.1, 2.7],
  ];
  for (let b = 0; b < tendonBundleOffsets.length; b++) {
    const [by, bz, br] = tendonBundleOffsets[b];
    const pts = [];
    const steps = 10;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const x = X_TEND_0 + t * (X_TEND_1 - X_TEND_0);
      const flare = 1 + 0.85 * (t * t);
      const twist = t * 0.28;
      const ry = by * Math.cos(twist) - bz * Math.sin(twist);
      const rz = by * Math.sin(twist) + bz * Math.cos(twist);
      pts.push([
        x,
        MUSC_CY * (0.45 + 0.55 * t) + ry * flare,
        MUSC_CZ * (0.45 + 0.55 * t) + rz * flare,
      ]);
    }
    tendonGeoms.push(taperTube(curve(pts), {
      segments: 36,
      radial: 14,
      radius: (t) => br * (0.86 + 0.52 * t * t) * (1 - 0.06 * Math.sin(t * Math.PI * 5 + b)),
      profile: (t, a) => 1 + 0.06 * Math.cos(4 * a + b),
    }));
  }
  // Interdigitații miotendinoase (prelungiri colagenice fine spre capetele fibrelor)
  for (let k = 0; k < 18; k++) {
    const a = (k / 18) * TAU;
    const rr = 6.5 + (k % 3) * 3.8;
    const y = MUSC_CY + rr * Math.cos(a);
    const z = MUSC_CZ + rr * Math.sin(a);
    tendonGeoms.push(taperTube(curve([
      [X_TEND_1 - 4, y * 0.82, z * 0.82],
      [X_TEND_1 + 1.5, y * 0.95, z * 0.95],
      [X_TEND_1 + 6.5, y, z],
    ]), { segments: 12, radial: 7, radius: (t) => 1.05 * (1 - 0.72 * t) }));
  }
  const tendonMat = tissue({
    color: 0xf4efe6, map: collagenMap, bumpMap: collagenMap, bumpScale: 0.45,
    roughness: 0.34, physical: true, sheen: 0.75, sheenColor: 0xffffff, clearcoat: 0.35, clearcoatRoughness: 0.3,
    freq: 0.35, colorVar: 0.05, cavity: 0.12,
  });
  const tendonMesh = new THREE.Mesh(merge(tendonGeoms), tendonMat);
  group.add(tendonMesh);

  /* ── 2. EPIMISIUM (teaca externă a mușchiului) ─────────── */
  const epiEnvelope = (x) => {
    const t = THREE.MathUtils.clamp((x - X_MUSC_0) / 14, 0, 1);
    const smooth = t * t * (3 - 2 * t);
    return 11.4 + (R_MUSC - 11.4) * smooth;
  };
  const epiRIn = (th, x) => (epiEnvelope(x) - 1.35) * muscProfile(th);
  const epiROut = (th, x) => epiEnvelope(x) * muscProfile(th);

  const epiOuterMat = tissue({
    color: 0xe6dcd0, map: collagenMap, bumpMap: collagenMap, bumpScale: 0.55,
    roughness: 0.52, physical: true, sheen: 0.5, sheenColor: 0xfff8ee,
    freq: 0.25, colorVar: 0.07, cavity: 0.14,
  });
  const epiCutMat = tissue({ color: 0xd8c6b8, roughness: 0.68, freq: 0.7, colorVar: 0.08, cavity: 0.15 });
  const epiMats = [epiOuterMat, epiCutMat, epiCutMat, epiCutMat];

  // Baza stângă intactă (-50 .. -37) + segmentul drept cu fereastră de secțiune (-37 .. -16)
  const epiBase = shellSector({ rIn: epiRIn, rOut: epiROut, x0: X_MUSC_0, x1: -37, t0: 0, tl: TAU, segT: 84, segX: 10, segR: 2, ends: [true, false] });
  epiBase.translate(MUSC_CY ? 0 : 0, MUSC_CY, MUSC_CZ);
  const epiCutFront = shellSector({
    rIn: epiRIn, rOut: epiROut, x0: -37.02, x1: X_MUSC_1,
    t0: THETA_OPEN + 0.92, tl: TAU - 1.84, segT: 72, segX: 10, segR: 2, ends: [true, true],
  });
  epiCutFront.translate(0, MUSC_CY, MUSC_CZ);
  const epiFullFront = shellSector({
    rIn: epiRIn, rOut: epiROut, x0: -37.02, x1: X_MUSC_1,
    t0: 0, tl: TAU, segT: 84, segX: 10, segR: 2, ends: [false, true],
  });
  epiFullFront.translate(0, MUSC_CY, MUSC_CZ);

  const epimisiumGroup = new THREE.Group();
  const epiBaseMesh = new THREE.Mesh(epiBase, epiMats);
  const epiOpenMesh = new THREE.Mesh(epiCutFront, epiMats);
  const epiClosedMesh = new THREE.Mesh(epiFullFront, epiMats);
  epiClosedMesh.visible = false;
  epimisiumGroup.add(epiBaseMesh, epiOpenMesh, epiClosedMesh);
  togglePairs.push({ cut: epiOpenMesh, full: epiClosedMesh });
  group.add(epimisiumGroup);

  /* ── 3. FASCICULE MUSCULARE ȘI PERIMISIUM ──────────────── */
  // Fasciculul #0 la (0, 0) este cel telescopat spre +X; alte 6 fascicule periferice umplu corpul muscular
  const fascSpecs = [
    { cy: 0, cz: 0, rad: R_FASC, lobes: 6, phase: 0.2, x1: X_FASC_1, telescoped: true },
    { cy: 10.6, cz: 5.8, rad: 5.6, lobes: 5, phase: 0.7, x1: X_MUSC_1 + 0.35 },
    { cy: -1.8, cz: 11.8, rad: 5.5, lobes: 5, phase: 1.9, x1: X_MUSC_1 + 0.25 },
    { cy: -12.6, cz: 5.2, rad: 5.9, lobes: 6, phase: 2.5, x1: X_MUSC_1 + 0.30 },
    { cy: -13.2, cz: -6.8, rad: 6.1, lobes: 5, phase: 0.4, x1: X_MUSC_1 + 0.20 },
    { cy: -2.4, cz: -13.0, rad: 5.7, lobes: 6, phase: 1.3, x1: X_MUSC_1 + 0.32 },
    { cy: 9.2, cz: -7.8, rad: 5.6, lobes: 5, phase: 2.8, x1: X_MUSC_1 + 0.28 },
  ];

  const fascSideMat = tissue({
    color: 0xb9444e, roughness: 0.56, physical: true, sheen: 0.35, sheenColor: 0xffb8b8,
    freq: 0.45, colorVar: 0.09, cavity: 0.18, bump: 0.18, bumpFreq: 1.5,
  });
  const fascCapMat = tissue({
    color: 0xffffff, map: fascSectionMap, bumpMap: fascSectionMap, bumpScale: 0.35,
    roughness: 0.62, freq: 0.6, colorVar: 0.05, cavity: 0.08,
  });

  const fascGeomsSide = [];
  const fascGeomsCap = [];
  for (const fs of fascSpecs) {
    if (fs.telescoped) continue;
    const g = polyCylinder({
      cy: fs.cy, cz: fs.cz, x0: -43, x1: fs.x1, radius: fs.rad,
      lobes: fs.lobes, lobeAmp: 0.065, phase: fs.phase, segT: 40, segX: 8, caps: [false, true],
    });
    // g are group 0 (lateral) și group 1 (capăt transversal)
    fascGeomsSide.push(g);
  }

  // În interiorul fasciculului #0 (-42 .. +12), împachetăm 11 fibre musculare satelite în jurul fibrei centrale #0 (0, 0)
  const satFibers = [];
  const nSatFib = 10;
  for (let i = 0; i < nSatFib; i++) {
    const a = (i / nSatFib) * TAU + 0.18;
    const dist = 5.45 + (i % 2) * 0.22;
    satFibers.push({
      cy: dist * Math.cos(a),
      cz: dist * Math.sin(a),
      rad: 1.48 + (i % 3) * 0.08,
      lobes: 5,
      phase: i * 1.1,
      th: a,
    });
  }

  const fibSideStriatedMat = tissue({
    color: 0xffffff, map: striationMap, roughness: 0.48,
    physical: true, sheen: 0.3, sheenColor: 0xffcccc, freq: 0.8, colorVar: 0.05, cavity: 0.08,
  });
  const fibCutFaceMat = tissue({
    color: 0xc24852, roughness: 0.58, freq: 2.6, colorVar: 0.14, cavity: 0.22, bump: 0.12, bumpFreq: 4.5,
  });

  const fascGroup = new THREE.Group();
  for (const g of fascGeomsSide) {
    fascGroup.add(new THREE.Mesh(g, [fascSideMat, fascCapMat]));
  }
  void fascGeomsCap;

  // Fibrele individuale din fasciculul telescopat #0
  const satFibGeoms = [];
  for (const sf of satFibers) {
    satFibGeoms.push(polyCylinder({
      cy: sf.cy, cz: sf.cz, x0: -38, x1: X_FASC_1, radius: sf.rad,
      lobes: sf.lobes, lobeAmp: 0.05, phase: sf.phase, segT: 26, segX: 16, caps: [false, true], uvStriated: true,
    }));
  }
  // Miezul profund al fasciculului #0 (între fibrele satelite și fibra centrală)
  const fascCoreMat = tissue({ color: 0xdccbc2, roughness: 0.72, freq: 1.2, colorVar: 0.08 });
  const fascCoreBack = new THREE.Mesh(
    new THREE.CylinderGeometry(R_FASC - 0.55, R_FASC - 0.55, 22, 40, 1, false),
    fascCoreMat,
  );
  fascCoreBack.rotation.z = Math.PI / 2;
  fascCoreBack.position.set(-27, 0, 0);
  fascGroup.add(fascCoreBack, new THREE.Mesh(merge(satFibGeoms, satFibGeoms.map(() => 0)), [fibSideStriatedMat, fibCutFaceMat]));
  // Capacele fibrelor satelite la x = X_FASC_1 ca discuri fine miofibrilare
  const satCapGeoms = satFibers.map((sf) => {
    const cg = new THREE.CircleGeometry(sf.rad * 0.98, 22);
    cg.rotateY(Math.PI / 2);
    cg.translate(X_FASC_1 + 0.02, sf.cy, sf.cz);
    return cg;
  });
  fascGroup.add(new THREE.Mesh(merge(satCapGeoms), fibCutFaceMat));
  group.add(fascGroup);

  // PERIMISIUM: septuri conjunctive între fascicule în mușchi + manșonul fasciculului #0 scos în relief
  const perimMat = tissue({
    color: 0xdfd1c5, map: collagenMap, bumpMap: collagenMap, bumpScale: 0.3,
    roughness: 0.62, physical: true, sheen: 0.4, sheenColor: 0xfff6ec, freq: 0.5, colorVar: 0.07, cavity: 0.14,
  });
  const perimGeoms = [];
  // Inele / gulere perimisiale în jurul fasciculelor periferice + punți septale radiale
  for (const fs of fascSpecs) {
    if (fs.telescoped) continue;
    const rInP = (th) => fs.rad * 1.01 * (1 + 0.065 * Math.cos(fs.lobes * th + fs.phase));
    const rOutP = (th) => (fs.rad + 0.58) * (1 + 0.065 * Math.cos(fs.lobes * th + fs.phase));
    const sg = shellSector({ rIn: rInP, rOut: rOutP, x0: -40, x1: X_MUSC_1 + 0.12, t0: 0, tl: TAU, segT: 38, segX: 4, segR: 1 });
    sg.translate(0, fs.cy, fs.cz);
    perimGeoms.push(sg);
    // Sept conjunctiv între fasciculul periferic și fasciculul central #0
    const midY = fs.cy * 0.52, midZ = fs.cz * 0.52;
    const ang = Math.atan2(fs.cz, fs.cy);
    const sept = new THREE.BoxGeometry(23, 0.52, 4.2);
    sept.rotateX(ang);
    sept.translate(-28.5, midY, midZ);
    perimGeoms.push(sept);
  }
  // Discul de matrice conjunctivă perimisială pe fața de secțiune x = X_MUSC_1 (în spatele fasciculelor, ușor retras)
  const perimPlate = shellSector({
    rIn: R_FASC + 0.35,
    rOut: (th) => (R_MUSC - 1.3) * muscProfile(th),
    x0: -38, x1: X_MUSC_1 - 0.05, t0: 0, tl: TAU, segT: 64, segX: 2, segR: 2,
  });
  // Translatăm doar conturul extern spre centrul mușchiului folosind deformare lină
  deform(perimPlate, (p) => {
    const d = Math.hypot(p.y, p.z);
    const k = THREE.MathUtils.clamp((d - (R_FASC + 0.4)) / (R_MUSC - R_FASC - 1.7), 0, 1);
    p.y += MUSC_CY * k;
    p.z += MUSC_CZ * k;
  });
  perimGeoms.push(perimPlate);

  // Manșonul de Perimisium pe fasciculul #0 telescopat (-16 .. +11.2), cu fereastră când cutaway = true
  const perimCollarIn = (th) => (R_FASC - 0.42) * (1 + 0.04 * Math.cos(6 * th + 0.2));
  const perimCollarOut = (th) => (R_FASC + 0.25) * (1 + 0.04 * Math.cos(6 * th + 0.2));
  const perimCollarBase = shellSector({ rIn: perimCollarIn, rOut: perimCollarOut, x0: X_MUSC_1 - 1, x1: -5, t0: 0, tl: TAU, segT: 56, segX: 4, segR: 1, ends: [false, false] });
  perimGeoms.push(perimCollarBase);

  const perimCollarCut = new THREE.Mesh(shellSector({
    rIn: perimCollarIn, rOut: perimCollarOut, x0: -5.02, x1: X_FASC_1 - 0.7,
    t0: THETA_OPEN + 0.95, tl: TAU - 1.9, segT: 48, segX: 6, segR: 1, ends: [true, true],
  }), perimMat);
  const perimCollarFull = new THREE.Mesh(shellSector({
    rIn: perimCollarIn, rOut: perimCollarOut, x0: -5.02, x1: X_FASC_1 - 0.7,
    t0: 0, tl: TAU, segT: 56, segX: 6, segR: 1, ends: [false, true],
  }), perimMat);
  perimCollarFull.visible = false;
  togglePairs.push({ cut: perimCollarCut, full: perimCollarFull });

  const perimisiumGroup = new THREE.Group();
  perimisiumGroup.add(new THREE.Mesh(merge(perimGeoms), perimMat), perimCollarCut, perimCollarFull);
  group.add(perimisiumGroup);

  /* ── 4. VASE ȘI NERV INTRAMUSCULAR (în epimisium și perimisium) ── */
  const artGeoms = [], venGeoms = [], nrvGeoms = [];
  // Pachet neurovascular principal în șanțul epimisial superior-anterior, cu ramuri septale în perimisium
  const nvMainPts = (dy, dz) => curve([
    [-46, 13.5 + dy, 10.5 + dz],
    [-38, 15.2 + dy, 12.2 + dz],
    [-30, 14.0 + dy, 12.6 + dz],
    [-23, 10.2 + dy, 10.4 + dz],
    [-17, 6.8 + dy, 7.6 + dz],
  ]);
  artGeoms.push(taperTube(nvMainPts(0, 0), { segments: 44, radial: 10, radius: (t) => 0.78 - 0.2 * t }));
  venGeoms.push(taperTube(nvMainPts(0.95, -0.7), { segments: 44, radial: 10, radius: (t) => 0.98 - 0.22 * t }));
  nrvGeoms.push(taperTube(nvMainPts(-0.85, 0.65), { segments: 44, radial: 9, radius: (t) => 0.68 - 0.14 * t }));

  // Ramură perforantă în perimisiul fasciculului #0 + fibră nervoasă motorie spre placa motorie a fibrei
  const subBranch = (dy, dz) => curve([
    [-23, 10.2 + dy, 10.4 + dz],
    [-14, 8.6 + dy * 0.6, 5.4 + dz * 0.6],
    [-4, 8.1 + dy * 0.5, 3.2 + dz * 0.5],
    [6, 7.9 + dy * 0.4, 2.0 + dz * 0.4],
  ]);
  artGeoms.push(taperTube(subBranch(0, 0), { segments: 32, radial: 8, radius: (t) => 0.48 - 0.18 * t }));
  venGeoms.push(taperTube(subBranch(0.55, -0.45), { segments: 32, radial: 8, radius: (t) => 0.58 - 0.2 * t }));
  // Axon motor mielinizat care coboară pe sarcolema fibrei #0
  nrvGeoms.push(taperTube(curve([
    [-14, 8.1, 5.8], [-3, 7.8, 4.1], [7, 6.6, 3.4], [14.5, 4.35, 1.5], [17.2, 4.02, 0.8],
  ]), { segments: 36, radial: 8, radius: (t) => 0.42 - 0.16 * t }));
  // Butoni sinaptici ai plăcii motorii pe sarcolemă la x ≈ 17.4
  for (const [dx, dy, dz] of [[0, 0, 0], [0.9, -0.12, 0.55], [0.8, 0.18, -0.5]]) {
    nrvGeoms.push(placed(blob({ radius: 0.42, scale: [1.3, 0.65, 1.1], detail: 2, seed: 8 }), {
      position: [17.4 + dx, 3.98 + dy, 0.8 + dz],
    }));
  }

  const artMat = tissue({ color: 0xc22b36, roughness: 0.34, physical: true, clearcoat: 0.5, freq: 1.0, colorVar: 0.08 });
  const venMat = tissue({ color: 0x4b5392, roughness: 0.4, physical: true, clearcoat: 0.4, freq: 1.0, colorVar: 0.08 });
  const nrvMat = tissue({ color: 0xedd695, roughness: 0.44, physical: true, sheen: 0.45, sheenColor: 0xfff8dc, freq: 1.4, colorVar: 0.08 });
  const vaseNervGroup = new THREE.Group();
  vaseNervGroup.add(
    new THREE.Mesh(merge(artGeoms), artMat),
    new THREE.Mesh(merge(venGeoms), venMat),
    new THREE.Mesh(merge(nrvGeoms), nrvMat),
  );
  group.add(vaseNervGroup);

  /* ── 5. ENDOMISIUM ȘI CAPILARE CONTINUE ────────────────── */
  const endoGeoms = [];
  const capGeoms = [];
  // Teacă fină de fibre reticulare pe fibrele vizibile în fereastra fasciculului #0 și la baza fibrei #0
  for (let i = 0; i < satFibers.length; i++) {
    const sf = satFibers[i];
    const eg = shellSector({
      rIn: sf.rad + 0.02, rOut: sf.rad + 0.14, x0: -6, x1: X_FASC_1 - 0.25,
      t0: 0, tl: TAU, segT: 20, segX: 3, segR: 1,
    });
    eg.translate(0, sf.cy, sf.cz);
    endoGeoms.push(eg);
  }
  // Guler delicat de endomisium pe baza fibrei #0 (x = +12 .. +16.2)
  endoGeoms.push(shellSector({
    rIn: R_FIB + 0.03, rOut: R_FIB + 0.18, x0: X_FASC_1 - 0.5, x1: 16.0,
    t0: 0, tl: TAU, segT: 48, segX: 4, segR: 1,
  }));

  // Capilare longitudinale continue cu anastomoze transversale pe fibra musculară și printre fibrele fasciculului
  const capAngles = [0.25, 1.38, -0.68, 2.55, -1.85];
  for (let k = 0; k < capAngles.length; k++) {
    const a0 = capAngles[k];
    const pts = [];
    for (let s = 0; s <= 10; s++) {
      const t = s / 10;
      const x = -5 + t * 24.5; // de la -5 până la +19.5 pe fibra #0
      const rad = x < X_FASC_1 ? THREE.MathUtils.lerp(5.8, R_FIB + 0.24, THREE.MathUtils.clamp((x + 5) / 17, 0, 1)) : R_FIB + 0.24;
      const a = a0 + 0.09 * Math.sin(s * 0.9 + k);
      pts.push([x, rad * Math.cos(a), rad * Math.sin(a)]);
    }
    capGeoms.push(taperTube(curve(pts), { segments: 40, radial: 7, radius: 0.16 }));
  }
  // Punte anastomotică transversală între primele două capilare la x = 14.5
  const anastPts = [];
  for (let s = 0; s <= 8; s++) {
    const a = THREE.MathUtils.lerp(capAngles[0], capAngles[1], s / 8);
    anastPts.push([14.4 + 0.4 * Math.sin((s / 8) * Math.PI), (R_FIB + 0.25) * Math.cos(a), (R_FIB + 0.25) * Math.sin(a)]);
  }
  capGeoms.push(taperTube(curve(anastPts), { segments: 18, radial: 6, radius: 0.13 }));

  const endoMat = tissue({
    color: 0xf0e6dc, map: endoReticMap, roughness: 0.62,
    fresnel: [0.32, 0.78], fresnelPower: 1.9, freq: 1.2, colorVar: 0.06, cavity: 0.05,
  });
  const capMat = tissue({ color: 0xc93348, roughness: 0.36, physical: true, clearcoat: 0.45, freq: 1.8, colorVar: 0.1 });
  const endomisiumGroup = new THREE.Group();
  endomisiumGroup.add(new THREE.Mesh(merge(endoGeoms), endoMat), new THREE.Mesh(merge(capGeoms), capMat));
  group.add(endomisiumGroup);

  /* ── 6. FIBRĂ MUSCULARĂ STRIATĂ: SARCOLEMĂ, NUCLEI ȘI CELULĂ SATELITĂ ── */
  const sarcRIn = R_FIB - 0.14;
  const sarcROut = R_FIB;
  const sarcOpenMat = tissue({
    color: 0xf3d8d2, roughness: 0.36, physical: true, sheen: 0.55, sheenColor: 0xffffff,
    clearcoat: 0.45, clearcoatRoughness: 0.28, fresnel: [0.44, 0.9], fresnelPower: 1.7,
    side: THREE.DoubleSide, freq: 0.9, colorVar: 0.06, cavity: 0.06,
  });
  const sarcRimMat = tissue({ color: 0xe6beb6, roughness: 0.52, freq: 1.5, colorVar: 0.08 });
  const sarcClosedMat = tissue({
    color: 0xf2d5cf, roughness: 0.32, physical: true, sheen: 0.6, sheenColor: 0xffffff,
    clearcoat: 0.5, fresnel: [0.24, 0.78], fresnelPower: 1.9, freq: 0.8, colorVar: 0.05, cavity: 0.04,
  });

  // Baza intactă a sarcolemei (x = +11.5 .. +16.2) + zona cu fereastră de disecție (+16.2 .. +45.4)
  const sarcBase = new THREE.Mesh(shellSector({
    rIn: sarcRIn, rOut: sarcROut, x0: X_FASC_1 - 0.5, x1: 16.2,
    t0: 0, tl: TAU, segT: 60, segX: 4, segR: 1, ends: [false, false],
  }), [sarcOpenMat, sarcOpenMat, sarcRimMat, sarcRimMat]);

  const sarcCut = new THREE.Mesh(shellSector({
    rIn: sarcRIn, rOut: sarcROut, x0: 16.18, x1: X_FIB_1 - 0.3,
    t0: THETA_OPEN + 1.18, tl: TAU - 2.36, segT: 56, segX: 10, segR: 1, ends: [true, true],
  }), [sarcOpenMat, sarcOpenMat, sarcRimMat, sarcRimMat]);

  const sarcFull = new THREE.Mesh(shellSector({
    rIn: sarcRIn, rOut: sarcROut, x0: 16.18, x1: X_FIB_1 - 0.3,
    t0: 0, tl: TAU, segT: 64, segX: 10, segR: 1, ends: [false, true],
  }), sarcClosedMat);
  sarcFull.visible = false;
  sarcBase.renderOrder = 3;
  sarcCut.renderOrder = 3;
  sarcFull.renderOrder = 3;
  togglePairs.push({ cut: sarcCut, full: sarcFull });

  const sarcolemaGroup = new THREE.Group();
  sarcolemaGroup.add(sarcBase, sarcCut, sarcFull);
  group.add(sarcolemaGroup);

  // NUCLEI SUBSARCOLEMALI: multipli nuclei alungiți, turtiți imediat sub sarcolemă (în afara ferestrei deschise, dar vizibili la margini!)
  const nucSpecs = [
    [19.5, THETA_OPEN + 1.34],
    [27.8, THETA_OPEN - 1.32],
    [35.2, THETA_OPEN + 1.38],
    [42.0, THETA_OPEN - 1.35],
    [23.5, Math.PI + 0.5],
    [32.0, Math.PI - 0.6],
    [39.8, Math.PI + 0.2],
    [14.2, THETA_OPEN + 0.35],
  ];
  const subsarcNucItems = nucSpecs.map(([x, th]) => {
    const rad = R_FIB - 0.32;
    const radial = new THREE.Vector3(0, Math.cos(th), Math.sin(th));
    const tang = new THREE.Vector3(0, -Math.sin(th), Math.cos(th));
    const m = new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), radial, tang);
    return {
      position: new THREE.Vector3(x, rad * Math.cos(th), rad * Math.sin(th)),
      quaternion: new THREE.Quaternion().setFromRotationMatrix(m),
      scale: [2.35, 0.34, 0.82],
    };
  });
  const nucMat = tissue({
    color: 0x5d4186, roughness: 0.44, physical: true, clearcoat: 0.3,
    freq: 1.8, colorVar: 0.14, cavity: 0.25, bump: 0.08, bumpFreq: 3.2,
  });
  const nucleiMesh = instanced(blob({ radius: 1, amp: 0.06, freq: 2.0, seed: 31, detail: 3 }), nucMat, subsarcNucItems);
  group.add(nucleiMesh);

  // CELULĂ SATELITĂ (mioblast quiescent între plasmalemă și lamina bazală, la marginea superioară vizibilă)
  const satTh = THETA_OPEN + 1.48;
  const satX = 25.5;
  const satRad = R_FIB + 0.06;
  const satRadial = new THREE.Vector3(0, Math.cos(satTh), Math.sin(satTh));
  const satTang = new THREE.Vector3(0, -Math.sin(satTh), Math.cos(satTh));
  const satBasis = new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), satRadial, satTang);
  const satQuat = new THREE.Quaternion().setFromRotationMatrix(satBasis);
  const satPos = new THREE.Vector3(satX, satRad * Math.cos(satTh), satRad * Math.sin(satTh));

  const satCellGroup = new THREE.Group();
  const satCytoGeo = placed(blob({ radius: 1, amp: 0.07, freq: 2.2, seed: 44, detail: 3 }), {
    position: satPos.toArray(), quaternion: satQuat, scale: [3.4, 0.52, 1.25],
  });
  const satNucGeo = placed(blob({ radius: 1, amp: 0.05, freq: 2.4, seed: 45, detail: 3 }), {
    position: satPos.clone().addScaledVector(satRadial, 0.04).toArray(), quaternion: satQuat, scale: [1.85, 0.34, 0.78],
  });
  const satCytoMat = tissue({
    color: 0x9ec4d8, roughness: 0.38, physical: true, sheen: 0.5, sheenColor: 0xeef8ff,
    fresnel: [0.48, 0.92], fresnelPower: 1.6, freq: 1.5, colorVar: 0.08,
  });
  const satNucMat = tissue({ color: 0x3f2d6e, roughness: 0.48, freq: 2.2, colorVar: 0.12, cavity: 0.25 });
  const satCytoMesh = new THREE.Mesh(satCytoGeo, satCytoMat);
  satCytoMesh.renderOrder = 4;
  satCellGroup.add(new THREE.Mesh(satNucGeo, satNucMat), satCytoMesh);
  group.add(satCellGroup);

  /* ── 7. MIOFIBRILE, MITOCONDRII, RETICUL SARCOPLASMATIC ȘI TUBULI T (TRIADE) ── */
  // Miofibrila centrală #0 la (0, 0) continuă în treapta 3; 9 miofibrile periferice umplu sarcoplasma fibrei #0
  const myoRingR = 2.38;
  const nPerimMyo = 9;
  const perimMyos = [];
  for (let i = 0; i < nPerimMyo; i++) {
    const th = THETA_OPEN + (i / nPerimMyo) * TAU;
    perimMyos.push({ cy: myoRingR * Math.cos(th), cz: myoRingR * Math.sin(th), rad: 0.74, th, idx: i });
  }

  const myoStriatedMat = tissue({
    color: 0xffffff, map: striationMap, roughness: 0.46,
    physical: true, sheen: 0.28, sheenColor: 0xffd2d2, freq: 1.1, colorVar: 0.05, cavity: 0.08,
  });
  const myoCapDotsMat = tissue({
    color: 0xb63845, roughness: 0.55, freq: 5.0, colorVar: 0.14, cavity: 0.25, bump: 0.08, bumpFreq: 8.0,
  });

  const myoGeoms = [];
  // Miofibrila centrală #0 de la -14 până la X_FIB_1 (+46), de unde continuă cu sarcomerele moleculare!
  myoGeoms.push(polyCylinder({
    cy: 0, cz: 0, x0: -14, x1: X_FIB_1 + 0.15, radius: R_MYO,
    lobes: 6, lobeAmp: 0.02, phase: 0, segT: 32, segX: 24, caps: [false, true], uvStriated: true,
  }));
  for (const pm of perimMyos) {
    myoGeoms.push(polyCylinder({
      cy: pm.cy, cz: pm.cz, x0: 10.5, x1: X_FIB_1 - 0.45, radius: pm.rad,
      lobes: 6, lobeAmp: 0.025, phase: pm.idx * 0.7, segT: 22, segX: 20, caps: [false, true], uvStriated: true,
    }));
  }
  const miofibrileGroup = new THREE.Group();
  miofibrileGroup.add(new THREE.Mesh(merge(myoGeoms, myoGeoms.map(() => 0)), [myoStriatedMat, myoCapDotsMat]));
  // Capetele transversale ale miofibrilelor periferice la x = X_FIB_1 - 0.45
  const myoEndCaps = perimMyos.map((pm) => {
    const c = new THREE.CircleGeometry(pm.rad * 0.98, 18);
    c.rotateY(Math.PI / 2);
    c.translate(X_FIB_1 - 0.44, pm.cy, pm.cz);
    return c;
  });
  miofibrileGroup.add(new THREE.Mesh(merge(myoEndCaps), myoCapDotsMat));
  group.add(miofibrileGroup);

  // MITOCONDRII SARCOPLASMATICE (șiruri longitudinale între miofibrile și grupuri subsarcolemale)
  const mitoItems = [];
  for (let i = 0; i < nPerimMyo; i++) {
    const thMid = THETA_OPEN + ((i + 0.5) / nPerimMyo) * TAU;
    for (let s = 0; s < 5; s++) {
      const x = 16.5 + s * 5.8 + (i % 2) * 2.1;
      if (x > X_FIB_1 - 2.2) continue;
      const rad = 1.62 + (s % 2) * 1.12;
      mitoItems.push({
        position: new THREE.Vector3(x, rad * Math.cos(thMid), rad * Math.sin(thMid)),
        quaternion: new THREE.Quaternion().setFromEuler(new THREE.Euler(r.range(-0.15, 0.15), r.range(-0.18, 0.18), Math.PI / 2)),
        scale: [0.24, 0.68 * r.range(0.85, 1.2), 0.24],
      });
    }
  }
  const mitoGeo = blob({ radius: 1, amp: 0.06, freq: 2.2, seed: 61, detail: 2 });
  const mitoMat = tissue({
    color: 0xd4623b, roughness: 0.38, physical: true, clearcoat: 0.35, sheen: 0.3, sheenColor: 0xffc6a8,
    freq: 2.4, colorVar: 0.1, cavity: 0.16,
  });
  const mitocondriiMesh = instanced(mitoGeo, mitoMat, mitoItems);
  group.add(mitocondriiMesh);

  // RETICUL SARCOPLASMATIC (cisterne terminale pereche + tubuli longitudinali anastomozanți pe miofibrilele expuse)
  // În fibra #0 (12 .. 46), discurile Z sunt la 12, 20.5, 29.0, 37.5, 46.0 (L_SARC = 8.5).
  // Joncțiunile A-I se află la xZ + 1.60 și xZ + 6.90 (2 joncțiuni A-I pe sarcomer -> 2 triade pe sarcomer!).
  const srGeoms = [];
  const tTubGeoms = [];
  // Îmbrăcăm cu manșoane SR miofibrilele expuse în fereastră (idx 0, 1, 8 și miofibrila centrală!)
  const srTargets = [
    { cy: 0, cz: 0, rad: R_MYO, t0: THETA_OPEN - 1.25, tl: 2.5 },
    { cy: perimMyos[0].cy, cz: perimMyos[0].cz, rad: perimMyos[0].rad, t0: 0, tl: TAU },
    { cy: perimMyos[1].cy, cz: perimMyos[1].cz, rad: perimMyos[1].rad, t0: 0, tl: TAU },
    { cy: perimMyos[8].cy, cz: perimMyos[8].cz, rad: perimMyos[8].rad, t0: 0, tl: TAU },
  ];

  const sarcStarts = [12.0, 20.5, 29.0, 37.5];
  for (const xZ of sarcStarts) {
    const ai1 = xZ + 1.62;
    const ai2 = xZ + L_SARC - 1.62;
    for (const ai of [ai1, ai2]) {
      if (ai < 16.5 || ai > 44.6) continue;

      // Tubul T transversal: coboară radial din sarcolemă și înconjoară miofibrilele exact la joncțiunea A-I!
      for (const tgt of srTargets) {
        const ringPts = [];
        const nPts = 20;
        const aStart = tgt.tl < TAU ? tgt.t0 : 0;
        const aSpan = tgt.tl;
        for (let k = 0; k <= nPts; k++) {
          const a = aStart + (k / nPts) * aSpan;
          const rr = tgt.rad + 0.085;
          ringPts.push([ai, tgt.cy + rr * Math.cos(a), tgt.cz + rr * Math.sin(a)]);
        }
        tTubGeoms.push(taperTube(curve(ringPts, 0.5, tgt.tl >= TAU - 0.01), {
          segments: 24, radial: 7, radius: 0.058, closed: tgt.tl >= TAU - 0.01,
        }));

        // Cele DOUĂ cisterne terminale ale reticulului sarcoplasmatic de o parte și de alta a tubului T (triada!)
        for (const dx of [-0.155, 0.155]) {
          const cistPts = [];
          for (let k = 0; k <= nPts; k++) {
            const a = aStart + (k / nPts) * aSpan;
            const rr = tgt.rad + 0.095;
            cistPts.push([ai + dx, tgt.cy + rr * Math.cos(a), tgt.cz + rr * Math.sin(a)]);
          }
          srGeoms.push(taperTube(curve(cistPts, 0.5, tgt.tl >= TAU - 0.01), {
            segments: 24, radial: 7, radius: 0.088, closed: tgt.tl >= TAU - 0.01,
          }));
        }
      }

      // Ramuri radiale ale tubulilor T care pornesc direct din ostiile sarcolemei spre interiorul fibrei
      for (const stemTh of [THETA_OPEN + 1.24, THETA_OPEN - 1.24, THETA_OPEN + 0.42, THETA_OPEN - 0.45]) {
        const rOuter = Math.abs(stemTh - THETA_OPEN) > 1.15 ? sarcRIn + 0.03 : myoRingR + 0.82;
        tTubGeoms.push(taperTube(curve([
          [ai, rOuter * Math.cos(stemTh), rOuter * Math.sin(stemTh)],
          [ai, (myoRingR * 0.65) * Math.cos(stemTh + 0.08), (myoRingR * 0.65) * Math.sin(stemTh + 0.08)],
          [ai, (R_MYO + 0.09) * Math.cos(stemTh), (R_MYO + 0.09) * Math.sin(stemTh)],
        ]), { segments: 10, radial: 6, radius: 0.052 }));
      }
    }

    // Tubuli longitudinali SR (rețea fenestrată peste banda A între ai1+0.16 și ai2-0.16, și punți peste banda I)
    const xA0 = Math.max(16.6, ai1 + 0.16);
    const xA1 = Math.min(44.5, ai2 - 0.16);
    if (xA1 - xA0 > 1.2) {
      for (const tgt of srTargets) {
        const nLong = tgt.rad > 1 ? 7 : 6;
        for (let k = 0; k < nLong; k++) {
          const a = tgt.t0 + ((k + 0.5) / nLong) * tgt.tl;
          const rr = tgt.rad + 0.082;
          const midWave = (k % 2 ? 1 : -1) * 0.09;
          srGeoms.push(taperTube(curve([
            [xA0, tgt.cy + rr * Math.cos(a), tgt.cz + rr * Math.sin(a)],
            [(xA0 + xA1) * 0.5, tgt.cy + rr * Math.cos(a + midWave), tgt.cz + rr * Math.sin(a + midWave)],
            [xA1, tgt.cy + rr * Math.cos(a), tgt.cz + rr * Math.sin(a)],
          ]), { segments: 12, radial: 6, radius: 0.048 }));
        }
        // Inel central fenestrat peste zona H (rete fenestratum)
        const xMid = (xA0 + xA1) * 0.5;
        const hPts = [];
        for (let k = 0; k <= 16; k++) {
          const a = tgt.t0 + (k / 16) * tgt.tl;
          const rr = tgt.rad + 0.085;
          hPts.push([xMid + 0.14 * Math.sin(k * 2.1), tgt.cy + rr * Math.cos(a), tgt.cz + rr * Math.sin(a)]);
        }
        srGeoms.push(taperTube(curve(hPts, 0.5, tgt.tl >= TAU - 0.01), {
          segments: 20, radial: 6, radius: 0.052, closed: tgt.tl >= TAU - 0.01,
        }));
      }
    }
  }

  const srMat = tissue({
    color: 0x74bfd4, roughness: 0.34, physical: true, clearcoat: 0.45, sheen: 0.4, sheenColor: 0xdcf6ff,
    freq: 2.0, colorVar: 0.08, cavity: 0.12,
  });
  const tTubMat = tissue({
    color: 0xebb94c, roughness: 0.32, physical: true, clearcoat: 0.5, sheen: 0.4, sheenColor: 0xfff3c4,
    freq: 2.2, colorVar: 0.08, cavity: 0.1,
  });
  const srMesh = new THREE.Mesh(merge(srGeoms), srMat);
  const tTubMesh = new THREE.Mesh(merge(tTubGeoms), tTubMat);
  group.add(srMesh, tTubMesh);

  /* ── 8. TREAPTA 3: MIOFIBRILĂ ȘI SARCOMER (miofilamente 3D + glisare animată) ── */
  // Construim 3 sarcomere complete între x = +46.0 și x = +71.5 (N_SARC_EXP = 3, L_SARC = 8.5):
  // - Discuri Z la k = 0, 1, 2, 3
  // - Linii M la k + 0.5
  // - Rețea hexagonală reală: 19 filamente groase de miozină (lungime constantă 5.26, zonă H nudă centrală + punți transversale S1)
  // - 36 filamente subțiri de actină în pozițiile trigonale (lungime constantă 3.38 pe fiecare parte a discului Z)
  const MYO_LEN = 5.26;
  const ACT_LEN = 3.38;
  const H_BARE_HALF = 0.72;

  // Pozițiile YZ în rețea hexagonală cristalină
  const hexSpacing = 0.52;
  const myosinYZ = [[0, 0]];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * TAU;
    myosinYZ.push([hexSpacing * Math.cos(a), hexSpacing * Math.sin(a)]);
  }
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * TAU;
    const rad = i % 2 === 0 ? hexSpacing * 2.0 : hexSpacing * Math.sqrt(3);
    myosinYZ.push([rad * Math.cos(a), rad * Math.sin(a)]);
  }

  // Pozițiile trigonale ale actinei (fiecare filament de actină stă echidistant între 3 filamente de miozină)
  const actinYZ = [];
  const addActinUnique = (y, z) => {
    if (Math.hypot(y, z) > R_MYO - 0.08) return;
    if (actinYZ.some(([py, pz]) => Math.hypot(py - y, pz - z) < 0.14)) return;
    actinYZ.push([y, z]);
  };
  for (let i = 0; i < 6; i++) {
    const a1 = ((i + 0.5) / 6) * TAU;
    addActinUnique((hexSpacing / Math.sqrt(3)) * Math.cos(a1), (hexSpacing / Math.sqrt(3)) * Math.sin(a1));
    addActinUnique((hexSpacing * 2 / Math.sqrt(3)) * Math.cos(a1), (hexSpacing * 2 / Math.sqrt(3)) * Math.sin(a1));
    const a2 = (i / 6) * TAU;
    addActinUnique((hexSpacing * 1.35) * Math.cos(a2 + 0.26), (hexSpacing * 1.35) * Math.sin(a2 + 0.26));
    addActinUnique((hexSpacing * 1.35) * Math.cos(a2 - 0.26), (hexSpacing * 1.35) * Math.sin(a2 - 0.26));
    addActinUnique((hexSpacing * 2.12) * Math.cos(a1), (hexSpacing * 2.12) * Math.sin(a1));
  }

  // Geometria unui Disc Z unitar (inel + zăbrele în zig-zag de alfa-actinină) centrat în x = 0
  function buildZDiscUnit() {
    const gs = [];
    const ring = new THREE.TorusGeometry(R_MYO - 0.02, 0.065, 10, 42);
    ring.rotateY(Math.PI / 2);
    gs.push(ring);
    const core = new THREE.CylinderGeometry(R_MYO - 0.03, R_MYO - 0.03, 0.09, 36);
    core.rotateZ(Math.PI / 2);
    gs.push(core);
    // Struturi în zig-zag de alfa-actinină pe ambele fețe ale discului Z
    for (let i = 0; i < actinYZ.length; i++) {
      const [ay, az] = actinYZ[i];
      const nearM = myosinYZ.reduce((best, cur) => (Math.hypot(cur[0] - ay, cur[1] - az) < Math.hypot(best[0] - ay, best[1] - az) ? cur : best), myosinYZ[0]);
      const midY = (ay + nearM[0]) * 0.5;
      const midZ = (az + nearM[1]) * 0.5;
      const dx = (i % 2 === 0 ? 1 : -1) * 0.12;
      gs.push(taperTube(curve([[0, ay, az], [dx, midY, midZ], [0, nearM[0], nearM[1]]]), { segments: 4, radial: 5, radius: 0.024 }));
    }
    return merge(gs);
  }

  // Geometria unei Linii M unitare (rețea transversală de miomezină între tijele de miozină) centrată în x = 0
  function buildMLineUnit() {
    const gs = [];
    const ring = new THREE.TorusGeometry(R_MYO - 0.08, 0.04, 8, 36);
    ring.rotateY(Math.PI / 2);
    gs.push(ring);
    for (let i = 0; i < myosinYZ.length; i++) {
      for (let j = i + 1; j < myosinYZ.length; j++) {
        const [y1, z1] = myosinYZ[i];
        const [y2, z2] = myosinYZ[j];
        if (Math.hypot(y1 - y2, z1 - z2) < hexSpacing * 1.18) {
          const d = new THREE.Vector3(0, y2 - y1, z2 - z1);
          const cyl = new THREE.CylinderGeometry(0.024, 0.024, d.length(), 5, 1, false);
          gs.push(placed(cyl, {
            position: [0, (y1 + y2) * 0.5, (z1 + z2) * 0.5],
            quaternion: alignY(d),
          }));
        }
      }
    }
    return merge(gs);
  }

  // Geometria unui pachet de miozină pentru 1 sarcomer (19 tije groase + punți transversale globulare S1 în afara zonei H nude)
  function buildMyosinBundleUnit() {
    const rodGeoms = [];
    const rodBase = new THREE.CylinderGeometry(0.056, 0.056, MYO_LEN, 9, 1, true);
    rodBase.rotateZ(Math.PI / 2);
    const capSphere = icosphere(1, 0.056);
    for (const [my, mz] of myosinYZ) {
      rodGeoms.push(placed(rodBase, { position: [0, my, mz] }));
      rodGeoms.push(placed(capSphere, { position: [-MYO_LEN * 0.5, my, mz] }));
      rodGeoms.push(placed(capSphere, { position: [MYO_LEN * 0.5, my, mz] }));
    }
    // Capetele de miozină (punți transversale) proiectate elicoidal spre filamentele de actină, LIPSIND în zona H centrală!
    const headGeo = icosphere(1, 1);
    const headItems = [];
    const xPositions = [-2.42, -2.06, -1.70, -1.34, -0.98, 0.98, 1.34, 1.70, 2.06, 2.42];
    for (let mIdx = 0; mIdx < myosinYZ.length; mIdx++) {
      const [my, mz] = myosinYZ[mIdx];
      for (let s = 0; s < xPositions.length; s++) {
        const x = xPositions[s];
        if (Math.abs(x) < H_BARE_HALF) continue;
        for (let k = 0; k < 2; k++) {
          const ang = s * 1.05 + k * Math.PI + mIdx * 0.52;
          const reach = 0.095;
          const dir = new THREE.Vector3(x > 0 ? -0.25 : 0.25, Math.cos(ang), Math.sin(ang)).normalize();
          headItems.push({
            position: new THREE.Vector3(x, my + Math.cos(ang) * reach, mz + Math.sin(ang) * reach),
            quaternion: alignY(dir),
            scale: [0.032, 0.068, 0.032],
          });
        }
      }
    }
    return { rodsGeo: merge(rodGeoms), headGeo, headItems };
  }

  // Geometria unui pachet de actină ancorat pe o față a discului Z (direcția sign = +1 sau -1)
  function buildActinHalfUnit(sign) {
    const gs = [];
    const rod = new THREE.CylinderGeometry(0.025, 0.025, ACT_LEN, 6, 1, false);
    rod.rotateZ(Math.PI / 2);
    for (const [ay, az] of actinYZ) {
      gs.push(placed(rod, { position: [sign * (ACT_LEN * 0.5), ay, az] }));
    }
    return merge(gs);
  }

  const zDiscMat = tissue({
    color: 0x5c4378, roughness: 0.44, physical: true, clearcoat: 0.35,
    freq: 3.0, colorVar: 0.1, cavity: 0.22,
  });
  const mLineMat = tissue({
    color: 0x8f5b7a, roughness: 0.48, physical: true, clearcoat: 0.3,
    freq: 3.5, colorVar: 0.1, cavity: 0.18,
  });
  const myosinMat = tissue({
    color: 0xc22b3f, roughness: 0.36, physical: true, sheen: 0.4, sheenColor: 0xff9aa4, clearcoat: 0.4,
    freq: 2.5, colorVar: 0.08, cavity: 0.15,
  });
  const actinMat = tissue({
    color: 0xf0a665, roughness: 0.38, physical: true, sheen: 0.45, sheenColor: 0xffe4c4, clearcoat: 0.3,
    freq: 3.2, colorVar: 0.08, cavity: 0.1,
  });

  const zUnitGeo = buildZDiscUnit();
  const mUnitGeo = buildMLineUnit();
  const myoUnit = buildMyosinBundleUnit();
  const actPlusGeo = buildActinHalfUnit(1);
  const actMinusGeo = buildActinHalfUnit(-1);

  const zDiscGroup = new THREE.Group();
  const mLineGroup = new THREE.Group();
  const myosinGroup = new THREE.Group();
  const actinGroup = new THREE.Group();

  const zDiscNodes = [];
  const mLineNodes = [];
  const myosinNodes = [];
  const actinPlusNodes = [];
  const actinMinusNodes = [];

  for (let k = 0; k <= N_SARC_EXP; k++) {
    const zm = new THREE.Mesh(zUnitGeo, zDiscMat);
    zDiscGroup.add(zm);
    zDiscNodes.push(zm);
  }
  for (let k = 0; k < N_SARC_EXP; k++) {
    const mm = new THREE.Mesh(mUnitGeo, mLineMat);
    mLineGroup.add(mm);
    mLineNodes.push(mm);

    const myoNode = new THREE.Group();
    myoNode.add(
      new THREE.Mesh(myoUnit.rodsGeo, myosinMat),
      instanced(myoUnit.headGeo, myosinMat, myoUnit.headItems),
    );
    myosinGroup.add(myoNode);
    myosinNodes.push(myoNode);

    const ap = new THREE.Mesh(actPlusGeo, actinMat);
    const am = new THREE.Mesh(actMinusGeo, actinMat);
    actinGroup.add(ap, am);
    actinPlusNodes.push(ap);
    actinMinusNodes.push(am);
  }

  // Semicilindru subțire de tranziție pe primul sfert al sarcomerului #0 ca trecerea fibră -> miofilamente să fie organică
  const collarTrans = new THREE.Mesh(shellSector({
    rIn: R_MYO - 0.02, rOut: R_MYO + 0.05, x0: X_FIB_1 - 0.2, x1: X_FIB_1 + 2.2,
    t0: THETA_OPEN + 1.35, tl: TAU - 2.7, segT: 28, segX: 4, segR: 1,
  }), myoStriatedMat);
  miofibrileGroup.add(collarTrans);

  group.add(zDiscGroup, mLineGroup, myosinGroup, actinGroup);

  function layoutSarcomeres(sarcLen) {
    for (let k = 0; k <= N_SARC_EXP; k++) {
      zDiscNodes[k].position.x = X_FIB_1 + k * sarcLen;
    }
    for (let k = 0; k < N_SARC_EXP; k++) {
      const xL = X_FIB_1 + k * sarcLen;
      const xR = X_FIB_1 + (k + 1) * sarcLen;
      const xMid = (xL + xR) * 0.5;
      mLineNodes[k].position.x = xMid;
      myosinNodes[k].position.x = xMid;
      actinPlusNodes[k].position.x = xL;
      actinMinusNodes[k].position.x = xR;
    }
  }
  layoutSarcomeres(L_SARC);

  // Animație fiziologică fină: glisarea filamentelor de actină printre cele de miozină (scurtare ±9%, banda A constantă!)
  function update(t) {
    const shorten = 0.5 * (1 - Math.cos(t * 1.35)); // 0 (relaxat) -> 1 (contractat) -> 0
    const curL = L_SARC * (1 - 0.13 * shorten);
    layoutSarcomeres(curL);
  }

  const cutaway = {
    label: 'Deschide sarcolema',
    initial: true,
    set(open) {
      for (const pair of togglePairs) {
        pair.cut.visible = open;
        pair.full.visible = !open;
      }
    },
  };

  /* ── Părți anatomice și histologice ────────────────────── */
  const G_ORG = 'Mușchi și teci conjunctive';
  const G_FIB = 'Fibră musculară (sincitiu)';
  const G_SARC = 'Sarcomer și miofilamente';

  const parts = [
    part('tendon', 'Tendon și joncțiune miotendinoasă', 'Tendo et junctio myotendinea',
      'Fascicule dense, paralele, de fibre de colagen de tip I care transmit osului forța generată de contracția musculară. La joncțiunea miotendinoasă, capetele fibrelor musculare prezintă invaginări adânci ale sarcolemei în care pătrund fibrilele de colagen, mărind suprafața de ancorare mecanică.',
      tendonMesh, { group: G_ORG, color: '#f2ece2' }),
    part('epimisium', 'Epimisium', 'Epimysium',
      'Teacă externă de țesut conjunctiv dens neregulat care învelește mușchiul scheletic în întregime și se continuă la capete cu tendonul. Prin el pătrund vasele și nervii principali care se distribuie apoi în septurile perimisiale.',
      epimisiumGroup, { group: G_ORG, color: '#e4d8ca' }),
    part('perimisium', 'Perimisium', 'Perimysium',
      'Septuri conjunctive derivate din epimisium care împart corpul muscular în fascicule de zeci până la sute de fibre musculare. Conține colagen de tip I și III, fibre elastice, arteriole, venule și ramuri nervoase motorii și proprioceptive.',
      perimisiumGroup, { group: G_ORG, color: '#dcd0c4' }),
    part('fascicule', 'Fascicule musculare', 'Fasciculi musculares',
      'Unități arhitecturale vizibile macroscopic pe secțiunea transversală a mușchiului, formate din fibre musculare poligonale strâns grupate. Un fascicul este extras spre dreapta pentru a ilustra trecerea de la scala tisulară la cea celulară.',
      fascGroup, { group: G_ORG, color: '#b9444e' }),
    part('endomisium', 'Endomisium și capilare', 'Endomysium et vasa capillaria',
      'Rețea delicată de fibre reticulare (colagen de tip III) și lamină externă care înconjoară fiecare fibră musculară în parte. Adăpostește o bogată rețea de capilare continue orientate longitudinal, cu punți anastomotice ce se adaptează scurtării fibrei.',
      endomisiumGroup, { group: G_ORG, color: '#e8dad0' }),
    part('vase-nerv', 'Vase și nerv intramuscular', 'Vasa et nervus intramuscularis',
      'Pachet neurovascular format din arteriole, venule și fibre nervoase mielinizate care străbat epimisiul și perimisiul. Axonul unui neuron motor alfa se termină pe sarcolemă prin butonii sinaptici ai plăcii motorii (joncțiunea neuromusculară).',
      vaseNervGroup, { group: G_ORG, color: '#c22b36' }),

    part('sarcolema', 'Sarcolemă', 'Sarcolemma',
      'Membrana plasmatică a fibrei musculare împreună cu lamina bazală externă; propagă potențialul de acțiune de la placa motorie pe toată suprafața celulei și în profunzime prin tubulii T. Complexele distroglican-distrofină leagă actina subsarcolemală de laminina din matrice.',
      sarcolemaGroup, { group: G_FIB, color: '#f0d2cc' }),
    part('nuclei', 'Nuclei subsarcolemali', 'Nuclei subsarcolemmales',
      'Fibra musculară scheletică este un sincitiu multinucleat lung (până la câțiva centimetri), rezultat prin fuziunea mioblastelor embrionare. Sutele de nuclei alungiți sunt împinși la periferie, imediat sub sarcolemă — criteriu esențial de diagnostic diferențial față de miocardocit și fibra netedă.',
      nucleiMesh, { group: G_FIB, color: '#5d4186' }),
    part('celula-satelita', 'Celulă satelită', 'Myosatellitocytus',
      'Celulă stem miogenă uninucleată, fusiformă, aflată în stare quiescentă între plasmalema fibrei musculare și lamina bazală comună. După microtraumatisme sau leziuni musculare se activează, proliferează și fuzionează pentru a regenera fibrele afectate.',
      satCellGroup, { group: G_FIB, color: '#9ec4d8' }),
    part('miofibrile', 'Miofibrile', 'Myofibrillae',
      'Organite cilindrice contractile de 1–2 µm diametru care ocupă circa 80% din volumul sarcoplasmei, paralele cu axul lung al fibrei. Alinierea în registru a benzilor întunecate A (anizotrope) și clare I (izotrope) conferă întregii fibre striația transversală caracteristică.',
      miofibrileGroup, { group: G_FIB, color: '#b83c48' }),
    part('mitocondrii', 'Mitocondrii sarcoplasmatice', 'Mitochondria sarcoplasmatica (Sarcosomata)',
      'Mitocondrii numeroase, dispuse în șiruri longitudinale între miofibrile și în grămezi subsarcolemale, bogate în criste. Furnizează ATP-ul necesar detașării capetelor de miozină de pe actină și pompării active a ionilor de Ca²⁺ înapoi în reticulul sarcoplasmatic (SERCA).',
      mitocondriiMesh, { group: G_FIB, color: '#d4623b' }),
    part('reticul-sarcoplasmatic', 'Reticul sarcoplasmatic', 'Reticulum sarcoplasmicum',
      'Reticul endoplasmatic neted specializat care îmbracă fiecare miofibrilă într-o rețea de tubuli longitudinali anastomozanți, dilatați la capete în două cisterne terminale. Stochează Ca²⁺ legat de calsechestrină și îl eliberează rapid în citosol prin canalul-receptor rianodinic (RyR1).',
      srMesh, { group: G_FIB, color: '#74bfd4' }),
    part('tubuli-t', 'Tubuli T și triade', 'Tubuli transversi et triades',
      'Invaginări tubulare transversale ale sarcolemei care pătrund adânc în jurul miofibrilelor. La mamifere, fiecare tubul T este flancat de două cisterne terminale ale reticulului sarcoplasmatic exact la joncțiunea dintre banda A și banda I, alcătuind o triadă (două triade pe sarcomer) pentru cuplarea excitație-contracție.',
      tTubMesh, { group: G_FIB, color: '#ebb94c' }),

    part('discuri-z', 'Discuri Z (linia Z)', 'Discus Z (Linea Z)',
      'Rețea proteică densă în zig-zag, bogată în α-actinină, desmină și titină, care bisectează fiecare bandă clară I și ancorează capetele plus ale filamentelor subțiri de actină. Segmentul cuprins între două discuri Z succesive definește sarcomerul (~2,2–2,5 µm în repaus), unitatea morfofuncțională contractilă.',
      zDiscGroup, { group: G_SARC, color: '#5c4378' }),
    part('linia-m', 'Linia M', 'Linea M',
      'Rețea transversală de proteine structurale (miomezină, proteina C și obscurină) situată în centrul zonei H și al benzii A. Menține filamentele groase de miozină fixate într-o rețea hexagonală stabilă în timpul contracției izotonice și izometrice.',
      mLineGroup, { group: G_SARC, color: '#8f5b7a' }),
    part('miozina', 'Filamente groase de miozină (banda A)', 'Myofilamenta crassa',
      'Tije bipolare de ~15 nm grosime și 1,6 µm lungime, alcătuite din sute de molecule de miozină II și stabilizate elastic de titină. Capetele globulare S1 cu activitate ATP-azică proemină spre actină în zonele laterale de suprapunere, lipsind în zona H nudă centrală; lungimea benzii A rămâne constantă în contracție.',
      myosinGroup, { group: G_SARC, color: '#c22b3f' }),
    part('actina', 'Filamente subțiri de actină (banda I)', 'Myofilamenta tenuia',
      'Dublu helix de actină F (~7 nm diametru, ~1 µm lungime) asociat cu tropomiozina și complexul troponinic (TnC, TnI, TnT), ancorat în discul Z. Când Ca²⁺ se leagă de troponina C, tropomiozina eliberează situsurile de legare, iar capetele de miozină trag filamentele de actină spre linia M, scurtând banda I și zona H.',
      actinGroup, { group: G_SARC, color: '#f0a665' }),
  ];

  return {
    group,
    parts,
    cutaway,
    update,
    animated: true,
    scale: 'mm → nm, telescopat (mușchi → fascicul → fibră → miofibrilă → sarcomer)',
    minDistance: 4.5,
    thumbView: { position: [10, 56, 198], target: [-2, -1, 0] },
    views: [
      { label: 'Ansamblu telescopat', position: [8, 62, 222], target: [-2, -1, 0] },
      { label: 'Epimisium și fascicule', position: [8, 36, 92], target: [-28, -1, 0] },
      { label: 'Fibră, reticul și triade', position: [36, 14, 34], target: [29, 0.2, 0] },
      { label: 'Sarcomer: actină și miozină', position: [64, 8.2, 22], target: [58.5, 0, 0] },
    ],
    labels: [
      { text: 'Mușchi', position: [-32, 22.8, 0], views: [0] },
      { text: 'Fascicul', position: [-2, 9.6, 0], views: [0] },
      { text: 'Fibră musculară', position: [29, 5.4, 0], views: [0] },
      { text: 'Miofibrilă / Sarcomer', position: [58.5, 2.8, 0], views: [0] },
    ],
  };
}
