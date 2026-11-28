// Alveole și bariera alveolo-capilară: acin pulmonar distal cu bronhiolă terminală și
// respiratorie, mușchi Reisseisen, canale și saci alveolari, rețea capilară perialveolară,
// septuri cu pori Kohn, pneumocite I și II, surfactant, macrofage și membrana respiratorie.
import {
  THREE, TAU, rng, fbm3, tissue, canvasTexture, voronoiCanvas, gridSurface, merge, placed,
  icosphere, deform, blob, taperTube, curve, erythrocyteGeometry, instanced, alignY, part,
} from './lib.mjs';

const Z_CUT = 24.0;
const SAC_OPEN_C = [14, -15, 16];

function colorTube(crv, { segments = 48, radial = 8, radius = 0.6, caps = false, closed = false, colorAt = null } = {}) {
  const g = taperTube(crv, { segments, radial, radius, caps, closed });
  const count = g.attributes.position.count;
  const col = new Float32Array(count * 3);
  const uv = g.attributes.uv;
  const c = colorAt ? colorAt(0) : { r: 1, g: 1, b: 1 };
  for (let i = 0; i < count; i++) {
    const t = uv.getX(i);
    const k = colorAt ? colorAt(t) : c;
    col[i * 3] = k.r;
    col[i * 3 + 1] = k.g;
    col[i * 3 + 2] = k.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(407);

  const cDeoxy = new THREE.Color(0x3e52a8);
  const cMid = new THREE.Color(0x8e3678);
  const cOxy = new THREE.Color(0xd62834);
  const tmpCol = new THREE.Color();
  const oxyGradient = (k) => {
    const u = Math.max(0, Math.min(1, k));
    return u < 0.5
      ? tmpCol.copy(cDeoxy).lerp(cMid, u * 2).clone()
      : tmpCol.copy(cMid).lerp(cOxy, (u - 0.5) * 2).clone();
  };

  /* ── Procedural histological textures ──────────────────── */
  // Squamous alveolar epithelium (Pneumocyte type I polygonal pavement)
  const sqMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 18, seed: 14, border: 0.055, light: '#f4dad4', dark: '#cfa09c' });
    for (const [px, py] of pts) {
      const g = ctx.createRadialGradient(px, py, 1, px, py, 12);
      g.addColorStop(0, 'rgba(128,88,136,0.42)');
      g.addColorStop(1, 'rgba(128,88,136,0)');
      ctx.fillStyle = g;
      for (const ox of [-w, 0, w]) {
        for (const oy of [-h, 0, h]) {
          ctx.beginPath();
          ctx.ellipse(px + ox, py + oy, 10, 7, 0.3, 0, TAU);
          ctx.fill();
        }
      }
    }
  }, { repeat: [2.2, 2.2] });

  // Outer alveolar wall subtle lobular/collagenous texture
  const alvOuterMap = canvasTexture(256, 256, (ctx, w, h) => {
    voronoiCanvas(ctx, w, h, { cells: 28, seed: 22, border: 0.08, light: '#efd3cb', dark: '#d6aca4' });
  }, { repeat: [2, 2] });

  // Bronchiolar wall texture (longitudinal mucosal folds + adventitia)
  const bronchMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#dfa9a2';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(31);
    for (let i = 0; i < 48; i++) {
      const y0 = rr() * h;
      ctx.strokeStyle = rr() < 0.5 ? 'rgba(246,220,214,0.55)' : 'rgba(176,112,108,0.45)';
      ctx.lineWidth = rr.range(2, 5);
      ctx.beginPath();
      for (let x = 0; x <= w; x += 8) {
        ctx.lineTo(x, y0 + Math.sin((x / w) * TAU * 2 + i) * 3.5);
      }
      ctx.stroke();
    }
  }, { repeat: [3, 2] });

  // Bronchiolar lumen (cuboidal ciliated + dome-shaped Clara cells)
  const bronchLumenMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 52, seed: 19, border: 0.12, light: '#e8b6b0', dark: '#b67d7c' });
    const rr = rng(55);
    for (const [px, py] of pts) {
      ctx.fillStyle = rr() < 0.35 ? '#f5d4c8' : '#7b5588';
      ctx.beginPath();
      ctx.arc(px, py, rr.range(3.5, 5.5), 0, TAU);
      ctx.fill();
    }
  }, { repeat: [3, 2] });

  // Septal cut face texture (stromal collagen + fibroblast nuclei)
  const septCutMap = canvasTexture(256, 128, (ctx, w, h) => {
    ctx.fillStyle = '#e5beb8';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(73);
    for (let i = 0; i < 45; i++) {
      ctx.strokeStyle = rr() < 0.5 ? 'rgba(250,232,226,0.65)' : 'rgba(182,120,118,0.55)';
      ctx.lineWidth = rr.range(1.5, 3.5);
      const x = rr() * w, y = rr() * h;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + rr.range(16, 42), y + rr.range(-8, 8));
      ctx.stroke();
    }
    for (let i = 0; i < 12; i++) {
      ctx.fillStyle = '#6c4572';
      ctx.beginPath();
      ctx.ellipse(rr() * w, rr() * h, 6, 2.4, rr.range(-0.4, 0.4), 0, TAU);
      ctx.fill();
    }
  }, { repeat: [2, 1] });

  /* ── Materials ─────────────────────────────────────────── */
  const bronchMat = tissue({
    color: 0xffffff, map: bronchMap, bumpMap: bronchMap, bumpScale: 0.45,
    roughness: 0.56, freq: 0.25, colorVar: 0.07, cavity: 0.16,
  });
  const bronchInMat = tissue({
    color: 0xffffff, map: bronchLumenMap, bumpMap: bronchLumenMap, bumpScale: 0.35,
    roughness: 0.42, physical: true, clearcoat: 0.35, side: THREE.DoubleSide, freq: 0.4, colorVar: 0.06,
  });
  const muscleMat = tissue({
    color: 0xb9525c, roughness: 0.46, physical: true, sheen: 0.35, sheenColor: 0xffb8b8,
    freq: 0.6, colorVar: 0.1, cavity: 0.2, bump: 0.18, bumpFreq: 1.8,
  });
  const ductMat = tissue({
    color: 0xecc6be, map: alvOuterMap, roughness: 0.54, side: THREE.DoubleSide,
    freq: 0.28, colorVar: 0.08, cavity: 0.18,
  });
  const alvMat = tissue({
    color: 0xf4d8d0, map: alvOuterMap, bumpMap: alvOuterMap, bumpScale: 0.3,
    roughness: 0.5, physical: true, sheen: 0.35, sheenColor: 0xfff0ea,
    freq: 0.22, colorVar: 0.08, cavity: 0.2,
  });
  const pneumo1Mat = tissue({
    color: 0xffffff, map: sqMap, bumpMap: sqMap, bumpScale: 0.22,
    roughness: 0.38, physical: true, clearcoat: 0.35, clearcoatRoughness: 0.35,
    side: THREE.DoubleSide, freq: 0.35, colorVar: 0.05, cavity: 0.1,
  });
  const pneumo1NucMat = tissue({
    color: 0x7b5688, roughness: 0.44, physical: true, clearcoat: 0.3, freq: 1.5, colorVar: 0.08,
  });
  const septMat = tissue({
    color: 0xe3b3ac, map: septCutMap, bumpMap: septCutMap, bumpScale: 0.25,
    roughness: 0.62, side: THREE.DoubleSide, freq: 0.45, colorVar: 0.08, cavity: 0.18,
  });
  const pneumo2BodyMat = tissue({
    color: 0xe89a84, roughness: 0.38, physical: true, sheen: 0.5, sheenColor: 0xffe4d4,
    fresnel: [0.68, 0.96], fresnelPower: 1.9, freq: 1.4, colorVar: 0.08, cavity: 0.12,
  });
  const lamellarMat = tissue({
    color: 0xf5d478, roughness: 0.22, physical: true, clearcoat: 0.7, freq: 3.0, colorVar: 0.1,
  });
  const surfactantMat = tissue({
    color: 0xdaf2f8, roughness: 0.08, physical: true, clearcoat: 0.95, clearcoatRoughness: 0.08,
    fresnel: [0.04, 0.3], fresnelPower: 1.8, side: THREE.DoubleSide, freq: 0.4, colorVar: 0.04, cavity: 0,
  });
  const macroCytoMat = tissue({
    color: 0xd8c3b8, roughness: 0.52, physical: true, sheen: 0.55, sheenColor: 0xfff5ee,
    fresnel: [0.58, 0.94], fresnelPower: 1.7, freq: 1.2, colorVar: 0.1, cavity: 0.2,
  });
  const dustMat = tissue({
    color: 0x352c32, roughness: 0.65, freq: 3.0, colorVar: 0.15,
  });
  const artMat = tissue({
    color: 0x4154a6, roughness: 0.36, physical: true, clearcoat: 0.45, clearcoatRoughness: 0.3,
    freq: 0.45, colorVar: 0.08, cavity: 0.15, bump: 0.12,
  });
  const venMat = tissue({
    color: 0xcf2935, roughness: 0.34, physical: true, clearcoat: 0.5, clearcoatRoughness: 0.28,
    freq: 0.45, colorVar: 0.08, cavity: 0.14, bump: 0.1,
  });
  const capNetMat = tissue({
    color: 0xffffff, vertexColors: true, roughness: 0.34, physical: true,
    clearcoat: 0.48, clearcoatRoughness: 0.28, freq: 0.8, colorVar: 0.06, cavity: 0.1,
  });
  const rbcMat = tissue({
    color: 0xc21824, roughness: 0.38, physical: true, sheen: 0.45, sheenColor: 0xff7a6e,
    clearcoat: 0.35, freq: 0.8, colorVar: 0.07, cavity: 0.06,
  });
  const elasticMat = tissue({
    color: 0xead488, roughness: 0.35, physical: true, sheen: 0.5, sheenColor: 0xfff8dc,
    freq: 1.4, colorVar: 0.08, cavity: 0.08,
  });
  const basalLamMat = tissue({
    color: 0xf4e6be, roughness: 0.28, physical: true, clearcoat: 0.65,
    side: THREE.DoubleSide, freq: 1.6, colorVar: 0.05,
  });
  const capEndoCutMat = tissue({
    color: 0xd45b68, roughness: 0.4, physical: true, clearcoat: 0.4,
    side: THREE.DoubleSide, freq: 1.4, colorVar: 0.08,
  });

  /* ── 1. Bronhiolă terminală și respiratorie ────────────── */
  const brCurve = curve([
    [-50, 62, -26],
    [-38, 47, -18],
    [-25, 32, -10],
    [-12, 17, -3],
  ]);
  const brRIn = (t) => 7.4 - 1.5 * t;
  const brROut = (t) => 9.2 - 1.7 * t;

  // Hollow thick-walled bronchiolar tube (open lumen at proximal end so mucosa is visible)
  const brFrames = brCurve.computeFrenetFrames(48, false);
  const brPt = (u, v, radFn, out) => {
    const idx = Math.min(48, Math.round(v * 48));
    const P = brCurve.getPointAt(v);
    const N = brFrames.normals[idx], B = brFrames.binormals[idx];
    const a = u * TAU;
    const w = 1 + 0.05 * Math.sin(a * 7 + v * 6); // subtle mucosal plicae on inner/outer profile
    const rad = radFn(v) * w;
    out.set(
      P.x + Math.cos(a) * rad * N.x + Math.sin(a) * rad * B.x,
      P.y + Math.cos(a) * rad * N.y + Math.sin(a) * rad * B.y,
      P.z + Math.cos(a) * rad * N.z + Math.sin(a) * rad * B.z,
    );
  };
  const brOuterGeo = gridSurface(40, 48, (u, v, p) => brPt(u, v, brROut, p));
  const brInnerGeo = gridSurface(40, 48, (u, v, p) => brPt(u, v, (t) => brRIn(t) * (1 + 0.07 * Math.sin(u * TAU * 9)), p), { flip: true });
  const brTopCapGeo = gridSurface(40, 2, (u, v, p) => {
    const ri = brRIn(0) * (1 + 0.07 * Math.sin(u * TAU * 9));
    const ro = brROut(0);
    brPt(u, 0, () => ri + (ro - ri) * v, p);
  }, { flip: false });

  // Solitary respiratory-bronchiole alveoli budding directly off the distal half of the bronchiole
  const respAlvGeoms = [];
  const respBuds = [
    { t: 0.58, ang: 0.4, rad: 8.6 },
    { t: 0.74, ang: 2.6, rad: 9.2 },
    { t: 0.86, ang: -1.1, rad: 9.6 },
  ];
  for (let i = 0; i < respBuds.length; i++) {
    const b = respBuds[i];
    const idx = Math.round(b.t * 48);
    const P = brCurve.getPointAt(b.t);
    const N = brFrames.normals[idx], B = brFrames.binormals[idx];
    const dir = new THREE.Vector3()
      .addScaledVector(N, Math.cos(b.ang))
      .addScaledVector(B, Math.sin(b.ang))
      .normalize();
    const center = P.clone().addScaledVector(dir, brROut(b.t) + b.rad * 0.58);
    respAlvGeoms.push(placed(blob({ radius: b.rad, amp: 0.07, freq: 1.6, seed: 80 + i, detail: 3 }), {
      position: center.toArray(),
    }));
  }

  // Dome-shaped Clara (club) cells bulging slightly inside the proximal cut lumen
  const claraItems = [];
  for (let k = 0; k < 18; k++) {
    const v = 0.02 + (k % 3) * 0.045;
    const u = (k / 18) + r.range(-0.02, 0.02);
    const P = new THREE.Vector3();
    brPt(u, v, brRIn, P);
    const center = brCurve.getPointAt(v);
    const inward = center.sub(P).normalize();
    claraItems.push({
      position: P.clone().addScaledVector(inward, 0.25),
      quaternion: alignY(inward),
      scale: [0.85, 1.15, 0.85],
    });
  }
  const bronchioleGroup = new THREE.Group();
  bronchioleGroup.add(
    new THREE.Mesh(merge([brOuterGeo, brTopCapGeo, ...respAlvGeoms]), bronchMat),
    new THREE.Mesh(brInnerGeo, bronchInMat),
    instanced(icosphere(2, 1), bronchInMat, claraItems),
  );
  group.add(bronchioleGroup);

  /* ── 2. Mușchi neted bronhiolar (Reisseisen) ───────────── */
  const muscleGeoms = [];
  for (const sign of [1, -1]) {
    for (let band = 0; band < 3; band++) {
      const pts = [];
      const steps = 42;
      for (let i = 0; i <= steps; i++) {
        const v = 0.02 + (i / steps) * 0.96;
        const idx = Math.min(48, Math.round(v * 48));
        const P = brCurve.getPointAt(v);
        const N = brFrames.normals[idx], B = brFrames.binormals[idx];
        const a = (band / 3) * TAU + sign * v * TAU * 1.65;
        const rad = brROut(v) + 0.42;
        pts.push(new THREE.Vector3(
          P.x + Math.cos(a) * rad * N.x + Math.sin(a) * rad * B.x,
          P.y + Math.cos(a) * rad * N.y + Math.sin(a) * rad * B.y,
          P.z + Math.cos(a) * rad * N.z + Math.sin(a) * rad * B.z,
        ));
      }
      muscleGeoms.push(taperTube(curve(pts), {
        segments: 56, radial: 8,
        radius: (t) => (0.68 - 0.22 * t),
        profile: (_t, ang) => (0.55 + 0.55 * Math.abs(Math.cos(ang))),
      }));
    }
  }
  // Sphincteric muscle rings at the entrances of the three alveolar ducts
  const ductStarts = [
    { pos: [-16, 10, 1], dir: [-0.62, -0.68, 0.38], rad: 6.4 },
    { pos: [-5, 13, -7], dir: [0.76, -0.25, -0.58], rad: 6.0 },
    { pos: [-6, 10, 4], dir: [0.58, -0.66, 0.48], rad: 6.6 },
  ];
  for (const ds of ductStarts) {
    const tor = new THREE.TorusGeometry(ds.rad, 0.52, 10, 32);
    const q = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(...ds.dir).normalize(),
    );
    muscleGeoms.push(placed(tor, { position: ds.pos, quaternion: q }));
  }
  const muscleMesh = new THREE.Mesh(merge(muscleGeoms), muscleMat);
  group.add(muscleMesh);

  /* ── 3. Canale alveolare și saci alveolari intacți ─────── */
  const ductCurves = [
    curve([[-12, 17, -3], [-24, 2, 4], [-36, -14, 9]]),        // Left-inferior duct → Sac A
    curve([[-12, 17, -3], [6, 13, -12], [25, 8, -19]]),        // Right-posterior duct → Sac B
    curve([[-12, 17, -3], [-1, 4, 6], [9, -7, 13]]),           // Anterior-inferior duct → Sac C (opened)
  ];
  const ductGeoms = [];
  for (let d = 0; d < ductCurves.length; d++) {
    ductGeoms.push(taperTube(ductCurves[d], {
      segments: 32, radial: 16,
      radius: (t) => 6.4 - 0.9 * t + 0.6 * Math.sin(t * Math.PI * 5),
      caps: false,
    }));
  }
  const ductMesh = new THREE.Mesh(merge(ductGeoms), ductMat);
  group.add(ductMesh);

  // Intact Alveolar Sacs (Sac A at bottom-left, Sac B at back-right, plus duct-wall alveoli)
  const intactAlveoli = [
    // Sac A (left-inferior grape cluster around [-38, -20, 10])
    { c: [-48, -10, 12], r: 12.5, seed: 101 },
    { c: [-52, -25, 8], r: 13.2, seed: 102 },
    { c: [-41, -35, 14], r: 13.0, seed: 103 },
    { c: [-27, -31, 16], r: 12.2, seed: 104 },
    { c: [-34, -22, 23], r: 12.4, seed: 105 },
    { c: [-43, -18, -3], r: 13.0, seed: 106 },
    { c: [-28, -16, -4], r: 11.8, seed: 107 },
    { c: [-26, -3, 14], r: 11.2, seed: 108 },
    { c: [-38, -32, -1], r: 12.0, seed: 109 },
    // Sac B (right-posterior grape cluster around [30, 6, -20])
    { c: [18, 20, -18], r: 12.0, seed: 111 },
    { c: [34, 19, -18], r: 12.8, seed: 112 },
    { c: [43, 6, -15], r: 13.2, seed: 113 },
    { c: [38, -8, -18], r: 12.6, seed: 114 },
    { c: [24, -7, -22], r: 12.2, seed: 115 },
    { c: [31, 7, -31], r: 12.8, seed: 116 },
    { c: [29, 9, -8], r: 11.6, seed: 117 },
    // Alveoli along anterior duct neck
    { c: [-2, 1, 16], r: 10.6, seed: 121 },
    { c: [13, 3, 9], r: 11.0, seed: 122 },
  ];

  const makeAlveolusPoly = (spec, detail = 3) => {
    const center = new THREE.Vector3(...spec.c);
    const g = icosphere(detail, spec.r);
    return deform(g, (p) => {
      const world = p.clone().add(center);
      // Gently flatten faces where neighboring alveoli press against each other (polyhedral look)
      for (const nb of intactAlveoli) {
        if (nb === spec) continue;
        const q = new THREE.Vector3(...nb.c);
        const diff = q.clone().sub(center);
        const dist = diff.length();
        if (dist < (spec.r + nb.r) * 0.96 && dist > 1e-3) {
          const dir = diff.divideScalar(dist);
          const midPlane = (dist * dist + spec.r * spec.r - nb.r * nb.r) / (2 * dist) - 0.35;
          const proj = p.dot(dir);
          if (proj > midPlane) {
            p.addScaledVector(dir, (midPlane - proj) * 0.78);
          }
        }
      }
      const d = 1 + 0.045 * (fbm3(world.x * 0.14, world.y * 0.14, world.z * 0.14, spec.seed) - 0.5) * 2;
      p.multiplyScalar(d);
    });
  };

  const intactAlvGeoms = intactAlveoli.map((s) => placed(makeAlveolusPoly(s, 3), { position: s.c }));

  /* ── 4. Sacul alveolar frontal (deschis prin cutaway) ───── */
  // 5 peripheral alveolar chambers arranged around central atrium SAC_OPEN_C = [14, -15, 16],
  // cleanly sectioned at Z = Z_CUT = 24.0 when cutaway is open!
  const [OCX, OCY, OCZ] = SAC_OPEN_C;
  const N_LOC = 5;
  const R_ATRIUM = 7.4;
  const R_OUTER_BASE = 22.8;
  const Z_BACK_CENTER = 3.5;

  const locAngles = [];
  for (let s = 0; s < N_LOC; s++) locAngles.push(0.28 + (s * TAU) / N_LOC);

  const outerProfileR = (ang) => {
    // Scalloped berry-like 5-lobed alveolar rosette profile
    let best = 0;
    for (let s = 0; s < N_LOC; s++) {
      const mid = locAngles[s] + TAU / (2 * N_LOC);
      let da = ((ang - mid) % TAU + TAU) % TAU;
      if (da > Math.PI) da -= TAU;
      const lobe = Math.cos(Math.min(Math.PI / 2, Math.abs(da) * (N_LOC / 2)));
      if (lobe > best) best = lobe;
    }
    return R_OUTER_BASE - 3.6 + 5.8 * Math.pow(best, 0.72);
  };

  // Back dome cup of the opened alveolar sac (lined inside by Pneumocyte type I, outside by alveolar wall)
  const openInnerGeoms = [];
  const openOuterGeoms = [];
  const septGeoms = [];

  // Inner & outer continuous 5-lobed alveolar cup up to Z_CUT
  const cupPoint = (u, v, wallOffset, target) => {
    const ang = u * TAU;
    const rMax = outerProfileR(ang) + wallOffset;
    // v = 0 at central posterior dome, v = 1 at front cut rim Z_CUT
    const rad = v * rMax;
    const lobeBulge = Math.sin(v * Math.PI) * 2.4 * Math.pow(Math.max(0, Math.cos((ang - 0.28) * (N_LOC / 2))), 2);
    const zCurve = Z_BACK_CENTER - wallOffset + (Z_CUT - (Z_BACK_CENTER - wallOffset)) * Math.pow(v, 1.55) - lobeBulge;
    target.set(
      OCX + Math.cos(ang) * rad,
      OCY + Math.sin(ang) * rad,
      Math.min(Z_CUT, zCurve),
    );
  };

  openInnerGeoms.push(gridSurface(90, 28, (u, v, p) => cupPoint(u, v, 0, p), {
    flip: true,
    uv: (u, v) => [u * 5, v * 2.5],
  }));
  openOuterGeoms.push(gridSurface(90, 28, (u, v, p) => cupPoint(u, v, 1.35, p), {
    flip: false,
    uv: (u, v) => [u * 5, v * 2.5],
  }));

  // Flat front histological cut rim along Z = Z_CUT for the outer cup wall
  septGeoms.push(gridSurface(90, 2, (u, v, p) => {
    const ang = u * TAU;
    const ri = outerProfileR(ang);
    const ro = ri + 1.35;
    const rad = ri + (ro - ri) * v;
    p.set(OCX + Math.cos(ang) * rad, OCY + Math.sin(ang) * rad, Z_CUT);
  }, { uv: (u, v) => [u * 8, v] }));

  // 5 radial interalveolar septa separating the 5 chambers, with true geometric Pores of Kohn!
  const SEPT_HALF = 0.68;
  const poreSpecs = [true, false, true, true, false]; // 3 septa feature open circular Pores of Kohn

  const buildSeptumPlate = (ang, hasPore) => {
    const dirX = Math.cos(ang), dirY = Math.sin(ang);
    const nrmX = -dirY, nrmY = dirX;
    const r0 = R_ATRIUM;
    const r1 = outerProfileR(ang) + 0.2;
    const zBackAt = (rr) => {
      const frac = Math.min(1, rr / (outerProfileR(ang) || 1));
      return Z_BACK_CENTER + (Z_CUT - Z_BACK_CENTER) * Math.pow(frac, 1.55);
    };

    const rMid = (r0 + r1) * 0.54;
    const zMid = (zBackAt(rMid) + Z_CUT) * 0.5 - 0.6;
    const poreR = 1.65;

    if (!hasPore) {
      for (const side of [-1, 1]) {
        openInnerGeoms.push(gridSurface(16, 12, (u, v, p) => {
          const rr = r0 + (r1 - r0) * u;
          const zb = zBackAt(rr);
          const zz = zb + (Z_CUT - zb) * v;
          const taper = side * SEPT_HALF * (0.65 + 0.35 * u);
          p.set(OCX + dirX * rr + nrmX * taper, OCY + dirY * rr + nrmY * taper, zz);
        }, { flip: side < 0 }));
      }
    } else {
      // Annular parametric patch from circular Pore of Kohn rim (v=0) to outer rectangular boundary (v=1)
      const boundaryRZ = (th) => {
        const dx = Math.cos(th), dz = Math.sin(th);
        let tBest = 1e9;
        if (dx > 1e-4) tBest = Math.min(tBest, (r1 - rMid) / dx);
        if (dx < -1e-4) tBest = Math.min(tBest, (r0 - rMid) / dx);
        if (dz > 1e-4) tBest = Math.min(tBest, (Z_CUT - zMid) / dz);
        if (dz < -1e-4) tBest = Math.min(tBest, (zBackAt(rMid) - 1.5 - zMid) / dz);
        const rr = Math.max(r0, Math.min(r1, rMid + dx * tBest));
        const zb = zBackAt(rr);
        const zz = Math.max(zb, Math.min(Z_CUT, zMid + dz * tBest));
        return [rr, zz];
      };
      for (const side of [-1, 1]) {
        openInnerGeoms.push(gridSurface(36, 8, (u, v, p) => {
          const th = u * TAU;
          const [rb, zb] = boundaryRZ(th);
          const pr = rMid + Math.cos(th) * poreR;
          const pz = zMid + Math.sin(th) * poreR;
          const rr = pr + (rb - pr) * v;
          const zz = Math.max(zBackAt(rr), pz + (zb - pz) * v);
          const lip = v < 0.15 ? Math.sin((v / 0.15) * (Math.PI / 2)) : 1;
          const off = side * SEPT_HALF * (0.65 + 0.35 * ((rr - r0) / (r1 - r0))) * lip;
          p.set(OCX + dirX * rr + nrmX * off, OCY + dirY * rr + nrmY * off, zz);
        }, { flip: side > 0, uv: (u, v) => [u * 2, v] }));
      }
      // Smooth inner lining of the Pore of Kohn tunnel connecting the two faces
      septGeoms.push(gridSurface(32, 4, (u, v, p) => {
        const th = u * TAU;
        const side = -1 + 2 * v;
        const bevel = 1 + 0.15 * (1 - Math.sin(v * Math.PI));
        const rr = rMid + Math.cos(th) * poreR * bevel;
        const zz = zMid + Math.sin(th) * poreR * bevel;
        const off = side * SEPT_HALF * 0.82 * Math.sin(v * Math.PI + 0.15);
        p.set(OCX + dirX * rr + nrmX * off, OCY + dirY * rr + nrmY * off, zz);
      }));
    }

    // Front cut face of septum at Z = Z_CUT
    septGeoms.push(gridSurface(14, 2, (u, v, p) => {
      const rr = r0 + (r1 - r0) * u;
      const off = (-1 + 2 * v) * SEPT_HALF * (0.65 + 0.35 * u);
      p.set(OCX + dirX * rr + nrmX * off, OCY + dirY * rr + nrmY * off, Z_CUT);
    }));

    // Free inner septal tip (rounded alveolar entrance ridge facing central atrium)
    septGeoms.push(gridSurface(14, 8, (u, v, p) => {
      const zb = zBackAt(r0);
      const zz = zb + (Z_CUT - zb) * u;
      const a = (v - 0.5) * Math.PI;
      const rr = r0 - Math.cos(a) * SEPT_HALF * 0.75;
      const off = Math.sin(a) * SEPT_HALF * 0.65;
      p.set(OCX + dirX * rr + nrmX * off, OCY + dirY * rr + nrmY * off, zz);
    }));
  };

  for (let s = 0; s < N_LOC; s++) buildSeptumPlate(locAngles[s], poreSpecs[s]);

  // Closed anterior alveolar dome cluster (shown when cutaway is OFF so the sac closes into an intact berry)
  const closedFrontSpecs = [];
  for (let s = 0; s < N_LOC; s++) {
    const mid = locAngles[s] + TAU / (2 * N_LOC);
    closedFrontSpecs.push({
      c: [OCX + Math.cos(mid) * 12.5, OCY + Math.sin(mid) * 12.5, Z_CUT + 3.2],
      r: 11.8,
      seed: 150 + s,
    });
  }
  closedFrontSpecs.push({ c: [OCX, OCY, Z_CUT + 6.5], r: 11.5, seed: 158 });
  const closedDomeGeoms = closedFrontSpecs.map((s) => placed(
    blob({ radius: s.r, amp: 0.06, freq: 1.5, seed: s.seed, detail: 3 }),
    { position: s.c },
  ));
  const closedDomeMesh = new THREE.Mesh(merge(closedDomeGeoms), alvMat);

  const alveoliGroup = new THREE.Group();
  alveoliGroup.add(
    new THREE.Mesh(merge([...intactAlvGeoms, ...openOuterGeoms]), alvMat),
    closedDomeMesh,
  );
  group.add(alveoliGroup);

  /* ── 5. Sept interalveolar, Pneumocite I & II, Surfactant, Macrofage ── */
  const cutInteriorGroup = new THREE.Group(); // visible when cutaway is open

  const septMesh = new THREE.Mesh(merge(septGeoms), septMat);
  cutInteriorGroup.add(septMesh);

  // Pneumocyte type I: squamous lining + flattened lenticular nuclei pressed flush on inner cup wall
  const p1NucItems = [];
  for (let s = 0; s < N_LOC; s++) {
    const baseAng = locAngles[s] + TAU / (2 * N_LOC);
    for (let k = 0; k < 5; k++) {
      const u = ((baseAng + r.range(-0.36, 0.36)) / TAU + 1) % 1;
      const v = r.range(0.28, 0.84);
      const P = new THREE.Vector3(), Pu = new THREE.Vector3(), Pv = new THREE.Vector3();
      cupPoint(u, v, -0.08, P);
      cupPoint((u + 0.006) % 1, v, -0.08, Pu);
      cupPoint(u, Math.min(0.98, v + 0.01), -0.08, Pv);
      const nrm = new THREE.Vector3().crossVectors(Pv.sub(P), Pu.sub(P)).normalize();
      p1NucItems.push({
        position: P.addScaledVector(nrm, 0.06),
        quaternion: alignY(nrm),
        scale: [1.55, 0.22, 1.05],
      });
    }
  }
  const pneumo1Group = new THREE.Group();
  pneumo1Group.add(
    new THREE.Mesh(merge(openInnerGeoms), pneumo1Mat),
    instanced(icosphere(2, 1), pneumo1NucMat, p1NucItems),
  );
  cutInteriorGroup.add(pneumo1Group);

  // Pneumocyte type II: plump cuboidal cells in septal angles with lamellar bodies & apical microvilli
  const p2BodyGeoms = [];
  const p2LamItems = [];
  const p2NucItems = [];
  for (let s = 0; s < N_LOC; s++) {
    for (const dAng of [0.16, (TAU / N_LOC) - 0.16]) {
      const u = ((locAngles[s] + dAng) / TAU + 1) % 1;
      const v = r.range(0.46, 0.78);
      const P = new THREE.Vector3(), Pu = new THREE.Vector3(), Pv = new THREE.Vector3();
      cupPoint(u, v, 0, P);
      cupPoint((u + 0.008) % 1, v, 0, Pu);
      cupPoint(u, Math.min(0.98, v + 0.012), 0, Pv);
      const nrm = new THREE.Vector3().crossVectors(Pv.sub(P), Pu.sub(P)).normalize();
      const q = alignY(nrm);
      const cellC = P.clone().addScaledVector(nrm, 0.95);

      const dome = deform(icosphere(2, 1.65), (pt) => {
        pt.y *= pt.y < 0 ? 0.55 : 0.92;
        const villi = pt.y > 0.45 ? 0.14 * Math.max(0, fbm3(pt.x * 5, pt.y * 5, pt.z * 5, s * 13 + 7) - 0.45) : 0;
        pt.multiplyScalar(1 + villi);
      });
      p2BodyGeoms.push(placed(dome, { position: cellC.toArray(), quaternion: q }));
      p2NucItems.push({
        position: P.clone().addScaledVector(nrm, 0.72),
        quaternion: q,
        scale: [0.72, 0.68, 0.72],
      });
      // Intracellular surfactant lamellar bodies
      for (let g = 0; g < 6; g++) {
        const off = r.unit().multiplyScalar(r.range(0.45, 0.95));
        off.y = Math.abs(off.y) * 0.7 + 0.25;
        off.applyQuaternion(q);
        p2LamItems.push({
          position: cellC.clone().add(off),
          scale: r.range(0.22, 0.34),
        });
      }
    }
  }
  const pneumo2Group = new THREE.Group();
  pneumo2Group.add(
    new THREE.Mesh(merge(p2BodyGeoms), pneumo2BodyMat),
    instanced(icosphere(1, 1), lamellarMat, p2LamItems),
    instanced(icosphere(2, 1), pneumo1NucMat, p2NucItems),
  );
  cutInteriorGroup.add(pneumo2Group);

  // Surfactant film: glistening ultra-thin inner coating (envelope: true so clicks pass right through)
  const surfGeo = gridSurface(72, 22, (u, v, p) => cupPoint(u, v * 0.97, -0.22, p), { flip: true });
  const surfactantMesh = new THREE.Mesh(surfGeo, surfactantMat);
  surfactantMesh.renderOrder = 3;
  cutInteriorGroup.add(surfactantMesh);

  // Alveolar macrophages (dust cells / macrofage cu praf) wandering on the inner alveolar wall
  const macroSpecs = [
    { s: 0, da: 0.55, v: 0.52, seed: 201 },
    { s: 2, da: 0.62, v: 0.64, seed: 202 },
    { s: 3, da: 0.42, v: 0.48, seed: 203 },
    { s: 4, da: 0.72, v: 0.68, seed: 204 },
  ];
  const macroGeoms = [];
  const macroNucItems = [];
  const macroDustItems = [];
  for (const ms of macroSpecs) {
    const u = ((locAngles[ms.s] + ms.da) / TAU + 1) % 1;
    const P = new THREE.Vector3(), Pu = new THREE.Vector3(), Pv = new THREE.Vector3();
    cupPoint(u, ms.v, -0.1, P);
    cupPoint((u + 0.008) % 1, ms.v, -0.1, Pu);
    cupPoint(u, ms.v + 0.012, -0.1, Pv);
    const nrm = new THREE.Vector3().crossVectors(Pv.sub(P), Pu.sub(P)).normalize();
    const q = alignY(nrm);
    const center = P.clone().addScaledVector(nrm, 1.15);

    const body = deform(icosphere(3, 2.25), (pt) => {
      const n = pt.clone().normalize();
      const ruffle = fbm3(n.x * 3.4, n.y * 3.4, n.z * 3.4, ms.seed) - 0.5;
      const pseudo = Math.pow(Math.max(0, fbm3(n.x * 2.1, 0.3, n.z * 2.1, ms.seed + 9) - 0.45), 1.4) * 1.4;
      pt.x *= 1 + pseudo;
      pt.z *= 1 + pseudo;
      pt.y *= pt.y < 0 ? 0.42 : 0.78;
      pt.multiplyScalar(1 + ruffle * 0.32);
    });
    macroGeoms.push(placed(body, { position: center.toArray(), quaternion: q }));
    macroNucItems.push({
      position: center.clone().addScaledVector(nrm, 0.08),
      quaternion: q,
      scale: [0.95, 0.62, 0.72],
    });
    for (let d = 0; d < 9; d++) {
      const off = r.unit().multiplyScalar(r.range(0.4, 1.35));
      off.y *= 0.45;
      off.applyQuaternion(q);
      macroDustItems.push({
        position: center.clone().add(off),
        scale: r.range(0.18, 0.32),
      });
    }
  }
  const macroGroup = new THREE.Group();
  macroGroup.add(
    new THREE.Mesh(merge(macroGeoms), macroCytoMat),
    instanced(icosphere(2, 1), pneumo1NucMat, macroNucItems),
    instanced(icosphere(1, 1), dustMat, macroDustItems),
  );
  cutInteriorGroup.add(macroGroup);

  /* ── 6. Barieră alveolo-capilară (Membrana respiratoria) & Eritrocite ── */
  // Hero high-detail cutaway septal capillary complex on the right-anterior cut rim (View 3 target!)
  // Shows the 3 layers of the blood-air barrier:
  //   1) squamous Pneumocyte I sheet, 2) fused basal lamina, 3) capillary endothelium + single-file RBCs!
  const barrierGeoms = { endo: [], basal: [], p1: [] };
  const rbcItems = [];
  const endoCutNucs = [];

  // Place sectioned capillaries along the front cut rim (outer wall + radial septa at Z = Z_CUT)
  const cutCapSites = [
    { ang: 0.06, hero: true },
    { ang: 0.32, hero: true },
    { ang: -0.22, hero: true },
    { ang: 0.92, hero: false },
    { ang: 1.65, hero: false },
    { ang: 2.38, hero: false },
    { ang: 3.15, hero: false },
    { ang: 4.05, hero: false },
    { ang: 4.85, hero: false },
    { ang: 5.55, hero: false },
  ];

  for (let idx = 0; idx < cutCapSites.length; idx++) {
    const site = cutCapSites[idx];
    const rr = outerProfileR(site.ang) + 0.68;
    const cx = OCX + Math.cos(site.ang) * rr;
    const cy = OCY + Math.sin(site.ang) * rr;
    const inward = new THREE.Vector3(-Math.cos(site.ang), -Math.sin(site.ang), 0);
    const tang = new THREE.Vector3(-Math.sin(site.ang), Math.cos(site.ang), 0);

    // Short capillary sleeve embedded in the wall, sliced flush at Z = Z_CUT
    const capR = site.hero ? 1.55 : 1.15;
    const len = site.hero ? 5.2 : 3.0;
    const sleevePts = [
      new THREE.Vector3(cx, cy, Z_CUT - len).addScaledVector(tang, -0.6),
      new THREE.Vector3(cx, cy, Z_CUT - len * 0.45),
      new THREE.Vector3(cx, cy, Z_CUT + 0.04),
    ];
    const capCrv = curve(sleevePts);

    // Endothelial cylinder + front cut ring
    barrierGeoms.endo.push(taperTube(capCrv, { segments: 14, radial: 20, radius: capR, caps: false }));
    barrierGeoms.endo.push(gridSurface(24, 1, (u, v, p) => {
      const a = u * TAU;
      const rad = (capR - 0.18) + 0.22 * v;
      p.set(cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, Z_CUT + 0.05);
    }));

    if (site.hero) {
      // Explicit 3-layer Respiratory Membrane arc facing the alveolar lumen (inward side):
      // Layer 2: Fused basal lamina ribbon (pale pearl-gold) between capillary endothelium & Pneumocyte I
      barrierGeoms.basal.push(gridSurface(22, 6, (u, v, p) => {
        const a = Math.atan2(inward.y, inward.x) + (u - 0.5) * 2.2;
        const zz = Z_CUT - 3.6 * (1 - v) + 0.06;
        const rad = capR + 0.14;
        p.set(cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, zz);
      }));
      barrierGeoms.basal.push(gridSurface(22, 1, (u, v, p) => {
        const a = Math.atan2(inward.y, inward.x) + (u - 0.5) * 2.2;
        const rad = capR + 0.04 + 0.16 * v;
        p.set(cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, Z_CUT + 0.065);
      }));
      // Layer 1: Thin Pneumocyte type I cytoplasmic lamina hugging the fused basal lamina
      barrierGeoms.p1.push(gridSurface(22, 6, (u, v, p) => {
        const a = Math.atan2(inward.y, inward.x) + (u - 0.5) * 2.4;
        const zz = Z_CUT - 3.8 * (1 - v) + 0.07;
        const rad = capR + 0.30;
        p.set(cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, zz);
      }));
      barrierGeoms.p1.push(gridSurface(22, 1, (u, v, p) => {
        const a = Math.atan2(inward.y, inward.x) + (u - 0.5) * 2.4;
        const rad = capR + 0.20 + 0.16 * v;
        p.set(cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, Z_CUT + 0.075);
      }));
      // Endothelial nucleus positioned on the thicker non-gas-exchange (stromal/outer) side
      endoCutNucs.push({
        position: new THREE.Vector3(cx - inward.x * (capR - 0.12), cy - inward.y * (capR - 0.12), Z_CUT - 0.6),
        quaternion: alignY(inward),
        scale: [0.55, 0.18, 0.85],
      });
    }

    // Single-file Erythrocytes squeezed inside the capillary right at the gas-exchange face
    const qRbc = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.35 + idx * 0.2, 0.25, site.ang));
    rbcItems.push({
      position: new THREE.Vector3(cx, cy, Z_CUT - 0.35),
      quaternion: qRbc,
      scale: site.hero ? [0.33, 0.36, 0.33] : [0.25, 0.28, 0.25],
      color: oxyGradient(0.78),
    });
    if (site.hero) {
      rbcItems.push({
        position: new THREE.Vector3(cx, cy, Z_CUT - 2.3),
        quaternion: new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.3, 0.4, site.ang + 0.5)),
        scale: [0.32, 0.35, 0.32],
        color: oxyGradient(0.55),
      });
    }
  }

  // Also add 2 longitudinally-opened capillary channels along radial septum 0 (`locAngles[0] ≈ 0.28 rad`)
  {
    const ang0 = locAngles[0];
    const dirX = Math.cos(ang0), dirY = Math.sin(ang0);
    for (const rr of [11.5, 16.8]) {
      const sx = OCX + dirX * rr, sy = OCY + dirY * rr;
      const capR = 0.92;
      barrierGeoms.endo.push(gridSurface(18, 8, (u, v, p) => {
        const a = Math.PI + u * Math.PI; // semicircular capillary trough opened at Z_CUT
        const offR = (v - 0.5) * 3.4;
        p.set(
          sx + dirX * offR - dirY * Math.cos(a) * capR,
          sy + dirY * offR + dirX * Math.cos(a) * capR,
          Z_CUT + Math.sin(a) * capR + 0.04,
        );
      }));
      barrierGeoms.basal.push(gridSurface(18, 2, (u, v, p) => {
        const offR = (u - 0.5) * 3.4;
        const side = v < 0.5 ? -1 : 1;
        p.set(
          sx + dirX * offR - dirY * side * (capR + 0.1),
          sy + dirY * offR + dirX * side * (capR + 0.1),
          Z_CUT + 0.055,
        );
      }));
      rbcItems.push({
        position: new THREE.Vector3(sx, sy, Z_CUT - 0.36),
        quaternion: new THREE.Quaternion().setFromEuler(new THREE.Euler(1.45, 0.15, ang0)),
        scale: [0.19, 0.22, 0.19],
        color: oxyGradient(0.68),
      });
    }
  }

  const barrierGroup = new THREE.Group();
  barrierGroup.add(
    new THREE.Mesh(merge(barrierGeoms.endo), capEndoCutMat),
    new THREE.Mesh(merge(barrierGeoms.basal), basalLamMat),
    new THREE.Mesh(merge(barrierGeoms.p1), pneumo1Mat),
    instanced(icosphere(2, 1), pneumo1NucMat, endoCutNucs),
  );
  cutInteriorGroup.add(barrierGroup);

  const rbcGeo = erythrocyteGeometry(3.91, 22, 8);
  const rbcMesh = instanced(rbcGeo, rbcMat, rbcItems, { color: true });
  cutInteriorGroup.add(rbcMesh);
  group.add(cutInteriorGroup);

  /* ── 7. Arteriolă pulmonară, Rețea capilară, Venulă pulmonară ── */
  // Pulmonary arteriole accompanies the bronchiole (centrilobular position, blue-violet venous blood)
  const artMain = curve([
    [-44, 65, -21],
    [-32, 50, -13],
    [-19, 35, -5],
    [-8, 21, 1],
  ]);
  const artBranches = [
    curve([[-8, 21, 1], [-20, 6, 8], [-34, -9, 13], [-44, -20, 12]]),
    curve([[-8, 21, 1], [6, 17, -8], [22, 13, -15], [32, 8, -19]]),
    curve([[-8, 21, 1], [1, 8, 10], [8, -2, 16]]),
  ];
  const artGeoms = [
    taperTube(artMain, { segments: 40, radial: 12, radius: (t) => 3.1 - 0.7 * t }),
    ...artBranches.map((c) => taperTube(c, { segments: 32, radial: 10, radius: (t) => 2.2 - 1.15 * t })),
  ];
  const artMesh = new THREE.Mesh(merge(artGeoms), artMat);
  group.add(artMesh);

  // Pulmonary venule exits peripherally in the interlobular septum (bright red oxygenated blood)
  const venMain = curve([
    [54, -28, 6],
    [56, -6, -2],
    [52, 18, -8],
    [45, 44, -14],
  ]);
  const venTributaries = [
    curve([[-24, -36, 12], [-2, -38, 12], [28, -34, 10], [54, -28, 6]]),
    curve([[40, -9, -15], [49, -15, -6], [54, -22, 3]]),
    curve([[31, -22, 16], [43, -25, 11], [54, -28, 6]]),
  ];
  const venGeoms = [
    taperTube(venMain, { segments: 40, radial: 12, radius: (t) => 2.5 + 0.9 * t }),
    ...venTributaries.map((c) => taperTube(c, { segments: 28, radial: 10, radius: (t) => 1.1 + 1.2 * t })),
  ];
  const venMesh = new THREE.Mesh(merge(venGeoms), venMat);
  group.add(venMesh);

  // Dense basket-like perialveolar capillary meshwork wrapping the alveoli, with smooth blue→red gradient!
  const oxyFactorAt = (pt) => {
    // Physiological transition along axis from centrilobular arteriole (top-left) to peripheral venule (bottom-right)
    const raw = (pt.x + 48) / 96 * 0.62 + (22 - pt.y) / 64 * 0.38;
    return Math.max(0.04, Math.min(0.98, raw));
  };

  const buildCapillaryBasket = (alveolusList, lift = 0.28) => {
    const geoms = [];
    const baseIco = icosphere(2, 1); // 42 vertices, 80 faces → crisp hexagonal/pentagonal basket!
    const posAttr = baseIco.attributes.position;
    const idxArr = baseIco.index.array;
    const edgePairs = [];
    const seen = new Set();
    for (let f = 0; f < idxArr.length; f += 3) {
      for (const [a, b] of [[idxArr[f], idxArr[f + 1]], [idxArr[f + 1], idxArr[f + 2]], [idxArr[f + 2], idxArr[f]]]) {
        const key = a < b ? `${a}_${b}` : `${b}_${a}`;
        if (!seen.has(key)) { seen.add(key); edgePairs.push([a, b]); }
      }
    }

    for (const spec of alveolusList) {
      const center = new THREE.Vector3(...spec.c);
      const verts = [];
      for (let i = 0; i < posAttr.count; i++) {
        const p = new THREE.Vector3().fromBufferAttribute(posAttr, i).multiplyScalar(spec.r + lift);
        const world = p.clone().add(center);
        const d = 1 + 0.045 * (fbm3(world.x * 0.14, world.y * 0.14, world.z * 0.14, spec.seed) - 0.5) * 2;
        p.multiplyScalar(d).add(center);
        verts.push(p);
      }
      for (const [a, b] of edgePairs) {
        const pa = verts[a], pb = verts[b];
        // Skip capillary segments buried deeply inside neighboring alveoli so basket wraps outer contours cleanly
        const mid = pa.clone().lerp(pb, 0.5);
        let buried = false;
        for (const nb of intactAlveoli) {
          if (nb === spec) continue;
          const qc = new THREE.Vector3(...nb.c);
          if (mid.distanceTo(qc) < nb.r * 0.88) { buried = true; break; }
        }
        if (buried) continue;
        const pMid = mid.clone().sub(center).normalize().multiplyScalar(spec.r + lift + 0.18).add(center);
        const ka = oxyFactorAt(pa), kb = oxyFactorAt(pb);
        geoms.push(colorTube(curve([pa, pMid, pb]), {
          segments: 5, radial: 6, radius: 0.42, caps: false,
          colorAt: (t) => oxyGradient(ka + (kb - ka) * t),
        }));
      }
    }
    return geoms;
  };

  const capOpenGeoms = buildCapillaryBasket(intactAlveoli, 0.28);
  // Also wrap the posterior/lateral outer surface of the opened alveolar sac!
  for (let ring = 0; ring < 4; ring++) {
    const v = 0.28 + ring * 0.21;
    const pts = [];
    for (let k = 0; k <= 24; k++) {
      const p = new THREE.Vector3();
      cupPoint(k / 24, v, 1.62, p);
      pts.push(p);
    }
    capOpenGeoms.push(colorTube(curve(pts, 0.5, true), {
      segments: 54, radial: 6, radius: 0.42, closed: true,
      colorAt: (t) => {
        const p = new THREE.Vector3();
        cupPoint(t, v, 1.62, p);
        return oxyGradient(oxyFactorAt(p));
      },
    }));
  }
  for (let spoke = 0; spoke < 15; spoke++) {
    const u = spoke / 15;
    const pts = [];
    for (let j = 0; j <= 6; j++) {
      const p = new THREE.Vector3();
      cupPoint(u + 0.015 * Math.sin(j), 0.18 + (j / 6) * 0.78, 1.62, p);
      pts.push(p);
    }
    capOpenGeoms.push(colorTube(curve(pts), {
      segments: 12, radial: 6, radius: 0.4, caps: false,
      colorAt: (t) => {
        const p = new THREE.Vector3();
        cupPoint(u, 0.18 + t * 0.78, 1.62, p);
        return oxyGradient(oxyFactorAt(p));
      },
    }));
  }

  // Capillary basket over the closed front dome (only visible when cutaway is OFF)
  const capClosedDomeGeoms = buildCapillaryBasket(closedFrontSpecs, 0.26);
  const capClosedDomeMesh = new THREE.Mesh(merge(capClosedDomeGeoms), capNetMat);

  const capGroup = new THREE.Group();
  capGroup.add(new THREE.Mesh(merge(capOpenGeoms), capNetMat), capClosedDomeMesh);
  group.add(capGroup);

  /* ── 8. Fibre elastice perialveolare ───────────────────── */
  const elasticGeoms = [];
  // Sweeping golden elastic fibers along alveolar ducts and looping around intact alveoli
  for (let i = 0; i < intactAlveoli.length; i++) {
    const s = intactAlveoli[i];
    const c = new THREE.Vector3(...s.c);
    for (let f = 0; f < 2; f++) {
      const axis = r.unit().normalize();
      const perp1 = new THREE.Vector3(-axis.y, axis.x, 0).normalize();
      if (perp1.lengthSq() < 0.01) perp1.set(1, 0, 0);
      const perp2 = new THREE.Vector3().crossVectors(axis, perp1).normalize();
      const pts = [];
      const a0 = r() * TAU;
      for (let k = 0; k <= 10; k++) {
        const a = a0 + (k / 10) * Math.PI * 1.45;
        const rad = s.r + 0.58;
        const pt = c.clone()
          .addScaledVector(perp1, Math.cos(a) * rad)
          .addScaledVector(perp2, Math.sin(a) * rad)
          .addScaledVector(axis, Math.sin(k * 0.9) * 1.8);
        pts.push(pt);
      }
      elasticGeoms.push(taperTube(curve(pts), { segments: 20, radial: 5, radius: 0.19, caps: false }));
    }
  }
  // Elastic rings framing the inner alveolar mouths around the opened atrium!
  for (let s = 0; s < N_LOC; s++) {
    const mid = locAngles[s] + TAU / (2 * N_LOC);
    const pts = [];
    for (let k = 0; k <= 12; k++) {
      const a = locAngles[s] + (k / 12) * (TAU / N_LOC);
      const rr = R_ATRIUM + 0.4 + 1.2 * Math.sin((k / 12) * Math.PI);
      pts.push(new THREE.Vector3(OCX + Math.cos(a) * rr, OCY + Math.sin(a) * rr, Z_BACK_CENTER + 6.5 + 3.5 * Math.sin((k / 12) * Math.PI)));
    }
    elasticGeoms.push(taperTube(curve(pts), { segments: 18, radial: 5, radius: 0.22, caps: false }));
    // Longitudinal fiber coursing from bronchiole/duct to outer sac
    const pStart = ductCurves[2].getPointAt(0.45 + 0.1 * (s % 3));
    const pEnd = new THREE.Vector3(OCX + Math.cos(mid) * (outerProfileR(mid) + 1.7), OCY + Math.sin(mid) * (outerProfileR(mid) + 1.7), 15);
    const pMid = pStart.clone().lerp(pEnd, 0.5).add(new THREE.Vector3(0, 0, -4));
    elasticGeoms.push(taperTube(curve([pStart, pMid, pEnd]), { segments: 18, radial: 5, radius: 0.2, caps: false }));
  }
  const elasticMesh = new THREE.Mesh(merge(elasticGeoms), elasticMat);
  group.add(elasticMesh);

  /* ── Cutaway controller ────────────────────────────────── */
  const cutaway = {
    label: 'Secțiune alveolă',
    initial: true,
    set(open) {
      cutInteriorGroup.visible = open;
      closedDomeMesh.visible = !open;
      capClosedDomeMesh.visible = !open;
    },
  };
  cutaway.set(true);

  /* ── Catalog of parts (Romanian with diacritics & Terminologia Histologica) ── */
  const G_AIR = 'Căi aeriene și parenchim';
  const G_WALL = 'Peretele alveolar și bariera respiratorie';
  const G_VASC = 'Vascularizație și stromă elastică';

  const parts = [
    part(
      'bronhiola',
      'Bronhiolă terminală și respiratorie',
      'Bronchiolus terminalis et respiratorius',
      'Conduct aerian distal cu diametrul sub 1 mm, lipsit complet de plăci cartilaginoase și glande submucoase, tapetat de epiteliu simplu cubic ciliat și celule Clara (club) neciliate, secretoare de proteine protectoare. Bronhiola respiratorie marchează tranziția spre zona de schimb gazos prin alveole izolate deschise direct în peretele ei.',
      bronchioleGroup,
      { group: G_AIR, color: '#dfa9a2' },
    ),
    part(
      'muschi-reisseisen',
      'Mușchi neted bronhiolar (Reisseisen)',
      'Myocyti leves bronchioli',
      'Fascicule helicoidale încrucișate de fibre musculare netede care învelesc bronhiolele și formează inele sfincteriene fine la originea canalelor alveolare. Reglează calibrul bronhiolar și distribuția ventilației: stimularea simpatică (β₂) produce bronhodilatație, iar cea parasimpatică (vag) sau histamina produc bronhoconstricție.',
      muscleMesh,
      { group: G_AIR, color: '#b9525c' },
    ),
    part(
      'canal-alveolar',
      'Canale alveolare',
      'Ductus alveolares',
      'Coridoare aeriene alungite care continuă bronhiolele respiratorii și se termină în buchete de saci alveolari. Peretele lor nu mai este continuu, ci alcătuit aproape exclusiv din succesiunea gurilor de deschidere ale alveolelor, întărite de inele musculo-elastice.',
      ductMesh,
      { group: G_AIR, color: '#ecc6be' },
    ),
    part(
      'alveole-pulmonare',
      'Alveole și saci alveolari',
      'Alveoli pulmonis et sacculi alveolares',
      'Cămăruțe poliedric-rotunjite de aproximativ 200 µm diametru, grupate în ciorchini numiți saci alveolari. Cei doi plămâni însumează circa 300–400 de milioane de alveole, oferind o suprafață respiratorie uriașă (70–100 m²) pentru difuziunea O₂ și CO₂.',
      alveoliGroup,
      { group: G_AIR, color: '#f4d8d0' },
    ),
    part(
      'sept-interalveolar',
      'Sept interalveolar și pori Kohn',
      'Septum interalveolare et pori alveolares',
      'Peretele subțire dintre două alveole vecine, format dintr-un ax conjunctivo-elastic tapetat pe ambele fețe de epiteliu alveolar și străbătut de cea mai densă rețea capilară din organism. Porii alveolari Kohn (10–15 µm) perforează septul, egalizează presiunea aerului între alveole și asigură ventilația colaterală.',
      septMesh,
      { group: G_WALL, color: '#e3b3ac' },
    ),
    part(
      'pneumocit-1',
      'Pneumocite de tip I',
      'Pneumocyti typi I',
      'Celule epiteliale pavimentoase extrem de subțiri (0,1–0,2 µm la periferie), cu nucleu turtit, unite prin joncțiuni strânse ce împiedică pătrunderea lichidului interstițial în alveolă. Deși reprezintă doar ~40% din numărul celulelor alveolare, acoperă circa 95% din suprafața alveolară și constituie versantul epitelial al schimbului gazos.',
      pneumo1Group,
      { group: G_WALL, color: '#f4dad4' },
    ),
    part(
      'pneumocit-2',
      'Pneumocite de tip II',
      'Pneumocyti typi II',
      'Celule cubice rotunjite, situate de obicei în unghiurile septale, bogate în corpuri lamelare (incluziuni fosfolipidice) și microvili apicali. Secretă surfactantul pulmonar (începând din săptămânile 24–28 de gestație) și acționează ca celule stem locale, capabile să se dividă și să înlocuiască pneumocitele de tip I lezate.',
      pneumo2Group,
      { group: G_WALL, color: '#e89a84' },
    ),
    part(
      'surfactant',
      'Peliculă de surfactant',
      'Stratum surfactans',
      'Film tensioactiv lipoproteic (bogat în dipalmitoil-fosfatidilcolină și apoproteinele SP-A..D) așternut peste hipofaza apoasă a suprafeței alveolare. Scade tensiunea superficială la interfața aer–lichid, prevenind colabarea alveolelor mici în expir (legea lui Laplace) și reducând efortul inspirator.',
      surfactantMesh,
      { group: G_WALL, color: '#daf2f8', envelope: true },
    ),
    part(
      'macrofag-alveolar',
      'Macrofage alveolare (celule cu praf)',
      'Macrophagocyti alveolares',
      'Fagocite derivate din monocitele sanguine care patrulează liber pe pelicula internă a alveolelor și trec prin porii Kohn. Ingeră particulele de praf carbonos inhalate, polenul, bacteriile și excesul de surfactant, fiind apoi eliminate fie spre ascensorul mucociliar, fie pe cale limfatică.',
      macroGroup,
      { group: G_WALL, color: '#d8c3b8' },
    ),
    part(
      'bariera-alveolo-capilara',
      'Barieră alveolo-capilară (membrana respiratorie)',
      'Membrana respiratoria',
      'Structura trilaminară ultrafină (grosime medie 0,2–0,6 µm) străbătută prin difuziune simplă de O₂ și CO₂: citoplasma subțire a pneumocitului de tip I, lama bazală comună (fuzionată) și citoplasma endoteliului capilar continuu (nefenestrat). Nucleii endoteliali se plasează pe versantul opus, lăsând liberă zona minimă de schimb.',
      barrierGroup,
      { group: G_WALL, color: '#f4e6be' },
    ),
    part(
      'arteriola-pulmonara',
      'Arteriolă pulmonară (sânge neoxigenat)',
      'Arteriola pulmonalis',
      'Ramură a arterei pulmonare care însoțește fidel bronhiola în axul acinului (poziție centro-acinară) și aduce sânge venos, bogat în CO₂ și sărac în O₂, de la ventriculul drept. Are perete subțire și presiune joasă, ramificându-se direct în coșulețul capilar perialveolar.',
      artMesh,
      { group: G_VASC, color: '#4154a6' },
    ),
    part(
      'capilare-perialveolare',
      'Rețea capilară perialveolară',
      'Rete capillare alveolare',
      'Rețea anastomotică în formă de coșuleț dens care îmbracă fiecare alveolă în peretele septal. Pe măsură ce sângele parcurge rețeaua în mai puțin de o secundă, cedează CO₂ și fixează O₂ pe hemoglobină, trecând treptat de la nuanța albastru-violacee venoasă la roșu-aprins arterial.',
      capGroup,
      { group: G_VASC, color: '#9c3670' },
    ),
    part(
      'eritrocite-capilare',
      'Eritrocite în capilarele septale',
      'Erythrocyti in vasis capillaribus',
      'Hematii biconcave deformabile (≈ 7,5 µm) surprinse în șir indian în lumenul îngust al capilarelor septale secționate. Contactul intim dintre membrana eritrocitară și peretele capilar scurtează la minimum drumul de difuziune în plasmă al oxigenului spre hemoglobină.',
      rbcMesh,
      { group: G_VASC, color: '#c21824' },
    ),
    part(
      'venula-pulmonara',
      'Venulă pulmonară (sânge oxigenat)',
      'Venula pulmonalis',
      'Colectează sângele proaspăt oxigenat de la periferia rețelei capilare acinare și părăsește lobulul prin septurile conjunctive interlobulare (spre deosebire de arteriolă, care rămâne centrală alături de bronhiolă), îndreptându-se spre venele pulmonare și atriul stâng.',
      venMesh,
      { group: G_VASC, color: '#cf2935' },
    ),
    part(
      'fibre-elastice',
      'Fibre elastice perialveolare',
      'Fibrae elasticae',
      'Rețea bogată de fibre de elastină care înconjoară gurile alveolelor și străbate septurile interalveolare în continuitate cu stroma bronhiolară. Înmagazinează energie elastică în timpul destinderii inspiratorii și asigură reculul elastic pasiv al plămânului în expirația de repaus.',
      elasticMesh,
      { group: G_VASC, color: '#ead488' },
    ),
  ];

  return {
    group,
    parts,
    cutaway,
    scale: 'câmp ≈ 1 mm, schematic · alveolă ≈ 200 µm',
    minDistance: 10,
    views: [
      { label: 'Ansamblu', position: [18, 42, 265], target: [2, 6, 0] },
      { label: 'Sac alveolar deschis', position: [22, -10, 102], target: [14, -15, 16] },
      { label: 'Rețeaua capilară', position: [-108, 12, 118], target: [-34, -16, 8] },
      { label: 'Bariera alveolo-capilară', position: [44, -11, 53], target: [35.5, -13.5, 24] },
    ],
    labels: [
      { text: 'Bronhiolă respiratorie', position: [-78, 36, -10], views: [0] },
      { text: 'Arteriolă pulmonară (CO₂)', position: [-2, 42, 4], views: [0] },
      { text: 'Sac alveolar (secțiune)', position: [14, -48, 26], views: [0] },
      { text: 'Venulă pulmonară (O₂)', position: [68, 22, -4], views: [0] },
    ],
  };
}
