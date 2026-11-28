// Nefronul și corpusculul renal (Malpighi): de la vasele arcuate și interlobulare la
// corpusculul renal deschis (capsula Bowman, glomerul, podocite cu pedicele, aparat
// juxtaglomerular și macula densa), sistemul tubular complet, tubul colector și vasa recta.
import {
  THREE, TAU, rng, fbm3, tissue, canvasTexture, voronoiCanvas, gridSurface, merge, placed,
  icosphere, deform, blob, taperTube, curve, instanced, alignY, part,
} from './lib.mjs';

const CORP_C = [-18, 56, 4];
const R_BOW_IN = 15.6;
const R_BOW_OUT = 17.2;
const Y_CMJ = 12.0; // Corticomedullary junction plane

function colorTube(crv, { segments = 48, radial = 8, radius = 0.6, caps = false, closed = false, colorAt = null } = {}) {
  const g = taperTube(crv, { segments, radial, radius, caps, closed });
  const count = g.attributes.position.count;
  const col = new Float32Array(count * 3);
  const uv = g.attributes.uv;
  const c0 = colorAt ? colorAt(0) : { r: 1, g: 1, b: 1 };
  for (let i = 0; i < count; i++) {
    const t = uv.getX(i);
    const k = colorAt ? colorAt(t) : c0;
    col[i * 3] = k.r;
    col[i * 3 + 1] = k.g;
    col[i * 3 + 2] = k.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(823);

  const cArt = new THREE.Color(0xc92633);
  const cMid = new THREE.Color(0x883b7c);
  const cVen = new THREE.Color(0x3f56a8);
  const tmpCol = new THREE.Color();
  const avGradient = (k) => {
    const u = Math.max(0, Math.min(1, k));
    return u < 0.5
      ? tmpCol.copy(cArt).lerp(cMid, u * 2).clone()
      : tmpCol.copy(cMid).lerp(cVen, (u - 0.5) * 2).clone();
  };

  /* ── Local frame of the Renal Corpuscle ────────────────── */
  // +Y_local points to Urinary Pole (right-downward into PCT);
  // -Y_local points to Vascular Pole (left-upward toward interlobular artery & macula densa);
  // +Z_local faces anterior camera so opening the front hemisphere exposes everything cleanly!
  const corpCenter = new THREE.Vector3(...CORP_C);
  const uAxis = new THREE.Vector3(0.80, -0.57, 0.18).normalize();
  const zHint = new THREE.Vector3(0, 0.12, 1).normalize();
  const xAxis = new THREE.Vector3().crossVectors(uAxis, zHint).normalize();
  const zAxis = new THREE.Vector3().crossVectors(xAxis, uAxis).normalize();
  const corpBasis = new THREE.Matrix4().makeBasis(xAxis, uAxis, zAxis);
  const corpQuat = new THREE.Quaternion().setFromRotationMatrix(corpBasis);

  const toWorld = (lx, ly, lz, target = new THREE.Vector3()) => target
    .set(lx, ly, lz)
    .applyQuaternion(corpQuat)
    .add(corpCenter);

  /* ── Procedural Histological Textures ──────────────────── */
  // Simple squamous parietal Bowman's capsule pavement
  const bowmanSqMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 22, seed: 17, border: 0.06, light: '#f2ded4', dark: '#c9a096' });
    for (const [px, py] of pts) {
      const g = ctx.createRadialGradient(px, py, 1, px, py, 10);
      g.addColorStop(0, 'rgba(116,80,126,0.45)');
      g.addColorStop(1, 'rgba(116,80,126,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(px, py, 9, 6, 0.2, 0, TAU);
      ctx.fill();
    }
  }, { repeat: [2.5, 2.0] });

  // Glomerular fenestrated capillary texture (tiny endothelial fenestrae pores)
  const glomFenMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#cf2b38';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(61);
    ctx.fillStyle = 'rgba(92,12,24,0.42)';
    for (let i = 0; i < 420; i++) {
      ctx.beginPath();
      ctx.arc(rr() * w, rr() * h, rr.range(1.4, 2.5), 0, TAU);
      ctx.fill();
    }
  }, { repeat: [6, 2] });

  // Proximal Convoluted Tubule: acidophilic cuboidal cells with interdigitated hazy borders
  const pctMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 34, seed: 29, border: 0.08, light: '#dc7c6d', dark: '#be6256' });
    for (const [px, py] of pts) {
      ctx.fillStyle = 'rgba(104,58,108,0.34)';
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, TAU);
      ctx.fill();
    }
  }, { repeat: [14, 2] });

  // Distal Convoluted Tubule: paler cuboidal cells, smaller size, more nuclei per profile
  const dctMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 48, seed: 37, border: 0.09, light: '#ecc3ae', dark: '#cfa08c' });
    for (const [px, py] of pts) {
      ctx.fillStyle = 'rgba(102,64,114,0.36)';
      ctx.beginPath();
      ctx.arc(px, py, 4.8, 0, TAU);
      ctx.fill();
    }
  }, { repeat: [14, 2] });

  // Collecting Duct: principal & intercalated cuboidal-columnar cells with crisp intercellular borders!
  const collectMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 44, seed: 49, border: 0.13, light: '#f3e3c8', dark: '#c5ab8b' });
    const rr = rng(51);
    for (const [px, py] of pts) {
      if (rr() < 0.22) {
        // Darker intercalated cell (acid-base regulation)
        ctx.fillStyle = 'rgba(214,178,150,0.55)';
        ctx.beginPath();
        ctx.arc(px, py, 9.5, 0, TAU);
        ctx.fill();
      }
      ctx.fillStyle = 'rgba(110,76,120,0.42)';
      ctx.beginPath();
      ctx.arc(px, py, 4.8, 0, TAU);
      ctx.fill();
    }
  }, { repeat: [2, 12] });

  /* ── Materials ─────────────────────────────────────────── */
  const bowmanOutMat = tissue({
    color: 0xf0d8cc, map: bowmanSqMap, bumpMap: bowmanSqMap, bumpScale: 0.25,
    roughness: 0.48, physical: true, sheen: 0.35, sheenColor: 0xfff3ec,
    freq: 0.22, colorVar: 0.06, cavity: 0.14,
  });
  const bowmanInMat = tissue({
    color: 0xf7e5dc, map: bowmanSqMap, bumpMap: bowmanSqMap, bumpScale: 0.22,
    roughness: 0.36, physical: true, clearcoat: 0.4, clearcoatRoughness: 0.3,
    freq: 0.25, colorVar: 0.05, cavity: 0.08,
  });
  const bowmanCutMat = tissue({
    color: 0xd9a79d, roughness: 0.62, side: THREE.DoubleSide, freq: 0.8, colorVar: 0.08, cavity: 0.1,
  });
  const glomMat = tissue({
    color: 0xffffff, map: glomFenMap, bumpMap: glomFenMap, bumpScale: 0.22,
    roughness: 0.32, physical: true, clearcoat: 0.55, clearcoatRoughness: 0.25,
    freq: 0.7, colorVar: 0.08, cavity: 0.15,
  });
  const mesangiumMat = tissue({
    color: 0xa45878, roughness: 0.55, physical: true, sheen: 0.4, sheenColor: 0xf0c2d4,
    freq: 0.9, colorVar: 0.12, cavity: 0.24, bump: 0.18,
  });
  const podoMat = tissue({
    color: 0xf4dcba, roughness: 0.38, physical: true, clearcoat: 0.35, clearcoatRoughness: 0.35,
    sheen: 0.45, sheenColor: 0xfff8ea, freq: 1.2, colorVar: 0.07, cavity: 0.16,
  });
  const nucVioletMat = tissue({
    color: 0x6f4a84, roughness: 0.44, physical: true, clearcoat: 0.3, freq: 1.8, colorVar: 0.09,
  });
  const artRedMat = tissue({
    color: 0xc42834, roughness: 0.35, physical: true, clearcoat: 0.48, clearcoatRoughness: 0.28,
    freq: 0.45, colorVar: 0.08, cavity: 0.14, bump: 0.1,
  });
  const veinBlueMat = tissue({
    color: 0x3e54a4, roughness: 0.38, physical: true, clearcoat: 0.42, clearcoatRoughness: 0.32,
    freq: 0.45, colorVar: 0.08, cavity: 0.14, bump: 0.1,
  });
  const jgCellMat = tissue({
    color: 0xd98a6c, roughness: 0.42, physical: true, sheen: 0.45, sheenColor: 0xffe4cc,
    fresnel: [0.74, 0.98], fresnelPower: 2.0, freq: 1.5, colorVar: 0.09, cavity: 0.18,
  });
  const reninGranMat = tissue({
    color: 0xf6cf58, roughness: 0.22, physical: true, clearcoat: 0.7, freq: 3.0, colorVar: 0.1,
  });
  const maculaMat = tissue({
    color: 0xd8a0b2, roughness: 0.44, physical: true, clearcoat: 0.35,
    freq: 1.4, colorVar: 0.08, cavity: 0.18,
  });
  const pctMat = tissue({
    color: 0xffffff, map: pctMap, bumpMap: pctMap, bumpScale: 0.38,
    roughness: 0.48, physical: true, sheen: 0.35, sheenColor: 0xffd6cc,
    freq: 0.28, colorVar: 0.07, cavity: 0.16,
  });
  const thinHenleMat = tissue({
    color: 0xe4bfb4, roughness: 0.38, physical: true, clearcoat: 0.42, clearcoatRoughness: 0.32,
    freq: 0.45, colorVar: 0.07, cavity: 0.12,
  });
  const thickHenleMat = tissue({
    color: 0xe29a80, map: dctMap, bumpMap: dctMap, bumpScale: 0.28,
    roughness: 0.48, physical: true, sheen: 0.3, sheenColor: 0xffe2d4,
    freq: 0.32, colorVar: 0.07, cavity: 0.15,
  });
  const dctMat = tissue({
    color: 0xffffff, map: dctMap, bumpMap: dctMap, bumpScale: 0.3,
    roughness: 0.45, physical: true, clearcoat: 0.28,
    freq: 0.32, colorVar: 0.06, cavity: 0.14,
  });
  const collectMatPbr = tissue({
    color: 0xffffff, map: collectMap, bumpMap: collectMap, bumpScale: 0.35,
    roughness: 0.42, physical: true, clearcoat: 0.35, clearcoatRoughness: 0.32,
    side: THREE.DoubleSide, freq: 0.22, colorVar: 0.06, cavity: 0.14,
  });
  const vasaGradMat = tissue({
    color: 0xffffff, vertexColors: true, roughness: 0.35, physical: true,
    clearcoat: 0.48, clearcoatRoughness: 0.28, freq: 0.65, colorVar: 0.06, cavity: 0.1,
  });
  const cmjBandMat = tissue({
    color: 0xd8c4b8, roughness: 0.65, fresnel: [0.06, 0.24], fresnelPower: 1.6,
    side: THREE.DoubleSide, freq: 0.2, colorVar: 0.06, cavity: 0,
  });

  /* ── 1. Capsula Bowman (foița parietală, cu cutaway) ───── */
  // Polar angle phi ∈ [0, phiMax]: phi = 0 is +Y_local (urinary pole neck), phi = phiMax is vascular pole collar.
  const PHI_MIN = 0.16;               // joins PCT neck smoothly (sin(0.16)*17.2 ≈ 2.75)
  const PHI_MAX = Math.PI - 0.36;     // leaves clean vascular pole opening (sin(0.36)*17.2 ≈ 6.0)

  const bowmanRadiusPair = (phi) => {
    // Taper into tubular funnel collar near urinary pole (phi → PHI_MIN)
    const funnel = phi < 0.42 ? Math.pow((0.42 - phi) / (0.42 - PHI_MIN), 1.8) : 0;
    const rIn = R_BOW_IN * (1 - 0.12 * funnel);
    const rOut = R_BOW_OUT * (1 - 0.09 * funnel);
    const neckBoostY = funnel * 3.4;
    return [rIn, rOut, neckBoostY];
  };

  const bowmanLocalPt = (phi, az, isOuter, out) => {
    const [rIn, rOut, neckY] = bowmanRadiusPair(phi);
    const rad = isOuter ? rOut : rIn;
    const s = Math.sin(phi), c = Math.cos(phi);
    out.set(rad * s * Math.cos(az), rad * c + neckY, rad * s * Math.sin(az));
    toWorld(out.x, out.y, out.z, out);
  };

  const buildBowmanShell = (az0, azLen) => {
    const full = azLen >= TAU - 1e-4;
    const nAz = full ? 72 : 52;
    const nPhi = 36;
    const outerG = gridSurface(nAz, nPhi, (u, v, p) => {
      bowmanLocalPt(PHI_MIN + v * (PHI_MAX - PHI_MIN), az0 + u * azLen, true, p);
    }, { flip: true });
    const innerG = gridSurface(nAz, nPhi, (u, v, p) => {
      bowmanLocalPt(PHI_MIN + v * (PHI_MAX - PHI_MIN), az0 + u * azLen, false, p);
    }, { flip: false });

    const rimGeoms = [];
    // Vascular pole collar rim (at PHI_MAX) & Urinary pole rim (at PHI_MIN)
    for (const [phiEdge, fl] of [[PHI_MIN, true], [PHI_MAX, false]]) {
      rimGeoms.push(gridSurface(nAz, 2, (u, v, p) => {
        const pIn = new THREE.Vector3(), pOut = new THREE.Vector3();
        bowmanLocalPt(phiEdge, az0 + u * azLen, false, pIn);
        bowmanLocalPt(phiEdge, az0 + u * azLen, true, pOut);
        p.copy(pIn).lerp(pOut, v);
      }, { flip: fl }));
    }
    // Longitudinal cut faces when Bowman's capsule is opened!
    if (!full) {
      for (const [azEdge, fl] of [[az0, false], [az0 + azLen, true]]) {
        rimGeoms.push(gridSurface(nPhi, 2, (u, v, p) => {
          const phi = PHI_MIN + u * (PHI_MAX - PHI_MIN);
          const pIn = new THREE.Vector3(), pOut = new THREE.Vector3();
          bowmanLocalPt(phi, azEdge, false, pIn);
          bowmanLocalPt(phi, azEdge, true, pOut);
          p.copy(pIn).lerp(pOut, v);
        }, { flip: fl }));
      }
    }
    const g = new THREE.Group();
    g.add(
      new THREE.Mesh(outerG, bowmanOutMat),
      new THREE.Mesh(innerG, bowmanInMat),
      new THREE.Mesh(merge(rimGeoms), bowmanCutMat),
    );
    return g;
  };

  // Azimuth in local XZ: az ∈ [0, π] has sin(az) > 0 (+Z_local = front hemisphere facing viewer).
  // Cut cup keeps az ∈ [π - 0.18, 2π + 0.18] (back ~200°), opening the entire front ~160° cleanly!
  const bowmanOpenMesh = buildBowmanShell(Math.PI - 0.18, Math.PI + 0.36);
  const bowmanClosedMesh = buildBowmanShell(0, TAU);
  bowmanClosedMesh.visible = false;

  // Flattened parietal squamous nuclei on the inner posterior cup wall
  const bowNucItems = [];
  for (let i = 0; i < 22; i++) {
    const phi = r.range(PHI_MIN + 0.22, PHI_MAX - 0.18);
    const az = Math.PI + 0.05 + r.range(0, Math.PI - 0.1);
    const P = new THREE.Vector3();
    bowmanLocalPt(phi, az, false, P);
    const inward = corpCenter.clone().sub(P).normalize();
    bowNucItems.push({
      position: P.addScaledVector(inward, 0.08),
      quaternion: alignY(inward),
      scale: [1.35, 0.18, 0.95],
    });
  }
  const bowmanGroup = new THREE.Group();
  bowmanGroup.add(bowmanOpenMesh, bowmanClosedMesh, instanced(icosphere(2, 1), nucVioletMat, bowNucItems));
  group.add(bowmanGroup);

  /* ── 2. Glomerul renal (ghem capilar fenestrat) & Mezangiu ── */
  // Vascular pole entry/exit points in local corpuscle coordinates:
  // Afferent enters at (-1.8, -15.8, 1.4), Efferent exits at (1.9, -15.8, -1.3)
  const loopLocalDefs = [
    // Anterior-left prominent loop (hosts Podocytes 0 & 1 — hero for View 1 & View 2!)
    [[-1.8, -15.2, 1.2], [-6.8, -9.2, 5.2], [-9.4, -1.5, 8.6], [-6.2, 6.8, 8.2], [-1.2, 8.5, 4.8], [1.4, 1.2, 2.0], [1.8, -15.2, -1.1]],
    // Anterior-central-right prominent loop (hosts Podocytes 2 & 3!)
    [[-1.6, -15.2, 1.1], [2.4, -8.8, 6.4], [7.6, -1.8, 9.0], [8.8, 6.2, 6.8], [4.2, 10.6, 2.8], [0.8, 4.0, -0.8], [1.9, -15.2, -1.2]],
    // Superior/urinary-pole loop (hosts Podocyte 4!)
    [[-1.7, -15.2, 1.0], [-4.2, -6.5, 1.8], [-5.8, 4.2, 3.2], [-1.5, 11.4, 2.5], [4.8, 8.4, -1.8], [4.2, -2.5, -3.2], [1.8, -15.2, -1.2]],
    // Posterior-left deep lobule
    [[-1.9, -15.2, 0.9], [-8.4, -7.5, -2.8], [-10.2, 1.4, -5.8], [-6.5, 8.4, -4.6], [-1.2, 5.6, -6.5], [0.8, -4.2, -5.2], [1.8, -15.2, -1.3]],
    // Posterior-right deep lobule
    [[-1.5, -15.2, 0.8], [3.6, -9.0, -3.5], [9.2, -1.2, -6.2], [8.4, 6.8, -4.8], [2.8, 7.2, -7.2], [2.2, -5.5, -5.4], [2.0, -15.2, -1.3]],
    // Anastomosing transverse bridge loop across middle of tuft
    [[-7.8, -3.2, 6.8], [-2.5, -2.0, 9.2], [3.5, -0.8, 8.8], [7.8, 2.4, 7.2]],
  ];

  const glomCurves = loopLocalDefs.map((pts) => curve(pts.map((p) => toWorld(p[0], p[1], p[2]))));
  const glomGeoms = glomCurves.map((crv, idx) => taperTube(crv, {
    segments: idx < 5 ? 64 : 28,
    radial: 14,
    radius: (t) => (idx < 5 ? 1.52 + 0.22 * Math.sin(t * Math.PI * 3 + idx) : 1.32),
  }));

  // Intraglomerular mesangium supporting the central stalk of the capillary tuft
  const mesangGeoms = [
    placed(blob({ radius: 4.8, scale: [1.15, 1.35, 0.92], amp: 0.18, freq: 1.6, seed: 301, detail: 3 }), {
      position: toWorld(0, -2.5, -0.4).toArray(),
      quaternion: corpQuat,
    }),
    placed(blob({ radius: 3.4, scale: [1.2, 0.95, 1.0], amp: 0.16, freq: 1.8, seed: 302, detail: 2 }), {
      position: toWorld(-3.2, 2.8, 1.2).toArray(),
      quaternion: corpQuat,
    }),
    placed(blob({ radius: 3.2, scale: [1.1, 1.0, 0.95], amp: 0.16, freq: 1.8, seed: 303, detail: 2 }), {
      position: toWorld(3.5, 2.4, 0.8).toArray(),
      quaternion: corpQuat,
    }),
  ];

  const glomGroup = new THREE.Group();
  glomGroup.add(
    new THREE.Mesh(merge(glomGeoms), glomMat),
    new THREE.Mesh(merge(mesangGeoms), mesangiumMat),
  );
  group.add(glomGroup);

  /* ── 3. Podocite (foița viscerală) cu procese primare și pedicele ── */
  const podoSpecs = [
    { loop: 0, t0: 0.36, outAng: 0.35, seed: 401 },
    { loop: 0, t0: 0.62, outAng: 0.15, seed: 402 },
    { loop: 1, t0: 0.35, outAng: -0.25, seed: 403 },
    { loop: 1, t0: 0.58, outAng: 0.20, seed: 404 },
    { loop: 2, t0: 0.50, outAng: 0.45, seed: 405 },
  ];
  const podoGeoms = [];
  const podoNucItems = [];

  for (const ps of podoSpecs) {
    const crv = glomCurves[ps.loop];
    const segN = 80;
    const frames = crv.computeFrenetFrames(segN, false);
    const frameAt = (t) => {
      const tc = Math.max(0.02, Math.min(0.98, t));
      const idx = Math.round(tc * segN);
      const P = crv.getPointAt(tc);
      const N = frames.normals[idx], B = frames.binormals[idx], T = frames.tangents[idx];
      // Orient outward direction away from corpuscle center toward viewer (+Z)
      const away = P.clone().sub(corpCenter).normalize();
      const cN = away.dot(N), cB = away.dot(B);
      const baseAng = Math.atan2(cB, cN) + ps.outAng;
      return { P, N, B, T, baseAng };
    };

    const f0 = frameAt(ps.t0);
    const rCap = 1.62;
    const radDir = new THREE.Vector3()
      .addScaledVector(f0.N, Math.cos(f0.baseAng))
      .addScaledVector(f0.B, Math.sin(f0.baseAng))
      .normalize();

    // Plump stellate podocyte cell body (soma / perikaryon) elevated slightly above capillary on subpodocyte space
    const somaPos = f0.P.clone().addScaledVector(radDir, rCap + 1.15);
    const somaQ = alignY(radDir);
    const somaGeo = deform(icosphere(3, 1.85), (pt) => {
      pt.y *= pt.y < 0 ? 0.48 : 0.78;
      pt.x *= 1.25;
      pt.z *= 1.12;
      const d = 1 + 0.08 * (fbm3(pt.x * 1.8, pt.y * 1.8, pt.z * 1.8, ps.seed) - 0.5) * 2;
      pt.multiplyScalar(d);
    });
    podoGeoms.push(placed(somaGeo, { position: somaPos.toArray(), quaternion: somaQ }));
    podoNucItems.push({
      position: somaPos.clone().addScaledVector(radDir, 0.12),
      quaternion: somaQ,
      scale: [0.95, 0.52, 0.78],
    });

    // 4 branching primary processes (trabeculae) coursing longitudinally & obliquely along the capillary loop
    for (const [dtSign, dAng] of [[-1, -0.52], [-1, 0.48], [1, -0.48], [1, 0.52]]) {
      const pPts = [somaPos.clone().addScaledVector(radDir, -0.35)];
      for (let step = 1; step <= 4; step++) {
        const tt = ps.t0 + dtSign * step * 0.036;
        const fk = frameAt(tt);
        const ang = fk.baseAng + dAng * (step / 4);
        const rSurface = rCap + 0.24;
        pPts.push(new THREE.Vector3()
          .copy(fk.P)
          .addScaledVector(fk.N, Math.cos(ang) * rSurface)
          .addScaledVector(fk.B, Math.sin(ang) * rSurface));
      }
      podoGeoms.push(taperTube(curve(pPts), {
        segments: 14, radial: 6,
        radius: (t) => 0.46 * (1 - 0.52 * t),
      }));
    }

    // Interdigitating secondary foot processes (pedicele) clasping the capillary circumference with filtration slits!
    for (let k = -8; k <= 8; k++) {
      const tt = ps.t0 + k * 0.017;
      const fk = frameAt(tt);
      const side = k % 2 === 0 ? 1 : -1;
      const startAng = fk.baseAng + side * 0.42;
      const endAng = fk.baseAng - side * 1.35; // clasps past midline so alternating pedicels interdigitate!
      const pedPts = [];
      for (let s = 0; s <= 5; s++) {
        const a = startAng + (endAng - startAng) * (s / 5);
        const rSurf = rCap + 0.13;
        pedPts.push(new THREE.Vector3()
          .copy(fk.P)
          .addScaledVector(fk.N, Math.cos(a) * rSurf)
          .addScaledVector(fk.B, Math.sin(a) * rSurf));
      }
      podoGeoms.push(taperTube(curve(pedPts), {
        segments: 8, radial: 5,
        radius: (t) => 0.14 * (1 - 0.25 * t),
      }));
    }
  }

  const podoGroup = new THREE.Group();
  podoGroup.add(
    new THREE.Mesh(merge(podoGeoms), podoMat),
    instanced(icosphere(2, 1), nucVioletMat, podoNucItems),
  );
  group.add(podoGroup);

  /* ── 4. Vase arcuate și interlobulare (Joncțiunea corticomedulară) ── */
  const arcArtCurve = curve([
    [-58, 9.0, -9.5],
    [-42, 12.2, -9.5],
    [-16, 13.4, -9.5],
    [16, 12.4, -9.5],
    [44, 10.2, -9.5],
  ]);
  const arcVeinCurve = curve([
    [-58, 5.5, -13.5],
    [-44, 9.2, -13.5],
    [-16, 10.4, -13.5],
    [16, 9.4, -13.5],
    [44, 7.0, -13.5],
  ]);
  const interlobArtCurve = curve([
    [-42.0, 12.2, -9.5],
    [-43.2, 38.0, -6.2],
    [-43.5, 68.5, -2.5],
    [-42.2, 86.0, -2.0],
  ]);
  const interlobVeinCurve = curve([
    [-46.5, 8.8, -13.5],
    [-47.5, 38.0, -10.5],
    [-47.8, 66.0, -8.0],
    [-46.8, 84.0, -7.5],
  ]);

  // Subtle translucent fibrous/architectural ribbon marking the corticomedullary plane Y ≈ 12
  const cmjRibbon = gridSurface(36, 4, (u, v, p) => {
    const x = -58 + u * 116;
    const archY = Y_CMJ + 1.4 * Math.sin(u * Math.PI) - 1.2;
    const z = -16 + v * 26;
    p.set(x, archY, z);
  });

  const arcuateGroup = new THREE.Group();
  arcuateGroup.add(
    new THREE.Mesh(merge([
      taperTube(arcArtCurve, { segments: 48, radial: 12, radius: (t) => 3.1 - 0.65 * t }),
      taperTube(interlobArtCurve, { segments: 40, radial: 10, radius: (t) => 2.15 - 0.75 * t }),
    ]), artRedMat),
    new THREE.Mesh(merge([
      taperTube(arcVeinCurve, { segments: 48, radial: 12, radius: (t) => 3.8 - 0.75 * t }),
      taperTube(interlobVeinCurve, { segments: 40, radial: 10, radius: (t) => 2.55 - 0.85 * t }),
    ]), veinBlueMat),
    new THREE.Mesh(cmjRibbon, cmjBandMat),
  );
  group.add(arcuateGroup);

  /* ── 5. Arteriolă aferentă, Arteriolă eferentă & Aparat juxtaglomerular ── */
  const vascEntryAff = toWorld(-1.8, -15.2, 1.2);
  const vascExitEff = toWorld(1.8, -15.2, -1.2);

  // Afferent arteriole (WIDER caliber ≈ 2.15 → high glomerular capillary hydrostatic pressure)
  const affCurve = curve([
    [-43.5, 68.5, -2.5],
    [-38.8, 68.2, -0.4],
    [-35.0, 66.8, 1.2],
    vascEntryAff.toArray(),
  ]);
  const affMesh = new THREE.Mesh(
    taperTube(affCurve, { segments: 28, radial: 12, radius: 2.15 }),
    artRedMat,
  );
  group.add(affMesh);

  // Efferent arteriole (NARROWER caliber ≈ 1.32 → maintains outflow resistance, feeds peritubular & vasa recta)
  const effCurve = curve([
    vascExitEff.toArray(),
    [-33.5, 61.8, -2.6],
    [-35.0, 52.0, -6.5],
    [-26.5, 36.0, -7.2],
    [-11.0, 22.0, -4.5],
  ]);
  const effMesh = new THREE.Mesh(
    taperTube(effCurve, { segments: 36, radial: 10, radius: (t) => 1.35 - 0.2 * t }),
    artRedMat,
  );
  group.add(effMesh);

  // Juxtaglomerular apparatus (JG renin-secreting cuff on afferent arteriole + Macula densa plaque + Lacis cells)
  const jgGeoms = [];
  const reninItems = [];
  const jgNucItems = [];

  // Cuff of 9 plump modified smooth-muscle juxtaglomerular cells around afferent arteriole (t ∈ [0.38, 0.78])
  const affFrames = affCurve.computeFrenetFrames(24, false);
  for (let i = 0; i < 9; i++) {
    const t = 0.38 + (i % 3) * 0.16;
    const idx = Math.round(t * 24);
    const P = affCurve.getPointAt(t);
    const N = affFrames.normals[idx], B = affFrames.binormals[idx];
    const ang = (i / 9) * TAU * 1.5;
    const dir = new THREE.Vector3().addScaledVector(N, Math.cos(ang)).addScaledVector(B, Math.sin(ang)).normalize();
    const cellP = P.clone().addScaledVector(dir, 2.35);
    const q = alignY(dir);
    jgGeoms.push(placed(blob({ radius: 1.35, scale: [1.15, 0.78, 1.05], amp: 0.1, freq: 2.0, seed: 500 + i, detail: 2 }), {
      position: cellP.toArray(),
      quaternion: q,
    }));
    jgNucItems.push({ position: cellP, quaternion: q, scale: [0.55, 0.45, 0.55] });
    for (let g = 0; g < 5; g++) {
      const off = r.unit().multiplyScalar(r.range(0.35, 0.8));
      reninItems.push({ position: cellP.clone().add(off), scale: r.range(0.18, 0.26) });
    }
  }

  // Macula densa plaque right where the thick ascending limb kisses the vascular pole [-34.8, 63.2, 2.8]
  const mdPos = new THREE.Vector3(-34.8, 63.2, 2.6);
  const mdDir = corpCenter.clone().sub(mdPos).normalize();
  const mdQuat = alignY(mdDir);
  const mdPlaque = deform(icosphere(3, 2.95), (pt) => {
    pt.x *= 0.85;
    pt.y *= 0.55;
    pt.z *= 1.32;
  });
  const mdGroupGeoms = [placed(mdPlaque, { position: mdPos.toArray(), quaternion: mdQuat })];
  // Crowded palisade nuclei of Macula densa (osmoreceptor / NaCl sensor cells!)
  for (let row = -2; row <= 2; row++) {
    for (let col = -1; col <= 1; col++) {
      const localOff = new THREE.Vector3(col * 0.72, 0.35, row * 0.78).applyQuaternion(mdQuat);
      jgNucItems.push({
        position: mdPos.clone().add(localOff),
        quaternion: mdQuat,
        scale: [0.34, 0.62, 0.34],
      });
    }
  }
  // Extraglomerular mesangial (Lacis / Goormaghtigh) cells in the triangular cleft
  const lacisPos = new THREE.Vector3(-33.0, 63.8, 0.9);
  const lacisMesh = new THREE.Mesh(
    placed(blob({ radius: 1.9, scale: [1.1, 0.85, 1.1], amp: 0.15, freq: 2.0, seed: 520, detail: 2 }), {
      position: lacisPos.toArray(),
    }),
    mesangiumMat,
  );

  const jgaGroup = new THREE.Group();
  jgaGroup.add(
    new THREE.Mesh(merge(jgGeoms), jgCellMat),
    new THREE.Mesh(merge(mdGroupGeoms), maculaMat),
    lacisMesh,
    instanced(icosphere(1, 1), reninGranMat, reninItems),
    instanced(icosphere(2, 1), nucVioletMat, jgNucItems),
  );
  group.add(jgaGroup);

  /* ── 6. Sistemul tubular al nefronului ─────────────────── */
  // Urinary pole exact connection point:
  const uNeckStart = toWorld(0, R_BOW_OUT * Math.cos(PHI_MIN) + 3.0, 0);

  // 6a. Tub contort proximal (PCT + pars recta) — thick acidophilic cortical coils
  const pctCurve = curve([
    uNeckStart.toArray(),
    [1.8, 42.5, 7.6],
    [10.5, 39.0, 9.5],
    [19.5, 45.5, 10.2],
    [22.0, 56.5, 7.2],
    [13.5, 64.0, 4.2],
    [5.5, 58.0, 11.8],
    [9.5, 48.0, 14.2],
    [21.5, 44.0, 2.8],
    [25.5, 33.5, 5.2],
    [15.5, 25.5, 6.8],
    [7.2, 18.5, 4.2],
    [6.0, 10.0, 3.2],
    [6.0, -11.5, 3.0], // Pars recta entering outer medulla
  ]);
  const pctMesh = new THREE.Mesh(
    taperTube(pctCurve, {
      segments: 150, radial: 16,
      radius: (t) => (t > 0.94 ? 3.05 - (t - 0.94) / 0.06 * 1.75 : 3.05),
    }),
    pctMat,
  );
  group.add(pctMesh);

  // 6b. Ansa Henle — ramura descendentă și segmentul subțire (bucla în ac de păr în medulara profundă)
  const thinHenleCurve = curve([
    [6.0, -11.0, 3.0],
    [5.9, -32.0, 2.8],
    [5.6, -58.0, 2.6],
    [4.8, -80.0, 2.5],
    [3.2, -88.5, 2.5],
    [0.0, -91.5, 2.5],   // Hairpin apex in deep medulla
    [-3.2, -88.5, 2.5],
    [-4.8, -76.0, 2.5],
    [-5.5, -56.0, 2.6],
    [-5.8, -38.0, 2.8],
  ]);
  const thinHenleMesh = new THREE.Mesh(
    taperTube(thinHenleCurve, { segments: 110, radial: 12, radius: 1.28 }),
    thinHenleMat,
  );
  group.add(thinHenleMesh);

  // 6c. Ansa Henle — ramura ascendentă groasă (urcă drept spre polul vascular propriu la macula densa!)
  const thickHenleCurve = curve([
    [-5.8, -38.5, 2.8],
    [-6.2, -16.0, 3.0],
    [-7.2, 10.0, 3.0],
    [-11.5, 25.5, 1.2],
    [-25.5, 35.0, -1.5],
    [-36.5, 47.5, 0.8],
    [-35.2, 62.8, 3.0],  // Touches vascular pole at Macula densa!
  ]);
  const thickHenleMesh = new THREE.Mesh(
    taperTube(thickHenleCurve, {
      segments: 96, radial: 14,
      radius: (t) => (t < 0.06 ? 1.28 + (t / 0.06) * 1.12 : 2.40),
    }),
    thickHenleMat,
  );
  group.add(thickHenleMesh);

  // 6d. Tub contort distal și tub conector (încolăciri mai palide și mai subțiri în corticala superioară)
  const dctCurve = curve([
    [-35.2, 62.8, 3.0],
    [-33.2, 74.5, 2.2],
    [-20.0, 81.5, -1.5],
    [-4.5, 80.5, -3.0],
    [10.0, 77.5, -1.5],
    [23.5, 81.0, 2.5],
    [32.5, 71.5, 5.2],
    [27.5, 61.5, -3.2],
    [36.5, 56.5, -1.8],
    [42.5, 66.0, 1.2],
    [48.5, 63.5, 0.0],   // Arched connecting tubule opening into cortical collecting duct
  ]);
  const dctMesh = new THREE.Mesh(
    taperTube(dctCurve, { segments: 120, radial: 14, radius: 2.48 }),
    dctMat,
  );
  group.add(dctMesh);

  /* ── 7. Tub colector cortical și medular (până la canalul papilar Bellini) ── */
  const collectCurve = curve([
    [47.8, 84.5, 0.0],
    [48.5, 63.5, 0.0],
    [49.2, 34.0, 0.0],
    [49.8, 10.0, 0.0],
    [50.6, -32.0, 0.0],
    [51.6, -72.0, 0.0],
    [52.6, -103.5, 0.0],
  ]);
  const collectROut = (t) => 2.85 + 1.85 * Math.pow(t, 1.35);
  const collectFrames = collectCurve.computeFrenetFrames(72, false);
  const collectPt = (u, v, radDelta, out) => {
    const idx = Math.min(72, Math.round(v * 72));
    const P = collectCurve.getPointAt(v);
    const N = collectFrames.normals[idx], B = collectFrames.binormals[idx];
    const a = u * TAU;
    const rad = collectROut(v) + radDelta;
    out.set(
      P.x + Math.cos(a) * rad * N.x + Math.sin(a) * rad * B.x,
      P.y + Math.cos(a) * rad * N.y + Math.sin(a) * rad * B.y,
      P.z + Math.cos(a) * rad * N.z + Math.sin(a) * rad * B.z,
    );
  };
  // Build hollow papillary open mouth at bottom (Bellini duct opening onto area cribrosa!)
  const colOuter = gridSurface(28, 72, (u, v, p) => collectPt(u, v, 0, p));
  const colLumenBot = gridSurface(28, 12, (u, v, p) => collectPt(u, 0.86 + v * 0.14, -0.85, p), { flip: true });
  const colRimBot = gridSurface(28, 2, (u, v, p) => collectPt(u, 1.0, -0.85 * (1 - v), p), { flip: true });
  const colCapTop = gridSurface(28, 2, (u, v, p) => collectPt(u, 0.0, -collectROut(0) * (1 - v), p), { flip: false });

  // Tributary stubs from neighboring nephrons along cortex & outer medulla
  const stubDefs = [
    [[41.5, 79.5, -2.5], [45.0, 77.5, -1.0], [48.1, 76.0, 0.0]],
    [[55.5, 52.0, 2.5], [52.0, 49.5, 1.0], [48.9, 48.0, 0.0]],
    [[42.0, 29.0, 3.2], [45.8, 27.2, 1.4], [49.4, 26.0, 0.0]],
    [[56.8, -6.0, -2.4], [53.2, -8.5, -1.0], [50.1, -10.0, 0.0]],
  ];
  const stubGeoms = stubDefs.map((pts) => taperTube(curve(pts), {
    segments: 16, radial: 12, radius: (t) => 2.1 + 0.35 * t,
  }));

  const collectMesh = new THREE.Mesh(
    merge([colOuter, colLumenBot, colRimBot, colCapTop, ...stubGeoms]),
    collectMatPbr,
  );
  group.add(collectMesh);

  /* ── 8. Capilare peritubulare corticale și Vasa recta medulare ── */
  const vascNetGeoms = [];

  // Cortical peritubular capillary loops emerging from efferent arteriole [-11, 22, -4.5],
  // weaving delicately around PCT & DCT without intersecting them, and draining to interlobular vein!
  const peritubPaths = [
    [[-11.0, 22.0, -4.5], [2.0, 28.0, -3.5], [16.0, 34.0, -2.5], [28.0, 44.0, -2.0], [22.0, 58.0, -3.5], [6.0, 68.0, -5.5], [-16.0, 76.0, -7.5], [-47.6, 70.0, -8.0]],
    [[-11.0, 22.0, -4.5], [-2.0, 34.0, 14.5], [14.0, 41.0, 15.8], [25.5, 51.0, 12.2], [18.0, 67.0, 8.5], [-4.0, 75.0, 4.0], [-32.0, 78.0, -4.0], [-47.2, 76.0, -7.8]],
    [[16.0, 34.0, -2.5], [31.0, 39.0, 6.0], [36.0, 51.0, 5.5], [39.0, 65.0, 6.2], [28.0, 76.0, 6.8], [6.0, 68.0, -5.5]],
    [[2.0, 28.0, -3.5], [-14.0, 32.0, -8.5], [-32.0, 39.0, -9.8], [-47.5, 42.0, -10.2]],
  ];
  for (const pts of peritubPaths) {
    vascNetGeoms.push(colorTube(curve(pts), {
      segments: 56, radial: 7, radius: 0.68, caps: false,
      colorAt: (t) => avGradient(t),
    }));
  }

  // Medullary Vasa recta (hairpin countercurrent arterial → venous loops accompanying Henle's loop!)
  const vasaRectaLoops = [
    // Deep loop hugging Henle's loop closely on the posterior-medial aspect
    [
      [-11.0, 22.0, -4.5], [-4.0, 10.0, -2.2], [2.2, -18.0, -0.6], [2.4, -55.0, -0.4],
      [1.8, -85.0, -0.4], [0.0, -89.0, -0.4], [-2.2, -85.0, -0.4],
      [-2.8, -52.0, -0.8], [-3.2, -16.0, -2.5], [-10.0, 10.2, -13.5],
    ],
    // Outer/mid-medullary flanking hairpin loop
    [
      [-11.0, 22.0, -4.5], [8.5, 8.0, -1.5], [10.2, -24.0, 0.2], [9.5, -62.0, 0.4],
      [6.5, -68.0, 0.2], [3.5, -62.0, -1.2], [3.2, -24.0, -3.2], [8.0, 9.8, -13.5],
    ],
  ];
  for (const pts of vasaRectaLoops) {
    vascNetGeoms.push(colorTube(curve(pts), {
      segments: 76, radial: 7, radius: 0.72, caps: false,
      colorAt: (t) => avGradient(t),
    }));
  }
  // Ladder-like plexiform transverse anastomoses between descending & ascending vasa recta
  for (const yCross of [-18, -34, -50, -68, -80]) {
    const frac = (yCross + 90) / 80;
    vascNetGeoms.push(colorTube(curve([
      [2.2, yCross, -0.5],
      [0.0, yCross - 1.5, 1.0],
      [-2.6, yCross + 0.6, -0.6],
    ]), {
      segments: 10, radial: 6, radius: 0.48, caps: false,
      colorAt: (t) => avGradient(0.25 + 0.5 * t * (1 - 0.1 * frac)),
    }));
  }

  const vasaRectaMesh = new THREE.Mesh(merge(vascNetGeoms), vasaGradMat);
  group.add(vasaRectaMesh);

  /* ── Cutaway controller ────────────────────────────────── */
  const cutaway = {
    label: 'Deschide capsula Bowman',
    initial: true,
    set(open) {
      bowmanOpenMesh.visible = open;
      bowmanClosedMesh.visible = !open;
    },
  };
  cutaway.set(true);

  /* ── Catalog of parts (Romanian with diacritics & Terminologia Histologica) ── */
  const G_CORP = 'Corpusculul renal (Malpighi)';
  const G_TUB = 'Sistemul tubular și colector';
  const G_VASC = 'Vascularizația renală';

  const parts = [
    part(
      'capsula-bowman',
      'Capsula Bowman — foița parietală',
      'Capsula glomeruli, paries externus',
      'Cupa epitelială cu perete dublu (~200 µm diametru) care învelește glomerulul în corticala renală. Foița parietală externă este alcătuită din epiteliu simplu pavimentos pe o lamă bazală groasă; între ea și foița viscerală podocitară se află spațiul urinar (capsular), unde se acumulează urina primară (ultrafiltratul glomerular, ~180 L/zi) ce se varsă prin polul urinar în tubul contort proximal.',
      bowmanGroup,
      { group: G_CORP, color: '#f0d8cc' },
    ),
    part(
      'glomerul',
      'Glomerul renal și mezangiu',
      'Glomerulus et mesangium',
      'Ghem de anse capilare tortuoase anastomozate, interpuse între două arteriole (sistem port arterial mirabil). Endoteliul glomerular este bogat fenestrat (pori de 70–90 nm fără diafragmă), iar în axul anselor se găsesc celulele mezangiale intraglomerulare cu rol contractil, fagocitar și de susținere.',
      glomGroup,
      { group: G_CORP, color: '#cf2b38' },
    ),
    part(
      'podocite',
      'Podocite (foița viscerală)',
      'Podocyti (paries internus capsulae)',
      'Celule epiteliale stelate înalt specializate care alcătuiesc foița viscerală a capsulei Bowman. Din corpul celular pornesc procese primare ramificate în prelungiri secundare fine (pedicele) ce se întrepătrund pe membrana bazală glomerulară, delimitând fante de filtrare de 25–40 nm acoperite de diafragme cu nefrină (barieră selectivă de mărime și sarcină împotriva trecerii albuminelor).',
      podoGroup,
      { group: G_CORP, color: '#f4dcba' },
    ),
    part(
      'arteriola-aferenta',
      'Arteriolă aferentă',
      'Arteriola glomerularis afferens',
      'Ramură desprinsă din artera interlobulară care pătrunde prin polul vascular în corpusculul renal. Are un calibru mai larg decât arteriola eferentă, ceea ce menține o presiune hidrostatică ridicată (~55–60 mmHg) în capilarele glomerulare, esențială pentru ultrafiltrare.',
      affMesh,
      { group: G_CORP, color: '#c42834' },
    ),
    part(
      'arteriola-eferenta',
      'Arteriolă eferentă',
      'Arteriola glomerularis efferens',
      'Vasul arterial care drenează capilarele glomerulare la polul vascular, având lumenul mai îngust decât arteriola aferentă. Vasoconstricția ei sub acțiunea angiotensinei II crește presiunea de filtrare glomerulară; în aval se capilarizează a doua oară în rețeaua peritubulară și vasa recta.',
      effMesh,
      { group: G_CORP, color: '#b4232e' },
    ),
    part(
      'aparat-juxtaglomerular',
      'Aparat juxtaglomerular și macula densa',
      'Apparatus juxtaglomerularis et macula densa',
      'Complex neuro-endocrin reglator situat la polul vascular, format din trei componente: macula densa (placă de celule cilindrice înalte cu nuclei înghesuiți în peretele tubului drept ascendent, care măsoară concentrația luminală de NaCl), celulele juxtaglomerulare granulare din tunica medie a arteriolei aferente (secretoare de renină) și celulele mezangiale extraglomerulare Lacis. Controlează tensiunea arterială prin sistemul renină–angiotensină–aldosteron și feedbackul tubulo-glomerular.',
      jgaGroup,
      { group: G_CORP, color: '#f6cf58' },
    ),
    part(
      'tub-proximal',
      'Tub contort proximal',
      'Tubulus contortus proximalis',
      'Cel mai lung și mai larg segment cortical al nefronului, tapetat de epiteliu simplu cubic intens acidofil (bogat în mitocondrii bazale) cu margine în perie densă de microvili la polul apical. Realizează reabsorbția obligatorie izoosmotică a ~65–70% din apă, Na⁺, Cl⁻, K⁺ și bicarbonat și a 100% din glucoza și aminoacizii filtrați.',
      pctMesh,
      { group: G_TUB, color: '#dc7c6d' },
    ),
    part(
      'ansa-henle-subtire',
      'Ansa Henle — ramura descendentă și subțire',
      'Ansa nephroni, crus descendens et pars tenuis',
      'Segment în formă de ac de păr care coboară adânc în piramida medulară (în special la nefronii juxtamedulari), căptușit cu epiteliu simplu pavimentos subțire. Ramura descendentă subțire este foarte permeabilă la apă (prin aquaporina-1), dar aproape impermeabilă la solviți, concentrând progresiv lichidul tubular în interstițiul medular hiperosmotic.',
      thinHenleMesh,
      { group: G_TUB, color: '#e4bfb4' },
    ),
    part(
      'ansa-henle-groasa',
      'Ansa Henle — ramura ascendentă groasă',
      'Ansa nephroni, crus ascendens spissum',
      'Segment rectiliniu cu epiteliu simplu cubic ce urcă din medulară înapoi în corticală până la polul vascular al propriului corpuscul renal. Este complet impermeabil la apă, dar pompează activ ioni prin cotransportorul Na⁺-K⁺-2Cl⁻ (ținta diureticelor de ansă precum furosemidul), diluând urina tubulară și generând gradientul osmotic cortico-papilar.',
      thickHenleMesh,
      { group: G_TUB, color: '#e29a80' },
    ),
    part(
      'tub-distal',
      'Tub contort distal și conector',
      'Tubulus contortus distalis et tubulus reuniens',
      'Segment cortical mai scurt, mai îngust și mai palid colorat decât tubul proximal, format din celule cubice fără margine în perie. Reabsoarbe fin Na⁺ și Cl⁻ (cotransportor sensibil la tiazide) și Ca²⁺ sub controlul parathormonului, făcând legătura prin tubul conector cu sistemul colector.',
      dctMesh,
      { group: G_TUB, color: '#ecc3ae' },
    ),
    part(
      'tub-colector',
      'Tub colector',
      'Tubulus renalis colligens',
      'Conduct rectiliniu care adună urina de la mai mulți nefroni și străbate corticala și medulara până la vârful papilei renale (canalele papilare Bellini din aria ciuruită). Epiteliul său cu limite intercelulare nete conține celule principale (inseră canale de apă aquaporina-2 sub acțiunea ADH/vasopresinei și reabsorb Na⁺ sub acțiunea aldosteronului) și celule intercalate (echilibru acido-bazic).',
      collectMesh,
      { group: G_TUB, color: '#f3e3c8' },
    ),
    part(
      'vase-arcuate',
      'Vase arcuate și interlobulare (joncțiunea corticomedulară)',
      'Arteria et vena arcuata; vasa interlobularia',
      'Artera și vena arcuată descriu arcuri orizontale exact la granița dintre corticală și baza piramidei medulare. Din convexitatea arterei arcuate urcă radiar în corticală arterele interlobulare (corticali radiare), din care se desprind în unghi arteriolele aferente ale corpusculilor renali.',
      arcuateGroup,
      { group: G_VASC, color: '#c42834' },
    ),
    part(
      'vasa-recta',
      'Capilare peritubulare și vasa recta',
      'Rete capillare peritubulare et vasa recta',
      'A doua rețea capilară renală, alimentată de arteriolele eferente: în corticală formează plexul peritubular bogat în jurul tubilor contorți, iar în medulară trimite anse drepte în ac de păr (vasa recta descendente arteriale și ascendente venoase). Funcționează ca schimbător osmotic în contracurent, hrănind medulara fără a spăla gradientul ei hiperosmotic.',
      vasaRectaMesh,
      { group: G_VASC, color: '#883b7c' },
    ),
  ];

  return {
    group,
    parts,
    cutaway,
    scale: 'schematic · corpuscul mărit ≈ 200 µm, nefron ≈ 2–4 cm',
    minDistance: 8,
    views: [
      { label: 'Ansamblu nefron', position: [10, 4, 415], target: [2, -8, 0] },
      { label: 'Corpusculul renal', position: [-12, 58, 78], target: [-18, 56, 4] },
      { label: 'Podocite și aparat juxtaglomerular', position: [-36, 65, 48], target: [-25, 60, 3] },
      { label: 'Ansa Henle și vasa recta', position: [18, -36, 198], target: [14, -44, 0] },
    ],
    labels: [
      { text: 'Corpuscul renal (Malpighi)', position: [-18, 76, 4], views: [0] },
      { text: 'Joncțiunea corticomedulară', position: [-42, 16, -8], views: [0] },
      { text: 'Ansa Henle (medulară)', position: [0, -95, 3], views: [0] },
      { text: 'Tub colector', position: [51, -28, 2], views: [0] },
    ],
  };
}
