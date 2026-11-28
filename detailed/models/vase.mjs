// Vase de sânge: arteră musculară, venă mijlocie cu valvulă bicuspidă și capilar cu pericit.
// Scenă comparativă alăturată, axul vaselor orientat vertical (Y), sensul fluxului venos/capilar în sus (+Y).
import {
  TAU, rng, tissue, canvasTexture, voronoiCanvas, gridSurface, merge, placed,
  icosphere, deform, blob, taperTube, curve, erythrocyteGeometry, instanced, randomQuat, part,
} from './lib.mjs';

const AX = -96;   // centrul arterei musculare
const VX = 20;    // centrul venei mijlocii
const CX = 116;   // centrul capilarului (mărit schematic)

const Y0 = -66, Y1 = 66;
const YC0 = -58, YC1 = 58;
const THETA_C = 0.12; // deschiderea secțiunii longitudinale orientată spre privitor (+Z ușor dreapta)

// Raze arteră musculară (circulară, perete gros, lumen rotund patent)
const R_A_LUM = 20.5;
const R_A_ENDO = 22.4;
const IEL_AMP = 0.62, IEL_WAVES = 38;
const R_A_MED = 36.2;
const EEL_AMP = 0.26, EEL_WAVES = 30;
const R_A_ADV = 44.2;

// Raze de bază venă mijlocie (ovală: ex = 1.15, ez = 0.84, lumen larg, medie subțire, adventice groasă)
const V_EX = 1.15, V_EZ = 0.84;
const R_V_LUM = 29.5;
const R_V_INT = 30.9;
const R_V_MED = 34.3;
const R_V_ADV = 43.0;
const Y_VALVE = -8;

// Raze capilar (scară mărită schematic)
const R_C_LUM = 11.2;
const R_C_ENDO = 13.0;
const R_C_BM = 14.4;

/**
 * Sector cilindric vertical (ax Y) cu secțiune eliptică/variabilă:
 * x = cx + r * ex * sin(th), y = y, z = cz + r * ez * cos(th); th = 0 privește spre +Z.
 * Grupuri materiale: 0 exterior, 1 interior, 2 capace transversale, 3 fețe longitudinale de secțiune.
 */
function verticalSector({
  cx = 0, cz = 0, ex = 1, ez = 1, rIn, rOut, y0, y1,
  t0 = 0, tl = TAU, segT = 128, segY = 14, segR = 2, ends = [true, true],
}) {
  const fin = typeof rIn === 'function' ? rIn : () => rIn;
  const fout = typeof rOut === 'function' ? rOut : () => rOut;
  const full = tl >= TAU - 1e-6;
  const len = y1 - y0;
  const meanScale = (ex + ez) * 0.5;
  const meanR = ((fin(t0, y0) + fout(t0, y0)) * 0.5) * meanScale;
  const P = (y, r, th, out) => out.set(cx + r * ex * Math.sin(th), y, cz + r * ez * Math.cos(th));
  const geoms = [], groups = [];

  geoms.push(gridSurface(segT, segY, (u, v, p) => {
    const th = t0 + u * tl, y = y0 + v * len;
    P(y, fout(th, y), th, p);
  }, { flip: false, uv: (u, v) => [u * tl * meanR, v * len] }));
  groups.push(0);

  geoms.push(gridSurface(segT, segY, (u, v, p) => {
    const th = t0 + u * tl, y = y0 + v * len;
    P(y, fin(th, y), th, p);
  }, { flip: true, uv: (u, v) => [u * tl * meanR, v * len] }));
  groups.push(1);

  const cap = (y, flip) => gridSurface(segT, segR, (u, v, p) => {
    const th = t0 + u * tl;
    const a = fin(th, y), b = fout(th, y);
    P(y, a + (b - a) * v, th, p);
  }, { flip, uv: (u, v) => [u * tl / TAU, v] });

  if (ends[0]) { geoms.push(cap(y0, false)); groups.push(2); }
  if (ends[1]) { geoms.push(cap(y1, true)); groups.push(2); }

  if (!full) {
    const wedge = (th, flip) => gridSurface(segY, segR, (u, v, p) => {
      const y = y0 + u * len;
      const a = fin(th, y), b = fout(th, y);
      P(y, a + (b - a) * v, th, p);
    }, { flip, uv: (u, v) => [u * len, v] });
    geoms.push(wedge(t0, true)); groups.push(3);
    geoms.push(wedge(t0 + tl, false)); groups.push(3);
  }
  return merge(geoms, groups);
}

export async function build(THREE) {
  const group = new THREE.Group();
  const r = rng(29);
  const swapPairs = [];

  const wrapDraw = (w, h, fn) => {
    for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) fn(ox, oy);
  };
  const spindle = (ctx, x, y, len, thick, fillA, fillB, ang = 0) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(ang);
    const g = ctx.createLinearGradient(0, -thick / 2, 0, thick / 2);
    g.addColorStop(0, fillB);
    g.addColorStop(0.5, fillA);
    g.addColorStop(1, fillB);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(-len / 2, 0);
    ctx.quadraticCurveTo(0, -thick, len / 2, 0);
    ctx.quadraticCurveTo(0, thick, -len / 2, 0);
    ctx.fill();
    ctx.restore();
  };

  /* ── Texturi procedurale ───────────────────────────────────── */
  let artEndoCells = [];
  const artEndoTu = (TAU * R_A_LUM) / 5, artEndoTv = 66;
  const endoMap = canvasTexture(256, 256, (ctx, w, h) => {
    artEndoCells = voronoiCanvas(ctx, w, h, { cells: 9, seed: 6, border: 0.07, light: '#ebd0cd', dark: '#ba8c92' });
    for (const [px, py] of artEndoCells) {
      const g = ctx.createRadialGradient(px, py, 1, px, py, 15);
      g.addColorStop(0, '#866296');
      g.addColorStop(1, 'rgba(150,115,155,0)');
      ctx.fillStyle = g;
      wrapDraw(w, h, (ox, oy) => {
        ctx.beginPath();
        ctx.ellipse(px + ox, py + oy, 11, 18, 0, 0, TAU);
        ctx.fill();
      });
    }
  }, { repeat: [1 / artEndoTu, 1 / artEndoTv] });

  // Limitanta elastică internă cu fenestrații ovale subtile
  const ielMap = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#f3e3ba';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(17);
    for (let i = 0; i < 26; i++) {
      const x = rr() * w, y = rr() * h;
      const rx = rr.range(6, 10), ry = rr.range(9, 15);
      wrapDraw(w, h, (ox, oy) => {
        ctx.fillStyle = 'rgba(182,142,112,0.52)';
        ctx.beginPath();
        ctx.ellipse(x + ox, y + oy, rx, ry, rr.range(-0.2, 0.2), 0, TAU);
        ctx.fill();
        ctx.strokeStyle = 'rgba(255,248,225,0.65)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });
    }
  }, { repeat: [1 / 28, 1 / 28] });

  // Tunica medie: fibre musculare netede circulare pe suprafața externă și pe secțiune
  const medSurf = canvasTexture(512, 256, (ctx, w, h) => {
    ctx.fillStyle = '#cb8b8d';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(23);
    const rows = 7;
    for (let row = 0; row < rows; row++) {
      for (let k = 0; k < 3; k++) {
        const x = (k / 3 + rr() * 0.12 + (row % 2) * 0.16) * w;
        const y = ((row + 0.5) / rows) * h + rr.range(-5, 5);
        const len = rr.range(0.55, 0.78) * w, th = rr.range(32, 42);
        wrapDraw(w, h, (ox, oy) => {
          spindle(ctx, x + ox, y + oy, len, th, '#b5525b', '#8d3843', rr.range(-0.03, 0.03));
          if (rr() < 0.78) {
            ctx.fillStyle = '#583156';
            ctx.beginPath();
            ctx.ellipse(x + ox, y + oy, len * 0.085, 3.1, 0, 0, TAU);
            ctx.fill();
          }
        });
      }
    }
  }, { repeat: [1 / 42, 1 / 28] });

  const medCap = canvasTexture(512, 160, (ctx, w, h) => {
    ctx.fillStyle = '#ddacab';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(33);
    const layersN = 5;
    for (let L = 0; L < layersN; L++) {
      for (let k = 0; k < 4; k++) {
        const x = ((k + rr() * 0.35 + (L % 2) * 0.5) / 4) * w;
        const y = ((L + 0.5) / layersN) * h + rr.range(-3, 3);
        const len = rr.range(0.34, 0.48) * w, th = rr.range(20, 26);
        for (const ox of [-w, 0, w]) {
          spindle(ctx, x + ox, y, len, th, '#b44b57', '#913748', rr.range(-0.05, 0.05));
          if (rr() < 0.55) {
            ctx.fillStyle = '#4c2a5c';
            ctx.beginPath();
            ctx.ellipse(x + ox, y, len * 0.12, 2.8, 0, 0, TAU);
            ctx.fill();
          }
        }
      }
      ctx.strokeStyle = 'rgba(248,226,192,0.52)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 8) ctx.lineTo(x, ((L + 1) / layersN) * h + Math.sin(x * 0.08 + L) * 2);
      ctx.stroke();
    }
  }, { repeat: [9, 1] });
  medCap.wrapT = THREE.ClampToEdgeWrapping;

  const medWedge = canvasTexture(256, 128, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 56, seed: 12, border: 0.18, light: '#b6555f', dark: '#daa6a8' });
    const rr = rng(14);
    for (const [px, py] of pts) {
      if (rr() < 0.42) {
        ctx.fillStyle = '#4e2b5d';
        ctx.beginPath();
        ctx.arc(px, py, rr.range(3.3, 4.8), 0, TAU);
        ctx.fill();
      }
    }
  }, { repeat: [1 / 28, 1] });
  medWedge.wrapT = THREE.ClampToEdgeWrapping;

  // Medie venoasă: mai laxă, mai bogată în colagen interstițial
  const veinMedSurf = canvasTexture(512, 256, (ctx, w, h) => {
    ctx.fillStyle = '#d7adb0';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(51);
    for (let i = 0; i < 45; i++) {
      ctx.strokeStyle = 'rgba(244,225,214,0.55)';
      ctx.lineWidth = rr.range(2, 4);
      const y0 = rr() * h;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 10) ctx.lineTo(x, y0 + Math.sin(x * 0.05 + i) * 3);
      ctx.stroke();
    }
    const rows = 4;
    for (let row = 0; row < rows; row++) {
      for (let k = 0; k < 3; k++) {
        const x = (k / 3 + rr() * 0.15 + (row % 2) * 0.18) * w;
        const y = ((row + 0.5) / rows) * h + rr.range(-6, 6);
        const len = rr.range(0.42, 0.65) * w, th = rr.range(24, 32);
        wrapDraw(w, h, (ox, oy) => {
          spindle(ctx, x + ox, y + oy, len, th, '#a85866', '#894250', rr.range(-0.05, 0.05));
          if (rr() < 0.65) {
            ctx.fillStyle = '#543258';
            ctx.beginPath();
            ctx.ellipse(x + ox, y + oy, len * 0.09, 2.8, 0, 0, TAU);
            ctx.fill();
          }
        });
      }
    }
  }, { repeat: [1 / 44, 1 / 30] });

  // Adventice: fascicule ondulate longitudinale de colagen + fibroblaste
  const advSurf = canvasTexture(256, 256, (ctx, w, h) => {
    ctx.fillStyle = '#cca392';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(41);
    for (let i = 0; i < 72; i++) {
      const x0 = rr() * w, amp = rr.range(2, 5.5), ph = rr() * TAU, f = rr.range(0.04, 0.07);
      ctx.strokeStyle = rr() < 0.52 ? 'rgba(243,219,202,0.78)' : 'rgba(154,108,98,0.52)';
      ctx.lineWidth = rr.range(2, 4.8);
      for (const ox of [-w, 0, w]) {
        ctx.beginPath();
        for (let y = 0; y <= h; y += 4) ctx.lineTo(x0 + ox + Math.sin(y * f * TAU / 2 + ph) * amp, y);
        ctx.stroke();
      }
    }
    for (let i = 0; i < 7; i++) {
      const x = rr() * w, y = rr() * h;
      wrapDraw(w, h, (ox, oy) => {
        ctx.fillStyle = '#5c395a';
        ctx.beginPath();
        ctx.ellipse(x + ox, y + oy, 2.8, 15, 0, 0, TAU);
        ctx.fill();
      });
    }
  }, { repeat: [1 / 34, 1 / 38] });

  const advCut = canvasTexture(256, 128, (ctx, w, h) => {
    ctx.fillStyle = '#dec0b2';
    ctx.fillRect(0, 0, w, h);
    const rr = rng(44);
    for (let i = 0; i < 58; i++) {
      ctx.strokeStyle = rr() < 0.6 ? 'rgba(196,142,130,0.72)' : 'rgba(247,230,216,0.88)';
      ctx.lineWidth = rr.range(2.8, 6.5);
      const x = rr() * w, y = rr() * h, l = rr.range(20, 56), a = rr.range(-0.5, 0.5);
      for (const ox of [-w, 0, w]) {
        ctx.beginPath();
        ctx.moveTo(x + ox, y);
        ctx.bezierCurveTo(x + ox + l * 0.3, y + 7 * Math.sin(a * 4), x + ox + l * 0.6, y - 7, x + ox + l * Math.cos(a), y + l * Math.sin(a));
        ctx.stroke();
      }
    }
    for (let i = 0; i < 7; i++) {
      ctx.fillStyle = '#5a395b';
      ctx.beginPath();
      ctx.ellipse(rr() * w, rr() * h, 8, 2.8, rr.range(-0.4, 0.4), 0, TAU);
      ctx.fill();
    }
  }, { repeat: [1 / 28, 1] });
  advCut.wrapT = THREE.ClampToEdgeWrapping;

  // Endoteliu capilar: joncțiuni intercelulare (fante) și arii fine fenestrate
  const capEndoMap = canvasTexture(256, 256, (ctx, w, h) => {
    const pts = voronoiCanvas(ctx, w, h, { cells: 6, seed: 19, border: 0.055, light: '#efd4d0', dark: '#9e6b74' });
    const rr = rng(27);
    for (const [px, py] of pts) {
      // grupuri discrete de pori/fenestrații citoplasmatice
      for (let k = 0; k < 14; k++) {
        const dx = rr.range(-28, 28), dy = rr.range(-32, 32);
        wrapDraw(w, h, (ox, oy) => {
          ctx.fillStyle = 'rgba(135,88,104,0.34)';
          ctx.beginPath();
          ctx.arc(px + dx + ox, py + dy + oy, 2.1, 0, TAU);
          ctx.fill();
        });
      }
    }
  }, { repeat: [1 / 26, 1 / 42] });

  /* ── Materiale comune ──────────────────────────────────────── */
  const endoSurfMat = tissue({ color: 0xecd5d2, map: endoMap, bumpMap: endoMap, bumpScale: 0.3, roughness: 0.36, physical: true, clearcoat: 0.45, clearcoatRoughness: 0.32, freq: 0.5, colorVar: 0.05, cavity: 0.05 });
  const endoCutMat = tissue({ color: 0xd69ca3, roughness: 0.68, freq: 1.4, colorVar: 0.1 });
  const ielMat = tissue({ color: 0xffffff, map: ielMap, bumpMap: ielMap, bumpScale: 0.35, roughness: 0.28, physical: true, clearcoat: 0.55, clearcoatRoughness: 0.22, freq: 0.6, colorVar: 0.05, cavity: 0.06 });
  const eelMat = tissue({ color: 0xeedbb2, roughness: 0.32, physical: true, clearcoat: 0.48, clearcoatRoughness: 0.26, freq: 0.65, colorVar: 0.07 });
  const medOuterMat = tissue({ color: 0xffffff, map: medSurf, bumpMap: medSurf, bumpScale: 1.1, roughness: 0.55, freq: 0.45, colorVar: 0.06, cavity: 0.1 });
  const medCapMat = tissue({ color: 0xffffff, map: medCap, bumpMap: medCap, bumpScale: 0.55, roughness: 0.7, freq: 0.7, colorVar: 0.05, cavity: 0 });
  const medWedgeMat = tissue({ color: 0xffffff, map: medWedge, bumpMap: medWedge, bumpScale: 0.55, roughness: 0.7, freq: 0.7, colorVar: 0.05, cavity: 0 });
  const advOuterMat = tissue({ color: 0xffffff, map: advSurf, bumpMap: advSurf, bumpScale: 1.4, roughness: 0.76, freq: 0.28, colorVar: 0.08, cavity: 0.14 });
  const advCutMat = tissue({ color: 0xffffff, map: advCut, bumpMap: advCut, bumpScale: 0.85, roughness: 0.8, freq: 0.5, colorVar: 0.05, cavity: 0 });
  const nucMat = tissue({ color: 0xb98eb8, roughness: 0.42, physical: true, clearcoat: 0.38, freq: 1.2, colorVar: 0.07 });
  const vasaArtMat = tissue({ color: 0xba3039, roughness: 0.34, physical: true, clearcoat: 0.5, freq: 0.9, colorVar: 0.1 });
  const vasaVenMat = tissue({ color: 0x564682, roughness: 0.38, physical: true, clearcoat: 0.42, freq: 0.9, colorVar: 0.1 });
  const nerviMat = tissue({ color: 0xe9d89e, roughness: 0.48, freq: 1.5, colorVar: 0.09, bump: 0.12 });
  const rbcMat = tissue({ color: 0xb51620, roughness: 0.4, physical: true, sheen: 0.5, sheenColor: 0xff7c70, clearcoat: 0.32, clearcoatRoughness: 0.42, freq: 0.35, colorVar: 0.07, cavity: 0.06 });

  const inWedge = (th, half) => {
    let d = ((th - THETA_C) % TAU + TAU) % TAU;
    if (d > Math.PI) d -= TAU;
    return Math.abs(d) < half;
  };

  function makeLayer({ cx, cz = 0, ex = 1, ez = 1, rIn, rOut, half, y0 = Y0, y1Cut, y1Full = Y1, mats, segT = 160, segY = 12 }) {
    const holder = new THREE.Group();
    const t0 = THETA_C + half;
    const cut = new THREE.Mesh(verticalSector({ cx, cz, ex, ez, rIn, rOut, y0, y1: y1Cut, t0, tl: TAU - 2 * half, segT, segY, segR: 1 }), mats);
    const full = new THREE.Mesh(verticalSector({ cx, cz, ex, ez, rIn, rOut, y0, y1: y1Full, t0, tl: TAU, segT: Math.round(segT * 1.15), segY, segR: 1 }), mats);
    full.visible = false;
    holder.add(cut, full);
    swapPairs.push({ cut, full });
    group.add(holder);
    return holder;
  }

  /* ══════════════════════════════════════════════════════════════
     1. ARTERA MUSCULARĂ (stânga, AX = -96)
     ══════════════════════════════════════════════════════════════ */
  const ielIn = (th) => R_A_ENDO + IEL_AMP * Math.sin(th * IEL_WAVES);
  const ielOut = (th) => R_A_ENDO + 1.35 + IEL_AMP * Math.sin(th * IEL_WAVES);
  const eelIn = (th) => R_A_MED + EEL_AMP * Math.sin(th * EEL_WAVES);
  const eelOut = (th) => R_A_MED + 1.15 + EEL_AMP * Math.sin(th * EEL_WAVES);

  const artEndo = makeLayer({ cx: AX, rIn: R_A_LUM, rOut: ielIn, half: 0.66, y1Cut: Y1, mats: [endoCutMat, endoSurfMat, endoCutMat, endoCutMat], segT: 260, segY: 8 });
  const artIel = makeLayer({ cx: AX, rIn: ielIn, rOut: ielOut, half: 0.77, y1Cut: Y1 - 8, mats: [ielMat, ielMat, ielMat, ielMat], segT: 320, segY: 8 });
  const artMedia = makeLayer({ cx: AX, rIn: ielOut, rOut: eelIn, half: 0.90, y1Cut: Y1 - 19, mats: [medOuterMat, medOuterMat, medCapMat, medWedgeMat], segT: 300, segY: 8 });
  const artEel = makeLayer({ cx: AX, rIn: eelIn, rOut: eelOut, half: 1.03, y1Cut: Y1 - 30, mats: [eelMat, eelMat, eelMat, eelMat], segT: 220, segY: 8 });
  const artAdvLayer = makeLayer({ cx: AX, rIn: eelOut, rOut: R_A_ADV, half: 1.16, y1Cut: Y1 - 40, mats: [advOuterMat, advCutMat, advCutMat, advCutMat], segT: 160, segY: 8 });

  // Nuclei endoteliali arterial alungiți în axul fluxului (Y)
  const nucGeo = icosphere(2, 1);
  const artNucItems = [];
  const artT0 = THETA_C + 0.66;
  for (let i = 0; i < 5; i++) {
    for (let j = 0; j < 2; j++) {
      for (const [px, py] of artEndoCells) {
        const arc = (px / 256 + i) * artEndoTu;
        const th = artT0 + arc / R_A_LUM;
        const y = Y0 + (j + py / 256) * artEndoTv;
        if (y < Y0 + 5 || y > Y1 - 5) continue;
        const radial = new THREE.Vector3(-Math.sin(th), 0, -Math.cos(th));
        const tangent = new THREE.Vector3(Math.cos(th), 0, -Math.sin(th));
        const m = new THREE.Matrix4().makeBasis(tangent, new THREE.Vector3(0, 1, 0), radial);
        artNucItems.push({
          position: new THREE.Vector3(AX + R_A_LUM * Math.sin(th), y, R_A_LUM * Math.cos(th)),
          quaternion: new THREE.Quaternion().setFromRotationMatrix(m),
          scale: [1.8, 4.8, 0.72],
          th,
          half: 0.69,
        });
      }
    }
  }
  const artNuclei = instanced(nucGeo, nucMat, artNucItems);
  artEndo.add(artNuclei);

  // Vasa vasorum și nervi vasorum pe adventicea arterială
  const onArtAdv = (y, th, lift) => new THREE.Vector3(AX + (R_A_ADV + lift) * Math.sin(th), y, (R_A_ADV + lift) * Math.cos(th));
  const artVasaA = [], artVasaV = [], artNervi = [];
  for (const [th0, seed] of [[THETA_C + 1.55, 11], [THETA_C - 1.55, 12], [THETA_C + 2.75, 13], [THETA_C - 2.65, 14]]) {
    const rr = rng(seed);
    const ptsA = [], ptsV = [], ptsN = [];
    const ya = Y0 + 0.5, yb = Y1 - 41.5;
    for (let k = 0; k <= 8; k++) {
      const y = ya + (yb - ya) * (k / 8);
      const w = 0.055 * Math.sin(k * 0.95 + seed);
      ptsA.push(onArtAdv(y, th0 + w, 0.55));
      ptsV.push(onArtAdv(y, th0 + 0.065 + w * 0.8, 0.72));
      ptsN.push(onArtAdv(y, th0 - 0.09 - w * 0.7, 0.38));
    }
    artVasaA.push(taperTube(curve(ptsA), { segments: 48, radial: 8, radius: 0.95 }));
    artVasaV.push(taperTube(curve(ptsV), { segments: 48, radial: 8, radius: 1.25 }));
    artNervi.push(taperTube(curve(ptsN), { segments: 48, radial: 6, radius: 0.55 }));
    const ym = rr.range(Y0 + 16, yb - 12);
    artVasaA.push(taperTube(curve([
      onArtAdv(ym, th0, 0.55),
      onArtAdv(ym + 5, th0 + 0.08, 0.1),
      onArtAdv(ym + 10, th0 + 0.15, -0.5),
    ]), { segments: 16, radial: 6, radius: (t) => 0.75 - 0.35 * t }));
  }
  const artAdvGroup = new THREE.Group();
  artAdvGroup.add(
    artAdvLayer,
    new THREE.Mesh(merge(artVasaA), vasaArtMat),
    new THREE.Mesh(merge(artVasaV), vasaVenMat),
    new THREE.Mesh(merge(artNervi), nerviMat),
  );
  group.add(artAdvGroup);

  /* ══════════════════════════════════════════════════════════════
     2. VENA MIJLOCIE CU VALVULĂ BICUSPIDĂ (centru, VX = 20)
     ══════════════════════════════════════════════════════════════ */
  // Dilatație parietală discretă în dreptul sinusurilor valvulare (y ≈ -6 .. +18)
  const sinusGain = (th, y) => 1 + 0.125 * Math.exp(-(((y - 4) / 11.5) ** 2)) * (Math.sin(th) ** 2);
  const vLumR = (th, y) => R_V_LUM * sinusGain(th, y);
  const vIntR = (th, y) => R_V_INT * sinusGain(th, y);
  const vMedR = (th, y) => R_V_MED * (1 + 0.095 * Math.exp(-(((y - 4) / 12) ** 2)) * (Math.sin(th) ** 2));
  const vAdvR = (th, y) => R_V_ADV * (1 + 0.065 * Math.exp(-(((y - 4) / 13) ** 2)) * (Math.sin(th) ** 2));

  const veinIntCutMat = tissue({ color: 0xd09aa8, roughness: 0.66, freq: 1.2, colorVar: 0.08 });
  const veinMedOuterMat = tissue({ color: 0xffffff, map: veinMedSurf, bumpMap: veinMedSurf, bumpScale: 0.9, roughness: 0.6, freq: 0.45, colorVar: 0.06, cavity: 0.08 });
  const veinAdvOuterMat = tissue({ color: 0xf4e4dc, map: advSurf, bumpMap: advSurf, bumpScale: 1.5, roughness: 0.78, freq: 0.26, colorVar: 0.08, cavity: 0.15 });

  const veinIntima = makeLayer({ cx: VX, ex: V_EX, ez: V_EZ, rIn: vLumR, rOut: vIntR, half: 0.58, y1Cut: Y1, mats: [veinIntCutMat, endoSurfMat, veinIntCutMat, veinIntCutMat], segT: 180, segY: 22 });
  const veinMedia = makeLayer({ cx: VX, ex: V_EX, ez: V_EZ, rIn: vIntR, rOut: vMedR, half: 0.74, y1Cut: Y1 - 15, mats: [veinMedOuterMat, veinMedOuterMat, medCapMat, medWedgeMat], segT: 180, segY: 22 });
  const veinAdvLayer = makeLayer({ cx: VX, ex: V_EX, ez: V_EZ, rIn: vMedR, rOut: vAdvR, half: 0.92, y1Cut: Y1 - 31, mats: [veinAdvOuterMat, advCutMat, advCutMat, advCutMat], segT: 160, segY: 20 });

  // Nuclei endoteliali venoși
  const veinNucItems = [];
  for (let row = 0; row < 11; row++) {
    for (let col = 0; col < 14; col++) {
      const th = (col + (row % 2) * 0.5) / 14 * TAU;
      const y = Y0 + 6 + (row / 10) * (Y1 - Y0 - 12) + r.range(-2, 2);
      const rad = vLumR(th, y);
      const nx = V_EZ * Math.sin(th), nz = V_EX * Math.cos(th);
      const radial = new THREE.Vector3(-nx, 0, -nz).normalize();
      const tangent = new THREE.Vector3(nz, 0, -nx).normalize();
      const m = new THREE.Matrix4().makeBasis(tangent, new THREE.Vector3(0, 1, 0), radial);
      veinNucItems.push({
        position: new THREE.Vector3(VX + rad * V_EX * Math.sin(th), y, rad * V_EZ * Math.cos(th)),
        quaternion: new THREE.Quaternion().setFromRotationMatrix(m),
        scale: [2.0, 4.4, 0.65],
        th,
        half: 0.61,
      });
    }
  }
  const veinNuclei = instanced(nucGeo, nucMat, veinNucItems);
  veinIntima.add(veinNuclei);

  // Vasa vasorum abundente pe adventicea venoasă
  const onVeinAdv = (y, th, lift) => {
    const rad = vAdvR(th, y) + lift;
    return new THREE.Vector3(VX + rad * V_EX * Math.sin(th), y, rad * V_EZ * Math.cos(th));
  };
  const veinVasaA = [], veinVasaV = [];
  for (const [th0, seed] of [[THETA_C + 1.35, 21], [THETA_C - 1.35, 22], [THETA_C + 2.55, 23], [THETA_C - 2.45, 24]]) {
    const ptsA = [], ptsV = [];
    const ya = Y0 + 0.5, yb = Y1 - 32.5;
    for (let k = 0; k <= 9; k++) {
      const y = ya + (yb - ya) * (k / 9);
      const w = 0.06 * Math.sin(k * 0.9 + seed);
      ptsA.push(onVeinAdv(y, th0 + w, 0.5));
      ptsV.push(onVeinAdv(y, th0 + 0.075 + w * 0.8, 0.72));
    }
    veinVasaA.push(taperTube(curve(ptsA), { segments: 48, radial: 8, radius: 0.9 }));
    veinVasaV.push(taperTube(curve(ptsV), { segments: 48, radial: 8, radius: 1.35 }));
  }
  const veinAdvGroup = new THREE.Group();
  veinAdvGroup.add(
    veinAdvLayer,
    new THREE.Mesh(merge(veinVasaA), vasaArtMat),
    new THREE.Mesh(merge(veinVasaV), vasaVenMat),
  );
  group.add(veinAdvGroup);

  // Valvulă venoasă bicuspidă: două cuspe semilunare (stânga s = -1, dreapta s = +1) cu marginea liberă în sus (+Y)
  function buildValveGeometry(open) {
    const geoms = [];
    const thick = 0.95;
    for (const s of [-1, 1]) {
      // Când secțiunea e deschisă, tăiem partea anterioară a cuspei exact lângă deschiderea intimei ca să se vadă profilul în V și buzunarul semilunar
      const uMin = open ? (s > 0 ? 0.21 : 0.02) : 0.02;
      const uMax = open ? (s > 0 ? 0.98 : 0.79) : 0.98;
      const thOf = (u) => {
        const phi = (uMin + u * (uMax - uMin)) * Math.PI; // 0 = +Z (anterior), π = -Z (posterior)
        return THETA_C + s * phi;
      };
      const evalMid = (u, v, out, offset = 0) => {
        const phi = (uMin + u * (uMax - uMin)) * Math.PI;
        const sinP = Math.sin(phi); // 1 în mijlocul buzunarului lateral, 0 spre comisuri
        const th = thOf(u);
        const yAttach = Y_VALVE + 17.5 * (1 - sinP);
        const yFree = Y_VALVE + 21.5 - 2.2 * sinP;
        const y = yAttach + (yFree - yAttach) * Math.pow(v, 0.86) - 2.4 * v * (1 - v) * sinP;
        const rWall = vLumR(th, y) + 0.35;
        const xWall = VX + rWall * V_EX * Math.sin(th);
        const zWall = rWall * V_EZ * Math.cos(th);
        // La marginea liberă (v = 1) rămâne o fantă eliptică centrală prin care urcă eritrocitele
        const xFree = VX + s * (2.6 + 2.2 * sinP) * Math.cos(THETA_C) + Math.sin(THETA_C) * zWall * 0.05;
        const zFree = zWall * (0.86 - 0.12 * sinP);
        const blend = Math.pow(v, 0.72);
        const mx = xWall + (xFree - xWall) * blend;
        const mz = zWall + (zFree - zWall) * blend;
        // Normală aproximativă spre lumen vs spre sinus pentru grosimea cuspei
        const nx = -s * 0.78;
        const ny = 0.58;
        const taper = thick * (1.15 - 0.45 * v);
        out.set(mx + nx * offset * taper, y + ny * offset * taper, mz);
      };
      const nu = 44, nv = 18;
      const flipSide = s < 0;
      geoms.push(gridSurface(nu, nv, (u, v, p) => evalMid(u, v, p, 0.5), { flip: !flipSide }));
      geoms.push(gridSurface(nu, nv, (u, v, p) => evalMid(u, v, p, -0.5), { flip: flipSide }));
      // Marginea liberă rotunjită (margo liber)
      geoms.push(gridSurface(nu, 3, (u, w, p) => {
        const a = new THREE.Vector3(), b = new THREE.Vector3();
        evalMid(u, 1, a, -0.5);
        evalMid(u, 1, b, 0.5);
        p.lerpVectors(a, b, w);
        p.y += Math.sin(w * Math.PI) * 0.38;
      }, { flip: !flipSide }));
      // Fața de secțiune anterioară a cuspei când secțiunea este deschisă
      if (open) {
        const uCut = s > 0 ? 0 : 1;
        geoms.push(gridSurface(nv, 2, (v, w, p) => {
          const a = new THREE.Vector3(), b = new THREE.Vector3();
          evalMid(uCut, v, a, -0.5);
          evalMid(uCut, v, b, 0.5);
          p.lerpVectors(a, b, w);
        }, { flip: s > 0 }));
      }
    }
    return merge(geoms);
  }

  const valveMat = tissue({
    color: 0xf2dada, roughness: 0.32, physical: true, sheen: 0.55, sheenColor: 0xfff2ee,
    clearcoat: 0.5, clearcoatRoughness: 0.25, side: THREE.DoubleSide, freq: 0.7, colorVar: 0.06, cavity: 0.08,
  });
  const valveGroup = new THREE.Group();
  const valveCut = new THREE.Mesh(buildValveGeometry(true), valveMat);
  const valveFull = new THREE.Mesh(buildValveGeometry(false), valveMat);
  valveFull.visible = false;
  valveGroup.add(valveCut, valveFull);
  swapPairs.push({ cut: valveCut, full: valveFull });
  group.add(valveGroup);

  // Eritrocite în lumenul venos: flux ascendent printre cuspe + câteva hematii în sinusurile valvulare
  const rbcVeinGeo = erythrocyteGeometry(3.8, 24, 10);
  const veinRbcItems = [];
  // jet central prin orificiul valvular și deasupra/dedesubtul valvulei
  for (let i = 0; i < 68; i++) {
    const y = r.range(Y0 + 6, Y1 - 6);
    const inValveBand = y > Y_VALVE - 2 && y < Y_VALVE + 22;
    const maxX = inValveBand ? 2.4 + 0.15 * Math.abs(y - (Y_VALVE + 14)) : 24;
    const maxZ = inValveBand ? 14 : 18;
    const dx = r.range(-maxX, maxX);
    const dz = r.range(-maxZ, maxZ);
    if ((dx / 28) ** 2 + (dz / 20) ** 2 > 0.82) continue;
    veinRbcItems.push({
      position: new THREE.Vector3(VX + dx, y, dz),
      quaternion: randomQuat(r),
      scale: r.range(0.92, 1.06),
      color: new THREE.Color(0xffffff).multiplyScalar(r.range(0.88, 1.06)),
    });
  }
  // hematii cantonate fiziologic în cele două buzunare (sinusuri) valvulare
  for (const s of [-1, 1]) {
    for (let k = 0; k < 7; k++) {
      const phi = r.range(0.95, 2.15);
      const th = THETA_C + s * phi;
      const y = Y_VALVE + r.range(5.5, 16.5);
      const rad = r.range(18, 25);
      veinRbcItems.push({
        position: new THREE.Vector3(VX + rad * V_EX * Math.sin(th), y, rad * V_EZ * Math.cos(th)),
        quaternion: randomQuat(r),
        scale: r.range(0.94, 1.04),
        color: new THREE.Color(0xffffff).multiplyScalar(r.range(0.86, 1.0)),
      });
    }
  }
  const veinRbc = instanced(rbcVeinGeo, rbcMat, veinRbcItems, { color: true });
  group.add(veinRbc);

  /* ══════════════════════════════════════════════════════════════
     3. CAPILARUL SANGUIN ȘI PERICITUL (dreapta, CX = 116)
     ══════════════════════════════════════════════════════════════ */
  const capEndoSurfMat = tissue({
    color: 0xf0d6d2, map: capEndoMap, bumpMap: capEndoMap, bumpScale: 0.35,
    roughness: 0.36, physical: true, clearcoat: 0.45, clearcoatRoughness: 0.3, freq: 0.65, colorVar: 0.06, cavity: 0.08,
  });
  const capEndoCutMat = tissue({ color: 0xd89ea6, roughness: 0.64, freq: 1.4, colorVar: 0.09 });
  const capEndo = makeLayer({
    cx: CX, rIn: R_C_LUM, rOut: R_C_ENDO, half: 0.72, y0: YC0, y1Cut: YC1, y1Full: YC1,
    mats: [capEndoSurfMat, capEndoSurfMat, capEndoCutMat, capEndoCutMat], segT: 140, segY: 14,
  });

  // Nuclei endoteliali capilari curbați după circumferința mică a lumenului
  const capNucGeoms = [];
  const capNucSpecs = [[-38, 2.25], [-16, -2.1], [8, 2.6], [31, -1.65], [46, 1.85]];
  for (const [yn, thn] of capNucSpecs) {
    const g = gridSurface(18, 12, (u, v, p) => {
      const a = (u - 0.5) * 0.92;
      const b = (v - 0.5) * 11.5;
      const dome = Math.cos(a / 0.46 * Math.PI * 0.5) * Math.cos(b / 5.75 * Math.PI * 0.5);
      const rad = (R_C_LUM + R_C_ENDO) * 0.5 - 0.85 * Math.max(0, dome);
      const th = thn + a;
      p.set(CX + rad * Math.sin(th), yn + b, rad * Math.cos(th));
    }, { flip: true });
    const gOut = gridSurface(18, 12, (u, v, p) => {
      const a = (u - 0.5) * 0.92;
      const b = (v - 0.5) * 11.5;
      const dome = Math.cos(a / 0.46 * Math.PI * 0.5) * Math.cos(b / 5.75 * Math.PI * 0.5);
      const rad = (R_C_LUM + R_C_ENDO) * 0.5 + 0.55 * Math.max(0, dome);
      const th = thn + a;
      p.set(CX + rad * Math.sin(th), yn + b, rad * Math.cos(th));
    }, { flip: false });
    capNucGeoms.push(g, gOut);
  }
  const capNucMesh = new THREE.Mesh(merge(capNucGeoms), nucMat);
  capEndo.add(capNucMesh);

  // Membrană bazală capilară translucidă (Lamina basalis), decupată în treaptă
  const bmMat = tissue({
    color: 0xdce4f2, roughness: 0.28, physical: true, sheen: 0.4, sheenColor: 0xffffff,
    fresnel: [0.22, 0.72], fresnelPower: 1.9, freq: 0.9, colorVar: 0.05, cavity: 0,
  });
  const bmCutMat = tissue({ color: 0xc9d4ea, roughness: 0.45, transparent: true, opacity: 0.58, depthWrite: false, freq: 1.2, colorVar: 0.05 });
  const capBasal = makeLayer({
    cx: CX, rIn: R_C_ENDO + 0.05, rOut: R_C_BM, half: 0.96, y0: YC0, y1Cut: YC1 - 15, y1Full: YC1 - 2,
    mats: [bmMat, bmMat, bmCutMat, bmCutMat], segT: 120, segY: 10,
  });
  capBasal.renderOrder = 2;

  // Pericit (Pericytus): corp celular cu nucleu + prelungiri primare longitudinale + gheare secundare circumferențiale
  const periGeoms = [];
  const periSomaTh = THETA_C - 1.38;
  const periSomaY = 4;
  const onCap = (y, th, lift = 0.35) => new THREE.Vector3(CX + (R_C_BM + lift) * Math.sin(th), y, (R_C_BM + lift) * Math.cos(th));

  // Corp celular mulat pe peretele capilar
  const somaPatch = gridSurface(28, 24, (u, v, p) => {
    const a = (u - 0.5) * 1.15;
    const b = (v - 0.5) * 21;
    const env = Math.max(0, 1 - (a / 0.575) ** 2 - (b / 10.5) ** 2);
    const bulge = 3.9 * Math.pow(env, 0.75);
    const th = periSomaTh + a;
    const rad = R_C_BM + 0.15 + bulge;
    p.set(CX + rad * Math.sin(th), periSomaY + b, rad * Math.cos(th));
  }, { flip: false });
  const somaUnder = gridSurface(28, 24, (u, v, p) => {
    const a = (u - 0.5) * 1.15;
    const b = (v - 0.5) * 21;
    const th = periSomaTh + a;
    const rad = R_C_BM + 0.12;
    p.set(CX + rad * Math.sin(th), periSomaY + b, rad * Math.cos(th));
  }, { flip: true });
  periGeoms.push(somaPatch, somaUnder);

  // Prelungire primară superioară și inferioară
  const primUp = [], primDown = [];
  for (let k = 0; k <= 10; k++) {
    const t = k / 10;
    primUp.push(onCap(periSomaY + 6 + t * 44, periSomaTh + 0.14 * Math.sin(t * 3.2), 0.75 - 0.3 * t));
    primDown.push(onCap(periSomaY - 6 - t * 46, periSomaTh - 0.16 * Math.sin(t * 3.0), 0.75 - 0.3 * t));
  }
  periGeoms.push(taperTube(curve(primUp), { segments: 44, radial: 10, radius: (t) => 1.85 * (1 - 0.58 * t) }));
  periGeoms.push(taperTube(curve(primDown), { segments: 44, radial: 10, radius: (t) => 1.85 * (1 - 0.58 * t) }));

  // O a doua prelungire longitudinală pe versantul opus (dreapta-spate)
  const primOpp = [];
  const oppTh = THETA_C + 1.62;
  for (let k = 0; k <= 10; k++) {
    const t = k / 10;
    primOpp.push(onCap(-44 + t * 76, oppTh + 0.12 * Math.cos(t * 3.5), 0.55));
  }
  periGeoms.push(taperTube(curve(primOpp), { segments: 44, radial: 8, radius: (t) => 1.15 * (1 - 0.35 * Math.abs(t - 0.5)) }));

  // Gheare secundare circumferențiale care îmbrățișează tubul endotelial
  const clawY = [-44, -35, -26, -17, -8, 0, 9, 18, 27, 36, 45];
  clawY.forEach((yc, idx) => {
    for (const dir of [-1, 1]) {
      const span = dir > 0 ? r.range(0.62, 0.88) : r.range(0.85, 1.35);
      // Nu intrăm în deschiderea secțiunii frontale (THETA_C ± 0.76)
      const pts = [];
      const steps = 10;
      for (let s = 0; s <= steps; s++) {
        const f = s / steps;
        const th = periSomaTh + dir * span * f;
        if (inWedge(th, 0.80)) break;
        const yOff = yc + Math.sin(f * Math.PI) * (idx % 2 ? 1.6 : -1.6);
        pts.push(onCap(yOff, th, 0.48 - 0.18 * f));
      }
      if (pts.length >= 4) {
        periGeoms.push(taperTube(curve(pts), { segments: 20, radial: 8, radius: (t) => 0.95 * (1 - 0.62 * t) + 0.14 * Math.sin(t * Math.PI * 3) * (t > 0.7 ? 1 : 0) }));
      }
    }
    // Gheare scurte de pe ramura opusă spre versantul drept-frontal (până la marginea secțiunii)
    if (idx % 2 === 0 && yc < YC1 - 16) {
      const ptsR = [];
      for (let s = 0; s <= 8; s++) {
        const f = s / 8;
        const th = oppTh - f * 0.64;
        if (inWedge(th, 0.80)) break;
        ptsR.push(onCap(yc + 2 + f * 1.4, th, 0.45 - 0.14 * f));
      }
      if (ptsR.length >= 4) {
        periGeoms.push(taperTube(curve(ptsR), { segments: 16, radial: 7, radius: (t) => 0.78 * (1 - 0.55 * t) }));
      }
    }
  });

  const periCytoMat = tissue({
    color: 0xe6b679, roughness: 0.44, physical: true, sheen: 0.45, sheenColor: 0xffe8c8,
    clearcoat: 0.28, freq: 0.8, colorVar: 0.09, cavity: 0.16, bump: 0.12, bumpFreq: 1.8,
  });
  const periNucGeo = placed(blob({ radius: 1, scale: [1.55, 4.4, 2.2], amp: 0.06, freq: 1.8, seed: 31, detail: 3 }), {
    position: [CX + (R_C_BM + 2.35) * Math.sin(periSomaTh), periSomaY, (R_C_BM + 2.35) * Math.cos(periSomaTh)],
    rotation: [0, periSomaTh, 0],
  });
  const periNucMat = tissue({ color: 0x6f4b86, roughness: 0.42, physical: true, clearcoat: 0.35, freq: 1.4, colorVar: 0.08 });
  const pericyteGroup = new THREE.Group();
  pericyteGroup.add(new THREE.Mesh(merge(periGeoms), periCytoMat), new THREE.Mesh(periNucGeo, periNucMat));
  group.add(pericyteGroup);

  // Eritrocite în șir indian („în parașută”), deformate elastic în lumenul capilar îngust
  const capRbcGeoms = [];
  const capRbcY = [-41, -21, -1, 19, 39];
  capRbcY.forEach((yc, idx) => {
    const g = deform(erythrocyteGeometry(9.8, 30, 12), (p) => {
      // erythrocyteGeometry stă în planul XZ cu axa Y; o îndoim în cupolă/parașută orientată în sus (+Y)
      const radFrac = Math.min(1, Math.hypot(p.x, p.z) / 9.8);
      p.x *= 0.94;
      p.z *= 0.94;
      p.y = p.y * 1.18 + 4.4 * (1 - radFrac * radFrac) - 1.8 * (radFrac ** 3);
      // ușoară asimetrie naturală de alunecare hidrodinamică („slipper”)
      p.x += 0.55 * Math.sin(idx * 1.9) * radFrac;
    });
    capRbcGeoms.push(placed(g, {
      position: [CX, yc, 0],
      rotation: [0.08 * Math.cos(idx * 1.4), idx * 0.85, 0.09 * Math.sin(idx * 1.7)],
    }));
  });
  const capRbc = new THREE.Mesh(merge(capRbcGeoms), rbcMat);
  group.add(capRbc);

  /* ── Comutator secțiune deschisă / închisă ─────────────────── */
  const syncNuclei = (mesh, items, open) => {
    const mtx = new THREE.Matrix4();
    const sc = new THREE.Vector3();
    items.forEach((it, i) => {
      const hidden = open && inWedge(it.th, it.half);
      sc.set(...(hidden ? [0, 0, 0] : it.scale));
      mtx.compose(it.position, it.quaternion, sc);
      mesh.setMatrixAt(i, mtx);
    });
    mesh.instanceMatrix.needsUpdate = true;
  };

  const cutaway = {
    label: 'Secțiune deschisă',
    initial: true,
    set(open) {
      for (const pair of swapPairs) {
        pair.cut.visible = open;
        pair.full.visible = !open;
      }
      syncNuclei(artNuclei, artNucItems, open);
      syncNuclei(veinNuclei, veinNucItems, open);
    },
  };
  cutaway.set(true);

  /* ── Catalog de părți (14 structuri grupate pe cele trei vase) ── */
  const GA = 'Artera musculară';
  const GV = 'Vena mijlocie';
  const GC = 'Capilarul';

  const parts = [
    part(
      'endoteliu-arterial',
      'Endoteliu și strat subendotelial arterial',
      'Endothelium et stratum subendotheliale',
      'Epiteliu pavimentos simplu cu celule fusiforme alungite în axul curentului sanguin și nuclei care bombează discret în lumen, sprijinit pe un strat subendotelial conjunctiv fin. Formează o suprafață antitrombotică netedă și reglează tonusul musculaturii parietale prin eliberare de oxid nitric și endotelină.',
      artEndo,
      { group: GA, color: '#ebd0cd' },
    ),
    part(
      'lei-arteriala',
      'Limitanta elastică internă',
      'Membrana elastica interna',
      'Lamă groasă, continuă și fenestrată de elastină care desparte tunica intimă de tunica medie în arterele musculare. Pe secțiune transversală are contur festonat caracteristic din cauza tonusului musculaturii netede, iar ferestrele ei permit difuziunea nutrienților din lumen spre straturile profunde.',
      artIel,
      { group: GA, color: '#f3e3ba' },
    ),
    part(
      'medie-arteriala',
      'Tunica medie arterială',
      'Tunica media arteriae',
      'Tunica dominantă a arterei musculare, alcătuită din numeroase straturi concentrice de celule musculare netede dispuse helicoidal-circular, printre care se interpun fibre elastice și colagen de tip III. Contracția sa menține lumenul rotund patent și reglează activ rezistența vasculară periferică și debitul local.',
      artMedia,
      { group: GA, color: '#b5525b' },
    ),
    part(
      'lee-arteriala',
      'Limitanta elastică externă',
      'Membrana elastica externa',
      'Lamă de elastină mai subțire și mai discontinuă decât cea internă, așezată la granița dintre tunica medie și adventice. Este bine individualizată în arterele musculare mijlocii și mari, unde preia și amortizează distensia sistolică a mediei.',
      artEel,
      { group: GA, color: '#eedbb2' },
    ),
    part(
      'adventice-arteriala',
      'Tunica adventice arterială și vasa vasorum',
      'Tunica adventitia et vasa vasorum',
      'Înveliș conjunctiv extern cu fascicule ondulate de colagen orientate longitudinal, fibre elastice și fibroblaste, mai subțire decât tunica medie. Conține microvase nutritive (vasa vasorum) și fibre nervoase simpatice nemielinizate (nervi vasorum) care eliberează noradrenalină pentru vasoconstricție.',
      artAdvGroup,
      { group: GA, color: '#cca392' },
    ),
    part(
      'intima-venoasa',
      'Tunica intimă venoasă',
      'Tunica intima venae',
      'Strat intern subțire format din endoteliu pavimentos continuu și o lamă subendotelială conjunctivă foarte fină. Spre deosebire de artera omonimă, nu prezintă o limitantă elastică internă continuă și festonată, ci doar fibre elastice rare.',
      veinIntima,
      { group: GV, color: '#e4c4c8' },
    ),
    part(
      'valvula-venoasa',
      'Valvulă venoasă bicuspidă',
      'Valvula venosa',
      'Pereche de pliuri semilunare ale tunicii intime, cu ax conjunctivo-elastic subțire tapetat pe ambele fețe de endoteliu și marginea liberă îndreptată în sensul fluxului sanguin (spre inimă). La tendința de reflux, sângele umple buzunarele laterale (sinusurile valvulare) și apropie cuspele, împiedicând curgerea retrogradă.',
      valveGroup,
      { group: GV, color: '#f2dada' },
    ),
    part(
      'medie-venoasa',
      'Tunica medie venoasă',
      'Tunica media venae',
      'Strat muscular mult mai subțire decât cel arterial, alcătuit din doar câteva rânduri de celule musculare netede circulare separate de fascicule bogate de colagen. Această medie redusă explică complianța mare a venelor și lumenul lor mai larg, ușor aplatizat pe preparatele histologice.',
      veinMedia,
      { group: GV, color: '#a85866' },
    ),
    part(
      'adventice-venoasa',
      'Tunica adventice venoasă',
      'Tunica adventitia venae',
      'Cea mai bine reprezentată tunică a venei mijlocii, considerabil mai groasă decât media, formată din colagen longitudinal, rețele elastice și numeroase vasa vasorum, necesare deoarece sângele venos este sărac în oxigen. Ancorează vasul în țesutul perivascular și limitează supradistensia la presiune ortostatică.',
      veinAdvGroup,
      { group: GV, color: '#dfc6ba' },
    ),
    part(
      'sange-venos',
      'Eritrocite în lumenul venos',
      'Erythrocyti in lumine venae',
      'Hematii surprinse în trecere printre cuspele deschise ale valvulei și în dreptul sinusurilor valvulare, unde curentul încetinește fiziologic. Sistemul venos funcționează ca rezervor de capacitanță, adăpostind circa două treimi din volumul sanguin total la presiune joasă.',
      veinRbc,
      { group: GV, color: '#b51620' },
    ),
    part(
      'endoteliu-capilar',
      'Endoteliu capilar',
      'Endothelium vasis capillaris',
      'Perete redus la un singur strat de celule endoteliale pavimentoase curbate în jurul lumenului îngust (6–8 µm), unite prin joncțiuni strânse și fante intercelulare. Absența tunicii medii și a adventicei reduce bariera de difuziune sub 0,5 µm, optimizând schimburile gazoase și metabolice.',
      capEndo,
      { group: GC, color: '#efd4d0' },
    ),
    part(
      'membrana-bazala-capilara',
      'Membrană bazală capilară',
      'Lamina basalis',
      'Lamă extracelulară continuă și subțire de colagen de tip IV, laminină și proteoglicani care învelește endoteliul capilar și se dedublează spre exterior pentru a îngloba pericitele. Oferă suport mecanic tubului endotelial și acționează ca filtru molecular selectiv.',
      capBasal,
      { group: GC, color: '#dce4f2' },
    ),
    part(
      'pericit',
      'Pericit (celulă Rouget)',
      'Pericytus',
      'Celulă mezenchimală ramificată cuprinsă în dedublarea membranei bazale, cu corp celular nucleat și prelungiri primare longitudinale din care se desprind gheare secundare circumferențiale. Conține filamente de actină și miozină prin care modulează fin calibrul capilar, stabilizează endoteliul și participă la angiogeneză.',
      pericyteGroup,
      { group: GC, color: '#e6b679' },
    ),
    part(
      'eritrocite-capilar',
      'Eritrocite în șir indian',
      'Erythrocyti in vase capillari',
      'Hematii de ~7,5 µm nevoite să avanseze una câte una și să se deformeze reversibil în formă de cupolă („parașută”) pentru a străbate lumenul capilar îngust. Apropierea strânsă de membrana endotelială și agitarea filmului plasmatic accelerează schimbul de O₂ și CO₂.',
      capRbc,
      { group: GC, color: '#c41c26' },
    ),
  ];

  return {
    group,
    parts,
    cutaway,
    scale: 'scări diferite, schematic · arteră/venă ≈ 1 mm, capilar ≈ 8 µm',
    minDistance: 18,
    views: [
      { label: 'Ansamblu', position: [16, 152, 438], target: [-2, -2, 0] },
      { label: 'Arteră și venă', position: [-34, 138, 252], target: [-38, 8, 0] },
      { label: 'Valvula venoasă', position: [34, 30, 140], target: [20, 4, 0] },
      { label: 'Capilar și pericit', position: [140, 26, 132], target: [116, 0, 2] },
    ],
    labels: [
      { text: 'Arteră musculară', sub: '≈ 1 mm', position: [AX, Y1 + 7, 0], views: [0] },
      { text: 'Venă mijlocie', sub: '≈ 1,2 mm', position: [VX, Y1 + 7, 0], views: [0] },
      { text: 'Capilar și pericit', sub: '≈ 8 µm (mărit)', position: [CX, YC1 + 7, 0], views: [0] },
    ],
  };
}
