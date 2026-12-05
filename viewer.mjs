import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/orbit-controls.js';
import { categories, geometryBounds, sectionContours } from './atlas-data.mjs';
import { SliceView } from './slice.mjs';
import { AXIAL_KINDS, KIND, fibreField, lightingChunk, materialFor, principalAxis, shadingChunk } from './materials.mjs';

const AXES = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
const views = {
  front: new THREE.Vector3(0, 0, 1),
  back: new THREE.Vector3(0, 0, -1),
  left: new THREE.Vector3(1, 0, 0),
  right: new THREE.Vector3(-1, 0, 0),
};
const PALETTE_WIDTH = 256;
const PICK_SIZE = 7;
const ACCENT = new THREE.Color('#ffc46b');
const AO_VERSION = 'ao-13';

// quality presets: detail = procedural micro-structure, ratio = max device pixel ratio
const QUALITY = {
  low: { detail: 0, maxRatio: 1, ao: .75 },
  medium: { detail: .6, maxRatio: 1.5, ao: .9 },
  high: { detail: 1, maxRatio: 2, ao: 1 },
};

const vertexShader = /* glsl */ `
  in float anatomyKey;
  in vec2 occlusion;
  uniform bool hasAO;
  flat out int vKey;
  out vec3 vPosition;
  out vec3 vView;
  out vec3 vNormal;
  out vec2 vAO;
  void main() {
    vKey = int(anatomyKey + 0.5);
    vPosition = position;
    vNormal = normalMatrix * normal;
    vAO = hasAO ? occlusion : vec2(1.0);
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    vView = viewPosition.xyz;
    gl_Position = projectionMatrix * viewPosition;
  }
`;
const fragmentCommon = /* glsl */ `
  uniform vec4 cuttingPlane;
  flat in int vKey;
  in vec3 vPosition;
  void clipSurface() {
    if (dot(cuttingPlane.xyz, vPosition) + cuttingPlane.w > 0.0) discard;
  }
`;
const fragmentShade = /* glsl */ `
  ${fragmentCommon}
  uniform sampler2D palette;
  uniform int chosen;
  uniform bool smoothSurface;
  uniform bool muted;
  in vec3 vView;
  in vec3 vNormal;
  in vec2 vAO;
  out vec4 shaded;
  ${shadingChunk}
  ${lightingChunk}
  void main() {
    clipSurface();
    ivec2 cell = ivec2(vKey % 256, vKey / 256);
    vec4 definition = texelFetch(palette, cell, 0);
    vec4 params = texelFetch(materials, ivec2(cell.x * 2, cell.y), 0);
    vec4 axisData = texelFetch(materials, ivec2(cell.x * 2 + 1, cell.y), 0);
    int kind = int(params.r * 255.0 + .5);
    float rough = params.g;
    float spec = params.b * 2.0;
    float strength = params.a;
    float wrap = axisData.a;
    vec3 axis = normalize(axisData.rgb * 2.0 - 1.0 + vec3(0.0, 1e-4, 0.0));

    vec3 faceNormal = normalize(cross(dFdx(vView), dFdy(vView)));
    vec3 n = faceNormal;
    if (smoothSurface && dot(vNormal, vNormal) > 0.001) {
      n = normalize(vNormal);
      if (dot(n, faceNormal) < 0.0) n = -n;
    }
    bool cutInside = false;
    if (cuttingPlane.xyz != vec3(0.0) && smoothSurface && dot(vNormal, vNormal) > 0.001 && dot(normalize(vNormal), faceNormal) < -0.2) cutInside = true;

    vec3 albedo = toLinear(definition.rgb);
    vec4 shape = texelFetch(shapes, ivec2(cell.x * 8, cell.y), 0);
    Surface s;
    if (kind == 2) s = muscle(vPosition, transpose(mat3(viewMatrix)) * n, cell, axis, shape, strength, albedo, rough);
    else s = tissue(kind, vPosition, axis, shape, strength, albedo, rough);
    float bumpScale = kind == 1 ? .00035 : kind == 2 ? 1.0 : kind == 15 ? .00035 : kind == 14 ? .0005 : .0003;
    if (s.height != 0.0) n = bumpNormal(vView, n, s.height * bumpScale);
    vec3 worldN = transpose(mat3(viewMatrix)) * n;

    float ao = isolated ? vAO.x : vAO.y;
    ao = mix(1.0, ao * ao * (3.0 - 2.0 * ao), aoStrength);
    float effAo = kind == 16 ? mix(1.0, ao, .40) : kind == 18 ? mix(1.0, ao, .65) : kind == 2 ? mix(1.0, ao, .64) : ao;

    vec3 sssTint = kind == 1 || kind == 16 ? vec3(1.0, .82, .66) : kind == 7 ? vec3(1.0, .62, .52) : kind == 4 || kind == 5 ? vec3(1.0, .8, .7) : kind == 2 ? vec3(1.0, .5, .36) : vec3(1.0, .4, .3);
    // isolated structures are shown in their natural colour (no amber tint or rim), so surface detail stays readable
    bool isChosen = !isolated && (chosen == vKey || definition.a > .75);
    bool isMember = !isolated && !isChosen && definition.a > .25;
    float lift = isChosen ? 1.10 : isMember ? 1.07 : 1.0;
    vec3 color = shadeSurface(n, worldN, s.albedo * lift, clamp(s.rough, .05, 1.0), spec, wrap, sssTint, effAo, s.cavity);
    if (cutInside) color *= .55;

    float nv = max(n.z, 0.0);
    float fres = pow(1.0 - nv, 2.4);
    if (isChosen) {
      color = mix(color, color * vec3(1.08, 1.0, .86), .5) + accent * (fres * fres * 1.1 + .025);
    } else if (isMember) {
      color += accent * fres * fres * .6;
    } else if (muted) {
      float grey = dot(color, vec3(.2126, .7152, .0722));
      color = mix(color, vec3(grey) * vec3(.92, .97, 1.0), .42) * .78;
    }
    if (hovered == vKey && !isChosen) color += vec3(.55, .78, .95) * (fres * .8 + .07);

    color *= exposure;
    color = toneMode == 1 ? toneACES(color) : toneNeutral(color);
    vec3 outColor = toSRGB(color);
    // tiny ordered dither against banding on dark gradients
    outColor += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255.0;
    shaded = vec4(outColor, 1.0);
  }
`;
const fragmentPick = /* glsl */ `
  ${fragmentCommon}
  out vec4 pick;
  void main() {
    clipSurface();
    int id = vKey + 1;
    pick = vec4(float(id & 255), float((id >> 8) & 255), float((id >> 16) & 255), 255.0) / 255.0;
  }
`;
// inverted-hull outline: the selection is redrawn expanded in screen space and pushed back in
// depth, so only a ring around its visible silhouette survives the depth test.
const outlineVertex = /* glsl */ `
  in float anatomyKey;
  uniform float outlineWidth;
  uniform float depthPush;
  flat out int vKey;
  out vec3 vPosition;
  void main() {
    vKey = int(anatomyKey + 0.5);
    vPosition = position;
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    vec2 d = (normalMatrix * normal).xy;
    float l = length(d);
    if (l > 1e-4) viewPosition.xy += d / l * outlineWidth;
    viewPosition.z -= depthPush;
    gl_Position = projectionMatrix * viewPosition;
  }
`;
const outlineFragment = /* glsl */ `
  ${fragmentCommon}
  uniform vec3 color;
  uniform float opacity;
  out vec4 outColor;
  void main() {
    clipSurface();
    outColor = vec4(color * opacity, opacity);
  }
`;
const fragmentGhost = /* glsl */ `
  ${fragmentCommon}
  uniform sampler2D palette;
  uniform int chosen;
  uniform bool smoothSurface;
  uniform bool shell;
  uniform float shellOpacity;
  in vec3 vView;
  in vec3 vNormal;
  out vec4 shaded;
  ${shadingChunk}
  ${lightingChunk}
  void main() {
    clipSurface();
    ivec2 cell = ivec2(vKey % 256, vKey / 256);
    vec4 definition = texelFetch(palette, cell, 0);
    vec3 faceNormal = normalize(cross(dFdx(vView), dFdy(vView)));
    vec3 n = smoothSurface && dot(vNormal, vNormal) > 0.001 ? normalize(vNormal) : faceNormal;
    if (dot(n, faceNormal) < 0.0) n = -n;
    vec3 worldN = transpose(mat3(viewMatrix)) * n;
    vec3 albedo = toLinear(definition.rgb);
    if (shell) {
      // context around a highlighted structure: only the nearest surface is drawn (depth pre-pass),
      // pale and slightly desaturated, so the solid structure underneath reads through it
      float grey = dot(albedo, vec3(.2126, .7152, .0722));
      albedo = mix(albedo, vec3(grey), .22);
      vec3 c = shadeSurface(n, worldN, albedo, .5, .5, .35, vec3(1.0, .75, .65), 1.0, 1.0);
      float f = pow(1.0 - max(n.z, 0.0), 2.0);
      if (hovered == vKey) c += vec3(.55, .78, .95) * (f * .7 + .08);
      c *= exposure;
      c = toneMode == 1 ? toneACES(c) : toneNeutral(c);
      shaded = vec4(toSRGB(c), clamp(shellOpacity + f * .42, 0.0, .9));
      return;
    }
    bool isChosen = chosen == vKey || definition.a > .75;
    vec3 color = shadeSurface(n, worldN, albedo * (isChosen ? 1.12 : .95), .42, .65, .35, vec3(1.0, .75, .65), 1.0, 1.0);
    float nv = max(n.z, 0.0);
    float fres = pow(1.0 - nv, 2.1);
    if (isChosen) color += accent * (fres * .9 + .05);
    else if (hovered == vKey) color += vec3(.55, .78, .95) * (fres * .7 + .05);
    color *= exposure;
    color = toneMode == 1 ? toneACES(color) : toneNeutral(color);
    float alpha = clamp((isChosen ? .26 : .15) + fres * .36, .14, .56);
    shaded = vec4(toSRGB(color), alpha);
  }
`;
const attachmentVertex = /* glsl */ `
  out vec3 vPosition;
  out vec3 vView;
  void main() {
    vPosition = position;
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    vView = viewPosition.xyz;
    gl_Position = projectionMatrix * viewPosition;
  }
`;
const attachmentFragment = /* glsl */ `
  uniform vec4 cuttingPlane;
  uniform vec3 patchColor;
  in vec3 vPosition;
  in vec3 vView;
  out vec4 outColor;
  void main() {
    if (dot(cuttingPlane.xyz, vPosition) + cuttingPlane.w > 0.0) discard;
    vec3 n = normalize(cross(dFdx(vView), dFdy(vView)));
    float lit = 0.48 + 0.52 * max(dot(n, normalize(vec3(-.45, .6, .66))), 0.0);
    float rim = pow(1.0 - max(abs(n.z), 0.0), 2.0);
    vec3 c = patchColor * lit + patchColor * rim * 0.35;
    outColor = vec4(c, 0.88);
  }
`;

function boxFromBounds(bounds) {
  return new THREE.Box3(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max));
}

const materialCache = new WeakMap();
function cachedMaterial(structure) {
  let material = materialCache.get(structure);
  if (!material) {
    const base = categories[structure.category]?.color || '#c8a8a0';
    material = materialFor(structure, base);
    materialCache.set(structure, material);
  }
  return material;
}

export function colorFor(structure) {
  return cachedMaterial(structure).color;
}

const ease = (t) => (t < .5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export class Viewer {
  constructor(host, catalog, positions, normals, onPick, onView, onContext) {
    this.host = host;
    this.positions = positions;
    this.structures = catalog.structures;
    this.byId = new Map(this.structures.map((entry, index) => [entry.id, { entry, index }]));
    this.box = boxFromBounds(catalog.bounds);
    this.box.getCenter(this.center = new THREE.Vector3());
    this.scale = this.box.getSize(new THREE.Vector3()).length();
    this.distance = this.scale * 2;
    this.baseHeight = this.scale;
    this.visible = [];
    this.clip = { axis: -1, value: 0, sign: 1 };
    this.pointers = new Map();
    this.onView = onView;
    this.onHover = null;
    this.rafId = 0;
    this.sectionDirty = false;
    this.tween = null;
    this.hoveredId = null;
    this.stats = { frames: 0, lastDraw: 0, samples: [], ratio: 1, quality: 'auto' };

    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setClearColor(0x000000, 0);
    this.deviceRatio = window.devicePixelRatio || 1;
    this.qualityName = 'auto';
    this.ratioCeiling = Math.min(this.deviceRatio, QUALITY.high.maxRatio);
    this.stats.ratio = Math.min(this.deviceRatio, 1.5);
    this.renderer.setPixelRatio(this.stats.ratio);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.setAttribute('aria-hidden', 'true');
    host.append(this.renderer.domElement);
    this.slice = new SliceView(host, positions, this.scale * .000002, colorFor, onPick);

    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, this.scale * .001, this.scale * 12);
    this.scene = new THREE.Scene();
    this.pickScene = new THREE.Scene();
    this.pickCamera = new THREE.OrthographicCamera();
    this.pickTarget = new THREE.WebGLRenderTarget(PICK_SIZE, PICK_SIZE, { depthBuffer: true });
    this.pickBuffer = new Uint8Array(PICK_SIZE * PICK_SIZE * 4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(this.center);
    this.controls.enableDamping = false;
    this.controls.minZoom = .24;
    this.controls.maxZoom = 145;
    this.controls.screenSpacePanning = true;
    this.controls.rotateSpeed = .74;
    this.controls.zoomSpeed = .85;
    this.controls.addEventListener('change', () => this.requestDraw());
    this.controls.addEventListener('start', () => { this.tween = null; this.interacting = true; });
    this.controls.addEventListener('end', () => { this.interacting = false; });

    this.cutUniform = { value: new THREE.Vector4() };
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    if (normals) geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3, true));
    geometry.boundingBox = this.box;
    geometry.boundingSphere = this.box.getBoundingSphere(new THREE.Sphere());
    const keys = new Uint16Array(positions.length / 3);
    this.indices = new Uint32Array(keys.length);
    const rows = Math.ceil(this.structures.length / PALETTE_WIDTH);
    const colors = new Uint8Array(PALETTE_WIDTH * rows * 4);
    const materialData = new Uint8Array(PALETTE_WIDTH * 2 * rows * 4);
    // per structure 8 texels: centre + radius | fibre focus, mode | extent, tendon tips | thin direction | 16 tendon samples
    const shapeData = new Float32Array(PALETTE_WIDTH * 8 * rows * 4);
    this.colors = colors;
    this.markedMembers = [];
    // organs split into parts (bladder): one shared pattern frame, so the fibres run on across the cuts
    const organSpan = new Map();
    this.structures.forEach((entry) => {
      if (!entry.count || !entry.sourceOrgan || cachedMaterial(entry).kind !== 15) return;
      const span = organSpan.get(entry.sourceOrgan) || [Infinity, 0];
      organSpan.set(entry.sourceOrgan, [Math.min(span[0], entry.start), Math.max(span[1], entry.start + entry.count)]);
    });
    this.structures.forEach((entry, index) => {
      keys.fill(index, entry.start, entry.start + entry.count);
      const look = cachedMaterial(entry);
      const color = look.color;
      colors[index * 4] = parseInt(color.slice(1, 3), 16);
      colors[index * 4 + 1] = parseInt(color.slice(3, 5), 16);
      colors[index * 4 + 2] = parseInt(color.slice(5, 7), 16);
      if (entry.count > 0) entry.bounds = geometryBounds(positions, entry.start, entry.count);
      const span = look.kind === 15 && entry.count > 0 ? organSpan.get(entry.sourceOrgan) : null;
      const fibre = entry.count > 0 && look.kind === KIND.muscle ? fibreField(positions, entry.start, entry.count, entry) : null;
      const shape = fibre || (entry.count > 0 && AXIAL_KINDS.has(look.kind)
        ? (span ? principalAxis(positions, span[0], span[1] - span[0]) : principalAxis(positions, entry.start, entry.count)) : null);
      const axis = shape ? shape.axis : [0, 1, 0];
      if (shape) shapeData.set([...shape.center, shape.radius], index * 32);
      if (fibre) shapeData.set([...fibre.aux, fibre.mode, ...fibre.ext, ...fibre.thin, fibre.squeeze, ...fibre.profile], index * 32 + 4);
      const m = index * 8;
      materialData[m] = look.kind;
      materialData[m + 1] = Math.round(look.roughness * 255);
      materialData[m + 2] = Math.round(look.specular * 127.5);
      materialData[m + 3] = Math.round(look.pattern * 255);
      materialData[m + 4] = Math.round((axis[0] * .5 + .5) * 255);
      materialData[m + 5] = Math.round((axis[1] * .5 + .5) * 255);
      materialData[m + 6] = Math.round((axis[2] * .5 + .5) * 255);
      materialData[m + 7] = Math.round(look.wrap * 255);
    });
    const palette = new THREE.DataTexture(colors, PALETTE_WIDTH, rows);
    palette.needsUpdate = true;
    const materialTexture = new THREE.DataTexture(materialData, PALETTE_WIDTH * 2, rows);
    materialTexture.needsUpdate = true;
    const shapeTexture = new THREE.DataTexture(shapeData, PALETTE_WIDTH * 8, rows, THREE.RGBAFormat, THREE.FloatType);
    shapeTexture.needsUpdate = true;
    const keyAttribute = new THREE.BufferAttribute(keys, 1);
    geometry.setAttribute('anatomyKey', keyAttribute);
    geometry.setIndex(new THREE.BufferAttribute(this.indices, 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setDrawRange(0, 0);
    this.geometry = geometry;
    this.uniforms = {
      cuttingPlane: this.cutUniform,
      palette: { value: palette },
      materials: { value: materialTexture },
      shapes: { value: shapeTexture },
      chosen: { value: -1 },
      hovered: { value: -1 },
      muted: { value: false },
      isolated: { value: false },
      smoothSurface: { value: Boolean(normals) },
      hasAO: { value: false },
      aoStrength: { value: 1 },
      detail: { value: 1 },
      pixelWorld: { value: .001 },
      accent: { value: new THREE.Vector3(ACCENT.r, ACCENT.g, ACCENT.b) },
      exposure: { value: .86 },
      shell: { value: false },
      shellOpacity: { value: .42 },
      toneMode: { value: 0 },
    };
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader, fragmentShader: fragmentShade, side: THREE.DoubleSide,
      uniforms: this.uniforms, toneMapped: false,
    });
    const pickMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader, fragmentShader: fragmentPick, side: THREE.DoubleSide,
      uniforms: { cuttingPlane: this.cutUniform, hasAO: this.uniforms.hasAO }, toneMapped: false,
    });
    this.mesh = new THREE.Mesh(geometry, this.material);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);
    const pickMesh = new THREE.Mesh(geometry, pickMaterial);
    pickMesh.frustumCulled = false;
    this.pickScene.add(pickMesh);

    // translucent "ghost" pass (shares vertex buffers, own dynamic index, depthWrite off)
    this.ghostIndices = new Uint32Array(keys.length);
    this.ghostGeometry = new THREE.BufferGeometry();
    this.ghostGeometry.setAttribute('position', geometry.getAttribute('position'));
    if (normals) this.ghostGeometry.setAttribute('normal', geometry.getAttribute('normal'));
    this.ghostGeometry.setAttribute('anatomyKey', keyAttribute);
    this.ghostGeometry.setIndex(new THREE.BufferAttribute(this.ghostIndices, 1).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeometry.setDrawRange(0, 0);
    const ghostMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader, fragmentShader: fragmentGhost, side: THREE.FrontSide,
      uniforms: this.uniforms, transparent: true, depthWrite: false, toneMapped: false,
    });
    this.ghostMesh = new THREE.Mesh(this.ghostGeometry, ghostMaterial);
    this.ghostMesh.frustumCulled = false;
    this.ghostMesh.renderOrder = 1;
    this.ghostMesh.visible = false;
    this.scene.add(this.ghostMesh);
    // depth-only pass for the context shell: after it, the colour pass keeps only the nearest ghost surface
    this.ghostDepthMesh = new THREE.Mesh(this.ghostGeometry, new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader, fragmentShader: fragmentPick, side: THREE.FrontSide,
      uniforms: { cuttingPlane: this.cutUniform, hasAO: this.uniforms.hasAO },
      transparent: true, colorWrite: false, depthWrite: true, toneMapped: false,
    }));
    this.ghostDepthMesh.frustumCulled = false;
    this.ghostDepthMesh.renderOrder = 4;
    this.ghostDepthMesh.visible = false;
    this.scene.add(this.ghostDepthMesh);
    this.ghostPickScene = new THREE.Scene();
    const ghostPickMesh = new THREE.Mesh(this.ghostGeometry, pickMaterial);
    ghostPickMesh.frustumCulled = false;
    this.ghostPickScene.add(ghostPickMesh);

    // muscle origin (crimson) and insertion (cobalt) overlays on bone
    this.attachmentPatches = [];
    for (const [hexColor, order] of [['#e8454a', 1.5], ['#3b86f7', 1.6]]) {
      const c = new THREE.Color(hexColor);
      const patchMat = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3, vertexShader: attachmentVertex, fragmentShader: attachmentFragment,
        side: THREE.DoubleSide, transparent: true, depthWrite: false, toneMapped: false,
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
        uniforms: { cuttingPlane: this.cutUniform, patchColor: { value: new THREE.Vector3(c.r, c.g, c.b) } },
      });
      const patchMesh = new THREE.Mesh(new THREE.BufferGeometry(), patchMat);
      patchMesh.frustumCulled = false;
      patchMesh.renderOrder = order;
      patchMesh.visible = false;
      this.attachmentPatches.push(patchMesh);
      this.scene.add(patchMesh);
    }

    // selection outline (shares the big vertex buffers, own small index)
    this.outlineGeometry = new THREE.BufferGeometry();
    this.outlineGeometry.setAttribute('position', geometry.getAttribute('position'));
    if (normals) this.outlineGeometry.setAttribute('normal', geometry.getAttribute('normal'));
    this.outlineGeometry.setAttribute('anatomyKey', keyAttribute);
    this.outlineGeometry.setIndex(new THREE.BufferAttribute(new Uint32Array(3), 1));
    this.outlineGeometry.setDrawRange(0, 0);
    this.outlines = [];
    for (const [width, opacity, order] of [[5.5, .22, 2], [1.9, .95, 3]]) {
      const outlineMaterial = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3, vertexShader: outlineVertex, fragmentShader: outlineFragment, side: THREE.DoubleSide,
        uniforms: {
          cuttingPlane: this.cutUniform,
          outlineWidth: { value: 0 },
          depthPush: { value: 0 },
          color: { value: new THREE.Vector3(1, .80, .48) },
          opacity: { value: opacity },
        },
        transparent: true, depthWrite: false, toneMapped: false,
        blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      });
      const mesh = new THREE.Mesh(this.outlineGeometry, outlineMaterial);
      mesh.frustumCulled = false;
      mesh.renderOrder = order;
      mesh.visible = false;
      mesh.userData.pixels = width;
      this.outlines.push(mesh);
      this.scene.add(mesh);
    }

    this.contours = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: '#ffe5b3', transparent: true, opacity: .92 }));
    this.contours.visible = false;
    this.contours.renderOrder = 4;
    this.scene.add(this.contours);

    const canvas = this.renderer.domElement;
    canvas.addEventListener('contextmenu', (event) => event.preventDefault());
    canvas.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      this.tween = null;
      if (this.pointers.size > 0) for (const pointer of this.pointers.values()) pointer.tapped = false;
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, tapped: this.pointers.size === 0 });
    });
    canvas.addEventListener('pointermove', (event) => {
      const pointer = this.pointers.get(event.pointerId);
      if (pointer && Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) > 6) pointer.tapped = false;
      if (event.pointerType === 'mouse' && !event.buttons) this.scheduleHover(event.clientX, event.clientY);
    });
    canvas.addEventListener('pointerleave', () => { clearTimeout(this.hoverTimer); this.setHover(null, true); });
    canvas.addEventListener('pointercancel', (event) => this.pointers.delete(event.pointerId));
    canvas.addEventListener('pointerup', (event) => {
      const pointer = this.pointers.get(event.pointerId);
      this.pointers.delete(event.pointerId);
      if (pointer?.tapped) onPick(this.pick(event.clientX, event.clientY));
    });
    canvas.addEventListener('webglcontextlost', (event) => { event.preventDefault(); onContext(false); });
    canvas.addEventListener('webglcontextrestored', () => { this.requestDraw(); onContext(true); });

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.resize();
    this.look('front');
    this.loadOcclusion();
    Object.defineProperty(window, '__atlasViewer', { value: this, configurable: true });
  }

  // --- baked ambient occlusion (optional asset, Uint8 [self, context] per vertex) ---
  async loadOcclusion() {
    const vertices = this.positions.length / 3;
    const female = new URLSearchParams(location.search).get('corp') === 'femeie';
    const candidates = female ? ['./assets/female/ao.bin', './assets/ao.bin'] : ['./assets/ao.bin', './assets/female/ao.bin'];
    for (const url of candidates) {
      try {
        const response = await fetch(url + '?v=' + AO_VERSION + '-' + vertices);
        if (!response.ok) continue;
        const buffer = await response.arrayBuffer();
        if (buffer.byteLength !== vertices * 2) continue;
        this.setOcclusion(new Uint8Array(buffer));
        return true;
      } catch { /* optional */ }
    }
    return false;
  }

  /** Install per-vertex AO (Uint8Array, 2 bytes per vertex: self, context). */
  setOcclusion(data) {
    if (!data || data.length !== this.positions.length / 3 * 2) return;
    const attribute = new THREE.BufferAttribute(data, 2, true);
    this.geometry.setAttribute('occlusion', attribute);
    this.ghostGeometry.setAttribute('occlusion', attribute);
    this.uniforms.hasAO.value = true;
    this.requestDraw();
  }

  resize() {
    const width = this.host.clientWidth;
    const height = this.host.clientHeight;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.slice.resize();
    this.camera.left = -this.baseHeight * width / height / 2;
    this.camera.right = -this.camera.left;
    this.camera.top = this.baseHeight / 2;
    this.camera.bottom = -this.camera.top;
    this.camera.updateProjectionMatrix();
    this.requestDraw();
  }

  requestDraw() {
    if (this.rafId) return;
    this.rafId = requestAnimationFrame((now) => {
      this.rafId = 0;
      if (this.tween) this.stepTween(now);
      if (!this.slice.canvas.hidden) {
        if (this.sectionDirty) this.slice.update(this.visible, this.clip, this.sectionBounds);
        this.sectionDirty = false;
      } else {
        if (this.sectionDirty) this.updateContours();
        this.beforeRender();
        this.renderer.render(this.scene, this.camera);
        this.onView(this.camera);
        this.measure(now);
      }
      if (this.tween) this.requestDraw();
    });
  }

  beforeRender() {
    const buffer = this.renderer.getDrawingBufferSize(this.sizeVector ||= new THREE.Vector2());
    const worldHeight = (this.camera.top - this.camera.bottom) / this.camera.zoom;
    const pixelWorld = worldHeight / Math.max(1, buffer.y);
    this.uniforms.pixelWorld.value = pixelWorld;
    const cssPixel = worldHeight / Math.max(1, this.host.clientHeight || buffer.y);
    for (const outline of this.outlines) {
      outline.material.uniforms.outlineWidth.value = outline.userData.pixels * cssPixel;
      outline.material.uniforms.depthPush.value = Math.max(cssPixel * 3, this.scale * .0006);
    }
  }

  // adaptive resolution: watch frame intervals while the view moves continuously
  measure(now) {
    const stats = this.stats;
    stats.frames++;
    const delta = now - stats.lastDraw;
    stats.lastDraw = now;
    if (delta <= 0 || delta > 70) return;
    stats.samples.push(delta);
    if (stats.samples.length < 24) return;
    const sorted = stats.samples.sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1];
    stats.median = median;
    stats.samples = [];
    if (this.qualityName !== 'auto') return;
    const ratio = stats.ratio;
    if (median > 23 && ratio > 1) {
      this.ratioCeiling = Math.max(1, ratio - .25);
      this.setPixelRatio(Math.max(1, ratio - .25));
      if (ratio <= 1.25 && this.uniforms.detail.value > .5) this.uniforms.detail.value = .5;
    } else if (median < 17.6 && ratio < this.ratioCeiling) {
      stats.good = (stats.good || 0) + 1;
      if (stats.good >= 2) { stats.good = 0; this.setPixelRatio(Math.min(this.ratioCeiling, ratio + .25)); }
    }
  }

  setPixelRatio(ratio) {
    if (Math.abs(ratio - this.stats.ratio) < .01) return;
    this.stats.ratio = ratio;
    this.renderer.setPixelRatio(ratio);
    this.resize();
  }

  /** 'auto' (adaptive, default), 'high', 'medium' or 'low'. */
  setQuality(name = 'auto') {
    this.qualityName = name;
    const preset = QUALITY[name] || QUALITY.high;
    this.uniforms.detail.value = preset.detail;
    this.uniforms.aoStrength.value = preset.ao;
    this.ratioCeiling = Math.min(this.deviceRatio, preset.maxRatio);
    this.setPixelRatio(name === 'auto' ? Math.min(this.deviceRatio, 1.5) : this.ratioCeiling);
    this.requestDraw();
  }

  /** Rendering statistics: { frames, median frame interval (ms), ratio, quality }. */
  getStats() {
    return { frames: this.stats.frames, median: this.stats.median ?? null, ratio: this.stats.ratio, quality: this.qualityName, ao: this.uniforms.hasAO.value };
  }

  /** shell: the ghosted rows are context around a highlighted structure (nearest surface only). */
  setVisible(rows, ghostSet = null, shell = false) {
    this.visible = rows;
    this.ghostSet = ghostSet;
    const solidRows = ghostSet?.size ? rows.filter((r) => !ghostSet.has(r.id)) : rows;
    const ghostRows = ghostSet?.size ? rows.filter((r) => ghostSet.has(r.id)) : [];
    // outer layers first: the skin / superficial structures fill the depth buffer early,
    // so the many hidden deep structures are rejected before running the material shader
    const ordered = solidRows.length > 1 ? [...solidRows].sort((a, b) => (a.depth ?? 0) - (b.depth ?? 0)) : solidRows;
    let index = 0;
    for (const entry of ordered) {
      const stop = entry.start + entry.count;
      for (let v = entry.start; v < stop; v++) this.indices[index++] = v;
    }
    const indexBuffer = this.geometry.getIndex();
    indexBuffer.clearUpdateRanges();
    if (index > 0) {
      indexBuffer.addUpdateRange(0, index);
      indexBuffer.needsUpdate = true;
    }
    this.geometry.setDrawRange(0, index);

    // translucent ghosted structures drawn back-to-front (deepest first)
    const ghostOrdered = ghostRows.length > 1 ? [...ghostRows].sort((a, b) => (b.depth ?? 0) - (a.depth ?? 0)) : ghostRows;
    let gIndex = 0;
    for (const entry of ghostOrdered) {
      const stop = entry.start + entry.count;
      for (let v = entry.start; v < stop; v++) this.ghostIndices[gIndex++] = v;
    }
    const ghostBuffer = this.ghostGeometry.getIndex();
    ghostBuffer.clearUpdateRanges();
    if (gIndex > 0) {
      ghostBuffer.addUpdateRange(0, gIndex);
      ghostBuffer.needsUpdate = true;
    }
    this.ghostGeometry.setDrawRange(0, gIndex);
    this.ghostMesh.visible = gIndex > 0;
    this.uniforms.shell.value = shell;
    this.ghostDepthMesh.visible = shell && gIndex > 0;
    // the outline of the highlighted structure (orders 2-3) has to be drawn before the shell hides it
    this.ghostMesh.renderOrder = shell ? 5 : 1;

    this.sectionDirty ||= this.clip.axis >= 0;
    this.updateOutline();
    this.requestDraw();
  }

  setSelection(id, isolated, extraIds = []) {
    const selected = this.byId.get(id);
    const group = selected?.entry.count === 0;
    this.material.uniforms.chosen.value = selected?.index ?? -1;
    this.material.uniforms.muted.value = id !== null && !isolated;
    this.uniforms.isolated.value = Boolean(isolated);
    for (const index of this.markedMembers) this.colors[index * 4 + 3] = 0;
    this.markedMembers = [];
    for (const memberId of selected?.entry.members || []) {
      const member = this.byId.get(memberId);
      if (member) {
        this.colors[member.index * 4 + 3] = group ? 255 : 128;
        this.markedMembers.push(member.index);
      }
    }
    for (const extraId of extraIds) {
      const member = this.byId.get(extraId);
      if (member && member.index !== selected?.index) {
        this.colors[member.index * 4 + 3] = 160;
        this.markedMembers.push(member.index);
      }
    }
    this.material.uniforms.palette.value.needsUpdate = true;
    this.selectedId = selected ? id : null;
    this.extraSelectedIds = extraIds;
    this.updateOutline();
    this.slice.selected = new Set([...(group ? selected.entry.members : [id]), ...extraIds]);
    this.slice.draw();
    this.requestDraw();
  }

  setAttachments(attachments) {
    const arrays = [attachments?.origin || null, attachments?.insertion || null];
    for (let i = 0; i < 2; i++) {
      const mesh = this.attachmentPatches[i];
      mesh.geometry.dispose();
      mesh.geometry = new THREE.BufferGeometry();
      if (arrays[i]?.length) {
        mesh.geometry.setAttribute('position', new THREE.BufferAttribute(arrays[i], 3));
        mesh.visible = true;
      } else {
        mesh.visible = false;
      }
    }
    this.requestDraw();
  }

  updateOutline() {
    const record = this.selectedId ? this.byId.get(this.selectedId) : null;
    let ranges = [];
    if (record && this.geometry.getAttribute('normal')) {
      const visible = new Set(this.visible);
      const parts = record.entry.count > 0 ? [record.entry] : (record.entry.members || []).map((m) => this.byId.get(m)?.entry).filter(Boolean);
      // Ghosted meshes write no depth, so an inverted-hull outline behind them would fill their interior;
      // ghosted selections are highlighted via their translucent Fresnel rim instead.
      // no outline while isolated: the structure is alone on screen and the amber hull hid its surface
      ranges = this.uniforms.isolated.value ? []
        : parts.filter((entry) => entry.count > 0 && visible.has(entry) && !this.ghostSet?.has(entry.id));
    }
    const total = ranges.reduce((sum, entry) => sum + entry.count, 0);
    let index = this.outlineGeometry.getIndex();
    if (total > index.count) {
      index = new THREE.BufferAttribute(new Uint32Array(Math.ceil(total * 1.25)), 1);
      this.outlineGeometry.setIndex(index);
    }
    let cursor = 0;
    for (const entry of ranges) for (let v = entry.start; v < entry.start + entry.count; v++) index.array[cursor++] = v;
    index.needsUpdate = true;
    this.outlineGeometry.setDrawRange(0, cursor);
    for (const outline of this.outlines) outline.visible = cursor > 0;
  }

  /** Highlight a structure under the pointer (null clears). Mouse hover calls this itself. */
  setHover(id, silent = false) {
    const index = id === null || id === undefined ? -1 : this.byId.get(id)?.index ?? -1;
    if (index === this.uniforms.hovered.value) return;
    this.uniforms.hovered.value = index;
    this.hoveredId = index < 0 ? null : id;
    this.renderer.domElement.style.cursor = index < 0 ? '' : 'pointer';
    if (!silent || this.onHover) this.onHover?.(this.hoveredId);
    this.requestDraw();
  }

  scheduleHover(x, y) {
    clearTimeout(this.hoverTimer);
    if (this.pointers.size || this.tween || !this.slice.canvas.hidden) return;
    this.hoverTimer = setTimeout(() => {
      if (this.pointers.size || this.interacting) return;
      this.setHover(this.pick(x, y));
    }, 70);
  }

  setSlice(active) {
    if (active === !this.slice.canvas.hidden) return;
    this.slice.canvas.hidden = !active;
    this.renderer.domElement.hidden = active;
    this.sectionDirty = true;
    this.requestDraw();
  }

  setSection(axis, value, sign, bounds = null) {
    this.sectionBounds = bounds;
    this.clip = { axis, value, sign };
    this.cutUniform.value.set(0, 0, 0, axis < 0 ? 0 : -value * sign);
    if (axis >= 0) this.cutUniform.value.setComponent(axis, sign);
    this.sectionDirty = true;
    this.requestDraw();
  }

  updateContours() {
    this.sectionDirty = false;
    const { axis, value, sign } = this.clip;
    const lengths = axis < 0 ? new Float32Array() : sectionContours(this.positions, this.visible, axis, value);
    this.contours.geometry.dispose();
    this.contours.geometry = new THREE.BufferGeometry();
    this.contours.geometry.setAttribute('position', new THREE.BufferAttribute(lengths, 3));
    this.contours.visible = lengths.length > 0;
    this.contours.position.set(0, 0, 0);
    if (axis >= 0) this.contours.position.setComponent(axis, sign * this.scale * .00005);
  }

  pick(x, y) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const left = Math.round(x - rect.left) - Math.floor(PICK_SIZE / 2);
    const top = Math.round(y - rect.top) - Math.floor(PICK_SIZE / 2);
    this.pickCamera.copy(this.camera);
    this.pickCamera.setViewOffset(rect.width, rect.height, left, top, PICK_SIZE, PICK_SIZE);
    const sampleScene = (targetScene) => {
      this.renderer.setRenderTarget(this.pickTarget);
      this.renderer.render(targetScene, this.pickCamera);
      this.renderer.readRenderTargetPixels(this.pickTarget, 0, 0, PICK_SIZE, PICK_SIZE, this.pickBuffer);
      this.renderer.setRenderTarget(null);
      let best = -1;
      let bestDistance = Infinity;
      for (let row = 0; row < PICK_SIZE; row++) {
        for (let column = 0; column < PICK_SIZE; column++) {
          const i = (row * PICK_SIZE + column) * 4;
          if (!this.pickBuffer[i + 3]) continue;
          const id = this.pickBuffer[i] + this.pickBuffer[i + 1] * 256 + this.pickBuffer[i + 2] * 65536 - 1;
          const distance = (row - 3) ** 2 + (column - 3) ** 2;
          if (id >= 0 && distance < bestDistance) { best = id; bestDistance = distance; }
        }
      }
      return best;
    };
    // Pick solid structures first (click right through ghosted occluders!); fall back to ghosted if empty behind.
    let best = sampleScene(this.pickScene);
    if (best < 0 && this.ghostMesh.visible) best = sampleScene(this.ghostPickScene);
    return this.structures[best]?.id ?? null;
  }

  getDirection() {
    return this.camera.position.clone().sub(this.controls.target).normalize();
  }

  look(name) {
    this.fit(this.box, views[name]);
  }

  align() {
    if (this.clip.axis < 0) return;
    if (this.sectionDirty) this.updateContours();
    const axis = this.clip.axis;
    const direction = AXES[axis].clone().multiplyScalar(this.clip.sign);
    if (axis === 1) direction.z = 0.00001 * this.clip.sign;
    const target = this.contours.visible
      ? new THREE.Box3().setFromBufferAttribute(this.contours.geometry.getAttribute('position'))
      : this.box;
    this.fit(target, direction);
  }

  boundsFor(id) {
    const record = this.byId.get(id);
    if (record.groupBounds) return record.groupBounds;
    const entry = record.entry;
    const box = entry.bounds ? boxFromBounds(entry.bounds) : new THREE.Box3();
    for (const member of entry.members || []) {
      const memberEntry = this.byId.get(member)?.entry;
      if (memberEntry?.bounds) box.union(boxFromBounds(memberEntry.bounds));
    }
    return record.groupBounds = { min: box.min.toArray(), max: box.max.toArray() };
  }

  focus(id, { isolated = this.uniforms.isolated.value } = {}) {
    if (!this.byId.has(id)) return this.fit(this.box);
    const box = boxFromBounds(this.boundsFor(id)).clone();
    if (box.isEmpty()) return;
    // Keep comfortable anatomical context so small structures (phalanges, branches, pelvic parts) never over-zoom.
    const size = box.getSize(new THREE.Vector3());
    const pad = isolated ? .38 : .88;
    box.expandByVector(size.clone().multiplyScalar(pad / 2));
    const minSpan = this.scale * (isolated ? .032 : .105);
    const current = box.getSize(new THREE.Vector3());
    const grow = new THREE.Vector3(
      Math.max(0, minSpan - current.x) / 2,
      Math.max(0, minSpan - current.y) / 2,
      Math.max(0, minSpan - current.z) / 2,
    );
    box.expandByVector(grow);
    void this.frame(box, { duration: 420 });
  }

  fitZoom(box, direction) {
    const right = new THREE.Vector3().crossVectors(this.camera.up, direction).normalize();
    const up = new THREE.Vector3().crossVectors(direction, right).normalize();
    const size = box.getSize(new THREE.Vector3());
    const projection = (axis) => Math.abs(axis.x) * size.x + Math.abs(axis.y) * size.y + Math.abs(axis.z) * size.z;
    const availableWidth = this.camera.right - this.camera.left;
    const widthLimit = availableWidth * .77 / Math.max(projection(right), this.scale * .006);
    const heightLimit = this.baseHeight * .82 / Math.max(projection(up), this.scale * .006);
    return THREE.MathUtils.clamp(Math.min(widthLimit, heightLimit), this.controls.minZoom, this.controls.maxZoom);
  }

  fit(box = this.box, direction = this.getDirection()) {
    this.tween = null;
    if (!direction.lengthSq()) direction = views.front;
    const target = box.getCenter(new THREE.Vector3());
    this.camera.zoom = this.fitZoom(box, direction);
    this.controls.target.copy(target);
    this.camera.position.copy(target).addScaledVector(direction, this.distance);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.requestDraw();
  }

  /**
   * Smoothly frame an axis-aligned box. bounds: { min: [x,y,z], max: [x,y,z] } or THREE.Box3.
   * options: { direction?: 'front'|'back'|'left'|'right'|Vector3|[x,y,z], duration?: ms (default 650),
   *            padding?: extra fraction around the box (default 0) }. Returns a Promise resolved
   * when the move ends (or is interrupted by the user).
   */
  frame(bounds, options = {}) {
    const box = bounds?.isBox3 ? bounds.clone() : boxFromBounds(bounds || { min: this.box.min.toArray(), max: this.box.max.toArray() });
    if (box.isEmpty()) return Promise.resolve();
    if (options.padding) box.expandByVector(box.getSize(new THREE.Vector3()).multiplyScalar(options.padding / 2));
    let direction = options.direction;
    if (typeof direction === 'string') direction = views[direction];
    else if (Array.isArray(direction)) direction = new THREE.Vector3(...direction);
    direction = (direction?.isVector3 ? direction.clone() : this.getDirection()).normalize();
    if (!direction.lengthSq()) direction = views.front.clone();
    const duration = options.duration ?? 650;
    const to = { target: box.getCenter(new THREE.Vector3()), zoom: this.fitZoom(box, direction), direction };
    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (duration <= 0 || reduceMotion) {
      this.fit(box, direction);
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      this.tween?.resolve();
      this.tween = {
        start: null, duration, resolve,
        from: { target: this.controls.target.clone(), zoom: this.camera.zoom, direction: this.getDirection() },
        to,
      };
      this.requestDraw();
    });
  }

  stepTween(now) {
    const tween = this.tween;
    tween.start ??= now;
    const t = Math.min(1, (now - tween.start) / tween.duration);
    const k = ease(t);
    const { from, to } = tween;
    const target = from.target.clone().lerp(to.target, k);
    let direction = from.direction.clone().lerp(to.direction, k);
    if (direction.lengthSq() < 1e-6) direction = to.direction.clone();
    direction.normalize();
    // zoom interpolated in log space so it feels uniform
    this.camera.zoom = Math.exp(Math.log(from.zoom) + (Math.log(to.zoom) - Math.log(from.zoom)) * k);
    this.controls.target.copy(target);
    this.camera.position.copy(target).addScaledVector(direction, this.distance);
    this.camera.updateProjectionMatrix();
    this.camera.lookAt(target);
    if (t >= 1) {
      this.tween = null;
      this.controls.update();
      tween.resolve();
    }
  }

  zoom(factor) {
    if (!this.slice.canvas.hidden) return this.slice.magnify(factor);
    this.tween = null;
    this.camera.zoom = THREE.MathUtils.clamp(this.camera.zoom * factor, this.controls.minZoom, this.controls.maxZoom);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.requestDraw();
  }

  panMode(enabled) {
    this.controls.touches.ONE = enabled ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE;
    this.controls.mouseButtons.LEFT = enabled ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
    this.host.classList.toggle('is-panning', enabled);
  }

  setOrbitEnabled(enabled) {
    this.controls.enabled = Boolean(enabled);
  }

  drawToCanvas(ctx, width, height) {
    if (!this.slice.canvas.hidden) {
      if (this.sectionDirty) this.slice.update(this.visible, this.clip, this.sectionBounds);
      this.sectionDirty = false;
      ctx.drawImage(this.slice.canvas, 0, 0, width, height);
      return;
    }
    if (this.sectionDirty) this.updateContours();
    this.beforeRender();
    this.renderer.render(this.scene, this.camera);
    ctx.drawImage(this.renderer.domElement, 0, 0, width, height);
  }
}
