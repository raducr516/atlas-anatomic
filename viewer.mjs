import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/orbit-controls.js';
import { categories, geometryBounds, sectionContours } from './atlas-data.mjs';
import { SliceView } from './slice.mjs';

const AXES = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
const views = {
  front: new THREE.Vector3(0, 0, 1),
  back: new THREE.Vector3(0, 0, -1),
  left: new THREE.Vector3(1, 0, 0),
  right: new THREE.Vector3(-1, 0, 0),
};
const PALETTE_WIDTH = 256;
const PICK_SIZE = 7;
const vertexShader = /* glsl */ `
  in float anatomyKey;
  flat out int vKey;
  out vec3 vPosition;
  out vec3 vView;
  out vec3 vNormal;
  void main() {
    vKey = int(anatomyKey + 0.5);
    vPosition = position;
    vNormal = normalMatrix * normal;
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
  out vec4 shaded;
  void main() {
    clipSurface();
    vec4 definition = texelFetch(palette, ivec2(vKey % 256, vKey / 256), 0);
    vec3 base = definition.rgb;
    vec3 faceNormal = normalize(cross(dFdx(vView), dFdy(vView)));
    vec3 n = faceNormal;
    if (smoothSurface && dot(vNormal, vNormal) > 0.001) {
      n = normalize(vNormal);
      if (dot(n, faceNormal) < 0.0) n = -n;
    }
    float key = max(dot(n, normalize(vec3(-0.45, 0.7, 0.75))), 0.0);
    float fill = max(dot(n, normalize(vec3(0.7, -0.05, 0.65))), 0.0);
    float rim = pow(1.0 - max(n.z, 0.0), 3.0);
    vec3 color = base * (0.41 + 0.52 * key + 0.16 * fill) + vec3(0.11, 0.12, 0.13) * rim;
    if (chosen == vKey) {
      color = mix(color, vec3(1.00, 0.84, 0.57), 0.60);
      color += vec3(0.22, 0.16, 0.08) * rim;
    } else if (definition.a > 0.5) {
      color *= 1.18;
    } else if (muted) {
      color = mix(color, vec3(0.30, 0.34, 0.34), 0.22);
    }
    shaded = vec4(color, 1.0);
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

function boxFromBounds(bounds) {
  return new THREE.Box3(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max));
}

export function colorFor(structure) {
  if (structure.category === 'vessel' && structure.subtype === 'vein') return '#578cd8';
  return categories[structure.category].color;
}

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
    this.frame = 0;
    this.sectionDirty = false;

    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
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
    this.colors = colors;
    this.markedMembers = [];
    this.structures.forEach((entry, index) => {
      keys.fill(index, entry.start, entry.start + entry.count);
      const color = colorFor(entry);
      colors[index * 4] = parseInt(color.slice(1, 3), 16);
      colors[index * 4 + 1] = parseInt(color.slice(3, 5), 16);
      colors[index * 4 + 2] = parseInt(color.slice(5, 7), 16);
      entry.bounds = geometryBounds(positions, entry.start, entry.count);
    });
    const palette = new THREE.DataTexture(colors, PALETTE_WIDTH, rows);
    palette.needsUpdate = true;
    geometry.setAttribute('anatomyKey', new THREE.BufferAttribute(keys, 1));
    geometry.setIndex(new THREE.BufferAttribute(this.indices, 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setDrawRange(0, 0);
    this.geometry = geometry;
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader, fragmentShader: fragmentShade, side: THREE.DoubleSide,
      uniforms: { cuttingPlane: this.cutUniform, palette: { value: palette }, chosen: { value: -1 }, muted: { value: false }, smoothSurface: { value: Boolean(normals) } },
      toneMapped: false,
    });
    const pickMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader, fragmentShader: fragmentPick, side: THREE.DoubleSide,
      uniforms: { cuttingPlane: this.cutUniform }, toneMapped: false,
    });
    this.scene.add(new THREE.Mesh(geometry, this.material));
    this.pickScene.add(new THREE.Mesh(geometry, pickMaterial));
    this.contours = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: '#ffe5b3', transparent: true, opacity: .92 }));
    this.contours.visible = false;
    this.contours.renderOrder = 1;
    this.scene.add(this.contours);

    const canvas = this.renderer.domElement;
    canvas.addEventListener('contextmenu', (event) => event.preventDefault());
    canvas.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      if (this.pointers.size > 0) for (const pointer of this.pointers.values()) pointer.tapped = false;
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, tapped: this.pointers.size === 0 });
    });
    canvas.addEventListener('pointermove', (event) => {
      const pointer = this.pointers.get(event.pointerId);
      if (pointer && Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) > 6) pointer.tapped = false;
    });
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
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      if (!this.slice.canvas.hidden) {
        if (this.sectionDirty) this.slice.update(this.visible, this.clip, this.sectionBounds);
        this.sectionDirty = false;
      } else {
        if (this.sectionDirty) this.updateContours();
        this.renderer.render(this.scene, this.camera);
        this.onView(this.camera);
      }
    });
  }

  setVisible(rows) {
    this.visible = rows;
    let index = 0;
    for (const entry of rows) {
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
    this.sectionDirty ||= this.clip.axis >= 0;
    this.requestDraw();
  }

  setSelection(id, isolated) {
    const selected = this.byId.get(id);
    this.material.uniforms.chosen.value = selected?.index ?? -1;
    this.material.uniforms.muted.value = id !== null && !isolated;
    for (const index of this.markedMembers) this.colors[index * 4 + 3] = 0;
    this.markedMembers = [];
    for (const memberId of selected?.entry.members || []) {
      const member = this.byId.get(memberId);
      if (member) {
        this.colors[member.index * 4 + 3] = 255;
        this.markedMembers.push(member.index);
      }
    }
    this.material.uniforms.palette.value.needsUpdate = true;
    this.slice.selected = id;
    this.slice.draw();
    this.requestDraw();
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
    this.renderer.setRenderTarget(this.pickTarget);
    this.renderer.render(this.pickScene, this.pickCamera);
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
    const box = boxFromBounds(entry.bounds);
    for (const member of entry.members || []) {
      const memberEntry = this.byId.get(member)?.entry;
      if (memberEntry) box.union(boxFromBounds(memberEntry.bounds));
    }
    return record.groupBounds = { min: box.min.toArray(), max: box.max.toArray() };
  }

  focus(id) {
    if (!this.byId.has(id)) return this.fit(this.box);
    this.fit(boxFromBounds(this.boundsFor(id)));
  }

  fit(box = this.box, direction = this.getDirection()) {
    if (!direction.lengthSq()) direction = views.front;
    const target = box.getCenter(new THREE.Vector3());
    const right = new THREE.Vector3().crossVectors(this.camera.up, direction).normalize();
    const up = new THREE.Vector3().crossVectors(direction, right).normalize();
    const size = box.getSize(new THREE.Vector3());
    const projection = (axis) => Math.abs(axis.x) * size.x + Math.abs(axis.y) * size.y + Math.abs(axis.z) * size.z;
    const availableWidth = this.camera.right - this.camera.left;
    const widthLimit = availableWidth * .77 / Math.max(projection(right), this.scale * .006);
    const heightLimit = this.baseHeight * .82 / Math.max(projection(up), this.scale * .006);
    this.camera.zoom = THREE.MathUtils.clamp(Math.min(widthLimit, heightLimit), this.controls.minZoom, this.controls.maxZoom);
    this.controls.target.copy(target);
    this.camera.position.copy(target).addScaledVector(direction, this.distance);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.requestDraw();
  }

  zoom(factor) {
    if (!this.slice.canvas.hidden) return this.slice.magnify(factor);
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
}
