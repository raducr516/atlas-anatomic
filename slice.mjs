import { sectionContours } from './atlas-data.mjs';

const projection = [
  { across: 2, up: 1, acrossSign: -1, upSign: 1, labels: ['Anterior', 'Posterior', 'Superior', 'Inferior'] },
  { across: 0, up: 2, acrossSign: 1, upSign: -1, labels: ['Dreapta', 'Stânga', 'Posterior', 'Anterior'] },
  { across: 0, up: 1, acrossSign: 1, upSign: 1, labels: ['Dreapta', 'Stânga', 'Superior', 'Inferior'] },
];

export function joinSegments(segments, across, up, tolerance) {
  const nodes = [];
  const edges = [];
  const grid = new Map();
  const seen = new Set();
  const squared = tolerance ** 2;

  function nodeAt(x, y) {
    const column = Math.floor(x / tolerance);
    const row = Math.floor(y / tolerance);
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) {
        const neighbors = grid.get((column + a) + ':' + (row + b));
        if (!neighbors) continue;
        for (const index of neighbors) {
          const point = nodes[index];
          if ((x - point.x) ** 2 + (y - point.y) ** 2 <= squared) return index;
        }
      }
    }
    const id = nodes.length;
    nodes.push({ x, y, edges: [] });
    const key = column + ':' + row;
    if (!grid.has(key)) grid.set(key, []);
    grid.get(key).push(id);
    return id;
  }

  for (let i = 0; i < segments.length; i += 6) {
    const a = nodeAt(segments[i + across], segments[i + up]);
    const b = nodeAt(segments[i + 3 + across], segments[i + 3 + up]);
    if (a === b) continue;
    const key = Math.min(a, b) + ':' + Math.max(a, b);
    if (seen.has(key)) continue;
    seen.add(key);
    const id = edges.length;
    edges.push({ a, b, used: false });
    nodes[a].edges.push(id);
    nodes[b].edges.push(id);
  }

  function walk(start, first) {
    const points = [nodes[start]];
    let previous = start;
    let index = first;
    let current;
    while (index !== undefined) {
      const edge = edges[index];
      edge.used = true;
      current = edge.a === previous ? edge.b : edge.a;
      points.push(nodes[current]);
      if (current === start) break;
      previous = current;
      index = nodes[current].edges.find((adjacent) => !edges[adjacent].used);
    }
    return { points, closed: current === start && points.length > 3 };
  }

  const trails = [];
  for (const [index, node] of nodes.entries()) {
    if (node.edges.length !== 1) continue;
    const first = node.edges[0];
    if (!edges[first].used) trails.push(walk(index, first));
  }
  for (const [index, edge] of edges.entries()) {
    if (!edge.used) trails.push(walk(edge.a, index));
  }
  return trails;
}

function approximateArea(trails) {
  let area = 0;
  for (const { closed, points } of trails) {
    if (!closed) continue;
    let twiceArea = 0;
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      twiceArea += a.x * b.y - a.y * b.x;
    }
    area += Math.abs(twiceArea) * .5;
  }
  return area;
}

export class SliceView {
  constructor(host, positions, tolerance, colorFor, onPick) {
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'slice-canvas';
    this.canvas.hidden = true;
    this.canvas.setAttribute('aria-hidden', 'true');
    this.context = this.canvas.getContext('2d');
    this.host = host;
    this.positions = positions;
    this.tolerance = tolerance;
    this.colorFor = colorFor;
    this.zoom = 1;
    this.offset = { x: 0, y: 0 };
    this.pointers = new Map();
    this.hits = [];
    this.parts = [];
    host.append(this.canvas);

    this.canvas.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      this.canvas.setPointerCapture(event.pointerId);
      if (this.pointers.size) for (const item of this.pointers.values()) item.tap = false;
      this.pointers.set(event.pointerId, this.pointer(event, !this.pointers.size));
    });
    this.canvas.addEventListener('pointermove', (event) => {
      const old = this.pointers.get(event.pointerId);
      if (!old) return;
      const previous = this.gesture();
      const next = this.pointer(event, old.tap);
      const deltaX = next.x - old.x, deltaY = next.y - old.y;
      next.distance = old.distance + Math.hypot(deltaX, deltaY);
      if (next.distance > 6) next.tap = false;
      this.pointers.set(event.pointerId, next);
      if (next.tap) return;
      const current = this.gesture();
      this.offset.x += current.x - previous.x;
      this.offset.y += current.y - previous.y;
      if (current.distance > 0 && previous.distance > 0) this.magnify(current.distance / previous.distance, current.x, current.y);
      this.draw();
    });
    this.canvas.addEventListener('pointerup', (event) => {
      const old = this.pointers.get(event.pointerId);
      this.pointers.delete(event.pointerId);
      if (old?.tap) onPick(this.pick(old.x, old.y));
    });
    this.canvas.addEventListener('pointercancel', (event) => this.pointers.delete(event.pointerId));
    this.canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      const point = this.pointer(event, false);
      this.magnify(Math.exp(-event.deltaY * .0019), point.x, point.y);
    }, { passive: false });
  }

  pointer(event, tap) {
    const box = this.canvas.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top, tap, distance: 0 };
  }

  gesture() {
    const [first, second] = this.pointers.values();
    if (!second) return { x: first.x, y: first.y, distance: 0 };
    return { x: (first.x + second.x) / 2, y: (first.y + second.y) / 2, distance: Math.hypot(first.x - second.x, first.y - second.y) };
  }

  resize() {
    this.width = this.host.clientWidth;
    this.height = this.host.clientHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.draw();
  }

  fit() {
    this.zoom = 1;
    this.offset.x = 0;
    this.offset.y = 0;
    this.draw();
  }

  magnify(factor, x = this.width / 2, y = this.height / 2) {
    const scale = Math.max(.35, Math.min(25, this.zoom * factor));
    const ratio = scale / this.zoom;
    this.offset.x += (x - this.width / 2 - this.offset.x) * (1 - ratio);
    this.offset.y += (y - this.height / 2 - this.offset.y) * (1 - ratio);
    this.zoom = scale;
    this.draw();
  }

  update(rows, clip, bounds) {
    if (this.canvas.hidden || clip.axis < 0) return;
    const { axis, value, sign } = clip;
    const axes = projection[axis];
    if (this.axes !== axes || this.bounds !== bounds) {
      this.zoom = 1;
      this.offset.x = 0;
      this.offset.y = 0;
    }
    this.axes = axes;
    this.sign = sign;
    this.bounds = bounds;
    this.parts = [];
    for (const row of rows) {
      if (value < row.bounds.min[axis] || value > row.bounds.max[axis]) continue;
      const segments = sectionContours(this.positions, [row], axis, value);
      if (!segments.length) continue;
      const trails = joinSegments(segments, axes.across, axes.up, this.tolerance);
      if (trails.length) this.parts.push({ row, trails, area: approximateArea(trails) });
    }
    this.parts.sort((a, b) => b.area - a.area);
    this.draw();
  }

  draw() {
    if (this.canvas.hidden || !this.axes || !this.width || !this.height) return;
    const { width, height, dpr, context, axes, bounds, sign } = this;
    const { across, up, acrossSign, upSign, labels } = axes;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    const midAcross = (bounds.min[across] + bounds.max[across]) / 2;
    const midUp = (bounds.min[up] + bounds.max[up]) / 2;
    const unit = Math.min(
      width * .70 / Math.max(.002, bounds.max[across] - bounds.min[across]),
      height * .71 / Math.max(.002, bounds.max[up] - bounds.min[up]),
    ) * this.zoom;
    const baseX = width / 2 + this.offset.x;
    const baseY = height / 2 + this.offset.y;
    const x = (point) => baseX + (point.x - midAcross) * unit * acrossSign * sign;
    const y = (point) => baseY - (point.y - midUp) * unit * upSign;
    this.hits = [];
    for (const { row, trails } of this.parts) {
      const closed = new Path2D();
      const outline = new Path2D();
      for (const trail of trails) {
        const path = trail.closed ? closed : outline;
        path.moveTo(x(trail.points[0]), y(trail.points[0]));
        for (const point of trail.points.slice(1)) path.lineTo(x(point), y(point));
        if (trail.closed) path.closePath();
      }
      const painted = this.colorFor(row);
      const selected = this.selected?.has(row.id);
      context.fillStyle = selected ? '#ffd58b' : painted;
      context.globalAlpha = .86;
      context.fill(closed, 'evenodd');
      context.globalAlpha = .96;
      context.strokeStyle = selected ? '#ffe6bc' : painted;
      context.lineWidth = 1.35;
      context.stroke(closed);
      context.stroke(outline);
      this.hits.push({ id: row.id, closed, outline });
    }
    context.globalAlpha = 1;
    context.font = '600 12px system-ui';
    context.fillStyle = '#d3dfdc';
    context.textBaseline = 'middle';
    context.textAlign = 'center';
    context.fillText(labels[sign > 0 ? 0 : 1], 44, height / 2);
    context.fillText(labels[sign > 0 ? 1 : 0], width - 44, height / 2);
    context.fillText(labels[2], width / 2, 51);
    context.fillText(labels[3], width / 2, height - 45);
    if (this.parts.length === 0) {
      context.fillStyle = '#d3dfdc';
      context.font = '500 14px system-ui';
      context.fillText('Planul nu intersectează structurile vizibile.', width / 2, height / 2 + 26, width - 36);
    }
  }

  pick(x, y) {
    const px = x * this.dpr, py = y * this.dpr;
    this.context.lineWidth = 6;
    for (let index = this.hits.length - 1; index >= 0; index--) {
      const { id, closed, outline } = this.hits[index];
      if (this.context.isPointInPath(closed, px, py, 'evenodd') ||
          this.context.isPointInStroke(outline, px, py) ||
          this.context.isPointInStroke(closed, px, py)) return id;
    }
    return null;
  }
}
