"""Fit the Visible Human lower-limb muscles inside the HRA female skin.

The donor muscles come from a different body than the HRA skin, so after the rigid
placement parts of the calves, the thigh and the buttocks stand proud of the skin.
`fit_limb` corrects this with a smooth, non-rigid radial warp per leg:

* every horizontal level is described in polar coordinates around the leg's axis;
* for each level and direction the outer muscle envelope `E` is compared with the
  skin (`R`, first hit of the ray, minus a margin);
* where `E > R` the outer band of the leg is compressed toward the axis with
  r' = r - (E - R) * ((r - r0) / (E - r0))**p   for r0 <= r <= E,
  which is the identity inside `r0` (bones and deep muscles stay put), C1 at `r0`
  and strictly monotonic, so muscles keep their order and never cross each other.

All fields are dilated/eroded and then blurred over height and angle, so neighbouring
muscles are deformed by one continuous map. A few passes remove residual protrusions.
`tuck` handles small local protrusions of other structures in the same spirit:
only the protruding vertices and a smooth neighbourhood move, along the skin normal.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

import igl

MARGIN = .0022        # metres kept between a muscle and the skin surface
BIN_HEIGHT = .002
ANGLES = 180


def inside_skin(skin, points):
    """Winding number test against the closed skin surface."""
    vertices, faces = skin
    return igl.fast_winding_number(vertices, faces, np.ascontiguousarray(points, dtype='f8')) > .5


def slice_segments(triangles, height):
    """Triangle/plane intersection segments in the X/Z plane."""
    triangles = triangles[(triangles[:, :, 1].min(1) < height) & (triangles[:, :, 1].max(1) >= height)]
    values = triangles[:, :, 1] - height
    ends = []
    for first, last in ((0, 1), (1, 2), (2, 0)):
        a, b = values[:, first], values[:, last]
        crosses = (a < 0) != (b < 0)
        weight = np.where(crosses, a / np.where(crosses, a - b, 1), 0)
        point = triangles[:, first] + weight[:, None] * (triangles[:, last] - triangles[:, first])
        ends.append(np.where(crosses[:, None], point[:, (0, 2)], np.nan))
    ends = np.stack(ends, 1)
    valid = ~np.isnan(ends[:, :, 0])
    keep = valid.sum(1) == 2
    ends, valid = ends[keep], valid[keep]
    order = np.argsort(~valid, axis=1, kind='stable')[:, :2]
    return np.take_along_axis(ends, order[:, :, None], 1)


def first_hit(segments, center, directions):
    """Distance from `center` to the first segment crossed by each ray."""
    if not len(segments):
        return np.full(len(directions), np.inf)
    p = segments[:, 0] - center
    q = segments[:, 1] - segments[:, 0]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    denominator = cross(directions[:, None], q[None])
    with np.errstate(divide='ignore', invalid='ignore'):
        t = cross(p[None], q[None]) / denominator
        s = cross(p[None], directions[:, None]) / denominator
    hit = (np.abs(denominator) > 1e-15) & (t > 0) & (s >= 0) & (s <= 1)
    return np.where(hit, t, np.inf).min(1)


def _polar(points, centers, low):
    level = np.clip((points[:, 1] - low) / BIN_HEIGHT, 0, len(centers) - 1)
    lower = np.floor(level).astype(int).clip(0, len(centers) - 2)
    alpha = (level - lower)[:, None]
    center = centers[lower] * (1 - alpha) + centers[lower + 1] * alpha
    offset = points[:, (0, 2)] - center
    angle = np.arctan2(offset[:, 1], offset[:, 0]) % (2 * np.pi)
    return level, angle * ANGLES / (2 * np.pi), np.hypot(offset[:, 0], offset[:, 1]), offset, center


def _sample(field, level, angle):
    """Bilinear lookup, periodic in angle."""
    i = np.floor(level).astype(int).clip(0, field.shape[0] - 2)
    a = (level - i).clip(0, 1)
    j = np.floor(angle).astype(int) % ANGLES
    b = angle - np.floor(angle)
    k = (j + 1) % ANGLES
    return ((field[i, j] * (1 - b) + field[i, k] * b) * (1 - a) +
            (field[i + 1, j] * (1 - b) + field[i + 1, k] * b) * a)


def _bins(level, angle, values, shape, empty):
    field = np.full(shape, empty)
    i = np.rint(level).astype(int).clip(0, shape[0] - 1)
    j = np.rint(angle).astype(int) % ANGLES
    np.maximum.at(field, (i, j), values) if empty < 0 else np.minimum.at(field, (i, j), values)
    return field


def _warp_pass(skin_triangles, bones, parts, label):
    points = np.concatenate([p for _, p, _ in parts])
    low, high = points[:, 1].min() - BIN_HEIGHT, points[:, 1].max() + BIN_HEIGHT
    levels = np.arange(low, high + BIN_HEIGHT, BIN_HEIGHT)
    shape = (len(levels), ANGLES)
    # The leg axis follows the muscle mass and is smoothed along the height.
    index = np.rint((points[:, 1] - low) / BIN_HEIGHT).astype(int)
    weight = np.bincount(index, minlength=len(levels)).astype(float)
    centers = np.zeros((len(levels), 2))
    for axis, column in enumerate((0, 2)):
        total = np.bincount(index, points[:, column], minlength=len(levels))
        smooth_total = gaussian_filter(total, 6, mode='nearest')
        centers[:, axis] = smooth_total / np.maximum(gaussian_filter(weight, 6, mode='nearest'), 1e-9)

    level, angle, radius, _, _ = _polar(points, centers, low)
    envelope = _bins(level, angle, radius, shape, -1.0)
    envelope = maximum_filter(envelope, size=(5, 5), mode=('nearest', 'wrap'))
    envelope = np.where(envelope < 0, 0, envelope)
    envelope = maximum_filter(gaussian_filter(envelope, (1.5, 1.5), mode=('nearest', 'wrap')), size=(3, 3),
                              mode=('nearest', 'wrap'))

    # Skin radius: first ray hit, the minimum over the bin's height range and angular width.
    directions = np.linspace(0, 2 * np.pi, ANGLES * 3, endpoint=False) - np.pi / ANGLES
    vectors = np.column_stack([np.cos(directions), np.sin(directions)])
    skin_radius = np.full(shape, np.inf)
    for i, height in enumerate(levels):
        hits = [first_hit(slice_segments(skin_triangles, h), centers[i], vectors)
                for h in (height - BIN_HEIGHT / 2, height, height + BIN_HEIGHT / 2)]
        hits = np.min(hits, axis=0)
        skin_radius[i] = np.roll(hits, -1).reshape(ANGLES, 3).min(1)
    finite = np.isfinite(skin_radius)
    skin_radius[~finite] = 1.0
    target = minimum_filter(skin_radius - MARGIN, size=(5, 5), mode=('nearest', 'wrap'))
    target = minimum_filter(gaussian_filter(target, (1.5, 1.5), mode=('nearest', 'wrap')), size=(3, 3),
                            mode=('nearest', 'wrap'))

    # Bones (and a 3 mm cushion) are never inside the compressed band.
    if len(bones):
        b_level, b_angle, b_radius, _, _ = _polar(bones, centers, low)
        inside = (bones[:, 1] >= low) & (bones[:, 1] <= high)
        bone_radius = _bins(b_level[inside], b_angle[inside], b_radius[inside], shape, -1.0)
        bone_radius = maximum_filter(bone_radius, size=(5, 5), mode=('nearest', 'wrap')).clip(0)
    else:
        bone_radius = np.zeros(shape)
    excess = np.maximum(envelope - target, 0)
    inner = np.maximum(bone_radius + .003, .3 * target)
    inner = gaussian_filter(maximum_filter(inner, size=(5, 5), mode=('nearest', 'wrap')), (1.5, 1.5),
                            mode=('nearest', 'wrap'))
    # Keep the warp strictly monotonic: r0 must leave room for the compression.
    exponent = np.clip((envelope - inner) / np.maximum(excess, 1e-9) * .85, 1.0, 2.0)
    inner = np.minimum(inner, envelope - excess * exponent / .85)

    moved = 0
    result = []
    for row, vertices, faces in parts:
        level, angle, radius, offset, center = _polar(vertices, centers, low)
        e = _sample(envelope, level, angle)
        x = _sample(excess, level, angle)
        r0 = _sample(inner, level, angle)
        p = _sample(exponent, level, angle)
        band = np.clip((radius - r0) / np.maximum(e - r0, 1e-9), 0, None)
        shrink = np.where(radius <= e, x * band ** p, x)
        shrink = np.where(radius > r0, shrink, 0)
        scale = (radius - shrink) / np.maximum(radius, 1e-12)
        vertices = vertices.copy()
        vertices[:, (0, 2)] = center + offset * scale[:, None]
        moved = max(moved, float(shrink.max()))
        result.append((row, vertices, faces))
    print(f'  {label}: largest radial correction {moved * 1000:.1f} mm')
    return result


def fit_limb(skin, bones, parts, label, passes=4):
    """Warp a leg's muscles (list of (row, points, faces)) inside the skin (vertices, faces)."""
    triangles = skin[0][skin[1]]

    def outside():
        return sum(int((~inside_skin(skin, p)).sum()) for _, p, _ in parts)

    before = outside()
    for number in range(passes):
        parts = _warp_pass(triangles, bones, parts, f'{label} pass {number + 1}')
        if not outside():
            break
    parts = [(row, tuck(skin, p, margin=MARGIN / 2), f) for row, p, f in parts]
    print(f'Limb {label}: vertices outside the skin {before} → {outside()}')
    return parts


def tuck(skin, points, margin=.0008, radius=.012, passes=6):
    """Pull protruding vertices just under the skin, dragging a smooth neighbourhood along."""
    vertices, faces = skin
    points = points.copy()
    tree = cKDTree(points)
    for _ in range(passes):
        signed, _, closest = igl.signed_distance(points, vertices, faces)[:3]
        bad = signed > -margin
        if not bad.any():
            break
        direction = closest[bad] - points[bad]
        length = np.linalg.norm(direction, axis=1, keepdims=True)
        normal = np.where(signed[bad, None] > 0, direction, -direction) / np.maximum(length, 1e-12)
        # Vector to a point `margin` below the surface along the inward normal.
        shift = (closest[bad] + normal * margin) - points[bad]
        seeds = np.flatnonzero(bad)
        total = np.zeros_like(points)
        weights = np.zeros(len(points))
        strongest = np.zeros(len(points))
        for seed, vector in zip(seeds, shift):
            near = tree.query_ball_point(points[seed], radius)
            distance = np.linalg.norm(points[near] - points[seed], axis=1)
            w = np.exp(-.5 * (distance / (radius / 2.5)) ** 2)
            total[near] += w[:, None] * vector
            weights[near] += w
            strongest[near] = np.maximum(strongest[near], w)
        moving = weights > 0
        points[moving] += total[moving] / weights[moving, None] * strongest[moving, None]
    return points
