"""Comparison metrics.
  - penetration count: number of surface edges piercing (non-adjacent) surface triangles. Should be 0.
  - minimum distance: minimum surface vertex–triangle distance (reuses d_min_v from detection)
  - kinetic energy
"""
import numpy as np
import warp as wp
from .model import Topo
from .collision import tri_aabbs


@wp.func
def seg_tri_64(p32: wp.vec3, q32: wp.vec3, a32: wp.vec3, b32: wp.vec3, c32: wp.vec3):
    """Segment–triangle intersection (Möller–Trumbore) in float64. In float32, 'nearly touching' edges at 1e-5 distance
    are misjudged as intersecting (actually encountered in an earlier tet-mat twist test)."""
    p = wp.vec3d(wp.float64(p32[0]), wp.float64(p32[1]), wp.float64(p32[2]))
    q = wp.vec3d(wp.float64(q32[0]), wp.float64(q32[1]), wp.float64(q32[2]))
    a = wp.vec3d(wp.float64(a32[0]), wp.float64(a32[1]), wp.float64(a32[2]))
    b = wp.vec3d(wp.float64(b32[0]), wp.float64(b32[1]), wp.float64(b32[2]))
    c = wp.vec3d(wp.float64(c32[0]), wp.float64(c32[1]), wp.float64(c32[2]))
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    d = q - p
    e1 = b - a
    e2 = c - a
    h = wp.cross(d, e2)
    det = wp.dot(e1, h)
    # relative threshold: for a segment lying (up to float32 rounding) in the triangle's plane, det is pure rounding
    # noise and u, v, t become garbage (false hits on flat slanted/curved meshes, seen with the GPU's FMA rounding)
    if wp.abs(det) <= wp.float64(1.0e-9) * wp.length(d) * wp.length(e1) * wp.length(e2):
        return False
    f = one / det
    s = p - a
    u = f * wp.dot(s, h)
    if u < zero or u > one:
        return False
    qq = wp.cross(s, e1)
    v = f * wp.dot(d, qq)
    if v < zero or u + v > one:
        return False
    t = f * wp.dot(e2, qq)
    return t > zero and t < one


@wp.kernel
def count_intersections(T: Topo, x: wp.array(dtype=wp.vec3), bvh: wp.uint64, out: wp.array(dtype=int)):
    e = wp.tid()
    ev = T.s_edges[e]
    p, q = x[ev[0]], x[ev[1]]
    query = wp.bvh_query_aabb(bvh, wp.min(p, q), wp.max(p, q))
    t = int(0)
    while wp.bvh_query_next(query, t):
        tri = T.s_tris[t]
        if tri[0] == ev[0] or tri[1] == ev[0] or tri[2] == ev[0] or tri[0] == ev[1] or tri[1] == ev[1] or tri[2] == ev[1]:
            continue
        if seg_tri_64(p, q, x[tri[0]], x[tri[1]], x[tri[2]]):
            wp.atomic_add(out, 0, 1)


def penetrations(sim):
    """Refit sim.detector's triangle BVH to the current x and count intersections."""
    det = sim.detector
    wp.launch(tri_aabbs, det.nt, inputs=[sim.T, sim.x, det.tlo, det.thi], device=sim.dev)
    det.tbvh.refit()
    out = wp.zeros(1, dtype=int, device=sim.dev)
    wp.launch(count_intersections, det.ne, inputs=[sim.T, sim.x, det.tbvh.id, out], device=sim.dev)
    return int(out.numpy()[0])


def kinetic_energy(sim):
    v = sim.v.numpy()
    return 0.5 * float((sim.T.mass.numpy() * (v * v).sum(1)).sum())


def min_distance(sim):
    d = sim.C.d_min_v.numpy()
    s = sim.T.is_surf.numpy().astype(bool)
    return float(d[s].min()) if s.any() else np.inf
