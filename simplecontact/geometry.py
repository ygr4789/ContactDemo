"""Geometry helpers (Warp funcs). Shared by contact detection, energies, and filters."""
import warp as wp

# closest-point feature codes (whether OGC's "face a" is a vertex/edge/interior)
FEAT_VA, FEAT_VB, FEAT_VC = 0, 1, 2
FEAT_EAB, FEAT_EBC, FEAT_ECA = 3, 4, 5
FEAT_FACE = 6


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    """Barycentric coordinates of the closest point on triangle abc to point p, and the feature type.
    Ericson, Real-Time Collision Detection 5.1.5 (same approach as Newton GK:87 and Gaia closestPointTriangle)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec3(1.0, 0.0, 0.0), FEAT_VA
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.vec3(0.0, 1.0, 0.0), FEAT_VB
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return wp.vec3(1.0 - v, v, 0.0), FEAT_EAB
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.vec3(0.0, 0.0, 1.0), FEAT_VC
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return wp.vec3(1.0 - w, 0.0, w), FEAT_ECA
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.vec3(0.0, 1.0 - w, w), FEAT_EBC
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return wp.vec3(1.0 - v - w, v, w), FEAT_FACE


@wp.func
def edge_edge_closest(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3):
    """Closest-point parameters of two segments (s, t, distance). c1 = p0 + s(p1-p0), c2 = q0 + t(q1-q0)."""
    r = wp.closest_point_edge_edge(p0, p1, q0, q1, 1.0e-12)
    return r[0], r[1], r[2]


@wp.func
def is_parallel(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3, eps: float):
    """Detects nearly parallel edge pairs (simply filtered out instead of an IPC mollifier; Newton/Gaia also skip them)."""
    u = p1 - p0
    v = q1 - q0
    return wp.length_sq(wp.cross(u, v)) < eps * wp.length_sq(u) * wp.length_sq(v)
