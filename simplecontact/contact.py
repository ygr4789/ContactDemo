"""Contact force/Hessian (common framework for all three methods). The only per-method difference is the activation function.

Contact energy E = g(d),  d = |x_v − c| (v-f) or |c_1 − c_2| (e-e)
  ∂d/∂x_j = s_j n  (s_j: weight of that vertex; the closest-point coordinates are treated as fixed)
  f_j = −g'(d) s_j n,   H_jj ≈ g''(d) s_j² n nᵀ   (Gauss–Newton: curvature term dropped → PSD)
  Source: Newton PVK:915 (v-f), PVK:786 (e-e) / Gaia VBDClothPhysics.cpp:1248, :1323
Friction: IPC-style smoothed (uses the current normal force instead of a lagged one, same as Newton·Gaia)
  u = tangential relative displacement (since step start), f = −μ f_n f1(|u|)/|u| · u,  H = μ f_n f1(|u|)/|u| (I − nnᵀ)
  Source: Newton PVK:1044 compute_friction / Gaia VBDClothPhysics.cpp:1500
"""
import warp as wp
from .model import Params, OGC, DAT, IPC
from .contact_ogc import ogc_activation
from .contact_ipc import ipc_activation
from .geometry import triangle_closest_point, edge_edge_closest


@wp.func
def activation(d: float, P: Params):
    if P.method == IPC:
        return ipc_activation(d, P.r, P.k_c)
    return ogc_activation(d, P.r, P.k_c)


@wp.func
def friction(n: wp.vec3, dx: wp.vec3, fn: float, P: Params):
    """dx: relative displacement since step start. Returns (force, Hessian) — at the contact point."""
    u = dx - wp.dot(dx, n) * n
    ul = wp.length(u)
    f1x = 0.0
    if ul > P.eps_u:
        f1x = 1.0 / ul
    else:
        f1x = (2.0 - ul / P.eps_u) / P.eps_u
    k = P.friction * fn * f1x
    return -k * u, k * (wp.identity(3, float) - wp.outer(n, n))


@wp.func
def point_contact(d: float, n: wp.vec3, s: float, dx: wp.vec3, P: Params):
    """(f, H) for a vertex with distance d, normal n (direction pushing the vertex away), weight s."""
    g1, g2 = activation(d, P)
    f = wp.vec3(0.0)
    H = wp.mat33(0.0)
    if g1 == 0.0:
        return f, H
    fn = -g1
    f = s * fn * n
    H = s * s * g2 * wp.outer(n, n)
    if P.friction > 0.0:
        ff, hf = friction(n, dx, fn, P)
        f = f + s * ff
        H = H + s * s * hf
    return f, H


@wp.func
def vf_force(xv: wp.vec3, xa: wp.vec3, xb: wp.vec3, xc: wp.vec3,
             pv: wp.vec3, pa: wp.vec3, pb: wp.vec3, pc: wp.vec3, which: int, P: Params):
    """(f, H) received by vertex `which` (0,1,2=a,b,c / 3=v) of a vertex v – triangle (a,b,c) pair. p*: step-start positions."""
    bary, feat = triangle_closest_point(xa, xb, xc, xv)
    c = bary[0] * xa + bary[1] * xb + bary[2] * xc
    diff = xv - c
    d = wp.length(diff)
    if d < 1.0e-12:
        return wp.vec3(0.0), wp.mat33(0.0)
    n = diff / d
    s = 1.0
    if which < 3:
        s = -bary[which]
    dx = (xv - pv) - (bary[0] * (xa - pa) + bary[1] * (xb - pb) + bary[2] * (xc - pc))
    return point_contact(d, n, s, dx, P)


@wp.func
def ee_force(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3,
             pp0: wp.vec3, pp1: wp.vec3, pq0: wp.vec3, pq1: wp.vec3, which: int, P: Params):
    """Edge (p0,p1) – edge (q0,q1). which 0,1 = p-side vertex (the q side is computed separately from the other edge's list)."""
    s, t, d = edge_edge_closest(p0, p1, q0, q1)
    if d < 1.0e-12:
        return wp.vec3(0.0), wp.mat33(0.0)
    c1 = p0 + s * (p1 - p0)
    c2 = q0 + t * (q1 - q0)
    n = (c1 - c2) / d
    w = 1.0 - s
    if which == 1:
        w = s
    dx = ((1.0 - s) * (p0 - pp0) + s * (p1 - pp1)) - ((1.0 - t) * (q0 - pq0) + t * (q1 - pq1))
    return point_contact(d, n, w, dx, P)


@wp.func
def collider_force(x: wp.vec3, xp: wp.vec3, P: Params):
    """Static ground (y = ground_y) and sphere. Uses the same activation function."""
    f = wp.vec3(0.0)
    H = wp.mat33(0.0)
    if P.ground == 1:
        ff, hh = point_contact(x[1] - P.ground_y, wp.vec3(0.0, 1.0, 0.0), 1.0, x - xp, P)
        f = f + ff
        H = H + hh
    if P.sphere == 1:
        dv = x - P.sphere_c
        L = wp.length(dv)
        if L > 1.0e-9:
            ff, hh = point_contact(L - P.sphere_r, dv / L, 1.0, x - xp, P)
            f = f + ff
            H = H + hh
    return f, H


@wp.func
def collider_distance(x: wp.vec3, P: Params):
    d = float(1.0e9)
    if P.ground == 1:
        d = wp.min(d, x[1] - P.ground_y)
    if P.sphere == 1:
        d = wp.min(d, wp.length(x - P.sphere_c) - P.sphere_r)
    return d
