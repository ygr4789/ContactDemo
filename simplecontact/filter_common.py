"""Parts shared by the three displacement filters.

Common filter input: base (current penetration-free positions), prop (positions proposed by the solver), Δ = prop − base.
Common output: x = base + (truncated Δ),  stats = [Σ|Δ_proposed|, Σ|Δ_accepted|, number of truncated/capped vertices]
"""
import warp as wp
from .model import Params


@wp.func
def halfspace_t(x: wp.vec3, dx: wp.vec3, n: wp.vec3, p: wp.vec3, gamma: float):
    """Max fraction t ∈ [0,1] that keeps point x inside the half-space {(y − p)·n > 0} (DAT Eq. 16).
    Source: Newton RVK:7845 planar_truncation_t"""
    s0 = wp.dot(x - p, n)
    s1 = s0 + wp.dot(dx, n)
    if s0 <= 0.0:                      # already on/behind the plane (numerical error) → only block moving further in
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= 0.0:                      # moving away or stopping in front of the plane → no truncation needed
        return 1.0
    return wp.clamp(gamma * s0 / (s0 - s1), 0.0, 1.0)


@wp.func
def collider_t(x: wp.vec3, dx: wp.vec3, P: Params, gamma: float):
    """Static ground/sphere: truncate so as not to cross the tangent plane (separating plane of the convex body)."""
    t = float(1.0)
    if P.ground == 1:
        t = wp.min(t, halfspace_t(x, dx, wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, P.ground_y, 0.0), gamma))
    if P.sphere == 1:
        dv = x - P.sphere_c
        L = wp.length(dv)
        if L > 1.0e-9:
            n = dv / L
            t = wp.min(t, halfspace_t(x, dx, n, P.sphere_c + P.sphere_r * n, gamma))
    return t


@wp.func
def add_stats(stats: wp.array(dtype=float), proposed: float, accepted: float, truncated: bool):
    """stats = [Σ|proposed displacement|, Σ|accepted displacement|, number of truncated or capped vertices]"""
    wp.atomic_add(stats, 0, proposed)
    wp.atomic_add(stats, 1, accepted)
    if truncated:
        wp.atomic_add(stats, 2, 1.0)


@wp.kernel
def fill(a: wp.array(dtype=float), v: float):
    a[wp.tid()] = v


@wp.kernel
def cap_prop(prop: wp.array(dtype=wp.vec3), x_det: wp.array(dtype=wp.vec3), cap: float,
             prop_c: wp.array(dtype=wp.vec3)):
    """First clamp the proposed position into a sphere of radius cap centered at the detection-time position x_det (guards against undetected pairs outside r_q, DAT §4).
    Order matters: the cap must come 'first' and the planar/CCD truncation is then done on that segment, so that
    the final position satisfies both (inside the sphere) ∧ (on the verified path). Done the other way, the cap pushes it off the verified path."""
    i = wp.tid()
    off = prop[i] - x_det[i]
    lo = wp.length(off)
    p = prop[i]
    if lo > cap:
        p = x_det[i] + off * (cap / lo)
    prop_c[i] = p


@wp.kernel
def commit(base: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3), prop_c: wp.array(dtype=wp.vec3),
           t_v: wp.array(dtype=float), t_global: wp.array(dtype=float),
           x: wp.array(dtype=wp.vec3), stats: wp.array(dtype=float)):
    """x = base + t·(prop_c − base),  t = (per-vertex t_v) × (global t_global)."""
    i = wp.tid()
    bi = base[i]                              # base and x may be the same array → read it first
    L = wp.length(prop[i] - bi)
    if L == 0.0:
        return
    t = t_v[i] * t_global[0]
    xi = bi + t * (prop_c[i] - bi)
    x[i] = xi
    add_stats(stats, L, wp.length(xi - bi), t < 1.0 or wp.length_sq(prop_c[i] - prop[i]) > 0.0)


@wp.kernel
def commit_ref(base: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3), ref: wp.array(dtype=wp.vec3),
               prop_c: wp.array(dtype=wp.vec3), t_v: wp.array(dtype=float),
               x: wp.array(dtype=wp.vec3), stats: wp.array(dtype=float)):
    """For Planar-DAT: x = ref + t·(prop_c − ref).  ref = detection-time position (Newton PVK:1994 apply_truncation_ts).
    stats are measured as accepted (base→x) vs. proposed (base→prop) for this call."""
    i = wp.tid()
    bi = base[i]                              # base and x may be the same array → read it first
    ri = ref[i]
    xi = ri + t_v[i] * (prop_c[i] - ri)
    x[i] = xi
    L = wp.length(prop[i] - bi)
    if L > 0.0:
        add_stats(stats, L, wp.length(xi - bi), wp.length(xi - prop[i]) > 1.0e-9)
