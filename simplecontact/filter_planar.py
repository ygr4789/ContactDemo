"""Planar Divide-and-Truncate (DAT §3.3, Eq. 5–16, Alg. 1) + tet inversion prevention (DAT §3.5).

For each pair (v-f, e-e):
  1. normal n through the closest points c (separating direction between convex bodies; projection theorem)
  2. how much each side approaches the other  δ_+ = max(−Δ·n), δ_− = max(+Δ·n)
  3. place the dividing plane within the gap "in proportion to the approach amounts":
       negative (−) side share λ = δ_− / (δ_+ + δ_−)  (½ if both are 0),  plane point p = c_− + λ·gap·n
     → a side moving away or tangentially gets a share of 0, and since it moves away from the plane anyway it is not truncated.
  4. for each of the pair's 4 vertices, compute the t that keeps it in its own half-space and atomic_min it (pair-parallel, DAT §4)
The normal n, the closest point and the gap depend only on the detection-time positions, so they are computed once per
detection (vf_planes / ee_planes); every filter call then only evaluates the approach amounts (steps 2–4).
Half-spaces are convex → if the endpoints are inside, the whole straight path is safe (DAT Theorem 3.1).
Pairs outside r_q are not seen, so first cap |x − x_det| ≤ ½ γ_r r_q, then do the planar truncation (isotropic fallback).

The reference (ref) is **the detection-time position x_det**, not "the current position", and Δ is **the accumulated displacement since detection** (same as Newton PVK:1773).
  → between two detections the gap shrinks by at most a fraction γ_r.
  (Initially the planes were re-placed per color relative to the current position; each call shrank the remaining gap by 85%,
   so the gap collapsed as 0.15^k — down to 7e-6 in an earlier tet-mat twist test. Hence this change.)

Source: Newton PVK:1773 / PVK:1812 (plane), RVK:7809 place_dat_division_plane (λ),
      PVK:1856 apply_planar_truncation_parallel_by_collision, PVK:1994 apply_truncation_ts
Simplification: Newton certifies the separating plane with several SAT-like candidate axes; here only the closest-point axis is used
       (always valid in a penetration-free state). Tet inversion is not in Newton; added following §3.5 of the paper.
"""
import warp as wp
from .model import Topo, Params, Contacts
from .geometry import triangle_closest_point, edge_edge_closest
from .filter_common import halfspace_t, collider_t, fill, cap_prop, commit_ref

LAMBDA_MIN = 0.05        # same clamp as Newton RVK:7830: keeps either side's share from becoming exactly 0


@wp.func
def split(gap: float, d_pos: float, d_neg: float):
    """Gap fraction λ taken by the negative (−) side (meaning of DAT Eq. 11: proportional to the approach amount)."""
    lam = 0.5
    if d_pos + d_neg > 0.0:
        lam = d_neg / (d_pos + d_neg)
    return wp.clamp(lam, LAMBDA_MIN, 1.0 - LAMBDA_MIN)


@wp.func
def divide_vf(t_v: wp.array(dtype=float), v: int, ia: int, ib: int, ic: int,
              xv: wp.vec3, xa: wp.vec3, xb: wp.vec3, xc: wp.vec3, dv: wp.vec3, da: wp.vec3, db: wp.vec3, dc: wp.vec3,
              n: wp.vec3, c: wp.vec3, gap: float, gamma: float):
    """Steps 2-4 for one vertex v (+ side) against three vertices a, b, c (− side, plane point c at distance gap)."""
    d_pos = wp.max(-wp.dot(dv, n), 0.0)                                                 # DAT Eq. 9
    d_neg = wp.max(wp.max(wp.dot(da, n), wp.dot(db, n)), wp.max(wp.dot(dc, n), 0.0))    # Eq. 10
    p = c + split(gap, d_pos, d_neg) * gap * n                                          # Eq. 11
    wp.atomic_min(t_v, v, halfspace_t(xv, dv, n, p, gamma))                             # Eq. 16
    wp.atomic_min(t_v, ia, halfspace_t(xa, da, -n, p, gamma))
    wp.atomic_min(t_v, ib, halfspace_t(xb, db, -n, p, gamma))
    wp.atomic_min(t_v, ic, halfspace_t(xc, dc, -n, p, gamma))


@wp.kernel
def vf_planes(T: Topo, C: Contacts, ref: wp.array(dtype=wp.vec3),
              pl_n: wp.array(dtype=wp.vec3), pl_c: wp.array(dtype=wp.vec3), pl_gap: wp.array(dtype=float)):
    """Step 1 for a v-f candidate: normal through the closest points at detection time (triangle (−) → vertex (+))."""
    i = wp.tid()
    pr = C.cand_vf[i]
    tri = T.s_tris[pr[1]]
    xv, xa, xb, xc = ref[pr[0]], ref[tri[0]], ref[tri[1]], ref[tri[2]]
    bary, feat = triangle_closest_point(xa, xb, xc, xv)
    c = bary[0] * xa + bary[1] * xb + bary[2] * xc
    gap = wp.length(xv - c)
    pl_gap[i] = gap
    pl_c[i] = c
    pl_n[i] = wp.vec3(0.0)
    if gap >= 1.0e-10:
        pl_n[i] = (xv - c) / gap


@wp.kernel
def ee_planes(T: Topo, C: Contacts, ref: wp.array(dtype=wp.vec3),
              pl_n: wp.array(dtype=wp.vec3), pl_c: wp.array(dtype=wp.vec3), pl_gap: wp.array(dtype=float)):
    """Step 1 for an e-e candidate: normal from the closest point on edge q (−) to the one on edge p (+)."""
    i = wp.tid()
    pr = C.cand_ee[i]
    ev = T.s_edges[pr[0]]
    fv = T.s_edges[pr[1]]
    p0, p1, q0, q1 = ref[ev[0]], ref[ev[1]], ref[fv[0]], ref[fv[1]]
    s, t, gap = edge_edge_closest(p0, p1, q0, q1)
    c1 = p0 + s * (p1 - p0)
    c2 = q0 + t * (q1 - q0)
    pl_gap[i] = gap
    pl_c[i] = c2
    pl_n[i] = wp.vec3(0.0)
    if gap >= 1.0e-10:
        pl_n[i] = (c1 - c2) / gap


@wp.kernel
def vf_pairs(T: Topo, P: Params, C: Contacts, ref: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3),
             pl_n: wp.array(dtype=wp.vec3), pl_c: wp.array(dtype=wp.vec3), pl_gap: wp.array(dtype=float),
             t_v: wp.array(dtype=float)):
    i = wp.tid()
    gap = pl_gap[i]
    if gap < 1.0e-10:
        return
    pr = C.cand_vf[i]
    v = pr[0]
    tri = T.s_tris[pr[1]]
    ia, ib, ic = tri[0], tri[1], tri[2]
    xv, xa, xb, xc = ref[v], ref[ia], ref[ib], ref[ic]
    dv, da, db, dc = prop[v] - xv, prop[ia] - xa, prop[ib] - xb, prop[ic] - xc
    if wp.length_sq(dv) + wp.length_sq(da) + wp.length_sq(db) + wp.length_sq(dc) == 0.0:
        return
    divide_vf(t_v, v, ia, ib, ic, xv, xa, xb, xc, dv, da, db, dc, pl_n[i], pl_c[i], gap, P.gamma)


@wp.kernel
def ee_pairs(T: Topo, P: Params, C: Contacts, ref: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3),
             pl_n: wp.array(dtype=wp.vec3), pl_c: wp.array(dtype=wp.vec3), pl_gap: wp.array(dtype=float),
             t_v: wp.array(dtype=float)):
    i = wp.tid()
    gap = pl_gap[i]
    if gap < 1.0e-10:
        return
    pr = C.cand_ee[i]
    ev = T.s_edges[pr[0]]
    fv = T.s_edges[pr[1]]
    p0, p1, q0, q1 = ref[ev[0]], ref[ev[1]], ref[fv[0]], ref[fv[1]]
    dp0, dp1 = prop[ev[0]] - p0, prop[ev[1]] - p1
    dq0, dq1 = prop[fv[0]] - q0, prop[fv[1]] - q1
    if wp.length_sq(dp0) + wp.length_sq(dp1) + wp.length_sq(dq0) + wp.length_sq(dq1) == 0.0:
        return
    n = pl_n[i]
    d_pos = wp.max(wp.max(-wp.dot(dp0, n), -wp.dot(dp1, n)), 0.0)
    d_neg = wp.max(wp.max(wp.dot(dq0, n), wp.dot(dq1, n)), 0.0)
    pp = pl_c[i] + split(gap, d_pos, d_neg) * gap * n
    wp.atomic_min(t_v, ev[0], halfspace_t(p0, dp0, n, pp, P.gamma))
    wp.atomic_min(t_v, ev[1], halfspace_t(p1, dp1, n, pp, P.gamma))
    wp.atomic_min(t_v, fv[0], halfspace_t(q0, dq0, -n, pp, P.gamma))
    wp.atomic_min(t_v, fv[1], halfspace_t(q1, dq1, -n, pp, P.gamma))


@wp.kernel
def tet_inversion(T: Topo, P: Params, ref: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3),
                  t_v: wp.array(dtype=float)):
    """DAT §3.5: vertex i must not cross the plane of the opposite face = exactly the same division as a v-f pair."""
    tt, i = wp.tid()
    tet = T.tets[tt]
    vi = tet[i]
    ia = tet[(i + 1) % 4]
    ib = tet[(i + 2) % 4]
    ic = tet[(i + 3) % 4]
    xv, xa, xb, xc = ref[vi], ref[ia], ref[ib], ref[ic]
    dv, da, db, dc = prop[vi] - xv, prop[ia] - xa, prop[ib] - xb, prop[ic] - xc
    if wp.length_sq(dv) + wp.length_sq(da) + wp.length_sq(db) + wp.length_sq(dc) == 0.0:
        return
    n = wp.normalize(wp.cross(xb - xa, xc - xa))
    gap = wp.dot(xv - xa, n)
    if gap < 0.0:
        n = -n
        gap = -gap
    if gap < 1.0e-10:
        return
    divide_vf(t_v, vi, ia, ib, ic, xv, xa, xb, xc, dv, da, db, dc, n, xa, gap, P.gamma)


@wp.kernel
def colliders(P: Params, ref: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3), t_v: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_min(t_v, i, collider_t(ref[i], prop[i] - ref[i], P, P.gamma))


class Planes:
    """Per-candidate plane data (normal, point on the (−) side, gap), grown on demand."""

    def __init__(self, dev):
        self.dev, self.size = dev, 0
        self.ensure(1)

    def ensure(self, m):
        if m > self.size:
            self.size = max(int(1.5 * m), 1024)
            self.n = wp.zeros(self.size, dtype=wp.vec3, device=self.dev)
            self.c = wp.zeros(self.size, dtype=wp.vec3, device=self.dev)
            self.gap = wp.zeros(self.size, dtype=float, device=self.dev)


class PlanarFilter:
    name = "Planar-DAT"

    def __init__(self, sim):
        self.sim = sim
        self.t_v = wp.zeros(sim.n, dtype=float, device=sim.dev)
        self.prop_c = wp.zeros(sim.n, dtype=wp.vec3, device=sim.dev)
        self.vf, self.ee = Planes(sim.dev), Planes(sim.dev)

    def on_detect(self):
        s, dev = self.sim, self.sim.dev
        self.vf.ensure(s.n_vf); self.ee.ensure(s.n_ee)
        wp.launch(vf_planes, s.n_vf, inputs=[s.T, s.C, s.x_det, self.vf.n, self.vf.c, self.vf.gap], device=dev)
        wp.launch(ee_planes, s.n_ee, inputs=[s.T, s.C, s.x_det, self.ee.n, self.ee.c, self.ee.gap], device=dev)

    def apply(self, base, prop):
        s, dev = self.sim, self.sim.dev
        ref = s.x_det                                   # the plane is placed at the detection-time positions
        wp.launch(cap_prop, s.n, inputs=[prop, ref, 0.5 * s.P.gamma * s.P.r_q, self.prop_c], device=dev)
        pc = self.prop_c                                # Δ = pc − ref (accumulated displacement since detection, capped)
        wp.launch(fill, s.n, inputs=[self.t_v, 1.0], device=dev)
        wp.launch(vf_pairs, s.n_vf, inputs=[s.T, s.P, s.C, ref, pc, self.vf.n, self.vf.c, self.vf.gap, self.t_v], device=dev)
        wp.launch(ee_pairs, s.n_ee, inputs=[s.T, s.P, s.C, ref, pc, self.ee.n, self.ee.c, self.ee.gap, self.t_v], device=dev)
        if s.info["n_tet"] > 0:
            wp.launch(tet_inversion, (s.info["n_tet"], 4), inputs=[s.T, s.P, ref, pc, self.t_v], device=dev)
        wp.launch(colliders, s.n, inputs=[s.P, ref, pc, self.t_v], device=dev)
        wp.launch(commit_ref, s.n, inputs=[base, prop, ref, pc, self.t_v, s.x, s.stats], device=dev)
