"""Mini-IPC penetration prevention: scales the whole displacement by a single α, the minimum "time of impact (TOI)" from CCD.

  x = base + α·Δ,   α = min_{all candidate pairs} TOI   (a single scalar — the core of IPC's CCD-aware line search)
  → if one spot is about to collide, every vertex, even far away ones, stops with it (OGC Fig.9b, DAT §1).
Original IPC: Optimizer.cpp:1884 largestFeasibleStepSize (slackness 0.8~0.9) → lineSearch
          (here the line search energy-decrease check is omitted: the VBD local Newton itself gives a descent direction)

The CCD is conservative advancement, the same idea as additive CCD (Li et al. 2021, C-IPC):
  upper bound of relative displacement l_p = |Δ_v| + max|Δ_tri|  →  the distance shrinks by at most l_p·t over time t
  →  iterating t ← t + (d(t) − η·d0)/l_p never goes below η·d0 (η = 0.1).
"""
import warp as wp
from .model import Topo, Params, Contacts
from .geometry import triangle_closest_point, edge_edge_closest
from .filter_common import collider_t, fill, cap_prop, commit

ETA = 0.1          # final distance ≥ η·d0
MAX_IT = 64


@wp.func
def vf_dist(xv: wp.vec3, xa: wp.vec3, xb: wp.vec3, xc: wp.vec3):
    bary, feat = triangle_closest_point(xa, xb, xc, xv)
    return wp.length(xv - (bary[0] * xa + bary[1] * xb + bary[2] * xc))


@wp.func
def toi_vf(xv: wp.vec3, xa: wp.vec3, xb: wp.vec3, xc: wp.vec3,
           dv: wp.vec3, da: wp.vec3, db: wp.vec3, dc: wp.vec3):
    lp = wp.length(dv) + wp.max(wp.max(wp.length(da), wp.length(db)), wp.length(dc))
    if lp == 0.0:
        return 1.0
    d0 = vf_dist(xv, xa, xb, xc)
    t = float(0.0)
    d = d0
    for it in range(MAX_IT):
        step = (d - ETA * d0) / lp
        if t + step >= 1.0:
            return 1.0
        t = t + step
        d = vf_dist(xv + t * dv, xa + t * da, xb + t * db, xc + t * dc)
    return t


@wp.func
def toi_ee(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3,
           dp0: wp.vec3, dp1: wp.vec3, dq0: wp.vec3, dq1: wp.vec3):
    lp = wp.max(wp.length(dp0), wp.length(dp1)) + wp.max(wp.length(dq0), wp.length(dq1))
    if lp == 0.0:
        return 1.0
    s, u, d0 = edge_edge_closest(p0, p1, q0, q1)
    t = float(0.0)
    d = d0
    for it in range(MAX_IT):
        step = (d - ETA * d0) / lp
        if t + step >= 1.0:
            return 1.0
        t = t + step
        s, u, d = edge_edge_closest(p0 + t * dp0, p1 + t * dp1, q0 + t * dq0, q1 + t * dq1)
    return t


@wp.kernel
def vf_toi(T: Topo, C: Contacts, base: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3),
           alpha: wp.array(dtype=float)):
    pr = C.cand_vf[wp.tid()]
    v = pr[0]
    tri = T.s_tris[pr[1]]
    xv, xa, xb, xc = base[v], base[tri[0]], base[tri[1]], base[tri[2]]
    t = toi_vf(xv, xa, xb, xc, prop[v] - xv, prop[tri[0]] - xa, prop[tri[1]] - xb, prop[tri[2]] - xc)
    if t < 1.0:
        wp.atomic_min(alpha, 0, t)


@wp.kernel
def ee_toi(T: Topo, C: Contacts, base: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3),
           alpha: wp.array(dtype=float)):
    pr = C.cand_ee[wp.tid()]
    ev = T.s_edges[pr[0]]
    fv = T.s_edges[pr[1]]
    p0, p1, q0, q1 = base[ev[0]], base[ev[1]], base[fv[0]], base[fv[1]]
    t = toi_ee(p0, p1, q0, q1, prop[ev[0]] - p0, prop[ev[1]] - p1, prop[fv[0]] - q0, prop[fv[1]] - q1)
    if t < 1.0:
        wp.atomic_min(alpha, 0, t)


@wp.kernel
def colliders_toi(P: Params, base: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3),
                  alpha: wp.array(dtype=float)):
    i = wp.tid()
    t = collider_t(base[i], prop[i] - base[i], P, 0.9)
    if t < 1.0:
        wp.atomic_min(alpha, 0, t)


class CCDFilter:
    name = "Global CCD (mini-IPC)"

    def __init__(self, sim):
        self.sim = sim
        self.alpha = wp.ones(1, dtype=float, device=sim.dev)
        self.ones = wp.ones(sim.n, dtype=float, device=sim.dev)
        self.prop_c = wp.zeros(sim.n, dtype=wp.vec3, device=sim.dev)

    def on_detect(self):
        pass

    def apply(self, base, prop):
        s, dev = self.sim, self.sim.dev
        wp.launch(cap_prop, s.n, inputs=[prop, s.x_det, 0.5 * 0.9 * s.P.r_q, self.prop_c], device=dev)
        pc = self.prop_c
        wp.launch(fill, 1, inputs=[self.alpha, 1.0], device=dev)
        wp.launch(vf_toi, s.n_vf, inputs=[s.T, s.C, base, pc, self.alpha], device=dev)
        wp.launch(ee_toi, s.n_ee, inputs=[s.T, s.C, base, pc, self.alpha], device=dev)
        wp.launch(colliders_toi, s.n, inputs=[s.P, base, pc, self.alpha], device=dev)
        wp.launch(commit, s.n, inputs=[base, prop, pc, self.ones, self.alpha, s.x, s.stats], device=dev)
