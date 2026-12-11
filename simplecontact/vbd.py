"""VBD (Vertex Block Descent, Chen et al. 2024) solver + the full flow of one step. Common to all three methods.

One step (OGC Alg. 3 / unified DAT flow):
  x_t ← x;  y = x + h v + h² g                       inertial target
  collision detection(x) → candidate pairs, contact set, d_min, x_det ← x
  pass the initial guess y through the filter          (OGC Eq. 28: the initial guess is truncated too, so we start penetration-free)
  repeat n_iter:
     per color:  per-vertex 3×3 Newton  x_v ← x_v + H_v⁻¹ f_v   (Gauss–Seidel, same color in parallel)
              → filter (base = current x, prop = proposed position)  ← the only part that differs per method
     if truncated vertex count ≥ γ_e·N, run collision detection again           (OGC Alg. 3 line 29)
  v ← (x − x_t)/h
Source: Newton SVBD:2697 step / PVK:3065 solve_elasticity, Gaia VBDClothPhysics.cpp:389 runStep_CDEveryIter
"""
import time
import numpy as np
import warp as wp
from .model import Topo, Params, Contacts, build_topo, alloc_contacts, OGC, DAT, IPC
from .materials import stvk_vertex, bending_vertex, neohookean_vertex
from .contact import vf_force, ee_force, collider_force
from .collision import Detector
from .filter_isotropic import IsotropicFilter
from .filter_planar import PlanarFilter
from .filter_ccd import CCDFilter


@wp.kernel
def inertia(T: Topo, P: Params, x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
            y: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if T.pinned[i] == 1:
        y[i] = x[i]
    else:
        y[i] = x[i] + P.dt * v[i] + P.dt * P.dt * P.gravity


BLOCK = 32          # threads per vertex in solve_color (one warp); the CPU backend runs a block as 1 thread


@wp.kernel
def solve_color(T: Topo, P: Params, C: Contacts, verts: wp.array(dtype=int),
                x: wp.array(dtype=wp.vec3), x_t: wp.array(dtype=wp.vec3), y: wp.array(dtype=wp.vec3),
                x_out: wp.array(dtype=wp.vec3)):
    """Local Newton for the vertices of one color (OGC Alg. 4).
    One block per vertex: the lanes split the element and contact terms (loops with stride = block size),
    then f and H are summed over the block (tile reduction) and lane 0 takes the 3×3 Newton step."""
    i, lane = wp.tid()
    nl = wp.block_dim()
    v = verts[i]
    f = wp.vec3(0.0)
    H = wp.mat33(0.0)
    if T.pinned[v] == 0:                               # no early return: every lane must reach the tile reduction
        if lane == 0:
            m_h2 = T.mass[v] / (P.dt * P.dt)
            f = -m_h2 * (x[v] - y[v])                  # inertia
            H = m_h2 * wp.identity(3, float)
            ff, hh = collider_force(x[v], x_t[v], P)
            f += ff
            H += hh
        # --- elasticity: adjacent triangles (StVK membrane), bending stencils, tets (Neo-Hookean)
        for k in range(T.v_tri_off[v] + lane, T.v_tri_off[v + 1], nl):
            e = T.v_tri[k] // 4
            t = T.tris[e]
            ff, hh = stvk_vertex(x[t[0]], x[t[1]], x[t[2]], T.tri_Dinv[e], T.tri_area[e], T.v_tri[k] % 4,
                                 P.mu_cloth, P.lam_cloth)
            f += ff
            H += hh
        for k in range(T.v_bend_off[v] + lane, T.v_bend_off[v + 1], nl):
            e = T.v_bend[k] // 4
            s = T.bend[e]
            ff, hh = bending_vertex(x[s[0]], x[s[1]], x[s[2]], x[s[3]], T.bend_w[e], T.bend_c[e], T.v_bend[k] % 4, P.k_bend)
            f += ff
            H += hh
        for k in range(T.v_tet_off[v] + lane, T.v_tet_off[v + 1], nl):
            e = T.v_tet[k] // 4
            t4 = T.tets[e]
            ff, hh = neohookean_vertex(x[t4[0]], x[t4[1]], x[t4[2]], x[t4[3]], T.tet_Dinv[e], T.tet_vol[e],
                                       T.v_tet[k] % 4, P.mu_tet, P.lam_tet)
            f += ff
            H += hh
        # --- contact (1) v-f pairs where v is the "vertex" side
        for k in range(lane, C.vf_cnt[v], nl):
            t = T.s_tris[C.vf_tri[v, k]]
            ff, hh = vf_force(x[v], x[t[0]], x[t[1]], x[t[2]], x_t[v], x_t[t[0]], x_t[t[1]], x_t[t[2]], 3, P)
            f += ff
            H += hh
        # --- contact (2) v-f pairs where v is on the "triangle" side: vertices attached to adjacent surface triangles
        for k in range(T.v_stri_off[v], T.v_stri_off[v + 1]):
            ti = T.v_stri[k] // 4
            loc = T.v_stri[k] % 4
            t = T.s_tris[ti]
            for j in range(lane, wp.min(C.tf_cnt[ti], C.tf_v.shape[1]), nl):
                u = C.tf_v[ti, j]
                ff, hh = vf_force(x[u], x[t[0]], x[t[1]], x[t[2]], x_t[u], x_t[t[0]], x_t[t[1]], x_t[t[2]], loc, P)
                f += ff
                H += hh
        # --- contact (3) e-e: energy lists of adjacent surface edges
        for k in range(T.v_sedge_off[v], T.v_sedge_off[v + 1]):
            ei = T.v_sedge[k] // 4
            loc = T.v_sedge[k] % 4
            ev = T.s_edges[ei]
            for j in range(lane, wp.min(C.ee_cnt[ei], C.ee_e.shape[1]), nl):
                fv = T.s_edges[C.ee_e[ei, j]]
                ff, hh = ee_force(x[ev[0]], x[ev[1]], x[fv[0]], x[fv[1]],
                                  x_t[ev[0]], x_t[ev[1]], x_t[fv[0]], x_t[fv[1]], loc, P)
                f += ff
                H += hh
    fs = wp.tile_sum(wp.tile(f, preserve_type=True))
    Hs = wp.tile_sum(wp.tile(H, preserve_type=True))
    if lane == 0 and T.pinned[v] == 0:
        Hv = Hs[0]
        if wp.abs(wp.determinant(Hv)) > 1.0e-20:
            x_out[v] = x[v] + wp.inverse(Hv) * fs[0]


@wp.kernel
def set_pinned(idx: wp.array(dtype=int), pos: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x[idx[i]] = pos[i]


@wp.kernel
def velocity(P: Params, x: wp.array(dtype=wp.vec3), x_t: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    v[i] = (x[i] - x_t[i]) / P.dt


FILTERS = {OGC: IsotropicFilter, DAT: PlanarFilter, IPC: CCDFilter}


class Sim:
    def __init__(self, mesh, params: Params, pinned=(), iterations=10, gamma_e=0.01, device="cuda:0"):
        self.dev = device
        self.T, colors, self.info = build_topo(mesh, pinned, device)
        self.n = self.T.n
        self.P = params
        self.C = alloc_contacts(self.n, self.info["n_stri"], self.info["n_sedge"], device)
        self.colors = [wp.array(c, dtype=int, device=device) for c in colors]
        self.iterations, self.gamma_e = iterations, gamma_e
        mk = lambda a=None: wp.array(a, dtype=wp.vec3, device=device) if a is not None else wp.zeros(self.n, wp.vec3, device=device)
        self.x, self.v, self.x_t, self.y, self.x_prop, self.x_det = mk(mesh.x), mk(), mk(), mk(), mk(), mk()
        self.stats = wp.zeros(3, dtype=float, device=device)
        self.detector = Detector(self.T, self.info, device)
        self.filter = FILTERS[params.method](self)
        self.pinned_idx = np.asarray(pinned, int)
        self.pinned_dev = wp.array(self.pinned_idx, dtype=int, device=device)
        self.t = 0.0
        self.log = dict(step_time=[], detect_time=[], n_detect=[], kept_ratio=[], truncated=[])

    def detect(self):
        self.n_vf, self.n_ee = self.detector.detect(self.P, self.C, self.x)
        wp.copy(self.x_det, self.x)
        self.filter.on_detect()

    def step(self, pinned_pos=None):
        """pinned_pos: (len(pinned),3) pinned vertex positions at the end of this step (scripted animation)."""
        wp.synchronize()
        t0 = time.perf_counter()
        wp.copy(self.x_t, self.x)
        if pinned_pos is not None and len(self.pinned_idx):
            pos = wp.array(np.asarray(pinned_pos, np.float32), dtype=wp.vec3, device=self.dev)   # small host→device copy
            wp.launch(set_pinned, len(self.pinned_idx), inputs=[self.pinned_dev, pos, self.x], device=self.dev)
        wp.launch(inertia, self.n, inputs=[self.T, self.P, self.x, self.v, self.y], device=self.dev)
        self.stats.zero_()
        td = time.perf_counter(); self.detect(); wp.synchronize(); det_t = time.perf_counter() - td
        n_det = 1
        self.filter.apply(self.x, self.y)                      # initial guess = inertial position (truncated)
        for it in range(self.iterations):
            truncated_before = float(self.stats.numpy()[2])
            for cv in self.colors:
                wp.copy(self.x_prop, self.x)
                wp.launch_tiled(solve_color, dim=[len(cv)], inputs=[self.T, self.P, self.C, cv, self.x, self.x_t, self.y,
                                self.x_prop], block_dim=BLOCK, device=self.dev)
                self.filter.apply(self.x, self.x_prop)
            n_trunc = float(self.stats.numpy()[2]) - truncated_before
            if n_trunc >= self.gamma_e * self.info["n_surf"] and it < self.iterations - 1:
                td = time.perf_counter(); self.detect(); wp.synchronize(); det_t += time.perf_counter() - td
                n_det += 1
        wp.launch(velocity, self.n, inputs=[self.P, self.x, self.x_t, self.v], device=self.dev)
        wp.synchronize()
        st = self.stats.numpy()
        self.log["step_time"].append(time.perf_counter() - t0)
        self.log["detect_time"].append(det_t)
        self.log["n_detect"].append(n_det)
        self.log["kept_ratio"].append(float(st[1] / st[0]) if st[0] > 0 else 1.0)
        self.log["truncated"].append(float(st[2]))
        ov = self.C.overflow.numpy()
        if ov.any():
            names = [nm for nm, o in zip(("MAX_VF", "MAX_TF", "MAX_EE", "candidate VF array", "candidate EE array"), ov) if o]
            print(f"[warn] contact buffer overflow: {names} (increase it in model.py or reduce r_q)")
            self.C.overflow.zero_()
        self.t += self.P.dt

    def unpin(self, idx):
        """Release the pins (the 'release' in cloth_twist_1). Afterwards pinned_pos only covers the remaining pinned vertices."""
        p = self.T.pinned.numpy(); p[idx] = 0; self.T.pinned.assign(p)
        keep = ~np.isin(self.pinned_idx, idx)
        self.pinned_idx = self.pinned_idx[keep]
        self.pinned_dev = wp.array(self.pinned_idx, dtype=int, device=self.dev)
