"""Collision detection (DCD). OGC paper Alg. 1 (vertex–facet), Alg. 2 (edge–edge).

A single detection pass produces three things.
  (1) compact candidate pair arrays (distance < r_q, each pair once) → used by all three displacement filters (for safety)
  (2) per-primitive lists of the pairs that enter the energy → OGC/DAT: block check + feature dedup
                                                              IPC    : feature dedup only, no block check
  (3) minimum distances d_min_v, d_min_t, d_min_e → for the OGC spherical bound b_v (Eq. 21–26)
Parallelization: one thread per query primitive; pairs are appended with atomic counters. e-e pairs are visited once
(only the partner with the larger id), and the result is written to both edges.
The BVH is built from the AABBs of the original faces (triangles, edges), not from offset blocks (OGC §4).
Source: Gaia ClothContactDetector.cpp:144 (VF callback), :731 (EE callback) / Newton GK:1172, GK:1343
"""
import warp as wp
from .model import Topo, Params, Contacts, IPC, MAX_VF, MAX_TF, MAX_EE
from .geometry import triangle_closest_point, edge_edge_closest, is_parallel
from .contact_ogc import feature_key, in_block


@wp.kernel
def tri_aabbs(T: Topo, x: wp.array(dtype=wp.vec3), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    t = T.s_tris[i]
    a, b, c = x[t[0]], x[t[1]], x[t[2]]
    lo[i] = wp.min(wp.min(a, b), c)
    hi[i] = wp.max(wp.max(a, b), c)


@wp.kernel
def edge_aabbs(T: Topo, x: wp.array(dtype=wp.vec3), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    e = T.s_edges[i]
    lo[i] = wp.min(x[e[0]], x[e[1]])
    hi[i] = wp.max(x[e[0]], x[e[1]])


@wp.kernel
def reset_tri_side(C: Contacts, r_q: float):
    t = wp.tid()
    C.tf_cnt[t] = 0
    C.d_min_t[t] = r_q


@wp.kernel
def reset_edge_side(C: Contacts, r_q: float):
    e = wp.tid()
    C.ee_cnt[e] = 0
    C.d_min_e[e] = r_q


@wp.kernel
def detect_vf(T: Topo, P: Params, C: Contacts, x: wp.array(dtype=wp.vec3), bvh: wp.uint64):
    """Alg. 1: per-vertex sphere query of radius r_q → candidate triangles."""
    v = wp.tid()
    C.vf_cnt[v] = 0
    if T.is_surf[v] == 0:
        C.d_min_v[v] = P.r_q
        return
    xv = x[v]
    rq = P.r_q
    dmin = rq
    cnt = int(0)
    query = wp.bvh_query_aabb(bvh, xv - wp.vec3(rq), xv + wp.vec3(rq))
    t = int(0)
    while wp.bvh_query_next(query, t):
        tri = T.s_tris[t]
        if tri[0] == v or tri[1] == v or tri[2] == v:          # skip incident faces
            continue
        a, b, c = x[tri[0]], x[tri[1]], x[tri[2]]
        bary, feat = triangle_closest_point(a, b, c, xv)
        cp = bary[0] * a + bary[1] * b + bary[2] * c
        d = wp.length(xv - cp)
        dmin = wp.min(dmin, d)                                 # d_min,v  (Eq. 22)
        wp.atomic_min(C.d_min_t, t, d)                         # d_min,t  (Eq. 26, multiple threads → atomic)
        if d >= rq:
            continue
        slot = wp.atomic_add(C.n_cand, 0, 1)                   # (1) candidate for the filters
        if slot < C.cand_vf.shape[0]:
            C.cand_vf[slot] = wp.vec2i(v, t)
        else:
            C.overflow[3] = 1
        key = feature_key(T, t, feat)                          # (2) energy: dedup + OGC block check (Eq. 12)
        ok = int(1)
        for j in range(cnt):
            if C.vf_key[v, j] == key:
                ok = 0
        if ok == 1 and P.method != IPC:
            if not in_block(T, x, key, xv):
                ok = 0
        if ok == 0:
            continue
        if cnt >= MAX_VF:
            C.overflow[0] = 1
            continue
        C.vf_tri[v, cnt] = t
        C.vf_key[v, cnt] = key
        cnt += 1
        k = wp.atomic_add(C.tf_cnt, t, 1)                      # back-reference so forces can also be gathered from the triangle side
        if k < MAX_TF:
            C.tf_v[t, k] = v
        else:
            C.overflow[1] = 1
    C.vf_cnt[v] = cnt
    C.d_min_v[v] = dmin


@wp.func
def append_ee(C: Contacts, e: int, other: int):
    k = wp.atomic_add(C.ee_cnt, e, 1)
    if k < MAX_EE:
        C.ee_e[e, k] = other
    else:
        C.overflow[2] = 1


@wp.kernel
def detect_ee(T: Topo, P: Params, C: Contacts, x: wp.array(dtype=wp.vec3), bvh: wp.uint64):
    """Alg. 2: query per edge; each pair is handled by its smaller edge id only and written to both edges."""
    e = wp.tid()
    ev = T.s_edges[e]
    p0, p1 = x[ev[0]], x[ev[1]]
    rq = P.r_q
    dmin = rq
    query = wp.bvh_query_aabb(bvh, wp.min(p0, p1) - wp.vec3(rq), wp.max(p0, p1) + wp.vec3(rq))
    e2 = int(0)
    while wp.bvh_query_next(query, e2):
        if e2 <= e:
            continue
        fv = T.s_edges[e2]
        if fv[0] == ev[0] or fv[0] == ev[1] or fv[1] == ev[0] or fv[1] == ev[1]:
            continue
        q0, q1 = x[fv[0]], x[fv[1]]
        s, t, d = edge_edge_closest(p0, p1, q0, q1)
        dmin = wp.min(dmin, d)                                 # d_min,e  (Eq. 24)
        wp.atomic_min(C.d_min_e, e2, d)
        if d >= rq:
            continue
        slot = wp.atomic_add(C.n_cand, 1, 1)                   # (1) candidate for the filters
        if slot < C.cand_ee.shape[0]:
            C.cand_ee[slot] = wp.vec2i(e, e2)
        else:
            C.overflow[4] = 1
        # (2) energy: only interior-interior of the two edges (endpoint cases are already covered by v-f contact;
        #     same simplification as Newton SCM:1520)
        if s > 0.0 and s < 1.0 and t > 0.0 and t < 1.0 and not is_parallel(p0, p1, q0, q1, 1.0e-6):
            append_ee(C, e, e2)
            append_ee(C, e2, e)
    wp.atomic_min(C.d_min_e, e, dmin)


class Detector:
    """Holds two BVHs (surface triangles, surface edges) and refits them on every detect()."""

    def __init__(self, T, info, dev):
        self.T, self.dev = T, dev
        nt, ne = info["n_stri"], info["n_sedge"]
        self.tlo, self.thi = wp.zeros(nt, wp.vec3, device=dev), wp.zeros(nt, wp.vec3, device=dev)
        self.elo, self.ehi = wp.zeros(ne, wp.vec3, device=dev), wp.zeros(ne, wp.vec3, device=dev)
        self.tbvh = self.ebvh = None
        self.nt, self.ne = nt, ne

    def detect(self, P, C, x):
        T, dev = self.T, self.dev
        wp.launch(tri_aabbs, self.nt, inputs=[T, x, self.tlo, self.thi], device=dev)
        wp.launch(edge_aabbs, self.ne, inputs=[T, x, self.elo, self.ehi], device=dev)
        if self.tbvh is None:
            self.tbvh = wp.Bvh(self.tlo, self.thi)
            self.ebvh = wp.Bvh(self.elo, self.ehi)
        else:
            self.tbvh.refit(); self.ebvh.refit()
        wp.launch(reset_tri_side, self.nt, inputs=[C, P.r_q], device=dev)
        wp.launch(reset_edge_side, self.ne, inputs=[C, P.r_q], device=dev)
        C.n_cand.zero_()
        wp.launch(detect_vf, T.n, inputs=[T, P, C, x, self.tbvh.id], device=dev)
        wp.launch(detect_ee, self.ne, inputs=[T, P, C, x, self.ebvh.id], device=dev)
        n = C.n_cand.numpy()                                   # host needs the pair counts to size the filter launches
        return min(int(n[0]), C.cand_vf.shape[0]), min(int(n[1]), C.cand_ee.shape[0])
