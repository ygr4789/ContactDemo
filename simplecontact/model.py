"""Data bundles (Warp structs) to upload to the GPU, and their builders.

  Topo     : constant topology/rest information (elastic elements, contact surface, adjacency CSR)
  Params   : physics/contact parameters (the contact model and filter change with method)
  Contacts : collision detection results (updated on every detection)
"""
import numpy as np
import warp as wp
from . import mesh as M
from . import materials as MAT

OGC, DAT, IPC = 0, 1, 2                      # method id (contact model × displacement filter combination)
METHODS = {"ogc": OGC, "dat": DAT, "ipc": IPC}
MAX_VF, MAX_TF, MAX_EE = 128, 64, 256         # energy-list sizes per vertex/triangle/edge (candidate arrays: see alloc_contacts)
                                              # (sized for mini-IPC, whose layers pack ~d̂ apart inside r_q)


@wp.struct
class Topo:
    n: int
    pinned: wp.array(dtype=int)              # 1 = pinned vertex moved by script (treated as infinite mass)
    mass: wp.array(dtype=float)
    # --- elastic elements
    tris: wp.array(dtype=wp.vec3i)
    tri_Dinv: wp.array(dtype=wp.mat22)
    tri_area: wp.array(dtype=float)
    bend: wp.array(dtype=wp.vec4i)
    bend_w: wp.array(dtype=wp.vec4)
    bend_c: wp.array(dtype=float)
    tets: wp.array(dtype=wp.vec4i)
    tet_Dinv: wp.array(dtype=wp.mat33)
    tet_vol: wp.array(dtype=float)
    # vertex → element adjacency (value = element id*4 + local index)
    v_tri_off: wp.array(dtype=int)
    v_tri: wp.array(dtype=int)
    v_bend_off: wp.array(dtype=int)
    v_bend: wp.array(dtype=int)
    v_tet_off: wp.array(dtype=int)
    v_tet: wp.array(dtype=int)
    # --- contact surface (cloth triangles + tet boundary faces)
    is_surf: wp.array(dtype=int)
    s_tris: wp.array(dtype=wp.vec3i)
    s_tri_edges: wp.array(dtype=wp.vec3i)    # (AB, BC, CA) edge ids of the triangle
    s_edges: wp.array(dtype=wp.vec2i)
    s_edge_opp: wp.array(dtype=wp.vec2i)     # opposite vertices of the two triangles attached to the edge (-1 = boundary)
    v_stri_off: wp.array(dtype=int)          # vertex → surface triangles (id*4+local)
    v_stri: wp.array(dtype=int)
    v_sedge_off: wp.array(dtype=int)         # vertex → surface edges (id*4+local)
    v_sedge: wp.array(dtype=int)
    v_nbr_off: wp.array(dtype=int)           # vertex → surface neighbor vertices (for the OGC vertex block check)
    v_nbr: wp.array(dtype=int)


@wp.struct
class Params:
    dt: float
    gravity: wp.vec3
    mu_cloth: float
    lam_cloth: float
    k_bend: float
    mu_tet: float
    lam_tet: float
    method: int
    r: float              # contact radius: r for OGC/DAT, d̂ for IPC
    k_c: float            # contact stiffness: OGC k_c, IPC κ
    r_q: float            # query radius (≥ r)
    friction: float
    eps_u: float          # friction smoothing displacement (= ε_v · dt)
    gamma: float          # OGC: γ_p, DAT: γ_r, IPC: (unused)
    ground: int
    ground_y: float
    sphere: int
    sphere_c: wp.vec3
    sphere_r: float


@wp.struct
class Contacts:
    # --- pairs that enter the contact energy (per-primitive lists, read by the VBD solve)
    vf_cnt: wp.array(dtype=int)              # number of energy triangles of vertex v
    vf_tri: wp.array2d(dtype=int)            # (v, k) → triangle id   (OGC: inside block + not a duplicate feature)
    vf_key: wp.array2d(dtype=int)            # closest feature key (for dedup)
    tf_cnt: wp.array(dtype=int)              # back-reference: vertices in energy contact with triangle t
    tf_v: wp.array2d(dtype=int)
    ee_cnt: wp.array(dtype=int)              # energy e-e pairs, stored in the lists of both edges
    ee_e: wp.array2d(dtype=int)
    # --- every pair closer than r_q (compact arrays, read by the displacement filters; each pair appears once)
    n_cand: wp.array(dtype=int)              # [number of v-f candidates, number of e-e candidates]
    cand_vf: wp.array(dtype=wp.vec2i)        # (vertex, triangle)
    cand_ee: wp.array(dtype=wp.vec2i)        # (edge, edge), first < second
    d_min_v: wp.array(dtype=float)           # OGC Eq. 22
    d_min_t: wp.array(dtype=float)           # OGC Eq. 26
    d_min_e: wp.array(dtype=float)           # OGC Eq. 24
    overflow: wp.array(dtype=int)            # [VF list, TF list, EE list, VF candidates, EE candidates]


def _arr(a, dtype, dev):
    a = np.asarray(a)
    if a.size == 0:                          # Warp makes zero-length arrays awkward in structs → use 1 dummy element
        a = np.zeros((1,) + a.shape[1:], a.dtype)
    return wp.array(a, dtype=dtype, device=dev)


def build_topo(mesh: M.Mesh, pinned_idx, dev):
    x = mesh.x.astype(np.float64)
    n = len(x)
    T = Topo()
    T.n = n
    pin = np.zeros(n, np.int32); pin[np.asarray(pinned_idx, int)] = 1
    T.pinned = _arr(pin, int, dev)
    T.mass = _arr(mesh.mass, float, dev)
    # elasticity
    Dinv, area = MAT.precompute_tris(x, mesh.tris)
    T.tris = _arr(mesh.tris, wp.vec3i, dev); T.tri_Dinv = _arr(Dinv, wp.mat22, dev); T.tri_area = _arr(area, float, dev)
    e, o = M.edges_of(mesh.tris) if len(mesh.tris) else (np.zeros((0, 2), np.int32), np.zeros((0, 2), np.int32))
    st, w, c = MAT.precompute_bending(x, e, o, mesh.tris)
    if mesh.seam is not None and len(st):                       # a sewn seam is folded at rest: no flat-rest bending there
        keep = ~(mesh.seam[st[:, 0]] & mesh.seam[st[:, 1]])
        st, w, c = st[keep], w[keep], c[keep]
    T.bend = _arr(st, wp.vec4i, dev); T.bend_w = _arr(w, wp.vec4, dev); T.bend_c = _arr(c, float, dev)
    TD, vol = MAT.precompute_tets(x, mesh.tets)
    T.tets = _arr(mesh.tets, wp.vec4i, dev); T.tet_Dinv = _arr(TD, wp.mat33, dev); T.tet_vol = _arr(vol, float, dev)
    for name, el in (("tri", mesh.tris), ("bend", st), ("tet", mesh.tets)):
        off, flat = M.vertex_adjacency(n, el)
        setattr(T, f"v_{name}_off", _arr(off, int, dev)); setattr(T, f"v_{name}", _arr(flat, int, dev))
    # contact surface
    s_tris = np.concatenate([mesh.tris, M.tet_surface(mesh.tets)]).astype(np.int32).reshape(-1, 3)
    s_edges, s_opp = M.edges_of(s_tris)
    eid = {(a, b): i for i, (a, b) in enumerate(s_edges)}
    key = lambda a, b: eid[(min(a, b), max(a, b))]
    tri_e = np.array([[key(t[0], t[1]), key(t[1], t[2]), key(t[2], t[0])] for t in s_tris], np.int32).reshape(-1, 3)
    is_surf = np.zeros(n, np.int32); is_surf[s_tris.ravel()] = 1
    T.is_surf = _arr(is_surf, int, dev)
    T.s_tris = _arr(s_tris, wp.vec3i, dev); T.s_tri_edges = _arr(tri_e, wp.vec3i, dev)
    T.s_edges = _arr(s_edges, wp.vec2i, dev); T.s_edge_opp = _arr(s_opp, wp.vec2i, dev)
    for name, el in (("stri", s_tris), ("sedge", s_edges)):
        off, flat = M.vertex_adjacency(n, el)
        setattr(T, f"v_{name}_off", _arr(off, int, dev)); setattr(T, f"v_{name}", _arr(flat, int, dev))
    nbr = [[] for _ in range(n)]
    for a, b in s_edges:
        nbr[a].append(b); nbr[b].append(a)
    off, flat = M.csr(nbr, n)
    T.v_nbr_off = _arr(off, int, dev); T.v_nbr = _arr(flat, int, dev)
    # VBD coloring: vertices sharing an element get different colors
    colors = M.greedy_coloring(n, list(mesh.tris) + list(st) + list(mesh.tets))
    info = dict(n_tri=len(mesh.tris), n_tet=len(mesh.tets), n_stri=len(s_tris), n_sedge=len(s_edges),
                n_surf=int(is_surf.sum()), n_colors=len(colors), s_tris=s_tris, s_edges=s_edges)
    return T, colors, info


def alloc_contacts(n, n_stri, n_sedge, dev):
    C = Contacts()
    z = lambda shape, dtype=int: wp.zeros(shape, dtype=dtype, device=dev)
    C.vf_cnt = z(n); C.vf_tri = z((n, MAX_VF)); C.vf_key = z((n, MAX_VF))
    C.tf_cnt = z(n_stri); C.tf_v = z((n_stri, MAX_TF))
    C.ee_cnt = z(n_sedge); C.ee_e = z((n_sedge, MAX_EE))
    C.n_cand = z(2)
    C.cand_vf = z(max(n * MAX_VF // 2, 1), wp.vec2i)
    C.cand_ee = z(max(n_sedge * MAX_EE // 4, 1), wp.vec2i)
    C.d_min_v = z(n, float)
    C.d_min_t = z(n_stri, float)
    C.d_min_e = z(n_sedge, float)
    C.overflow = z(5)
    return C
