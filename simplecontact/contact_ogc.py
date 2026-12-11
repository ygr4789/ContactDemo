"""The two core components of OGC (Offset Geometric Contact, Chen et al. 2025).

1) Block (feasible region) check — "which face to treat as in contact" (OGC §3.2–3.3)
   If the closest feature a of vertex v is
     - triangle interior → always inside the block (prism)
     - an edge         → edge block: has it not crossed past the two adjacent faces (OGC Eq. 9)
     - a vertex u      → vertex block: is it on the outer side of the planes perpendicular to all neighbor edges (OGC Eq. 8)
   Inside the block, x_v − c(x_v, a) ∥ normal → the contact force is perpendicular to the face.
   Source: Gaia TriMeshCollisionGeometry.cpp:7 checkFeasibleRegion, :91 checkEdgeFeasibleRegion,
         :155 checkVertexFeasibleRegion. (Newton does not do a block check for particle self-contact.)

2) 2-stage activation g(d) (OGC Eq. 18–20)
     d ≥ τ :  g = k/2 (r − d)²                  (quadratic, most contacts)
     d < τ :  g = −k' log d + b                (log barrier, diverges to infinity)
     C¹: k' = τ k (r − τ),  C²: τ = r/2   →  k' = k τ²
   Source: Newton PVK:727 evaluate_self_contact_force_norm (k' = τ² k, same as above)
         Gaia VBDClothPhysics.cpp:1533 (k' = 0.5 τ² k — half, so the force is discontinuous at d=τ; see docs/analysis.md)
"""
import warp as wp
from .model import Topo
from .geometry import FEAT_VA, FEAT_VB, FEAT_VC, FEAT_EAB, FEAT_EBC, FEAT_ECA

BLOCK_EPS = 1.0e-6


@wp.func
def ogc_activation(d: float, r: float, k: float):
    """Returns: (dg/dd, d²g/dd²). dg/dd < 0 means a repulsive force."""
    tau = 0.5 * r
    if d >= r:
        return 0.0, 0.0
    if d >= tau:
        return -k * (r - d), k
    kp = k * tau * (r - tau)          # = k τ²  (C¹ condition)
    dd = wp.max(d, 1.0e-9)
    return -kp / dd, kp / (dd * dd)


@wp.func
def vertex_block_contains(T: Topo, x: wp.array(dtype=wp.vec3), u: int, p: wp.vec3):
    """OGC Eq. 8: (p − x_u)·(x_u − x_u') ≥ 0  ∀ neighbor u'   (the sphere radius condition is handled by the energy)"""
    xu = x[u]
    for k in range(T.v_nbr_off[u], T.v_nbr_off[u + 1]):
        if wp.dot(p - xu, xu - x[T.v_nbr[k]]) < -BLOCK_EPS:
            return False
    return True


@wp.func
def edge_block_contains(T: Topo, x: wp.array(dtype=wp.vec3), e: int, p: wp.vec3):
    """OGC Eq. 9: the edge cylinder clipped by the planes perpendicular to the adjacent faces.
    For the foot q of the perpendicular from the opposite vertex o of an adjacent face onto the edge line, (p − q)·(q − x_o) ≥ 0."""
    ab = T.s_edges[e]
    xa = x[ab[0]]
    xb = x[ab[1]]
    t = xb - xa
    if wp.dot(p - xa, t) < 0.0 or wp.dot(p - xb, -t) < 0.0:   # slabs at both ends of the edge
        return False
    tn = wp.normalize(t)
    opp = T.s_edge_opp[e]
    for k in range(2):
        o = opp[k]
        if o >= 0:
            xo = x[o]
            q = xa + wp.dot(xo - xa, tn) * tn
            if wp.dot(p - q, q - xo) < -BLOCK_EPS:
                return False
    return True


@wp.func
def feature_key(T: Topo, t: int, feat: int):
    """Closest feature as a global key: vertex→v, edge→N+e, face→N+E+t. If the same feature
    is found from multiple triangles, it counts as a contact only once (Gaia ClothContactDetector.cpp:198)."""
    tri = T.s_tris[t]
    n = T.n
    ne = T.s_edges.shape[0]
    if feat == FEAT_VA:
        return tri[0]
    if feat == FEAT_VB:
        return tri[1]
    if feat == FEAT_VC:
        return tri[2]
    te = T.s_tri_edges[t]
    if feat == FEAT_EAB:
        return n + te[0]
    if feat == FEAT_EBC:
        return n + te[1]
    if feat == FEAT_ECA:
        return n + te[2]
    return n + ne + t


@wp.func
def in_block(T: Topo, x: wp.array(dtype=wp.vec3), key: int, p: wp.vec3):
    """Is p inside the OGC block U_a of the given feature key?"""
    n = T.n
    ne = T.s_edges.shape[0]
    if key < n:
        return vertex_block_contains(T, x, key, p)
    if key < n + ne:
        return edge_block_contains(T, x, key - n, p)
    return True                                           # triangle interior = prism block
