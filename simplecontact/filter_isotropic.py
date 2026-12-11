"""OGC penetration prevention = Isotropic Divide-and-Truncate (OGC §3.7, Eq. 21–27, Alg. 3).

  b_v = γ_p · min(d_min,v , min_{e∋v} d_min,e , min_{t∋v} d_min,t)      (Eq. 21)
  if the accumulated displacement from the detection-time position x_det exceeds b_v, truncate to the sphere surface   (Eq. 27)
  → if each side moves at most γ_p < ½ of its distance, they cannot meet even when rushing toward each other.
Source: Gaia VBDClothPhysics.cpp:779-816 (b_v), :1223 applyConservativeBoundTruncation
      (Newton has no such per-vertex bound, only a uniform cap of 0.5·γ_r·r_q)
"""
import warp as wp
from .model import Topo, Params, Contacts
from .contact import collider_distance
from .filter_common import add_stats


@wp.kernel
def compute_bounds(T: Topo, P: Params, C: Contacts, x: wp.array(dtype=wp.vec3), b: wp.array(dtype=float)):
    v = wp.tid()
    if T.is_surf[v] == 0:                 # interior tet vertices are irrelevant to surface contact
        b[v] = 1.0e9
        return
    d = C.d_min_v[v]                                            # Eq. 22
    for k in range(T.v_sedge_off[v], T.v_sedge_off[v + 1]):     # Eq. 23-24
        d = wp.min(d, C.d_min_e[T.v_sedge[k] // 4])
    for k in range(T.v_stri_off[v], T.v_stri_off[v + 1]):       # Eq. 25-26
        d = wp.min(d, C.d_min_t[T.v_stri[k] // 4])
    d = wp.min(d, collider_distance(x[v], P))                    # static colliders are treated the same way
    b[v] = P.gamma * wp.max(d, 0.0)


@wp.kernel
def truncate(base: wp.array(dtype=wp.vec3), prop: wp.array(dtype=wp.vec3), x_det: wp.array(dtype=wp.vec3),
             b: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), stats: wp.array(dtype=float)):
    i = wp.tid()
    bi = base[i]                              # base and x may be the same array → read it first
    d = prop[i] - bi
    L = wp.length(d)
    if L == 0.0:
        return
    acc = prop[i] - x_det[i]                  # accumulated displacement since detection
    la = wp.length(acc)
    xi = prop[i]
    if la > b[i]:
        xi = x_det[i] + acc * (b[i] / la)
    x[i] = xi
    add_stats(stats, L, wp.length(xi - bi), la > b[i])


class IsotropicFilter:
    name = "Isotropic (OGC)"

    def __init__(self, sim):
        self.sim = sim
        self.b = wp.zeros(sim.n, dtype=float, device=sim.dev)

    def on_detect(self):
        s = self.sim
        wp.launch(compute_bounds, s.n, inputs=[s.T, s.P, s.C, s.x, self.b], device=s.dev)

    def apply(self, base, prop):
        s = self.sim
        wp.launch(truncate, s.n, inputs=[base, prop, s.x_det, self.b, s.x, s.stats], device=s.dev)
