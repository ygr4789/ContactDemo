"""Scene parameters (dict) → Params struct.

All three methods start from the same scene values; only IPC changes the following (original IPC conventions):
  - the contact radius d̂ is small (default r/4) — IPC targets "actual distance 0", so it uses a small d̂
  - the query radius r_q stays OGC's (r_q_scale · r): it sets the per-detection motion cap, so it must not shrink with d̂.
    Because IPC lets surfaces get ~d̂ apart, more layers fall inside r_q -> the candidate buffers (model.py) are sized for that
  - κ is matched so that the force at d = radius/2 equals OGC's (contact_ipc.kappa_matching_ogc)
  - gamma is unused (CCD uses a fixed slackness of 0.9)
"""
import warp as wp
from .model import Params, METHODS, IPC
from .contact_ipc import kappa_matching_ogc

DEFAULTS = dict(
    dt=1.0 / 240, gravity=(0.0, -9.8, 0.0),
    mu_cloth=2.0e3, lam_cloth=2.0e3, k_bend=1.0e-4,       # cloth: StVK Lamé constants [N/m], bending [N·m]
    mu_tet=1.0e5, lam_tet=4.0e5,                          # tet: Neo-Hookean [Pa]
    r=0.01, k_c=2.0e3, r_q_scale=2.0, friction=0.2, eps_v=1.0e-2,
    gamma_p=0.45, gamma_r=0.85, ipc_dhat_scale=0.25,
    ground=None, sphere=None,                              # ground=y,  sphere=((cx,cy,cz), R)
)


def make_params(method_name, **kw):
    c = dict(DEFAULTS); c.update(kw)
    m = METHODS[method_name]
    P = Params()
    P.dt = c["dt"]; P.gravity = wp.vec3(*c["gravity"])
    P.mu_cloth, P.lam_cloth, P.k_bend = c["mu_cloth"], c["lam_cloth"], c["k_bend"]
    P.mu_tet, P.lam_tet = c["mu_tet"], c["lam_tet"]
    P.method = m
    r = c["r"]
    if m == IPC:
        P.r = c["ipc_dhat_scale"] * r
        P.k_c = kappa_matching_ogc(c["k_c"], r, P.r)
        P.gamma = 0.9
    else:
        P.r = r
        P.k_c = c["k_c"]
        P.gamma = c["gamma_p"] if method_name == "ogc" else c["gamma_r"]
    P.r_q = c["r_q_scale"] * r                         # same query radius for all methods
    P.friction = c["friction"]
    P.eps_u = c["eps_v"] * c["dt"]
    P.ground = 0 if c["ground"] is None else 1
    P.ground_y = 0.0 if c["ground"] is None else float(c["ground"])
    P.sphere = 0 if c["sphere"] is None else 1
    sc, sr = ((0.0, 0.0, 0.0), 0.0) if c["sphere"] is None else c["sphere"]
    P.sphere_c = wp.vec3(*sc); P.sphere_r = float(sr)
    return P, c
