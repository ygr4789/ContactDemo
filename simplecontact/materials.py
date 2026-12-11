"""Elastic energy: per-vertex force f_i = -∂E/∂x_i and the 3x3 Hessian block H_ii.

VBD solves a local Newton per vertex, so only the "own block" H_ii is needed, not the full Hessian.
Only one energy model per type (simplification for learning):
  - cloth membrane: StVK          (same family as Gaia VBDCloth. Newton uses a stable Neo-Hookean membrane)
  - cloth bending: quadratic bending (Bergou et al. 2006) — constant Hessian, so the simplest.
             (Newton/Gaia use dihedral angle bending; here readability comes first)
  - volumetric tet: stable Neo-Hookean (Smith et al. 2018, log term omitted — same form as Newton PVK:180)

Common notation: F = Ds·Dm⁻¹, "shape function gradient" g_i of vertex i (i-th row of Dm⁻¹, g_0 = -Σ g_j).
  ∂F/∂x_i [δ] = δ g_iᵀ   →   f_i = -V·P·g_i
"""
import warp as wp


# ----------------------------------------------------------------------------- StVK membrane
@wp.func
def stvk_vertex(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, Dinv: wp.mat22, area: float,
                local: int, mu: float, lam: float):
    """Force and Hessian that one triangle's StVK membrane energy applies to a vertex (local=0,1,2).
    Ψ(F) = μ E:E + λ/2 tr(E)²,  E = ½(FᵀF − I),  P = F S,  S = 2μE + λ tr(E) I.
    Hessian (vertex block, derived):  H = A[(gᵀSg)·I + μ(g·g)·FFᵀ + (μ+λ)(Fg)(Fg)ᵀ]
    (if gᵀSg is negative it becomes indefinite under compression, so clamp it to 0 → guarantees PSD)
    """
    d1 = x1 - x0
    d2 = x2 - x0
    f0 = d1 * Dinv[0, 0] + d2 * Dinv[1, 0]          # first column of F
    f1 = d1 * Dinv[0, 1] + d2 * Dinv[1, 1]          # second column of F
    g = wp.vec2(0.0)
    if local == 1:
        g = wp.vec2(Dinv[0, 0], Dinv[0, 1])
    elif local == 2:
        g = wp.vec2(Dinv[1, 0], Dinv[1, 1])
    else:
        g = -wp.vec2(Dinv[0, 0] + Dinv[1, 0], Dinv[0, 1] + Dinv[1, 1])
    E00 = 0.5 * (wp.dot(f0, f0) - 1.0)
    E11 = 0.5 * (wp.dot(f1, f1) - 1.0)
    E01 = 0.5 * wp.dot(f0, f1)
    tr = E00 + E11
    S = wp.mat22(2.0 * mu * E00 + lam * tr, 2.0 * mu * E01,
                 2.0 * mu * E01, 2.0 * mu * E11 + lam * tr)
    Sg = S * g
    Fg = f0 * g[0] + f1 * g[1]
    force = -area * (f0 * Sg[0] + f1 * Sg[1])
    gSg = wp.max(wp.dot(g, Sg), 0.0)
    FFt = wp.outer(f0, f0) + wp.outer(f1, f1)
    H = area * (gSg * wp.identity(3, float) + mu * wp.dot(g, g) * FFt + (mu + lam) * wp.outer(Fg, Fg))
    return force, H


# ----------------------------------------------------------------------------- quadratic bending
@wp.func
def bending_vertex(xs0: wp.vec3, xs1: wp.vec3, xs2: wp.vec3, xs3: wp.vec3, w: wp.vec4, c: float,
                   local: int, kb: float):
    """E = ½ kb c (Σ_j w_j x_j)²  (Bergou 2006: in a flat rest state Σ w_j x_j = 0 = mean curvature normal).
    f_i = -kb c w_i (Σ_j w_j x_j),  H_ii = kb c w_i² I  (constant)."""
    s = xs0 * w[0] + xs1 * w[1] + xs2 * w[2] + xs3 * w[3]
    wi = w[local]
    return -kb * c * wi * s, kb * c * wi * wi * wp.identity(3, float)


# ----------------------------------------------------------------------------- stable Neo-Hookean tet
@wp.func
def neohookean_vertex(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, Dinv: wp.mat33, vol: float,
                      local: int, mu: float, lam: float):
    """Ψ = μ/2 (tr(FᵀF) − 3) + λ'/2 (J − α)²,  λ' = λ + μ,  α = 1 + μ/λ'.
    P = μF + λ'(J−α)·cof(F),  cof(F) columns = [f1×f2, f2×f0, f0×f1].
    Hessian (vertex block): det(F + t·δgᵀ) is linear in t, so the second-derivative term of J is exactly 0 →
        H = V[μ(g·g) I + λ'(cof·g)(cof·g)ᵀ]   (always PSD)
    """
    d1 = x1 - x0
    d2 = x2 - x0
    d3 = x3 - x0
    # j-th column of F: f_j = Σ_k d_k Dinv[k, j]
    f0 = d1 * Dinv[0, 0] + d2 * Dinv[1, 0] + d3 * Dinv[2, 0]
    f1 = d1 * Dinv[0, 1] + d2 * Dinv[1, 1] + d3 * Dinv[2, 1]
    f2 = d1 * Dinv[0, 2] + d2 * Dinv[1, 2] + d3 * Dinv[2, 2]
    g = wp.vec3(0.0)
    if local == 0:
        g = -(wp.vec3(Dinv[0, 0], Dinv[0, 1], Dinv[0, 2]) + wp.vec3(Dinv[1, 0], Dinv[1, 1], Dinv[1, 2])
              + wp.vec3(Dinv[2, 0], Dinv[2, 1], Dinv[2, 2]))
    else:
        r = local - 1
        g = wp.vec3(Dinv[r, 0], Dinv[r, 1], Dinv[r, 2])
    lam_p = lam + mu
    alpha = 1.0 + mu / lam_p
    J = wp.dot(f0, wp.cross(f1, f2))
    cofg = wp.cross(f1, f2) * g[0] + wp.cross(f2, f0) * g[1] + wp.cross(f0, f1) * g[2]
    Fg = f0 * g[0] + f1 * g[1] + f2 * g[2]
    force = -vol * (mu * Fg + lam_p * (J - alpha) * cofg)
    H = vol * (mu * wp.dot(g, g) * wp.identity(3, float) + lam_p * wp.outer(cofg, cofg))
    return force, H


# ----------------------------------------------------------------------------- rest-state preprocessing (numpy)
def precompute_tris(x, tris):
    """Per triangle: inverse of the 2D rest edge matrix Dm (in an in-plane frame t1, t2) and rest area."""
    import numpy as np
    x = np.asarray(x, np.float64)
    e1, e2 = x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]
    t1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    n = np.cross(e1, e2)
    t2 = np.cross(n / np.linalg.norm(n, axis=1, keepdims=True), t1)
    dot = lambda a, b: np.sum(a * b, axis=1)
    Dm = np.stack([np.stack([dot(e1, t1), dot(e2, t1)], 1),
                   np.stack([dot(e1, t2), dot(e2, t2)], 1)], 1)      # columns of the 2D rest coordinates = edges
    return np.linalg.inv(Dm).astype(np.float32), (0.5 * np.linalg.norm(n, axis=1)).astype(np.float32)


def precompute_tets(x, tets):
    """Per tet: inverse rest edge matrix Dm^-1 and rest volume."""
    import numpy as np
    x = np.asarray(x, np.float64)
    Dm = np.stack([x[tets[:, k]] - x[tets[:, 0]] for k in (1, 2, 3)], 2)
    return np.linalg.inv(Dm).astype(np.float32), (np.abs(np.linalg.det(Dm)) / 6).astype(np.float32)


def precompute_bending(x, edges, opp, tris):
    """Per interior edge: stencil (x0,x1: the edge, x2,x3: opposite vertices) and coefficients w(4), c = 3/(A0+A1)."""
    import numpy as np
    x = np.asarray(x, np.float64)
    edges, opp = np.asarray(edges), np.asarray(opp)
    keep = (opp[:, 0] >= 0) & (opp[:, 1] >= 0)                         # boundary edges have no bending stencil
    i0, i1, o0, o1 = edges[keep, 0], edges[keep, 1], opp[keep, 0], opp[keep, 1]
    x0, x1, x2, x3 = x[i0], x[i1], x[o0], x[o1]
    e0, e1, e2, e3, e4 = x1 - x0, x2 - x0, x3 - x0, x2 - x1, x3 - x1

    def cot(a, b):
        return np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12)
    c01, c02, c03, c04 = cot(e0, e1), cot(e0, e2), cot(-e0, e3), cot(-e0, e4)
    w = np.stack([c03 + c04, c01 + c02, -c01 - c03, -c02 - c04], 1)
    A = 0.5 * (np.linalg.norm(np.cross(e0, e1), axis=1) + np.linalg.norm(np.cross(e0, e2), axis=1))
    return (np.stack([i0, i1, o0, o1], 1).astype(np.int32).reshape(-1, 4), w.astype(np.float32).reshape(-1, 4),
            (3.0 / A).astype(np.float32))
