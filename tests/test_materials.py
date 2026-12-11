"""Check material forces/Hessians by finite differences: since f = -∂E/∂x_i, Hessian ≈ -∂f/∂x_i (StVK is checked in a stretched state because of the clamp)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import warp as wp
from simplecontact import materials as M

wp.init()


@wp.kernel
def k_stvk(x: wp.array(dtype=wp.vec3), Dinv: wp.mat22, area: float, local: int,
           f: wp.array(dtype=wp.vec3), H: wp.array(dtype=wp.mat33)):
    ff, hh = M.stvk_vertex(x[0], x[1], x[2], Dinv, area, local, 1.0, 2.0)
    f[0] = ff
    H[0] = hh


@wp.kernel
def k_nh(x: wp.array(dtype=wp.vec3), Dinv: wp.mat33, vol: float, local: int,
         f: wp.array(dtype=wp.vec3), H: wp.array(dtype=wp.mat33)):
    ff, hh = M.neohookean_vertex(x[0], x[1], x[2], x[3], Dinv, vol, local, 1.0, 3.0)
    f[0] = ff
    H[0] = hh


def run(kernel, xs, extra, local):
    xa = wp.array(xs, dtype=wp.vec3, device="cpu")
    f = wp.zeros(1, dtype=wp.vec3, device="cpu"); H = wp.zeros(1, dtype=wp.mat33, device="cpu")
    wp.launch(kernel, 1, inputs=[xa, *extra, local, f, H], device="cpu")
    return f.numpy()[0].astype(np.float64), H.numpy()[0].astype(np.float64)


def fd_check(kernel, rest, deformed, extra, n):
    worst = 0.0
    for local in range(n):
        f0, H = run(kernel, deformed, extra, local)
        Hfd = np.zeros((3, 3))
        h = 1e-3
        for k in range(3):
            xp = deformed.copy(); xp[local, k] += h
            xm = deformed.copy(); xm[local, k] -= h
            Hfd[:, k] = -(run(kernel, xp, extra, local)[0] - run(kernel, xm, extra, local)[0]) / (2 * h)
        err = np.abs(H - Hfd).max() / max(np.abs(Hfd).max(), 1e-9)
        worst = max(worst, err)
    return worst


rng = np.random.default_rng(0)
# triangle: stretched state (tension) -> gᵀSg > 0, so the clamp does not trigger
tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
Dinv, area = M.precompute_tris(tri.astype(np.float64), np.array([[0, 1, 2]]))
deformed = (tri * 1.3 + rng.normal(0, 0.05, tri.shape)).astype(np.float32)
f_rest, _ = run(k_stvk, tri, [wp.mat22(*Dinv[0].flatten()), float(area[0])], 1)
print("StVK rest force (≈0):", np.abs(f_rest).max())
print("StVK Hessian FD rel err:", fd_check(k_stvk, tri, deformed, [wp.mat22(*Dinv[0].flatten()), float(area[0])], 3))

tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
TD, vol = M.precompute_tets(tet.astype(np.float64), np.array([[0, 1, 2, 3]]))
deformed = (tet + rng.normal(0, 0.1, tet.shape)).astype(np.float32)
extra = [wp.mat33(*TD[0].flatten()), float(vol[0])]
f_rest, _ = run(k_nh, tet, extra, 2)
print("NH rest force (≈0):", np.abs(f_rest).max())
print("NH Hessian FD rel err:", fd_check(k_nh, tet, deformed, extra, 4))

# bending: Σ w_j x_j must be 0 on a flat grid
from simplecontact.mesh import cloth_grid, edges_of
m = cloth_grid(5, 5, 1.0, 1.0)
e, o = edges_of(m.tris)
st, w, c = M.precompute_bending(m.x.astype(np.float64), e, o, m.tris)
s = np.einsum("ij,ijk->ik", w, m.x[st])
print("bending flat residual (≈0):", np.abs(s).max(), " stencils:", len(st))
