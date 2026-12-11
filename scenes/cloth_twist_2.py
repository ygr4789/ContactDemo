"""Twist a square cloth by half a circle with a LARGE contact radius (approximates OGC paper Fig. 2: 1 m square,
200 x 200 grid, fixed contact radius 5 mm ~ one edge length, for IPC and OGC alike).
What to watch: the IPC contact model is a capsule around every face, so a vertex also touches the faces of its 2-ring
neighbors; with a radius this large the barrier pushes neighbors apart and its forces are not normal to the faces
  - mini-IPC (d̂ = r here, not r/4): stretching / bulging of the vertices and oscillation
  - OGC / Planar-DAT: the offset blocks only produce forces normal to the faces -> smooth, stable
`stretch` = max edge length / rest edge length, `roughness_mm` = mean |x - average of its 4 grid neighbors| [mm]
(vertex bulging), `ke` (kinetic energy) shows the oscillation."""
import numpy as np
from simplecontact import mesh as M

N, SIZE, R = 200, 1.0, 0.005          # 40,000 vertices, edge ~5 mm, contact radius 5 mm (paper Fig. 2)
OMEGA = np.pi / 5                     # rotation speed of the right edge [rad/s]: the corners move 0.65 mm/step, below the
T_TWIST = 5.0                         # OGC bound (~1.5 mm at rest, d_min ~ 3.4 mm); pinned vertices bypass the filters, and
                                      # at pi/2 rad/s OGC left the row next to the pins behind (edges stretched 14x)
                                      # -> half a circle in 5 s, then held
VIEW = dict(zoom=1.1)

def build():
    c = M.cloth_grid(N, N, SIZE, SIZE, origin=(0.0, 0.5, -SIZE / 2))
    left = np.arange(N)
    right = (N - 1) * N + np.arange(N)
    pinned = np.concatenate([left, right])
    x0 = c.x[pinned].copy()
    center = np.array([SIZE, 0.5, 0.0])
    e, _ = M.edges_of(c.tris)
    rest = np.linalg.norm(c.x[e[:, 0]] - c.x[e[:, 1]], axis=1)

    def pin_fn(t):
        th = OMEGA * min(t, T_TWIST)
        Rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
        p = x0.copy()
        p[N:] = (x0[N:] - center) @ Rx.T + center
        return p

    def track(x, t):
        g = x.reshape(N, N, 3)                       # grid-scale bumpiness: |x - mean of its 4 grid neighbors|
        lap = g[1:-1, 1:-1] - 0.25 * (g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2])
        return dict(stretch=float((np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / rest).max()),
                    roughness_mm=1e3 * float(np.linalg.norm(lap, axis=-1).mean()))

    return dict(
        mesh=c, params=dict(gravity=(0.0, 0.0, 0.0), r=R, friction=0.1, dt=1.0 / 480, ipc_dhat_scale=1.0,
                    mu_cloth=5.0e2, lam_cloth=5.0e2),   # 4x softer membrane than the default: the IPC artifact is
                                                         # visible at 2e3 too, but much clearer here (roughness 3-12x OGC)
        pinned=pinned, pin_fn=pin_fn, track=track,
        frames=420, substeps=8, iterations=10, check_every=5,
    )
