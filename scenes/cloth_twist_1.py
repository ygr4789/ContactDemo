"""Paper scale: twist a 10k-vertex cloth strip 8 turns, then release it (approximates OGC Fig.12 / DAT Fig.14).
What to watch: after release (t > 8.5 s, run until t = 20 s), how fast each method lets the coiled strip unwind.
  - mini-IPC: one global CCD step size for all vertices -> the whole strip stalls
  - OGC: spherical per-vertex bound also cuts tangential sliding -> sticky, slow unwinding
  - Planar-DAT: only the approaching component is truncated -> unwinds fastest"""
import numpy as np
from simplecontact import mesh as M

NX, NZ, LX, LZ = 200, 50, 2.0, 0.5          # 10,000 vertices, edge length ~0.01
OMEGA = np.pi        # rotation speed of the right end [rad/s]
T_TWIST = 8.0        # -> 8 turns
T_HOLD = 0.5         # hold, then release the right end
VIEW = dict(zoom=1.2)  # view.py camera

def build():
    c = M.cloth_grid(NX, NZ, LX, LZ, origin=(0.0, 0.5, -LZ / 2))
    left = np.arange(NZ)
    right = (NX - 1) * NZ + np.arange(NZ)
    pinned = np.concatenate([left, right])
    x0 = c.x[pinned].copy()
    center = np.array([LX, 0.5, 0.0])

    def pin_fn(t):
        th = OMEGA * min(t, T_TWIST)
        R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
        p = x0.copy()
        p[NZ:] = (x0[NZ:] - center) @ R.T + center
        return p

    def track(x, t):
        e = x[right[-1]] - x[right[0]]                     # angle of the right-end edge in the yz plane
        return dict(angle=float(np.arctan2(e[1], e[2])))

    return dict(
        mesh=c, params=dict(gravity=(0.0, 0.0, 0.0), friction=0.1, r=0.0025, k_bend=1e-5, dt=1.0 / 480),
        pinned=pinned, pin_fn=pin_fn, release=(right, T_TWIST + T_HOLD), track=track,
        frames=1200, substeps=8, iterations=10, check_every=5,   # dt 1/480 so the end moves < bound per step
    )
