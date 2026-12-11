"""Free fall of a sewn two-sheet "envelope" (sheets in contact the whole time) next to a single sheet.
What to watch: both should fall exactly like y0 - g t^2 / 2, since nothing ever pushes the sheets against each other.
  - OGC: the spherical bound b_v = gamma_p * d_min limits motion in every direction, including the shared tangential fall,
    so the envelope (d_min = gap) is expected to lag behind free fall, more than the single sheet (d_min = r_q)
  - Planar-DAT: the sheets do not approach each other, so the planes do not truncate the fall (only the uniform cap applies)
  - mini-IPC: no time of impact along the fall, alpha = 1 (only the uniform cap applies)
`lag_*` = actual mean height minus the analytic free-fall height [m] (0 = perfect free fall, > 0 = falling too slowly).
dt = 1/960 keeps the free-fall step (g t dt < 5 mm over 0.5 s) below the per-detection caps of all three methods, so only the
contact-dependent truncation is tested (with dt = 1/240 every method, even for the single sheet, hits a ~2 m/s speed limit:
about two cap lengths per step)."""
import numpy as np
from simplecontact import mesh as M

N, SIZE, R = 21, 0.4, 0.005          # 21x21 grid per sheet, edge 0.02, contact radius 0.005
GAP = R                               # interior gap between the two sheets: in contact range (d < r_q) everywhere
Y0, G = 1.0, 9.8
VIEW = dict(look_at=(0.5, 0.55, 0.0), zoom=0.55)   # view.py camera: keep the whole fall in view

def build():
    env = M.cloth_envelope(N, N, SIZE, SIZE, GAP, origin=(0.0, Y0, 0.0))
    single = M.cloth_grid(N, N, SIZE, SIZE, origin=(0.6, Y0, 0.0), plane="xy")
    mesh = M.Mesh.merge([env, single])
    n_env = len(env.x)
    y_env0 = float(env.x[:, 1].mean()); y_one0 = float(single.x[:, 1].mean())

    def track(x, t):
        free = 0.5 * G * t * t
        return dict(lag_envelope=float(x[:n_env, 1].mean() - (y_env0 - free)),
                    lag_single=float(x[n_env:, 1].mean() - (y_one0 - free)))

    return dict(mesh=mesh, params=dict(r=R, friction=0.0, dt=1.0 / 960), track=track,
                frames=30, substeps=16, iterations=10)
