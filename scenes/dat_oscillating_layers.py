"""Oscillating cloth layers (approximates DAT paper Fig. 15): three stacked horizontal sheets, the left edge of each
is fixed, the right edge moves up and down sinusoidally. The layers stay in close contact the whole time.
What to watch: how far the wave travels into the sheets.
  - OGC (= "Isotropic-DAT"): the spherical bound damps the oscillation -> smaller amplitude away from the driven edge
  - Planar-DAT: only the approach between layers is truncated -> more responsive wave propagation
`y_mid` = height of the middle of the top sheet [m] (oscillates around the rest height).
In this approximation the difference is moderate: OGC keeps ~30% less kinetic energy (amplitude of the center is
similar; the drive has to stay below the OGC bound, see AMP)."""
import numpy as np
from simplecontact import mesh as M

NX, NZ, SIZE = 48, 49, 0.5        # 3 sheets x 2,352 vertices = 7,056 vertices / 13,536 triangles (paper: ~7k / 14k)
GAP, R = 0.005, 0.003             # layer spacing (> r, < r_q), contact radius
Y0 = 0.5
AMP, FREQ = 0.02, 5.0             # oscillation of the right edge [m], [Hz]: peak edge speed 0.63 m/s = 2.1 mm/step at
                                  # dt = 1/300 (paper), just below the OGC bound 0.45 * GAP. Pinned vertices bypass the
                                  # filters, so they must not outrun it: with 0.1 m / 2 Hz, OGC penetrated after 2.2 s.
VIEW = dict(zoom=1.1)

def build():
    sheets = [M.cloth_grid(NX, NZ, SIZE, SIZE, origin=(0.0, Y0 + k * GAP, -SIZE / 2)) for k in range(3)]
    mesh = M.Mesh.merge(sheets)
    n = NX * NZ
    left = np.concatenate([k * n + np.arange(NZ) for k in range(3)])
    right = np.concatenate([k * n + (NX - 1) * NZ + np.arange(NZ) for k in range(3)])
    pinned = np.concatenate([left, right])
    x0 = mesh.x[pinned].copy()
    is_right = np.arange(len(pinned)) >= len(left)
    mid = 2 * n + (NX // 2) * NZ + NZ // 2                   # center vertex of the top sheet

    def pin_fn(t):
        p = x0.copy()
        p[is_right, 1] += AMP * np.sin(2 * np.pi * FREQ * t)
        return p

    def track(x, t):
        return dict(y_mid=float(x[mid, 1]))

    return dict(mesh=mesh, pinned=pinned, pin_fn=pin_fn, track=track,
                params=dict(r=R, friction=0.2, dt=1.0 / 300),
                frames=360, substeps=5, iterations=10)
