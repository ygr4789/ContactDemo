"""Cloth unrolling under gravity (approximates DAT paper Fig. 11): a rolled strip is released above a prism-shaped
collider, lands on its slope, rolls down and unrolls.
What to watch: how freely the roll unwinds while its layers are in dense, sliding self-contact.
  - OGC (= "Isotropic-DAT" in the DAT paper): the spherical bound also limits the sliding between layers -> slower unrolling
  - Planar-DAT: only the approach between layers is truncated -> natural falling/unrolling
  - mini-IPC: one global CCD step size -> the closest pair anywhere slows everything
The prism is a pinned (static) triangle mesh, so the ordinary self-contact code handles cloth-prism contact.
`spread` = horizontal extent of the strip [m] (grows as it unrolls), `com_y` = strip center-of-mass height [m]."""
import numpy as np
from simplecontact import mesh as M

NS, NW, L, W = 100, 30, 1.0, 0.3      # strip 1.0 x 0.3 m, 100 x 30 = 3,000 vertices / 5,742 triangles (paper: ~3k / 5.7k)
R0, PITCH, R = 0.03, 0.005, 0.0025     # inner radius, layer spacing (> r: no initial contact force, < r_q: candidates)
HALF_W, H = 0.3, 0.25                  # prism: base half-width, height (slope ~40 deg), ridge along z
VIEW = dict(look_at=(0.35, 0.1, 0.0), zoom=0.9)

def build():
    # the outer end is tucked on the slope side of the roll (slope normal points to ~50 deg, so the contact point is at
    # ~-130 deg): it lands under the roll and gets caught, so the roll unwinds as it rolls down toward +x
    roll = M.cloth_spiral(NS, NW, L, W, R0, PITCH, center=(0.11, 0.29, 0.0), end_angle=np.radians(-145.0))
    prism = M.tent(31, 17, HALF_W, H, 0.8)
    mesh = M.Mesh.merge([roll, prism])
    n = len(roll.x)
    pinned = np.arange(n, n + len(prism.x))

    def track(x, t):
        s = x[:n]
        return dict(spread=float(s[:, 0].max() - s[:, 0].min()), com_y=float(s[:, 1].mean()))

    return dict(mesh=mesh, pinned=pinned, track=track,
                params=dict(r=R, ground=0.0, friction=0.5, dt=1.0 / 600),
                frames=360, substeps=10, iterations=10)
