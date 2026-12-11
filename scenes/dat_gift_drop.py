"""Wrapped gift box drop (approximates DAT paper Fig. 12 / Newton example_softbody_gift.py, scaled 0.2, y up):
four stacked soft blocks tied together by two perpendicular closed cloth straps fall onto the ground.
What to watch: the free fall before the impact. Nothing pushes the parts together while falling, yet they are all
within the contact radius of each other (block gaps and strap offsets ~ r):
  - OGC (= "Isotropic-DAT"): the spherical bound b_v = gamma_p * d_min caps every vertex near a contact -> falls too slowly
    ("overdamped" in the paper)
  - Planar-DAT / mini-IPC: motion that does not approach a neighbor is not truncated -> free fall
`lag` = center-of-mass height minus the analytic free fall (until the impact) [m]; 0 = perfect free fall."""
import numpy as np
from simplecontact import mesh as M

BX, BY, BZ = 0.4, 0.2, 0.4             # one block [m]; four are stacked along y
CELL, R = 0.04, 0.005                  # tet cell size, contact radius
GAP = 0.006                            # gaps: between blocks, block -> strap 1, strap 1 -> strap 2 (just above r:
                                       # tightly wrapped, so OGC's d_min ~ GAP everywhere)
Y0, G = 1.0, 9.8                       # bottom of the stack; impact at ~0.45 s with ~4.4 m/s = 3.7 mm/step at
                                       # dt = 1/1200, below DAT's per-step cap 0.5·gamma_r·r_q = 4.25 mm but above
                                       # OGC's bound gamma_p·d_min ~ 2.7 mm -> only OGC should lag
VIEW = dict(look_at=(0.0, 0.85, 0.0), zoom=0.45)

def build():
    blocks = []
    for i in range(4):
        blocks.append(M.tet_box(int(BX / CELL) + 1, int(BY / CELL) + 1, int(BZ / CELL) + 1, (BX, BY, BZ),
                                origin=(-BX / 2, Y0 + i * (BY + GAP), -BZ / 2), density=100.0))
    top = Y0 + 4 * BY + 3 * GAP
    cy = (Y0 + top) / 2
    hy = (top - Y0) / 2
    s1 = M.strap_loop(7, BX / 2 + GAP, hy + GAP, 0.12, 0.02, center=(0.0, cy, 0.0), axis="x")
    s2 = M.strap_loop(7, BZ / 2 + 2 * GAP, hy + 2 * GAP, 0.12, 0.02, center=(0.0, cy, 0.0), axis="z")
    mesh = M.Mesh.merge(blocks + [s1, s2])
    y_com0 = float((mesh.mass * mesh.x[:, 1]).sum() / mesh.mass.sum())
    t_hit = np.sqrt(2 * (Y0 - 2 * GAP) / G)                      # the lower strap reaches the ground

    def track(x, t):
        com = float((mesh.mass * x[:, 1]).sum() / mesh.mass.sum())
        tt = min(t, t_hit)
        return dict(com_y=com, lag=float(com - (y_com0 - 0.5 * G * tt * tt)) if t <= t_hit else float("nan"))

    return dict(mesh=mesh, track=track,
                params=dict(r=R, ground=0.0, friction=0.5, dt=1.0 / 1200, mu_cloth=1.0e5, lam_cloth=1.0e5,
                            mu_tet=2.0e4, lam_tet=8.0e4),            # stiff straps: they stay tight
                frames=150, substeps=20, iterations=10)
