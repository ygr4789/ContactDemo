"""Paper scale: 50 cloth sheets (245k vertices) fall onto a sphere and pile up on the ground (approximates OGC Fig.10).
What to watch: zero penetrations with 50 stacked layers; step time and kept-displacement ratio as the pile grows."""
import numpy as np
from simplecontact import mesh as M

N_LAYERS, RES, SIZE = 50, 70, 0.6            # 50 x 70 x 70 = 245,000 vertices
GAP = 0.012                                   # initial vertical spacing between sheets
VIEW = dict(look_at=(0.3, 0.26, 0.3), zoom=1.1)  # view.py camera: closer on the pile around the sphere

def build():
    cloths = []
    for k in range(N_LAYERS):
        c = M.cloth_grid(RES, RES, SIZE, SIZE, origin=(0.0, 0.0, 0.0))
        a = 0.13 * k                                       # rotate each sheet a little more than the one below
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        c.x = ((c.x - [SIZE / 2, 0, SIZE / 2]) @ R.T + [0.3, 0.35 + GAP * k, 0.3]).astype(np.float32)
        cloths.append(c)
    return dict(
        mesh=M.Mesh.merge(cloths),
        params=dict(ground=0.0, sphere=((0.3, 0.15, 0.3), 0.15), friction=0.3, r=0.003, dt=1.0 / 480),
        frames=150, substeps=8, iterations=10, check_every=10,   # dt 1/480: falling sheets move < r_q per step
    )
